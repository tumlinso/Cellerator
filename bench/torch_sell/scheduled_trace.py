#!/usr/bin/env python3
"""Verify and reduce address-aware fixed-budget SELL upload traces."""

import argparse
from itertools import accumulate
import json
from pathlib import Path
import sqlite3

from allocation_trace import (PASSES, attribution, descriptor, packet_rows, phase_data, ranges,
                              read_api, read_gpu, require)


COPY_PREFIX = "sell-copy/"


def identify_copies(copies, api, marks, owners, order):
    """Associate each copy with its pinned source and the actual destination."""
    host_copy = {corr: (start, end, tid) for start, end, _, tid, corr, status in api if not status}
    remaining = list(range(len(order)))
    covered = [[] for _ in order]
    groups = [[] for _ in order]
    spans = [None] * len(order)
    for activity in copies:
        *_, size, _, _, corr = activity
        begin, end, thread = host_copy[corr]
        wrappers = [mark for mark in marks if mark[3] == thread and mark[1] <= begin <= end <= mark[2]]
        require(len(wrappers) == 1, f"unassociated H2D call {corr}, {size} B")
        _, src, dst, count = wrappers[0][0].split("/")
        src, dst = int(src, 16), int(dst, 16)
        require(size == int(count), f"CUDA span and tag disagree at H2D call {corr}")
        source = [(k, src-base) for k, (base, n) in enumerate(owners) if 0 <= src-base <= n-size]
        require(len(source) == 1, f"H2D call {corr} is outside the provisioned pinned packets")
        identity, offset = source[0]
        i = next((idx for idx in remaining if order[idx] == identity), None)
        require(i is not None, f"extra H2D copy for packet identity {identity}")
        full = owners[identity][1]
        previous = covered[i]
        lo, hi = offset, offset+size
        require(all(hi <= a or b <= lo for a, b in previous), f"duplicate copy in packet {i}")
        previous.append((lo, hi))
        groups[i].append(activity)
        destination = dst-offset
        require(not destination % 32 and (spans[i] is None or spans[i] == destination),
                f"packet {i} has no consistent aligned device span")
        spans[i] = destination
        if sum(b-a for a, b in previous) == full:
            remaining.remove(i)
    require(not remaining, f"incomplete packet uploads {remaining}")
    return groups, covered, spans


def verify_lifetimes(rows, ranges_by_packet, spans, reservation, arena_bytes, label):
    if arena_bytes:
        arenas = [event for event in reservation["events"] if event["delta_bytes"] == arena_bytes
                  and all(event["address"] <= addr <= event["address"]+arena_bytes-row["packed_bytes"]
                          for addr, row in zip(spans, rows))]
        require(len(arenas) == 1, f"{label}: no single fixed device arena contains every transferred packet")
        base = arenas[0]["address"]
    else:
        base = min(spans)
    live = []
    for i, (row, copied, start) in enumerate(zip(rows, ranges_by_packet, spans)):
        row["device_offset_bytes"] = start-base
        for segment, (lo, hi) in zip(row["segments"], copied):
            segment["packet_offset_bytes"] = lo
            lower, upper = start+lo, start+hi
            for older, old_start in zip(rows[:i], spans[:i]):
                if lower < old_start+older["packed_bytes"] and old_start < upper:
                    require(older["reader_end_ns"] <= segment["start_ns"],
                            f"{label}: upload for {i} overwrites {older['packet']} before final reader")
            live.extend(((segment["start_ns"], hi-lo), (row["reader_end_ns"], lo-hi)))
    high_water = max(accumulate(change for _, change in sorted(live)), default=0)
    require(not arena_bytes or high_water <= arena_bytes, f"{label}: live bytes exceed arena")
    return high_water


def reduce_trace(path, measures):
    results = []
    owners = tuple(zip(measures["host_addresses"], measures["packet_bytes"]))
    db_path = path.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(db_path, uri=True) as db:
        all_ranges = ranges(db)
        for span in (r for r in all_ranges if PASSES.fullmatch(r[0] or "")):
            label, start, end, _ = span
            fixture, arm, phase = descriptor(label)
            require(phase == "cold", f"unexpected trace pass {label}")
            order = measures["fixtures"][fixture]
            kernels, copies = read_gpu(db, start, end)
            require(all(op[1] <= end for op in kernels + copies), f"{label}: incomplete GPU bracket")
            require(len({copy[3] for copy in copies}) == 1, f"{label}: expected exactly one H2D stream")
            pinned = db.execute("""
                SELECT m.srcKind, count(*) FROM CUPTI_ACTIVITY_KIND_MEMCPY m
                WHERE m.copyKind=1 AND m.start >= ? AND m.start < ? GROUP BY m.srcKind
                """, (start, end)).fetchall()
            kind = db.execute("SELECT id FROM ENUM_CUDA_MEM_KIND WHERE lower(label) LIKE '%pinned%'").fetchall()
            require(len(kind) == 1 and pinned == [(kind[0][0], len(copies))],
                    f"{label}: unexpected host memory kinds {pinned}")
            api = read_api(db, start, end)
            marks = [r for r in all_ranges if r[0] and r[0].startswith(COPY_PREFIX) and start <= r[1] < end]
            groups, covered, spans = identify_copies(copies, api, marks, owners, order)
            rows = packet_rows(kernels, copies, "".join("ABCD"[i%4] for i in order),
                               start, label, groups=groups)
            arena = 0 if arm == "torch_owned" else measures["input_capacity_bytes"][fixture]
            data = phase_data(db, label, phase, rows, span, start, all_ranges, api, 0)
            live = verify_lifetimes(rows, covered, spans, data["device_reservation_delta"], arena, label)
            counts = attribution(api, all_ranges, start, end, start)["counts"]
            require(not counts.get("host_free_or_unregister"), f"{label}: timed pass freed pinned storage")
            data.update(fixture=fixture, arm=arm, arena_bytes=arena, peak_live_input_bytes=live)
            # Retain useful relative placements while dropping process addresses.
            if data["device_reservation_delta"]:
                for event in data["device_reservation_delta"]["events"]:
                    event.pop("address")
            results.append(data)
    require(len(results) == len(measures["runs"]), "trace pass count differs from harness")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--measures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    measures = json.loads(args.measures.read_text())
    passes = reduce_trace(args.trace, measures)
    args.output.write_text(json.dumps({"artifacts": measures["artifacts"], "passes": passes}, indent=2) + "\n")
    for run in passes:
        print(run["fixture"], run["arm"], run["h2d_segments"], run["peak_live_input_bytes"],
              round(run["input_wait_after_compute_us"]["sum"]/1000, 3))


if __name__ == "__main__":
    main()

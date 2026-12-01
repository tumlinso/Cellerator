#!/usr/bin/env python3
"""Time public cached reads of repeated and scattered embryo 25 selections."""

import argparse
from bisect import bisect_right
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np

from embryo import fingerprint, published_rows
from embryo_rows import wait_quiet


def workloads():
    rng = random.Random(531)
    singles = [(source, row, 1) for source in (0, 1) for row in rng.sample(range(32768), 64)]
    rng.shuffle(singles)
    starts = (63, 933, 2029, 4094, 8093, 12321, 16381, 24060)
    near = [(source, row, 8) for row in starts for source in (0, 1)]
    hot_windows = [near[i] for i in (0, 3, 9, 14)] * 16
    seq = [(source, row, 1024) for row in range(0, 32768, 1024) for source in (0, 1)]
    shuffled = seq.copy()
    rng.shuffle(shuffled)
    return {
        "scatter-single": [[run] for run in singles],
        "scatter-grouped": [singles[i:i + 32] for i in range(0, len(singles), 32)],
        "hot-single": [[run] for run in singles[:8] * 16],
        "hot-window": [[run] for run in hot_windows],
        "near-single": [[(source, i, 1)] for source, row, count in near for i in range(row, row + count)],
        "near-window": [[run] for run in near],
        "scan-sequential": [[run] for run in seq],
        "scan-shuffled": [[run] for run in shuffled],
    }


def call(dataset, request, timeout):
    if len(request) == 1:
        return dataset.read(*request[0], source_precision=False, require_source_verified=True, timeout=timeout)
    return dataset.read_cells(request, feature_source=0, require_verified=True)


def arrays(result):
    if isinstance(result, dict):
        return result["values"], result["indices"], result["offsets"]
    return result.values, result.indices, result.offsets


def inspect(result):
    values, indices, offsets = arrays(result)
    if (values.dtype.str, indices.dtype.str, offsets.dtype.str) != ("<f2", "<u4", "<u8"):
        raise ValueError("unexpected public sparse widths")
    verified = result["validation"] if isinstance(result, dict) else result.validation
    if verified != "source_verified":
        raise ValueError("test request did not return source-verified rows")
    counts = None if isinstance(result, dict) else result.counters
    if counts and (counts["encoded_bytes"] or counts["decoded_bytes"]):
        raise ValueError("test request decoded original gzip")
    return len(values), sum(x.nbytes for x in (values, indices, offsets)), counts


def load_reference(dataset, oracle, timeout):
    reference = {}
    for source, assay in enumerate(oracle):
        for expected in assay["windows"]:
            first, count = expected["first"], expected["count"]
            output = call(dataset, [(source, first, count)], timeout)
            entries, _, _ = inspect(output)
            batch = arrays(output)
            names = ("values", "indices", "offsets")
            if entries != expected["entries"] or fingerprint(*batch) != [expected[name] for name in names]:
                raise ValueError(f"R oracle mismatch at {source, first, count}")
            reference[source, first] = batch
    return reference


def subreference(reference, request):
    values = []
    indices = []
    offsets = np.empty(1 + sum(n for _, _, n in request), dtype="<u8")
    offsets[0] = 0
    rows = cursor = 0
    for source, start, count in request:
        while count:
            block = start // 1024 * 1024
            cv, ci, cp = reference[source, block]
            local = start - block
            size = min(count, len(cp) - 1 - local)
            a, b = int(cp[local]), int(cp[local + size])
            values.append(cv[a:b])
            indices.append(ci[a:b])
            offsets[rows + 1:rows + size + 1] = cp[local + 1:local + size + 1] - a + cursor
            rows += size
            cursor += b - a
            start += size
            count -= size
    return fingerprint(values[0] if len(values) == 1 else np.concatenate(values),
                       indices[0] if len(indices) == 1 else np.concatenate(indices), offsets)


class ActiveParts:
    def __init__(self, dataset, status):
        self.parts = [[], []]
        after = 0
        for _ in range(status["parts"]):
            part = dataset.next_part(after=after)
            after = part["sequence"]
            part["file_bytes"] = Path(part["path"]).stat().st_size
            self.parts[part["source"]].append(part)
        for source in self.parts:
            source.sort(key=lambda part: part["first"])
        self.starts = [[part["first"] for part in source] for source in self.parts]

    def intersect(self, source, first, count):
        parts = self.parts[source]
        index = bisect_right(self.starts[source], first) - 1
        end = first + count
        while first < end:
            part = parts[index]
            limit = part["first"] + part["count"]
            if first < part["first"] or first >= limit:
                raise ValueError(f"uncovered cached rows at {source, first}")
            yield part
            first = limit
            index += 1


def activity(parts, requests):
    visits = 0
    bodies = 0
    files = 0
    unique = set()
    requests_traffic = []
    for request in requests:
        inspected = [p for source, first, count in request for p in parts.intersect(source, first, count)]
        size = sum(p["bytes"] for p in inspected)
        visits += len(inspected)
        bodies += size
        files += sum(p["file_bytes"] for p in inspected)
        unique.update(p["path"] for p in inspected)
        requests_traffic.append((len(inspected), size))
    return {"visits": visits, "unique_parts": len(unique), "payload_bytes": bodies, "file_stat_bytes": files,
            "counters_observable": all(len(x) == 1 for x in requests)}, requests_traffic


def process_io():
    fields = ("rchar", "syscr", "read_bytes")
    content = Path("/proc/self/io").read_text().splitlines()
    return {key: int(value) for key, value in (x.split(":") for x in content) if key in fields}


def measure(dataset, requests, traffic, timeout):
    entries = io_bytes = 0
    times = []
    before_io = process_io()
    start = time.monotonic_ns()
    for request, (expected_parts, expected_bytes) in zip(requests, traffic):
        before = time.monotonic_ns()
        result = call(dataset, request, timeout)
        times.append(time.monotonic_ns() - before)
        n, out_bytes, counts = inspect(result)
        entries += n
        io_bytes += out_bytes
        if counts and (counts["backend_reads"], counts["backend_bytes"]) != (expected_parts, expected_bytes):
            raise ValueError(f"unexpected backend part traffic for {request}")
    elapsed = time.monotonic_ns() - start
    after_io = process_io()
    return {"wall_ns": elapsed, "requests_ns": times, "entries": entries, "output_bytes": io_bytes,
            "process_io": {key: after_io[key] - before_io[key] for key in before_io}}


def open_layout(io, stack, sources, case, timeout):
    directory = Path(case["manifest_path"]).parent.parent
    before = time.monotonic()
    dataset = stack.enter_context(io.autoload(
        sources, cache_directory=directory, packing=case["packing"], tune=False, workers=4,
        workspace_bytes=512 << 20, cache_bytes=case["cache_mib"] << 20, slice_rows=16, sort_window=256,
        compact_columns=True, compact_row_maps=False, compact_row_offsets=False,
    ))
    opened = time.monotonic()
    status = wait_quiet(dataset, timeout)
    ready = time.monotonic()
    if status["manifest"] != case["manifest_path"] or any(n < 32768 for n in published_rows(status)):
        raise ValueError("reopen did not retain the requested prefix cache")
    return dataset, ActiveParts(dataset, status), {"open_s": opened - before, "ready_s": ready - before,
                                                   "parts": status["parts"], "published": published_rows(status)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit-workloads", action="store_true", help="write the exact query order as JSON")
    parser.add_argument("--row-run", type=Path, help="retained CSR and SELL cache details from embryo_rows.py")
    parser.add_argument("--oracle", type=Path, help="reference array from embryo_oracle.py")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--rounds", type=int, default=8)
    args = parser.parse_args()
    plans = workloads()
    if args.emit_workloads:
        print(json.dumps(plans))
        return
    if not (args.row_run and args.oracle and args.output) or args.rounds < 2:
        parser.error("timing requires --row-run, --oracle, --output and at least two rounds")

    from cellerator import _io, io

    built = json.loads(args.row_run.read_text())
    oracle = json.loads(args.oracle.read_text())
    result = {"io_extension_sha256": hashlib.sha256(Path(_io.__file__).read_bytes()).hexdigest(),
              "affinity": sorted(os.sched_getaffinity(0)), "queries": plans, "cases": {}}
    with ExitStack() as stack:
        data = {}
        traffic = {}
        before = time.monotonic()
        for label in ("csr", "sell"):
            dataset, parts, setup = open_layout(io, stack, built["sources"], built["cases"][label + "-wide"], args.timeout)
            data[label] = dataset
            result["cases"][label] = {"setup": setup, "workloads": {}}
            traffic[label] = {}
            for name, requests in plans.items():
                stats, request_traffic = activity(parts, requests)
                result["cases"][label]["workloads"][name] = {"parts": stats, "samples": []}
                traffic[label][name] = request_traffic

        reference = load_reference(data["csr"], oracle, args.timeout)
        for name, requests in plans.items():
            expected = [subreference(reference, request) for request in requests]
            for dataset in data.values():
                for request, digest in zip(requests, expected):
                    output = call(dataset, request, args.timeout)
                    inspect(output)
                    if fingerprint(*arrays(output)) != digest:
                        raise ValueError(f"R-oracle slice or order changed for {name} {request}")
        result["setup_and_validation_s"] = time.monotonic() - before
        print(f"Reference and all workload slices verified in {result['setup_and_validation_s']:.3f}s", flush=True)

        keys = list(plans)
        for rotation in range(args.rounds):
            position = rotation % len(keys)
            for name in keys[position:] + keys[:position]:
                order = ("csr", "sell") if rotation % 2 == 0 else ("sell", "csr")
                for label in order:
                    case = result["cases"][label]["workloads"][name]
                    case["samples"].append(measure(data[label], plans[name], traffic[label][name], args.timeout))
            args.output.write_text(json.dumps(result))
            print(f"Completed rotation {rotation + 1}/{args.rounds}", flush=True)


if __name__ == "__main__":
    main()

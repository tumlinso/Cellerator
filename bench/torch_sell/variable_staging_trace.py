#!/usr/bin/env python3
"""Reduce one traced pass per SELL policy/width to actual device-side input waits."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
from statistics import median


ARMS = ("cuda_staging", "one_successor", "lookahead")
POSITIONS = "ABCD"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stats_us(values):
    if not values:
        return None
    return {
        "min": min(values) / 1000,
        "mean": sum(values) / len(values) / 1000,
        "median": median(values) / 1000,
        "max": max(values) / 1000,
        "sum": sum(values) / 1000,
    }


def merge_intervals(rows):
    merged = []
    for start, end in sorted((row[0], row[1]) for row in rows):
        if merged and start <= merged[-1][1]:
            previous_start, previous_end = merged[-1]
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return merged


def overlap(row, intervals):
    start, end = row[:2]
    return sum(max(0, min(end, upper) - max(start, lower)) for lower, upper in intervals)


def packet_copies(arm, copies, packet_bytes, early_bytes, packets, label):
    grouped = []
    first = 0
    for number in range(packets):
        position = number % len(POSITIONS)
        size = packet_bytes[position]
        if arm == "lookahead" and position == 3:
            expected = (early_bytes, size - early_bytes)
        else:
            expected = (size,)
        segments = copies[first:first + len(expected)]
        observed = tuple(segment[2] for segment in segments)
        require(observed == expected,
                f"{label}, packet {number} ({POSITIONS[position]}): "
                f"H2D segment bytes {observed}, expected {expected}")
        grouped.append(segments)
        first += len(expected)
    require(first == len(copies), f"{label}: used {first} copies, trace has {len(copies)}")
    return grouped


def reduce_pass(connection, label, start, end, packet_bytes, early_bytes, expected_packets):
    _, arm, width = label.split("/")
    width = int(width)
    require(arm in ARMS and width > 0, f"unexpected pass label {label!r}")
    kernels = list(connection.execute("""
        SELECT k.start, k.end, s.value, k.streamId, k.deviceId
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
        WHERE k.start >= ? AND k.start < ? ORDER BY k.start, k.end
    """, (start, end)))
    copies = list(connection.execute("""
        SELECT start, end, bytes, streamId, deviceId
        FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE copyKind = 1 AND start >= ? AND start < ? ORDER BY start, end
    """, (start, end)))
    require(all(row[1] <= end for row in kernels + copies),
            f"{label}: a CUDA operation outlives its pass bracket")
    forward = [kernel for kernel in kernels if kernel[2] == "multiply"]
    transpose = [kernel for kernel in kernels if kernel[2] == "multiply_transpose"]
    count = len(forward)
    require(count >= 4 and count % 4 == 0 and count == len(transpose),
            f"{label}: expected complete A/B/C/D cycles, found {count} forwards and "
            f"{len(transpose)} transposes (kernel names: {dict(Counter(k[2] for k in kernels))})")
    if expected_packets is not None:
        require(count == expected_packets, f"{label}: found {count} packets, expected {expected_packets}")
    require(len({row[3] for row in kernels}) == 1 and len({row[3] for row in copies}) == 1,
            f"{label}: expected one stream per kind (compute and H2D)")
    require(kernels[0][3] != copies[0][3] and len({row[4] for row in kernels + copies}) == 1,
            f"{label}: expected distinct copy and compute streams on one device")
    grouped = packet_copies(arm, copies, packet_bytes, early_bytes, count, label)
    compute = merge_intervals(kernels)
    kernel_counts = dict(Counter(row[2] for row in kernels))
    rows = []
    for i, segments in enumerate(grouped):
        ready = max(segment[1] for segment in segments)
        forward_start = forward[i][0]
        final_reader = transpose[i][1]
        require(ready <= forward_start and forward[i][1] <= transpose[i][0],
                f"{label}, packet {i}: verify upload completion and forward/transpose order")
        previous_reader = transpose[i - 1][1] if i else None
        if previous_reader is None:
            transfer_wait = handoff = ready_slack = None
        else:
            require(previous_reader <= forward_start,
                    f"{label}, packet {i}: compute order overlaps")
            transfer_wait = max(0, ready - previous_reader)
            handoff = forward_start - previous_reader
            ready_slack = previous_reader - ready
        rows.append({
            "packet": i,
            "position": POSITIONS[i % len(POSITIONS)],
            "packed_bytes": sum(segment[2] for segment in segments),
            "segments": [
                {"bytes": n, "start_ns": lo - start, "end_ns": hi - start}
                for lo, hi, n, *_ in segments
            ],
            "h2d_active_ns": sum(segment[1] - segment[0] for segment in segments),
            "h2d_overlapping_kernel_ns": sum(overlap(segment, compute) for segment in segments),
            "previous_reader_end_ns": previous_reader - start if i else None,
            "ready_ns": ready - start,
            "forward_start_ns": forward_start - start,
            "last_reader_end_ns": final_reader - start,
            "copy_exposure_ns": transfer_wait,
            "reader_to_forward_ns": handoff,
            "ready_slack_ns": ready_slack,
        })
    by_position = {}
    for position in POSITIONS:
        steps = [row for row in rows[1:] if row["position"] == position]
        by_position[position] = {
            "handoffs": len(steps),
            "already_ready": sum(row["copy_exposure_ns"] == 0 for row in steps),
            "copy_exposure_us": stats_us([row["copy_exposure_ns"] for row in steps]),
            "reader_to_forward_us": stats_us([row["reader_to_forward_ns"] for row in steps]),
            "ready_slack_us": stats_us([row["ready_slack_ns"] for row in steps]),
        }
    handoffs = rows[1:]
    return {
        "label": label,
        "arm": arm,
        "outputs": width,
        "packet_count": count,
        "kernel_counts": kernel_counts,
        "h2d_transfers": len(copies),
        "h2d_bytes": sum(row["packed_bytes"] for row in rows),
        "h2d_active_us": sum(row["h2d_active_ns"] for row in rows) / 1000,
        "h2d_overlapping_kernel_us": sum(row["h2d_overlapping_kernel_ns"] for row in rows) / 1000,
        "gpu_span_us": (max(kernels[-1][1], copies[-1][1]) - min(kernels[0][0], copies[0][0])) / 1000,
        "pass_bracket_us": (end - start) / 1000,
        "already_ready": sum(row["copy_exposure_ns"] == 0 for row in handoffs),
        "first_upload_to_first_forward_us": (forward[0][0] - copies[0][0]) / 1000,
        "copy_exposure_us": stats_us([row["copy_exposure_ns"] for row in handoffs]),
        "reader_to_forward_us": stats_us([row["reader_to_forward_ns"] for row in handoffs]),
        "by_position": by_position,
        "packets": rows,
    }


def reduce_trace(path, packet_bytes, early_bytes, expected_packets):
    database = path.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(database, uri=True) as connection:
        labels = list(connection.execute("""
            SELECT COALESCE(n.text, s.value) AS label, n.start, n.end
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
            WHERE label LIKE 'variable-sell/%/%' AND n.end > n.start ORDER BY n.start
        """))
        require(labels, "no complete variable-sell/<arm>/<outputs> NVTX ranges found")
        require(len(set(row[0] for row in labels)) == len(labels), "multiple passes for one arm/width")
        passes = [reduce_pass(connection, *row, packet_bytes, early_bytes, expected_packets) for row in labels]
    for width in {result["outputs"] for result in passes}:
        same = [result for result in passes if result["outputs"] == width]
        require({result["arm"] for result in same} == set(ARMS), f"missing arms for width {width}")
        require(len({(result["packet_count"], result["h2d_bytes"]) for result in same}) == 1,
                f"mismatched packet counts or bytes across width-{width} arms")
    return passes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Nsight Systems SQLite export")
    parser.add_argument("--packet-bytes", nargs=4, type=int, required=True, metavar=("A", "B", "C", "D"))
    parser.add_argument("--arena-bytes", type=int, required=True)
    parser.add_argument("--packets", type=int, help="expected packets per profiled pass")
    parser.add_argument("--output", type=Path, help="write per-packet data and all timing statistics to JSON")
    args = parser.parse_args()
    _, b, c, d = args.packet_bytes
    early_bytes = args.arena_bytes-b-c
    require(min(args.packet_bytes) > 0 and 0 < early_bytes < d,
            "expected positive packet sizes and a split of D beside B and C")
    passes = reduce_trace(args.trace, args.packet_bytes, early_bytes, args.packets)
    print("width arm packets H2D_count H2D_bytes H2D_ms overlap_ms copy_wait_ms total_handoff_ms ready")
    for result in sorted(passes, key=lambda x: (x["outputs"], ARMS.index(x["arm"]))):
        print(result["outputs"], result["arm"], result["packet_count"], result["h2d_transfers"],
              result["h2d_bytes"], f"{result['h2d_active_us']/1000:.3f}",
              f"{result['h2d_overlapping_kernel_us']/1000:.3f}",
              f"{result['copy_exposure_us']['sum']/1000:.3f}",
              f"{result['reader_to_forward_us']['sum']/1000:.3f}",
              f"{result['already_ready']}/{result['packet_count']-1}")
        for name, pos in result["by_position"].items():
            if pos["handoffs"]:
                delay = pos["copy_exposure_us"]
                print(f"  {name}: wait [min, median, mean, max] us = "
                      f"{delay['min']:.1f}, {delay['median']:.1f}, {delay['mean']:.1f}, {delay['max']:.1f}; "
                      f"ready {pos['already_ready']}/{pos['handoffs']}")
    if args.output is not None:
        args.output.write_text(json.dumps({"packet_bytes": args.packet_bytes, "arena_bytes": args.arena_bytes,
                                          "early_bytes": early_bytes, "passes": passes}, indent=2) + "\n")


if __name__ == "__main__":
    main()

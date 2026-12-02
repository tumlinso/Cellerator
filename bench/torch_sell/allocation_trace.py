#!/usr/bin/env python3
"""Reduce allocation benchmark traces from Nsight Systems SQLite exports.

Device allocation counts are low-level successful CUDA calls, while input
allocation tags attribute only calls inside an explicitly marked CPU scope.
The optional CUDA memory trace measures changes in device reservation within
each timed range. A negative delta can reflect freeing an earlier allocation.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sqlite3

from variable_staging_trace import merge_intervals, overlap, stats_us


SIZES = dict(zip("ABCD", (1975840, 3951648, 987936, 4939552)))
PASS_SIZE = 48
PHASES = {"cold", "warm", "validation"}
PASSES = re.compile(
    r"(?:allocation/[^/]+/(?:repeat|spike|late)|allocation-torch/(?:repeat|spike|late)/[^/]+)"
    r"(?:/(?:cold|warm|validation))?$"
)
# Nsight appends _vNNNN to versioned CUDA API names.
API_VERSION = re.compile(r"_v\d+(?:_ptsz)?$")
ALLOC = {"cudaMalloc", "cudaMallocAsync", "cudaMallocFromPoolAsync", "cudaMallocManaged",
         "cudaMallocPitch", "cudaMallocArray", "cudaMalloc3D", "cudaMalloc3DArray",
         "cuMemAlloc", "cuMemAllocAsync", "cuMemAllocFromPoolAsync", "cuMemCreate"}
FREE = {"cudaFree", "cudaFreeAsync", "cudaFreeArray", "cuMemFree", "cuMemFreeAsync", "cuMemRelease"}
HOST_ALLOC = {"cudaHostAlloc", "cudaMallocHost", "cudaHostRegister", "cuMemAllocHost", "cuMemHostAlloc",
              "cuMemHostRegister"}
HOST_FREE = {"cudaFreeHost", "cudaHostUnregister", "cuMemFreeHost", "cuMemHostUnregister"}
SYNCHRONIZE = {"cudaDeviceSynchronize", "cudaEventSynchronize", "cudaStreamSynchronize",
               "cuCtxSynchronize", "cuEventSynchronize", "cuStreamSynchronize"}
INPUT_TAG = re.compile(r"allocation/(input_stage|input_alloc|input_free|reader_drain)/(\d+)$")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fixture_symbols(name):
    if name in {"repeat", "repeated"}:
        return "ABCD" * 12
    if name in {"spike", "late"}:
        return "ABC" * 8 + "D" + ("ABC" * 8)[:23]
    raise ValueError(f"unknown allocation fixture {name!r}")


def descriptor(label):
    parts = label.split("/")
    phase = parts.pop() if parts[-1] in PHASES else None
    if parts[0] == "allocation-torch":
        _, fixture, arm = parts
    else:
        _, arm, fixture = parts
    return fixture, arm, phase


def ranges(db):
    return list(db.execute("""
        SELECT COALESCE(n.text, s.value), n.start, n.end, n.globalTid
        FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
        WHERE n.end > n.start ORDER BY n.start, n.end DESC
    """))


def read_gpu(db, start, end):
    kernels = list(db.execute("""
        SELECT k.start, k.end, s.value, k.streamId, k.deviceId, k.correlationId
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
        WHERE k.start >= ? AND k.start < ? ORDER BY k.start, k.end
    """, (start, end)))
    copies = list(db.execute("""
        SELECT start, end, bytes, streamId, deviceId, correlationId
        FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE copyKind=1 AND start >= ? AND start < ? ORDER BY start, end
    """, (start, end)))
    return kernels, copies


def group_copies(copies, symbols, label):
    """Copy submissions preserve logical packet order, even when a packet splits."""
    groups = []
    cursor = 0
    for i, symbol in enumerate(symbols):
        first = cursor
        delivered = 0
        while cursor < len(copies) and delivered < SIZES[symbol]:
            delivered += copies[cursor][2]
            cursor += 1
        require(delivered == SIZES[symbol],
                f"{label}, packet {i}: accounted for {delivered} bytes, expected {SIZES[symbol]}")
        groups.append(copies[first:cursor])
    require(cursor == len(copies), f"{label}: {len(copies)-cursor} extra H2D operations")
    return groups


def packet_rows(kernels, copies, symbols, origin, label, groups=None):
    forwards = [row for row in kernels if row[2] == "multiply"]
    readers = [row for row in kernels if row[2] == "multiply_transpose"]
    require(len(forwards) == len(readers) == len(symbols),
            f"{label}: expected {len(symbols)} forwards/transposes but found {len(forwards)}/{len(readers)}; "
            f"observed {dict(Counter(row[2] for row in kernels))}")
    require(len({row[4] for row in kernels + copies}) == 1, f"{label}: expected one CUDA device")
    require(len({row[3] for row in forwards}) == 1, f"{label}: expected one forward stream")
    if groups is None:
        groups = group_copies(copies, symbols, label)
    kernel_intervals = merge_intervals(kernels)
    rows = []
    cursor = 0
    for i, (symbol, forward, reader, segments) in enumerate(zip(symbols, forwards, readers, groups)):
        ready = max(segment[1] for segment in segments)
        require(ready <= forward[0] and forward[1] <= reader[0],
                f"{label}, packet {i}: upload readiness or compute order violated")
        prior = readers[i-1][1] if i else None
        prior_work = prior
        while cursor < len(kernels) and kernels[cursor][0] < forward[0]:
            start, end, _, stream, *_ = kernels[cursor]
            if prior is not None and prior <= start and stream == forward[3]:
                prior_work = max(prior_work, end)
            cursor += 1
        require(prior is None or prior_work <= forward[0], f"{label}, packet {i}: overlapping compute")
        rows.append({
            "packet": i, "symbol": symbol, "packed_bytes": SIZES[symbol],
            "segments": [{"start_ns": lo-origin, "end_ns": hi-origin, "bytes": n,
                          "stream": stream, "correlation": corr}
                         for lo, hi, n, stream, _, corr in segments],
            "h2d_active_ns": sum(hi-lo for lo, hi, *_ in segments),
            "h2d_overlap_compute_ns": sum(overlap(segment, kernel_intervals) for segment in segments),
            "upload_ready_ns": ready-origin, "forward_start_ns": forward[0]-origin,
            "reader_end_ns": reader[1]-origin,
            "previous_reader_end_ns": prior-origin if prior is not None else None,
            "previous_compute_end_ns": prior_work-origin if prior_work is not None else None,
            "input_wait_after_reader_ns": max(0, ready-prior) if prior is not None else None,
            "input_wait_after_compute_ns": max(0, ready-prior_work) if prior_work is not None else None,
            "reader_to_forward_ns": forward[0]-prior if prior is not None else None,
        })
    return rows


def read_api(db, start, end):
    return list(db.execute("""
        SELECT r.start,r.end,s.value,r.globalTid,r.correlationId,r.returnValue
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
        WHERE r.start >= ? AND r.start < ? ORDER BY r.start
    """, (start, end)))


def event_kind(name):
    name = API_VERSION.sub("", name)
    if name in ALLOC:
        return "device_alloc"
    if name in FREE:
        return "device_free"
    if name in HOST_ALLOC:
        return "host_alloc_or_register"
    if name in HOST_FREE:
        return "host_free_or_unregister"
    if name in SYNCHRONIZE:
        return "host_synchronize"
    return None


def attribution(api, all_ranges, start, end, origin):
    counts = defaultdict(list)
    scopes = []
    for tag, lo, hi, tid in all_ranges:
        match = INPUT_TAG.fullmatch(tag or "")
        if match and start <= lo < hi <= end:
            scopes.append({"scope": match[1], "packet": int(match[2]), "start_ns": lo-origin,
                           "end_ns": hi-origin, "thread": tid})
    events = []
    for lo, hi, name, tid, corr, status in api:
        if not start <= lo < end:
            continue
        kind = event_kind(name)
        if not kind:
            continue
        timestamp = lo-origin
        matches = [s for s in scopes if s["thread"] == tid and s["start_ns"] <= timestamp < s["end_ns"]]
        scope = min(matches, key=lambda span: span["end_ns"]-span["start_ns"], default=None)
        event = {"kind": kind, "name": name, "start_ns": timestamp, "end_ns": hi-origin,
                 "correlation": corr, "status": status,
                 "scope": scope["scope"] if scope else None, "packet": scope["packet"] if scope else None}
        events.append(event)
        if status == 0:
            counts[kind].append(hi-lo)
            if scope:
                counts[f"{scope['scope']}:{kind}"].append(hi-lo)
    return {"counts": {kind: len(times) for kind, times in counts.items()},
            "duration_us": {kind: stats_us(times) for kind, times in counts.items()},
            "scopes": scopes, "api_calls": events}


def input_handoff_api(packet, api):
    """Measure CUDA API intervals tagged to this input within its GPU handoff."""
    lo, hi = packet["previous_compute_end_ns"], packet["upload_ready_ns"]
    result = defaultdict(list)
    if hi <= lo:
        return {}
    for event in api:
        if event["status"] != 0 or event["packet"] != packet["packet"]:
            continue
        begin, end = max(lo, event["start_ns"]), min(hi, event["end_ns"])
        if begin < end:
            result[event["kind"]].append((begin, end))
    return {kind: sum(end-start for start, end in merge_intervals(intervals))/1000
            for kind, intervals in result.items()}


def gpu_memory(db, events, start, end, origin):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='CUDA_GPU_MEMORY_USAGE_EVENTS'").fetchone():
        return None
    changes = []
    api_by_correlation = {event["correlation"]: event for event in events if event["correlation"] is not None}
    for ts, action, size, corr, address in db.execute("""
        SELECT m.start,m.memoryOperationType,m.bytes,m.correlationId,m.address
        FROM CUDA_GPU_MEMORY_USAGE_EVENTS m
        WHERE m.start >= ? AND m.start < ? AND m.memKind=2 ORDER BY m.start
    """, (start, end)):
        api = api_by_correlation.get(corr)
        require(action in (0, 1), f"unknown device memory operation {action}")
        changes.append({"start_ns": ts-origin, "delta_bytes": size if action == 0 else -size,
                        "address": address, "correlation": corr,
                        "scope": api["scope"] if api else None, "packet": api["packet"] if api else None})
    balance = peak = 0
    for change in changes:
        balance += change["delta_bytes"]
        peak = max(peak, balance)
    return {"peak_delta_bytes": peak, "ending_delta_bytes": balance, "events": changes}


def phase_data(db, label, phase, rows, host_span, session_origin, all_ranges, api, index):
    _, start, end, _ = host_span
    selected = rows[index:index+PASS_SIZE]
    data = attribution(api, all_ranges, start, end, session_origin)
    steady = selected[1:]
    first_d = next(p for p in selected if p["symbol"] == "D")
    return {"label": label, "phase": phase, "origin_trace_ns": session_origin,
            "host_span_start_ns": start-session_origin, "host_span_end_ns": end-session_origin,
            "h2d_bytes": sum(p["packed_bytes"] for p in selected),
            "h2d_segments": sum(len(p["segments"]) for p in selected),
            "h2d_active_us": sum(p["h2d_active_ns"] for p in selected)/1000,
            "h2d_overlap_compute_us": sum(p["h2d_overlap_compute_ns"] for p in selected)/1000,
            "input_wait_after_reader_us": stats_us([p["input_wait_after_reader_ns"] for p in steady]),
            "input_wait_after_compute_us": stats_us([p["input_wait_after_compute_ns"] for p in steady]),
            "reader_to_forward_us": stats_us([p["reader_to_forward_ns"] for p in steady]),
            "first_d": first_d,
            "first_d_handoff_api_overlap_us": input_handoff_api(first_d, data["api_calls"]),
            "cuda": data, "device_reservation_delta": gpu_memory(db, data["api_calls"], start, end, session_origin),
            "packets": selected}


def reduce_trace(path):
    db_path = path.resolve().as_uri() + "?mode=ro"
    result = []
    with sqlite3.connect(db_path, uri=True) as db:
        all_ranges = ranges(db)
        tagged = [r for r in all_ranges if PASSES.fullmatch(r[0] or "")]
        require(tagged, "no allocation benchmark NVTX pass ranges")
        outer = []
        for span in tagged:  # Parent spans sort before child spans.
            if not any(parent[1] <= span[1] and span[2] <= parent[2] for parent in outer):
                outer.append(span)
        for root in outer:
            label, start, end, _ = root
            fixture, arm, phase = descriptor(label)
            if phase == "validation":
                continue
            children = [span for span in tagged if span != root and start <= span[1] < span[2] <= end
                        and descriptor(span[0])[2] in {"cold", "warm"}]
            if phase:
                phases = [root]
            else:
                phases = children
            require(phases, f"{label}: missing nested cold/warm phase labels")
            phase_names = [descriptor(span[0])[2] for span in phases]
            require(len(phase_names) <= 2 and len(set(phase_names)) == len(phase_names),
                    f"{label}: expected one pass per phase, found {phase_names}")
            kernels, copies = read_gpu(db, start, end)
            require(all(op[1] <= end for op in kernels + copies),
                    f"{label}: CUDA activity outlives bracket; synchronize before ending NVTX")
            rows = packet_rows(kernels, copies, fixture_symbols(fixture)*len(phases), start, label)
            api = read_api(db, start, end)
            result.append({"label": label, "fixture": fixture, "arm": arm,
                           "phases": [phase_data(db, span[0], name, rows, span, start, all_ranges, api,
                                                 i*PASS_SIZE)
                                      for i, (span, name) in enumerate(zip(phases, phase_names))],
                           "kernel_counts": dict(Counter(row[2] for row in kernels))})
    require(result, "no timing passes in trace")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Nsight Systems SQLite export")
    parser.add_argument("--output", type=Path, help="write phase and packet statistics to JSON")
    args = parser.parse_args()
    results = reduce_trace(args.trace)
    print("fixture arm phase H2D_ms reader_wait_ms compute_wait_ms first_D_gap_us cuda_alloc cuda_free")
    for session in results:
        for p in session["phases"]:
            counts = p["cuda"]["counts"]
            print(session["fixture"], session["arm"], p["phase"], f"{p['h2d_active_us']/1000:.3f}",
                  f"{p['input_wait_after_reader_us']['sum']/1000:.3f}",
                  f"{p['input_wait_after_compute_us']['sum']/1000:.3f}",
                  f"{p['first_d']['reader_to_forward_ns']/1000:.1f}",
                  counts.get("device_alloc", 0), counts.get("device_free", 0))
    if args.output:
        args.output.write_text(json.dumps({"passes": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare row metadata encodings after embryo 25 caches finish building."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
import time

from embryo import compare_oracle, prefix_parts, published_rows, read, wait_coverage


CASES = (
    ("csr-wide", "csr", False, False),
    ("csr-offsets", "csr", False, True),
    ("sell-wide", "sliced_ell", False, False),
    ("sell-maps", "sliced_ell", True, False),
    ("sell-offsets", "sliced_ell", False, True),
    ("sell-both", "sliced_ell", True, True),
)


def stored_parts(io, parts, compact_maps, compact_offsets):
    results = []
    for part in parts:
        path = Path(part["path"])
        batch = io.read_part(path)
        if batch.indices.dtype.str != "<u4" or batch.offsets.dtype.str != "<u8":
            raise ValueError(f"part changed public ordinal or offset width at {path}")
        if batch.entries != part["entries"] or batch.column_bits != 16:
            raise ValueError(f"part changed stored entries or gene encoding at {path}")
        metadata = ("row_map_bits", "row_offset_bits", "row_map_window")
        for field in metadata:
            if getattr(batch, field) != part[field]:
                raise ValueError(f"catalog and part disagree on {field} at {path}")
        window = min(256, part["count"]) if compact_maps else 0
        expected_maps = 0 if part["packing"] == "csr" else 32
        if compact_maps:
            expected_maps = 8 if window > 1 else 0
        if (batch.row_map_bits, batch.row_map_window) != (expected_maps, window if window > 1 else 0):
            raise ValueError(f"unexpected row map window at {path}")
        offsets = batch.offsets
        span = max((int(offsets[min(first + 31, part["count"] - 1)]) - int(offsets[first])
                    for first in range(0, part["count"], 32)), default=0)
        expected_offsets = 16 if compact_offsets and span <= 65535 else 64
        if batch.row_offset_bits != expected_offsets:
            raise ValueError(f"unexpected prefix width at {path}")
        record = {key: part[key] for key in ("source", "first", "count", "entries", *metadata)}
        record.update(file_bytes=path.stat().st_size, packed_slots=batch.packed_slots, path=str(path))
        results.append(record)
    return sorted(results, key=lambda x: (x["source"], x["first"], x["count"]))


def read_sweep(dataset, ranges, entries, timeout, stored_precision):
    requests = []
    actual_entries = 0
    start = time.monotonic_ns()
    for source, first, count in ranges:
        before = time.monotonic_ns()
        batch = dataset.read(source, first, count, source_precision=stored_precision, timeout=timeout)
        requests.append(time.monotonic_ns() - before)
        actual_entries += batch.entries
        if batch.validation != "source_verified" or batch.counters["encoded_bytes"] or batch.counters["decoded_bytes"]:
            raise ValueError("timed query did not use verified cached data")
    elapsed = time.monotonic_ns() - start
    if actual_entries != entries:
        raise ValueError("timed sweep changed sparse entry count")
    return {"wall_s": elapsed / 1e9, "request_s": sum(requests) / 1e9,
            "p95_s": sorted(requests)[(95 * len(requests) + 99) // 100 - 1] / 1e9,
            "entries": actual_entries, "requests_ns": requests}


def wait_quiet(dataset, timeout):
    deadline = time.monotonic() + timeout
    status = wait_coverage(dataset, [], timeout, full=True)
    while status["active_workers"]:
        if time.monotonic() >= deadline:
            raise TimeoutError("completed dataset has active workers")
        time.sleep(0.01)
        status = dataset.status()
    return status


def prepare(io, stack, paths, cache_root, row_case, ranges, cells, timeout, oracle):
    label, packing, compact_maps, compact_offsets = row_case
    # Leave room for both assays to reach the selected prefix, then wait
    # for the quota to stop speculative work before retaining the handle.
    cache_mib = 384 if packing == "csr" else 480
    directory = cache_root / label
    directory.mkdir()
    start = time.monotonic()
    original = stack.enter_context(io.autoload(
        paths, cache_directory=directory, packing=packing, tune=False, workers=4,
        workspace_bytes=512 << 20, cache_bytes=cache_mib << 20, slice_rows=16, sort_window=256,
        compact_columns=True, compact_row_maps=compact_maps, compact_row_offsets=compact_offsets,
    ))
    open_s = time.monotonic() - start
    original.read(0, 0, ranges[0][2], timeout=timeout)
    first_s = time.monotonic() - start
    prefix = wait_coverage(original, cells, timeout, full=False)
    prefix_s = time.monotonic() - start
    if any(n < need for n, need in zip(published_rows(prefix), cells)):
        raise ValueError(f"{label} finished before covering the test prefix: {prefix}")
    stopped = wait_quiet(original, timeout)
    drain_s = time.monotonic() - start
    manifest_path = stopped["manifest"]
    parts = stored_parts(io, prefix_parts(original, cells, prefix["parts"]), compact_maps, compact_offsets)
    start_original_prime = time.monotonic()
    expected = {}
    verified = read(original, label, ranges, expected, timeout, require_cache=True)
    oracle_windows = compare_oracle(expected, oracle)
    original_prime_s = time.monotonic() - start_original_prime
    start_manifest = time.monotonic()
    manifest = stack.enter_context(io.open_collection(manifest_path, workers=4, workspace_bytes=512 << 20))
    manifest_open_s = time.monotonic() - start_manifest
    read(manifest, label, ranges, expected, timeout, require_cache=True, manifest_precision=True)
    manifest_prime_s = time.monotonic() - start_manifest
    wait_quiet(manifest, timeout)
    return ((original, manifest), {
        "label": label, "packing": packing, "compact_row_maps": compact_maps,
        "compact_row_offsets": compact_offsets, "cache_mib": cache_mib,
        "original_open_s": open_s, "first_raw_s": first_s, "prefix_s": prefix_s, "quota_drained_s": drain_s,
        "manifest_path": manifest_path, "original_prime_s": original_prime_s,
        "manifest_open_s": manifest_open_s, "manifest_prime_s": manifest_prime_s,
        "published_after_quota": published_rows(stopped), "part_inventory": parts,
        "selected_entries": verified["entries"], "oracle_windows": oracle_windows, "samples": [],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="directory with the original embryo 25 RDS files")
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--keep-cache", type=Path, help="retain caches in a new directory for inspection")
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--rounds", type=int, default=12)
    args = parser.parse_args()
    if args.rounds < 2:
        parser.error("--rounds must be at least two")

    from cellerator import _io, io

    paths = [args.root / f"embryo_25_exp_{assay}.rds" for assay in ("exon", "intron")]
    cells = [32768, 32768]
    ranges = [(source, first, 1024) for first in range(0, cells[0], 1024) for source in (0, 1)]
    random.Random(0).shuffle(ranges)
    results = {"io_extension_sha256": hashlib.sha256(Path(_io.__file__).read_bytes()).hexdigest(),
               "affinity": sorted(os.sched_getaffinity(0)), "sources": [str(path) for path in paths],
               "ranges": ranges, "cases": {}}
    with ExitStack() as stack:
        if args.keep_cache:
            args.keep_cache.mkdir()
            cache_root = args.keep_cache
        else:
            cache_root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="cellerator-emb25-rows-")))
        handles = {}
        for case in CASES:
            label = case[0]
            print(f"Preparing {label}", flush=True)
            handles[label], result = prepare(io, stack, paths, cache_root, case, ranges, cells, args.timeout, args.oracle)
            results["cases"][label] = result
            args.output.write_text(json.dumps(results))
            print(f"{label} ready, retained manifest {result['manifest_path']}", flush=True)

        labels = list(handles)
        for rotation in range(args.rounds):
            position = rotation % len(labels)
            for label in labels[position:] + labels[:position]:
                case = results["cases"][label]
                routes = (0, 1) if rotation % 2 == 0 else (1, 0)
                sample = {"rotation": rotation}
                for route in routes:
                    name = ("same_handle", "primed_manifest")[route]
                    sample[name] = read_sweep(handles[label][route], ranges, case["selected_entries"],
                                              args.timeout, stored_precision=route == 1)
                case["samples"].append(sample)
            args.output.write_text(json.dumps(results))
            print(f"Completed rotation {rotation + 1}/{args.rounds}", flush=True)


if __name__ == "__main__":
    main()

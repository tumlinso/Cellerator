#!/usr/bin/env python3
"""Compare repeat reads of paired embryo RDS sources on the installed wheel."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import shutil
import subprocess
import tempfile
import time

import numpy as np


MODES = {
    "indexed": {"packing": "csr", "tune": False, "cache_bytes": 0},
    "csr": {"packing": "csr", "tune": False},
    "sorted-sell": {"packing": "sliced_ell", "tune": False, "slice_rows": 16, "sort_window": 256},
    "adaptive": {"packing": "auto", "tune": True},
}


def inventory(directory):
    sizes = {}
    for path in directory.rglob("*"):
        if path.is_file():
            suffix = path.suffix
            sizes[suffix] = sizes.get(suffix, 0) + path.stat().st_size
    return sizes


def fingerprint(values, indices, offsets):
    return [hashlib.sha256(data.view("u1")).hexdigest() for data in (values, indices, offsets)]


def compare_oracle(fingerprints, oracle_path):
    oracle = json.loads(oracle_path.read_text())
    matched = 0
    for source, assay in enumerate(oracle):
        for window in assay["windows"]:
            key = f"{source}/{window['first']}/{window['count']}"
            expected = {"entries": window["entries"],
                        "sha256": [window[field] for field in ("values", "indices", "offsets")]}
            if fingerprints.get(key) != expected:
                raise ValueError(f"independent R oracle mismatch at {key}")
            matched += 1
    if matched != len(fingerprints):
        raise ValueError("the oracle does not cover every requested range")
    return matched


def wait_coverage(dataset, wanted, timeout, full):
    deadline = time.monotonic() + timeout
    while True:
        status = dataset.status()
        if any(source["stage"] == "failed" for source in status["inputs"]):
            raise RuntimeError(status)
        if status["complete"] or (not full and all(
            source["published_rows"] >= rows
            for source, rows in zip(status["inputs"], wanted)
        )):
            return status
        if time.monotonic() >= deadline:
            raise TimeoutError(status)
        time.sleep(0.01)


def read(dataset, mode, ranges, fingerprints, timeout, use_feedback=False, require_cache=False,
         manifest_precision=False):
    latencies = []
    requests = []
    counters = {}
    elapsed = 0
    entries = 0
    for source, first, count in ranges:
        start = time.monotonic_ns()
        batch = dataset.read(source, first, count, timeout=timeout,
                             source_precision=mode == "indexed" or manifest_precision)
        requests.append(time.monotonic_ns() - start)
        if (manifest_precision or require_cache) and (
            batch.layout, batch.values.dtype.str, batch.indices.dtype.str, batch.offsets.dtype.str
        ) != ("csr", "<f2", "<u4", "<u8"):
            raise ValueError(f"unexpected returned sparse layout at {source, first, count}")
        # Both routes deliver the same logical dtypes for the CPU consumer.
        values = np.asarray(batch.values, dtype="<f2")
        indices = np.asarray(batch.indices, dtype="<u4")
        offsets = np.asarray(batch.offsets, dtype="<u8")
        latencies.append(time.monotonic_ns() - start)
        total = values.sum(dtype=np.float64)
        elapsed += time.monotonic_ns() - start
        if use_feedback:
            dataset.observe(batch, time.monotonic_ns() - start)
        if not np.isfinite(total) or offsets[-1] != len(indices) or len(indices) != len(values):
            raise ValueError(f"invalid sparse data at {source, first, count}")
        key = f"{source}/{first}/{count}"
        digest = {"entries": batch.entries, "sha256": fingerprint(values, indices, offsets)}
        if key in fingerprints and digest != fingerprints[key]:
            raise ValueError(f"changed sparse data at {key}")
        fingerprints[key] = digest
        entries += batch.entries
        for field in ("backend_reads", "backend_bytes", "encoded_bytes", "decoded_bytes"):
            counters[field] = counters.get(field, 0) + batch.counters[field]
        if require_cache and batch.validation != "source_verified":
            raise ValueError(f"cached window lost source verification at {key}")
        if require_cache and (batch.counters["encoded_bytes"] or batch.counters["decoded_bytes"]):
            raise ValueError(f"cached window decoded the original RDS at {key}")
    return {"read_and_reduce_s": elapsed / 1e9, "first_s": latencies[0] / 1e9,
            "request_only_s": sum(requests) / 1e9,
            "request_p95_s": sorted(requests)[(95 * len(requests) + 99) // 100 - 1] / 1e9,
            "p95_s": sorted(latencies)[(95 * len(latencies) + 99) // 100 - 1] / 1e9,
            "entries": entries, "requests": len(ranges), "foreground_counters": counters}


def published_rows(status):
    return [source["published_rows"] for source in status["inputs"]]


def prefix_parts(dataset, cells, count):
    parts = []
    after = 0
    for _ in range(count):
        part = dataset.next_part(after=after)
        if part is None:
            raise ValueError("published part inventory changed")
        after = part["sequence"]
        if part["first"] < cells[part["source"]]:
            parts.append(part)
    return parts


def verify_parts(io, parts, compact_columns):
    result = []
    for part in parts:
        path = Path(part["path"])
        batch = io.read_part(path)
        if batch.indices.dtype.str != "<u4" or batch.entries != part["entries"]:
            raise ValueError(f"published part did not return its U32 column ordinals at {path}")
        record = {key: part[key] for key in ("source", "first", "count", "entries", "packing")}
        record["file_bytes"] = path.stat().st_size
        record["packed_slots"] = batch.packed_slots
        record["column_bits"] = getattr(batch, "column_bits", None)
        record["column_base"] = getattr(batch, "column_base", None)
        if compact_columns is not None:
            low = int(batch.indices.min()) if batch.entries else 0
            high = int(batch.indices.max()) if batch.entries else 0
            span_limit = 65535 - (part["packing"] == "sliced_ell")
            expected = (16, low) if compact_columns and high - low <= span_limit else (32, 0)
            if (record["column_bits"], record["column_base"]) != expected:
                raise ValueError(f"unexpected stored column width or base at {path}")
        if "column_bits" in part and (record["column_bits"], record["column_base"]) != (
            part["column_bits"], part["column_base"]
        ):
            raise ValueError(f"published column descriptor changed at {path}")
        result.append(record)
    return sorted(result, key=lambda x: (x["source"], x["first"], x["count"]))


def observe_idle_resume(dataset, initial, seconds):
    start = time.monotonic()
    before = published_rows(initial)
    while True:
        elapsed = time.monotonic() - start
        current = dataset.status()
        after = published_rows(current)
        if after != before or current["complete"] or elapsed >= seconds:
            return {"elapsed_s": elapsed, "published_rows": after, "complete": current["complete"],
                    "resumed": after != before, "revision": current["revision"]}
        time.sleep(0.01)


def observe_idle_tuning(dataset, seconds):
    counters = ("trials", "promotions", "runtime_trials", "runtime_pairs", "runtime_promotions")
    initial = dataset.status()
    start = time.monotonic()
    while True:
        elapsed = time.monotonic() - start
        current = dataset.status()
        deltas = {key: current[key] - initial[key] for key in counters}
        measured = any(deltas[key] > 0 for key in counters if key != "runtime_trials")
        if measured or current["complete"] or elapsed >= seconds:
            return {"elapsed_s": elapsed, "counter_deltas": deltas, "complete": current["complete"],
                    "rows_before": published_rows(initial), "rows_after": published_rows(current)}
        time.sleep(0.01)


def reopen(paths, options, mode, shuffled, fingerprints, args, manifest_path):
    from cellerator import io

    start = time.monotonic()
    if manifest_path:
        dataset = io.open_collection(manifest_path, workers=4, workspace_bytes=512 << 20)
    else:
        dataset = io.autoload(paths, **options)
    with dataset:
        opened = time.monotonic()
        result = read(dataset, mode, shuffled, fingerprints, args.timeout,
                      require_cache=args.same_handle and mode != "indexed")
        finished = time.monotonic()
        result["setup_s"] = opened - start
        result["pass_wall_s"] = finished - opened
        result["wall_s"] = finished - start
        if manifest_path and args.primed_manifest:
            ready = time.monotonic()
            prime = read(dataset, mode, shuffled, fingerprints, args.timeout, require_cache=True,
                         manifest_precision=True)
            prime["wall_s"] = time.monotonic() - ready
            result["primed_replay"] = prime
        return result, dataset.status()


def run(paths, directory, mode, args, fingerprints):
    from cellerator import io

    options = dict(cache_directory=directory, workers=4, workspace_bytes=512 << 20,
                   cache_bytes=4 << 30)
    options.update(MODES[mode])
    if args.compact_columns is not None:
        options["compact_columns"] = args.compact_columns
    start = time.monotonic()
    inputs = paths
    index_build = None
    if mode == "indexed":
        inputs = []
        for source, path in enumerate(paths):
            sidecar = directory / f"source-{source}.rdsidx"
            subprocess.run([args.index_builder, "build", path, sidecar, "as-is"],
                           check=True, timeout=args.timeout, stdout=subprocess.DEVNULL)
            inputs.append({"path": path, "index_path": sidecar})
        index_build = time.monotonic() - start
    with io.autoload(inputs, **options) as dataset:
        first = dataset.read(0, 0, args.batch, source_precision=True, timeout=args.timeout)
        initial = time.monotonic() - start
        validation = first.validation
        del first
        if mode == "indexed":
            # Verification and preparation of the explicit sidecars are timed.
            index = wait_coverage(dataset, [], args.timeout, full=True)
            if index["parts"] or not all(s["validation"] == "source_verified" for s in index["inputs"]):
                raise ValueError("the indexed route must verify every source without publishing parts")
            index_ready = time.monotonic() - start
        else:
            index_ready = None
        shapes = []
        for source in range(len(paths)):
            dataset.read(source, 0, 1, source_precision=True, timeout=args.timeout)
            shapes.append(dataset.source_info(source)["shape"])
        cells = [min(n, args.cells) if args.cells else n for _, n in shapes]
        forward = [(source, first, min(args.batch, n - first))
                   for first in range(0, max(cells), args.batch)
                   for source, n in enumerate(cells) if first < n]
        shuffled = forward.copy()
        random.Random(0).shuffle(shuffled)
        pass_start = time.monotonic()
        first_pass = read(dataset, mode, forward, fingerprints, args.timeout, mode == "adaptive")
        first_pass_wall = time.monotonic() - pass_start
        status = wait_coverage(dataset, cells, args.timeout, full=not args.cells or mode == "indexed")
        cold_ready = time.monotonic() - start
        if mode != "indexed" and any(s["published_rows"] < n for s, n in zip(status["inputs"], cells)):
            raise ValueError("spool did not cover the requested ranges")
        live = None
        if args.same_handle:
            start_replay = time.monotonic()
            live = read(dataset, mode, shuffled, fingerprints, args.timeout, require_cache=mode != "indexed")
            live["wall_s"] = time.monotonic() - start_replay
            live["before_status"] = status
            live["after_status"] = dataset.status()
            if mode != "indexed" and not live["after_status"]["complete"]:
                live["idle"] = observe_idle_resume(dataset, live["after_status"], args.idle_timeout)
                if args.require_idle_resume and not live["idle"]["resumed"]:
                    raise ValueError("background tail did not resume after the foreground burst")
        alignment = dataset.alignment(0, 1)
        cache_before_close = inventory(directory)
        selected_parts = prefix_parts(dataset, cells, status["parts"]) if args.part_inventory else []
    persisted = inventory(directory)
    parts = {p.resolve() for p in directory.rglob("*.cspack")}
    order = ("manifest", "original") if args.manifest_first else ("original", "manifest")
    manifest = None
    for route in order:
        if route == "manifest" and status["manifest"]:
            manifest, _ = reopen(inputs, options, mode, shuffled, fingerprints, args, status["manifest"])
        if route == "original":
            warm, warm_status = reopen(inputs, options, mode, shuffled, fingerprints, args, None)
    idle_tuning = None
    if args.observe_idle_tuning and mode == "adaptive":
        with io.autoload(paths, **options) as dataset:
            read(dataset, mode, shuffled[:1], fingerprints, args.timeout, require_cache=True)
            idle_tuning = observe_idle_tuning(dataset, args.idle_timeout)
    return {"mode": mode, "compressed_bytes": [path.stat().st_size for path in paths],
            "shapes": shapes, "selected_cells": cells, "first_use_s": initial,
            "first_use_validation": validation, "index_build_s": index_build, "index_ready_s": index_ready,
            "first_pass": first_pass, "first_pass_wall_s": first_pass_wall,
            "cold_ready_wall_s": cold_ready, "cold_status": status, "alignment": alignment,
            "same_handle": live, "reopen_order": order, "manifest_replay": manifest,
            "idle_tuning_after_reopens": idle_tuning,
            "warm": warm, "warm_wall_s": warm["wall_s"], "warm_status": warm_status,
            "cache_before_close_bytes": cache_before_close, "persisted_bytes": persisted,
            "compact_columns": args.compact_columns,
            "prefix_parts": verify_parts(io, selected_parts, args.compact_columns),
            "warm_part_paths_retained": len(parts & {p.resolve() for p in directory.rglob("*.cspack")}),
            "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--embryo", type=int, required=True)
    parser.add_argument("--cells", type=int, default=0, help="prefix cells per assay (0 for all)")
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--mode", choices=MODES, action="append")
    parser.add_argument("--index-builder", type=Path, default=shutil.which("cellerator_rds_access_bench"),
                        help="path to the CMake-built cellerator_rds_access_bench for the indexed route")
    parser.add_argument("--same-handle", action="store_true", help="replay on the cold handle before closing")
    parser.add_argument("--manifest-first", action="store_true", help="reopen manifest before original paths")
    parser.add_argument("--idle-timeout", type=float, default=3, help="seconds allowed to observe tail progress")
    parser.add_argument("--require-idle-resume", action="store_true", help="assert progress after live replay")
    parser.add_argument("--observe-idle-tuning", action="store_true", help="check for tuning after the timed routes")
    parser.add_argument("--primed-manifest", action="store_true", help="also replay on an already-ready manifest handle")
    parser.add_argument("--part-inventory", action="store_true", help="record actual file sizes and verify published parts")
    parser.add_argument("--compact-columns", action=argparse.BooleanOptionalAction, default=None,
                        help="force the installed writer's compact or wide column policy")
    parser.add_argument("--oracle", type=Path, help="reference array from embryo_oracle.py")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    modes = args.mode or MODES
    if "indexed" in modes:
        if args.index_builder is None or not os.access(args.index_builder, os.X_OK):
            parser.error("the indexed route requires --index-builder with a built cellerator_rds_access_bench")
        args.index_builder = args.index_builder.resolve()
    if args.require_idle_resume and not args.same_handle:
        parser.error("--require-idle-resume requires --same-handle")
    from cellerator import _io

    paths = [args.root / f"embryo_{args.embryo}_exp_{assay}.rds" for assay in ("exon", "intron")]
    results = {"embryo": args.embryo, "paths": [str(path) for path in paths],
               "affinity": sorted(os.sched_getaffinity(0)),
               "io_extension_sha256": hashlib.sha256(Path(_io.__file__).read_bytes()).hexdigest(),
               "cases": [], "fingerprints": {}}
    for mode in modes:
        print(f"Starting embryo {args.embryo} {mode}", flush=True)
        with tempfile.TemporaryDirectory(prefix=f"cellerator-embryo-{args.embryo}-{mode}-") as cache:
            case = run(paths, Path(cache), mode, args, results["fingerprints"])
        if args.oracle:
            case["independent_windows"] = compare_oracle(results["fingerprints"], args.oracle)
        results["cases"].append(case)
        args.output.write_text(json.dumps(results, indent=2))
        summary = {key: value for key, value in case.items()
                   if not key.endswith("_status") and key != "prefix_parts"}
        summary["prefix_part_count"] = len(case["prefix_parts"])
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

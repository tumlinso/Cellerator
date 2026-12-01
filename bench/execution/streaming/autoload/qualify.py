#!/usr/bin/env python3
"""CPU delivery benchmark for an installed Cellerator wheel."""

import argparse
import hashlib
import importlib.util
import json
import multiprocessing
import os
import platform
import random
import resource
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

MODES = {
    "sell": ("sliced_ell", False),
    "sorted-sell": ("sliced_ell", False),
    "csr": ("csr", False),
    "adaptive": ("auto", True),
}
FEATURES = 1024
COUNTERS = ("backend_reads", "backend_bytes", "encoded_bytes", "decoded_bytes", "wire_bytes", "provider_ns")
RDS_CONVERT = """
args <- commandArgs(TRUE)
suppressPackageStartupMessages(library(Matrix))
x <- as(readMM(args[[1]]), "CsparseMatrix")
dimnames(x) <- list(sprintf("gene%04d", seq_len(nrow(x))),
                    sprintf("cell%06d", seq_len(ncol(x))))
saveRDS(x, args[[2]], version=3, compress="gzip")
"""


def expected_row(source, cell):
    """Produce sorted unique feature positions and binary16-exact counts."""
    length = (500 + cell % 211) if (cell + 3 * source) % 17 == 0 else (cell * 7 + source) % 37
    addresses = sorted((cell * 17 + source * 29 + position * 13) % FEATURES for position in range(length))
    return addresses, [(gene * 19 + cell * 7 + source * 11) % 1023 + 1 for gene in addresses]


def matrix_market(path, source, cells):
    entries = sum(len(expected_row(source, cell)[0]) for cell in range(cells))
    with path.open("w", encoding="ascii") as output:
        output.write(f"%%MatrixMarket matrix coordinate integer general\n{FEATURES} {cells} {entries}\n")
        for cell in range(cells):
            genes, counts = expected_row(source, cell)
            for gene, count in zip(genes, counts):
                output.write(f"{gene + 1} {cell + 1} {count}\n")


def make_inputs(root, workload, cells):
    root.mkdir()
    sources = []
    convert = root / "convert.R"
    convert.write_text(RDS_CONVERT, encoding="ascii")
    for source in range(2):
        mtx = root / f"source-{source}.mtx"
        matrix_market(mtx, source, cells)
        if source == 0 or workload == "rds":
            rds = root / f"source-{source}.rds"
            subprocess.run(["Rscript", str(convert), str(mtx), str(rds)], check=True)
            mtx.unlink()
            sources.append(rds)
        else:
            mex = root / "mex"
            mex.mkdir()
            mtx.rename(mex / "matrix.mtx")
            (mex / "barcodes.tsv").write_text(
                "".join(f"cell{row:06d}\n" for row in range(1, cells + 1)), encoding="ascii"
            )
            (mex / "features.tsv").write_text(
                "".join(f"gene{gene:04d}\tgene{gene:04d}\tGene Expression\n"
                        for gene in range(1, FEATURES + 1)), encoding="ascii"
            )
            sources.append(mex)
    return sources


def read_oracle(batch, source, first, count):
    offsets = np.asarray(batch.offsets)
    indices = np.asarray(batch.indices)
    values = np.asarray(batch.values)
    if len(offsets) != count + 1 or offsets[0] != 0 or offsets[-1] != len(values):
        raise AssertionError(f"incorrect sparse extent: {source=} {first=} {count=}")
    if len(values) != len(indices):
        raise AssertionError("indices and values disagree")
    expected_offsets = [0]
    expected_indices = []
    expected_values = []
    for cell in range(first, first + count):
        genes, counts = expected_row(source, cell)
        expected_indices.extend(genes)
        expected_values.extend(counts)
        expected_offsets.append(len(expected_indices))
    context = f"source {source}, cells {first}:{first+count}"
    np.testing.assert_array_equal(offsets, expected_offsets, err_msg=context)
    np.testing.assert_array_equal(indices, expected_indices, err_msg=context)
    np.testing.assert_array_equal(values, expected_values, err_msg=context)
    return len(values)


def process_io():
    with open("/proc/self/io", encoding="ascii") as counters:
        return {key: int(value) for key, value in (line.split(":") for line in counters)}


def part_inventory(dataset):
    result = []
    after = 0
    while True:
        part = dataset.next_part(after=after, timeout=0)
        if part is None:
            return result
        result.append(part)
        after = part["sequence"]


def wait_complete(dataset, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = dataset.status()
        if status["complete"]:
            return status
        time.sleep(0.005)
    raise TimeoutError(f"background build exceeded {timeout} seconds: {dataset.status()}")


def part_dtype(workload, source):
    return np.dtype("int64" if workload == "mixed" and source == 1 else "float16")


def replay_manifest(io, manifest, sources, ranges, workload, args):
    inputs = [{"path": manifest, "array": str(source)} for source in range(sources)]
    started = time.monotonic_ns()
    batches = []
    with io.autoload(inputs, workers=args.workers, workspace_bytes=args.workspace_mib << 20,
                     cache_bytes=0, tune=False) as reader:
        for source, first, count in ranges:
            batch = reader.read(source, first, count, timeout=args.timeout)
            batches.append((batch, source, first, count))
        elapsed = time.monotonic_ns() - started
    entries = sum(read_oracle(*item) for item in batches)
    if any(batch.values.dtype != part_dtype(workload, source) for batch, source, *_ in batches):
        raise AssertionError("manifest replay changed the stored precision")
    return {"elapsed_ns": elapsed, "entry_occurrences": entries}


def run_session(paths, cache, workload, mode, condition, args):
    from cellerator import io

    packing, tune = MODES[mode]
    ranges = [(source, first, min(args.batch, args.cells - first))
              for first in range(0, args.cells, args.batch) for source in range(len(paths))]
    rng = random.Random(1234)
    repeated = ranges.copy()
    rng.shuffle(repeated)
    supplied_parts = {part.resolve() for part in cache.rglob("*.cspack")}
    io_before = process_io()
    start = time.monotonic_ns()
    latencies = []
    batches = []
    consumer_ns = 0
    consumer_total = 0
    first_ns = None
    live_part = None
    geometry = {"slice_rows": 16, "sort_window": 256} if mode == "sorted-sell" else {}
    with io.autoload(paths, cache_directory=cache, packing=packing, tune=tune,
                     workers=args.workers, workspace_bytes=args.workspace_mib << 20,
                     cache_bytes=args.cache_mib << 20, allow_fp16_conversion=True, **geometry) as dataset:
        for request_index, (source, first, count) in enumerate(ranges + repeated):
            if request_index == len(ranges):
                wait_complete(dataset, args.timeout)
            before = time.monotonic_ns()
            batch = dataset.read(source, first, count, timeout=args.timeout,
                                 source_precision=request_index == 0)
            arrived = time.monotonic_ns()
            if first_ns is None:
                first_ns = arrived - start
            latencies.append(arrived - before)
            batches.append((batch, source, first, count))
            if args.live_replay and request_index == 0:
                part = dataset.next_part(timeout=args.timeout)
                if part is None:
                    raise AssertionError("no published part available to the first reader")
                complete = dataset.status()["complete"]
                external = io.read_part(part["path"])
                if read_oracle(external, part["source"], part["first"], part["count"]) != part["entries"]:
                    raise AssertionError("live part entries disagree with the published descriptor")
                live_part = {"source": part["source"], "rows": part["count"], "completed_build": complete}
            if args.consumer:
                consumer_start = time.monotonic_ns()
                consumer_total += int(np.sum(batch.values, dtype=np.float64))
                duration = time.monotonic_ns() - consumer_start
                consumer_ns += duration
                dataset.observe(batch, time.monotonic_ns() - before)
        elapsed = time.monotonic_ns() - start
        status = wait_complete(dataset, args.timeout)
        io_after = process_io()
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        parts = part_inventory(dataset)
        manifest_replay = replay_manifest(io, status["manifest"], len(paths), repeated, workload, args)
    oracle_start = time.monotonic_ns()
    entries = sum(read_oracle(*item) for item in batches)
    if args.consumer:
        expected_total = sum(sum(expected_row(source, cell)[1])
                             for source, first, count in ranges + repeated
                             for cell in range(first, first + count))
        if consumer_total != expected_total:
            raise AssertionError(f"incorrect consumer sum: {consumer_total} != {expected_total}")
    oracle_ns = time.monotonic_ns() - oracle_start
    if not parts:
        raise AssertionError(f"{mode} produced no ready parts: {status}")
    reused_parts = sum(Path(part["path"]).resolve() in supplied_parts for part in parts)
    if condition == "warm" and args.require_warm and reused_parts == 0:
        raise AssertionError(f"{mode} reopened a seeded cache without reusing any published part")
    for source in range(len(paths)):
        coverage = sorted((part["first"], part["first"] + part["count"])
                          for part in parts if part["source"] == source)
        end = 0
        for first, last in coverage:
            if first > end:
                break
            end = max(end, last)
        if end != args.cells:
            raise AssertionError(f"incomplete spool coverage for {source=}: {coverage}")
    padding = []
    for part in parts:
        dtype = part_dtype(workload, part["source"])
        if dtype == np.int64 and part["packing"] != "csr":
            raise AssertionError("integer part was not published as CSR")
        if dtype == np.float16 and mode != "adaptive" and part["packing"] != packing:
            raise AssertionError(f"static mode {packing} emitted a different layout for a floating-point source")
        stored = io.read_part(part["path"])
        if stored.values.dtype != dtype:
            raise AssertionError(f"part did not preserve the published {dtype} value encoding")
        if read_oracle(stored, part["source"], part["first"], part["count"]) != part["entries"]:
            raise AssertionError("part entries disagree with the published descriptor")
        slots = getattr(stored, "packed_slots", None)
        padding.append(None if slots is None else slots - part["entries"])
    read_counters = [batch.counters for batch, *_ in batches]
    foreground_counters = {}
    for bit, field in enumerate(COUNTERS):
        measured = [counter[field] for counter in read_counters if counter["valid"] & (1 << bit)]
        foreground_counters[field] = {"total": sum(measured), "measured_requests": len(measured)}
    p95_index = (95 * len(latencies) + 99) // 100 - 1
    return {
        "workload": workload, "mode": mode, "condition": condition,
        "requests": len(latencies), "cell_occurrences": 2 * len(paths) * args.cells,
        "entry_occurrences": entries, "first_usable_ns": first_ns,
        "foreground_p95_ns": sorted(latencies)[p95_index],
        "fixed_work_ns": elapsed, "oracle_ns": oracle_ns,
        "consumer_ns": consumer_ns if args.consumer else None,
        "logical_io_read_bytes": io_after["rchar"] - io_before["rchar"],
        "logical_io_write_bytes": io_after["wchar"] - io_before["wchar"],
        "storage_read_bytes": io_after["read_bytes"] - io_before["read_bytes"],
        "storage_write_bytes": io_after["write_bytes"] - io_before["write_bytes"],
        "foreground_counters": foreground_counters,
        "peak_process_rss_bytes": peak_rss,
        "spool_part_bytes": sum(part["bytes"] for part in parts),
        "published_parts": len(parts),
        "reused_part_paths": reused_parts,
        "live_first_part": live_part,
        "prepared_manifest_replay": manifest_replay,
        "published_padding_slots": sum(padding) if all(value is not None for value in padding) else None,
        "status": status,
    }


def session_process(connection, paths, cache, workload, mode, condition, args):
    with connection:
        connection.send(run_session(paths, cache, workload, mode, condition, args))


def run_isolated(context, paths, cache, workload, mode, condition, args):
    reader, writer = context.Pipe(duplex=False)
    process = context.Process(target=session_process, args=(writer, paths, cache, workload, mode, condition, args))
    with reader, writer:
        process.start()
        writer.close()
        try:
            result = reader.recv()
        except EOFError as error:
            process.join()
            raise RuntimeError(f"{workload}/{mode}/{condition} exited with code {process.exitcode}") from error
        process.join()
    if process.exitcode:
        raise RuntimeError(f"{workload}/{mode}/{condition} exited with code {process.exitcode}")
    process.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=6144)
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--workspace-mib", type=int, default=64)
    parser.add_argument("--cache-mib", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--workload", choices=["rds", "mixed"], action="append")
    parser.add_argument("--mode", choices=MODES, action="append")
    parser.add_argument("--consumer", action="store_true", help="report measured FP64 reduction latency")
    parser.add_argument("--require-warm", action="store_true", help="require reuse of a published part when reopening")
    parser.add_argument("--live-replay", action="store_true", help="open and check the first part during production")
    parser.add_argument("--fixtures-only", action="store_true", help="check fixture construction without importing Cellerator")
    parser.add_argument("--output", type=Path, help="write full JSON evidence to this file")
    args = parser.parse_args()
    if min(args.cells, args.batch, args.rounds, args.workers, args.workspace_mib,
           args.cache_mib, args.timeout) <= 0:
        parser.error("counts, limits, and timeout must be positive")
    modes = args.mode or list(MODES)
    workloads = args.workload or ["rds", "mixed"]
    results = []
    context = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="cellerator-autoload-bench-") as temporary:
        root = Path(temporary)
        for workload in workloads:
            paths = make_inputs(root / workload, workload, args.cells)
            if args.fixtures_only:
                for path in paths:
                    if path.is_file():
                        with path.open("rb") as payload:
                            if payload.read(2) != b"\x1f\x8b":
                                raise AssertionError(f"expected gzip RDS at {path}")
                    elif not (path / "matrix.mtx").is_file():
                        raise AssertionError(f"missing MEX matrix at {path}")
                print(json.dumps({"generated": workload, "sources": len(paths), "cells": args.cells}), flush=True)
                continue
            for iteration in range(args.rounds):
                order = modes[iteration % len(modes):] + modes[:iteration % len(modes)]
                for mode in order:
                    with tempfile.TemporaryDirectory(prefix=f"{workload}-{mode}-", dir=root) as cache:
                        for condition in ("cold", "warm"):
                            result = run_isolated(context, paths, Path(cache), workload, mode, condition, args)
                            result["round"] = iteration
                            results.append(result)
                            print(json.dumps(result, sort_keys=True), flush=True)
    if args.fixtures_only:
        return
    metrics = ["first_usable_ns", "foreground_p95_ns", "fixed_work_ns", "oracle_ns",
               "spool_part_bytes", "peak_process_rss_bytes", "logical_io_read_bytes", "logical_io_write_bytes"]
    grouped = []
    for workload in workloads:
        for mode in modes:
            for condition in ("cold", "warm"):
                samples = [r for r in results if (r["workload"], r["mode"], r["condition"])
                           == (workload, mode, condition)]
                grouped.append({"workload": workload, "mode": mode, "condition": condition,
                                "warm_reuse_verified": (all(r["reused_part_paths"] > 0 for r in samples)
                                                        if condition == "warm" else None),
                                **{key: statistics.median(r[key] for r in samples) for key in metrics}})
    print(json.dumps({"medians": grouped}, sort_keys=True), flush=True)
    if args.output:
        settings = {key: value for key, value in vars(args).items() if key != "output"}
        host = {"platform": platform.platform(), "python": platform.python_version(),
                "cpu_affinity": sorted(os.sched_getaffinity(0))}
        module = importlib.util.find_spec("cellerator._io")
        with open(module.origin, "rb") as binary:
            host["io_module_sha256"] = hashlib.file_digest(binary, "sha256").hexdigest()
        args.output.write_text(json.dumps({"settings": settings, "host": host,
                                          "runs": results, "medians": grouped}, indent=2) + "\n")


if __name__ == "__main__":
    main()

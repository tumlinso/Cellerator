#!/usr/bin/env python3
"""Attribute time in cached public reads to exclusive foreground stages."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from embryo_live import call, inspect
from embryo_live_trace_build import STAGES
from embryo_rows import wait_quiet


class Trace:
    def __init__(self, path):
        api = ctypes.CDLL(path)
        self.start = api.cellerator_live_trace_start
        self.start.argtypes = []
        self.start.restype = None
        self.stop = api.cellerator_live_trace_stop
        self.stop.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        self.stop.restype = None
        self.buffer = (ctypes.c_uint64 * (3 * len(STAGES)))()

    def collect(self):
        self.stop(self.buffer)
        return {name: dict(zip(("ns", "calls", "bytes"), self.buffer[3*i:3*i+3]))
                for i, name in enumerate(STAGES)}


def load_json(path):
    if path.suffix == ".gz":
        import gzip
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def run_queries(dataset, requests, trace=None):
    if trace:
        trace.start()
    latencies = []
    backend_reads = backend_bytes = entries = rows = 0
    for runs in requests:
        start = perf_counter_ns()
        batch = call(dataset, runs, 30)
        latencies.append(perf_counter_ns()-start)
        nnz, _, counters = inspect(batch)
        if counters:
            backend_reads += counters["backend_reads"]
            backend_bytes += counters["backend_bytes"]
        entries += nnz
        rows += sum(run[2] for run in runs)
    result = {"latencies_ns": latencies, "requests": len(requests), "sum_ns": sum(latencies),
              "backend_reads": backend_reads, "backend_bytes": backend_bytes,
              "returned_entries": entries, "returned_rows": rows}
    if trace:
        stages = trace.collect()
        elapsed = sum(s["ns"] for s in stages.values())
        read, digest = stages["payload_read"], stages["payload_digest"]
        if digest["calls"] > read["calls"] or digest["bytes"] > read["bytes"]:
            raise ValueError("payload digest charged more loads than were read")
        if stages["payload_validation"]["calls"] != read["calls"]:
            raise ValueError("not every loaded payload passed structural validation")
        result.update(stages=stages, attributed_ns=elapsed, outside_native_binding_ns=sum(latencies)-elapsed,
                      verified_reuse_reads=read["calls"]-digest["calls"],
                      verified_reuse_bytes=read["bytes"]-digest["bytes"])
        if all(len(r) == 1 for r in requests):
            if read["bytes"] != backend_bytes or read["calls"] != backend_reads:
                raise ValueError("payload_read disagrees with public backend counters")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-receipt", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--untraced", action="store_true", help="measure against the stock extension")
    parser.add_argument("--case", action="append", help="restrict timed query patterns")
    args = parser.parse_args()

    from cellerator import _io, io

    receipt = load_json(args.cache_receipt)
    paths = receipt["sources"]
    queries = load_json(args.queries)
    if args.case:
        queries = {k: queries[k] for k in args.case}
    trace = None if args.untraced else Trace(_io.__file__)
    results = {"affinity": sorted(os.sched_getaffinity(0)), "sources": paths,
               "io_sha256": hashlib.sha256(Path(_io.__file__).read_bytes()).hexdigest(),
               "queries": queries, "layouts": {}}
    for case_name in ("csr-wide", "sell-wide"):
        case = receipt["cases"][case_name]
        packing = case["packing"]
        cache = Path(case["manifest_path"]).parent.parent
        with io.autoload(paths, cache_directory=cache, workers=4,
                         workspace_bytes=512 << 20, cache_bytes=case["cache_mib"] << 20,
                         packing=packing, tune=False, slice_rows=16, sort_window=256,
                         compact_columns=True, compact_row_maps=False, compact_row_offsets=False) as ds:
            status = wait_quiet(ds, 180)
            if Path(status["manifest"]) != Path(case["manifest_path"]):
                raise ValueError(f"loaded unexpected manifest {status['manifest']}")
            raw = {name: {"on": [], "off": []} for name in queries}
            results["layouts"][packing] = raw
            names = list(queries)
            # Warm the actual route, including the collection plan if requested.
            for requests in queries.values():
                run_queries(ds, requests)
            for i in range(args.rounds):
                pos = i % len(names)
                for name in names[pos:] + names[:pos]:
                    modes = (("off", "on") if i % 2 == 0 else ("on", "off")) if trace else ("off",)
                    for mode in modes:
                        raw[name][mode].append(run_queries(ds, queries[name], trace if mode == "on" else None))
                args.output.write_text(json.dumps(results))
            for name in queries:
                modes = raw[name]
                m = {k: median(s["sum_ns"] for s in v)/1e6 for k, v in modes.items() if v}
                print(packing, name, m, flush=True)


if __name__ == "__main__":
    main()

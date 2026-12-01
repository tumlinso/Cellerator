#!/usr/bin/env python3
"""Time first-use and repeated part verification on restored autoload handles."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import time

from embryo import fingerprint
from embryo_live import (
    activity, arrays, call, inspect, load_reference, measure, open_layout,
    process_io, subreference, workloads,
)


WORKLOADS = ("hot-single", "scatter-single", "scan-sequential", "scan-shuffled")


def qualified(dataset, request, expected, timeout):
    output = call(dataset, request, timeout)
    inspect(output)
    if fingerprint(*arrays(output)) != expected:
        raise ValueError(f"R-oracle slice changed at {request}")


def first_request(dataset, request, expected, traffic, timeout):
    before_io = process_io()
    before = time.monotonic_ns()
    output = call(dataset, request, timeout)
    elapsed = time.monotonic_ns() - before
    after_io = process_io()
    entries, out_bytes, counters = inspect(output)
    if (counters["backend_reads"], counters["backend_bytes"]) != tuple(traffic):
        raise ValueError(f"unexpected backend part traffic at {request}")
    if fingerprint(*arrays(output)) != expected:
        raise ValueError(f"restored handle disagrees with R at {request}")
    return {"api_ns": elapsed, "entries": entries, "output_bytes": out_bytes,
            "backend_reads": counters["backend_reads"], "backend_bytes": counters["backend_bytes"],
            "process_io": {key: after_io[key] - before_io[key] for key in before_io}}


def run_case(io, built, layout, requests, expected, args):
    source = built["cases"][layout + "-wide"]
    first = []
    with ExitStack() as stack:
        dataset, parts, setup = open_layout(io, stack, built["sources"], source, args.timeout)
        io_model, traffic = activity(parts, requests)
        touched = time.monotonic()
        observed = first_request(dataset, requests[0], expected[0], traffic[0], args.timeout)
        observed["setup"] = setup
        first.append(observed)

        # Check each slice through its first and already-used paths before
        # timing repeats. Hashing stays outside the measured sweeps.
        for _ in range(2):
            for request, digest in zip(requests, expected):
                qualified(dataset, request, digest, args.timeout)
        repeated = [measure(dataset, requests, traffic, args.timeout) for _ in range(args.rounds)]
        elapsed = time.monotonic() - touched
        if elapsed >= 60:
            raise TimeoutError("the repeated cohort crossed the 60-second receipt interval")

    for _ in range(1, args.first_rounds):
        with ExitStack() as stack:
            dataset, parts, setup = open_layout(io, stack, built["sources"], source, args.timeout)
            _, hits = activity(parts, requests[:1])
            sample = first_request(dataset, requests[0], expected[0], hits[0], args.timeout)
            sample["setup"] = setup
            first.append(sample)

    return {"manifest_path": source["manifest_path"], "parts": io_model,
            "first": first, "repeated": repeated, "within_ttl_elapsed_s": elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row-run", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--first-rounds", type=int, default=8)
    parser.add_argument("--reverse", action="store_true", help="reverse workload and initial layout order")
    args = parser.parse_args()
    if min(args.rounds, args.first_rounds) < 2:
        parser.error("require at least two samples for both phases")

    from cellerator import _io, io

    built = json.loads(args.row_run.read_text())
    oracle = json.loads(args.oracle.read_text())
    plans = workloads()
    with ExitStack() as stack:
        dataset, _, _ = open_layout(io, stack, built["sources"], built["cases"]["csr-wide"], args.timeout)
        reference = load_reference(dataset, oracle, args.timeout)
    expected = {name: [subreference(reference, request) for request in plans[name]] for name in WORKLOADS}
    del reference

    result = {"io_extension_sha256": hashlib.sha256(Path(_io.__file__).read_bytes()).hexdigest(),
              "affinity": sorted(os.sched_getaffinity(0)), "sources": built["sources"],
              "queries": {name: plans[name] for name in WORKLOADS}, "cases": {"csr": {}, "sell": {}}}
    order = WORKLOADS[::-1] if args.reverse else WORKLOADS
    for pos, name in enumerate(order):
        layouts = ("csr", "sell") if (pos + args.reverse) % 2 == 0 else ("sell", "csr")
        for layout in layouts:
            print(f"Timing {layout} {name}", flush=True)
            result["cases"][layout][name] = run_case(io, built, layout, plans[name], expected[name], args)
            args.output.write_text(json.dumps(result))


if __name__ == "__main__":
    main()

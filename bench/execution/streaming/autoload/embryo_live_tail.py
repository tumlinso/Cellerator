"""Measure short notebook read bursts while an embryo 25 spool is still growing."""

import argparse
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from embryo import fingerprint, published_rows, wait_coverage


def run(io, paths, oracle, layout, cache):
    with io.autoload(paths, cache_directory=cache, packing=layout, tune=False,
                     workers=4, slice_rows=16, sort_window=256) as ds:
        wait_coverage(ds, [1024, 1024], 180, full=False)
        references = []
        for source in range(2):
            ref = ds.read(source, 0, 1024, source_precision=False,
                          require_source_verified=True, timeout=180)
            window = next(w for w in oracle[source]["windows"] if w["first"] == 0 and w["count"] == 1024)
            assert fingerprint(ref.values, ref.indices, ref.offsets) == [window[k] for k in ("values","indices","offsets")]
            references.append(ref)
        # A pause lets background workers proceed. The next three calls
        # model a notebook expanding and revisiting that same neighbourhood.
        records = []
        start = ds.status()
        for visit in range(24):
            source = visit % 2
            first = (visit * 97) % 980
            ref = references[source]
            time.sleep(0.125)
            for view in (1, 16, 1, 16):
                then = time.perf_counter_ns()
                batch = ds.read(source, first, view, source_precision=False,
                                require_source_verified=True, timeout=180)
                latency = time.perf_counter_ns() - then
                lo, hi = int(ref.offsets[first]), int(ref.offsets[first+view])
                assert batch.validation == "source_verified"
                assert not batch.counters["decoded_bytes"] and not batch.counters["encoded_bytes"]
                np.testing.assert_array_equal(batch.values, ref.values[lo:hi])
                np.testing.assert_array_equal(batch.indices, ref.indices[lo:hi])
                np.testing.assert_array_equal(batch.offsets, ref.offsets[first:first+view+1]-lo)
                records.append(dict(rows=view, latency_ns=latency, reads=batch.counters["backend_reads"],
                                    payload_bytes=batch.counters["backend_bytes"]))
        end = ds.status()
        assert sum(published_rows(end)) > sum(published_rows(start)), "tail did not advance"
        return dict(start=published_rows(start), end=published_rows(end), complete=end["complete"],
                    records=records)


if __name__ == "__main__":
    from cellerator import io

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    paths = [args.root / f"embryo_25_exp_{name}.rds" for name in ("exon", "intron")]
    oracle = json.loads(args.oracle.read_text())
    output = {}
    for layout in ("csr", "sliced_ell"):
        with tempfile.TemporaryDirectory() as cache:
            output[layout] = run(io, paths, oracle, layout, cache)
        args.output.write_text(json.dumps(output))

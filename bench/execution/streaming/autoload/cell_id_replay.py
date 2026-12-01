"""Paired foreground CPU check for the autoload cell-ID and exact-count change."""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time


def prepare(source, root):
    for assay in ("exon", "intron"):
        src = source / assay
        features = (src / "features.tsv").read_bytes().splitlines(keepends=True)
        with (src / "barcodes.tsv").open("rb") as stream:
            barcodes = [next(stream) for _ in range(256)]
        records = [[] for _ in barcodes]
        with (src / "matrix.mtx").open() as stream:
            assert next(stream).split()[3] == "integer"
            genes, cells, _ = map(int, next(stream).split())
            assert genes == len(features) and cells >= len(barcodes)
            for line in stream:
                gene, cell, count = map(int, line.split())
                if cell > len(barcodes):
                    break
                records[cell - 1].append((gene, count))
        if assay == "intron":
            barcodes.reverse()
            features.reverse()
            records = [sorted((genes + 1 - g, v) for g, v in row) for row in reversed(records)]
        for field in ("integer", "real"):
            dest = root / field / assay
            dest.mkdir(parents=True)
            (dest / "barcodes.tsv").write_bytes(b"".join(barcodes))
            (dest / "features.tsv").write_bytes(b"".join(features))
            with (dest / "matrix.mtx").open("w") as stream:
                stream.write(f"%%MatrixMarket matrix coordinate {field} general\n")
                stream.write(f"{genes} {len(records)} {sum(map(len, records))}\n")
                for i, row in enumerate(records, 1):
                    stream.writelines(f"{g} {i} {v}\n" for g, v in row)


def sample(root):
    import numpy as np
    from cellerator import io

    def elapsed(start):
        return (time.perf_counter_ns() - start) / 1e6

    def repeated(operation):
        operation()  # charge steady-state reads separately from their first touch
        samples = []
        for i in range(25):
            start = time.perf_counter_ns()
            operation()
            samples.append(elapsed(start))
        return statistics.median(samples)

    with tempfile.TemporaryDirectory() as cache:
        start = time.perf_counter_ns()
        with io.autoload([root / "exon", root / "intron"], cache_directory=cache,
                         workers=2, workspace_bytes=128 << 20, cache_bytes=64 << 20,
                         packing="csr", tune=False) as ds:
            batch = ds.read(0, 0, 32, timeout=30)
            first = elapsed(start)
            status = ds.wait(30)
            complete = elapsed(start)
            assert status["complete"] and all(s["error"] == "ok" for s in status["inputs"])
            assert all(s["published_rows"] == 256 for s in status["inputs"])
            parts = [ds.next_part(timeout=1) for _ in range(status["parts"])]
            sizes = sum(Path(p["path"]).stat().st_size for p in parts)
            pin = ds.snapshot()
            runs = [(1, 13, 16), (0, 65, 16), (1, 130, 16), (0, 195, 16)]
            raw = lambda: ds.read(0, 0, 32, snapshot=pin)
            packed = lambda: ds.read(0, 0, 32, source_precision=False, snapshot=pin)
            stack = lambda **kw: ds.read_cells(runs, snapshot=pin, **kw)
            np.testing.assert_array_equal(batch.values, packed().values)
            result = dict(first_ms=first, complete_ms=complete, pack_bytes=sizes,
                          source32_ms=repeated(raw), cached32_ms=repeated(packed),
                          stack64_ms=repeated(stack), dtype=str(stack()["values"].dtype),
                          sum=int(stack()["values"].sum(dtype=np.int64)), entries=len(stack()["values"]))
            if hasattr(ds, "cell_ids"):
                result["stack64_ids_ms"] = repeated(lambda: stack(include_cell_ids=True))
            return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="embryo MEX directory containing exon/ and intron/")
    parser.add_argument("builds", nargs="*", type=Path, help="baseline and candidate installed package roots")
    args = parser.parse_args()
    if not args.builds:
        print(json.dumps(sample(args.source)))
    else:
        if len(args.builds) != 2:
            parser.error("supply both baseline and candidate")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepare(args.source, root)
            for round_number in range(6):
                for i in ((0, 1) if round_number % 2 == 0 else (1, 0)):
                    for field in (("real", "integer") if round_number % 2 == 0 else ("integer", "real")):
                        env = dict(os.environ, PYTHONPATH=str(args.builds[i].resolve()), OPENBLAS_NUM_THREADS="1")
                        output = subprocess.check_output([sys.executable, __file__, root / field], env=env)
                        print(json.dumps(dict(round=round_number, build=("before","after")[i],
                                              field=field, **json.loads(output))), flush=True)

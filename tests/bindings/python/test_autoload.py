"""Exercise the full CPU I/O wheel, including an independently running notebook."""

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np


def make_rds_pair(root, cells):
    script = """
args <- commandArgs(trailingOnly = TRUE)
cells <- as.integer(args[[3L]])
n <- seq_len(cells)
x <- Matrix::sparseMatrix(
  i = as.integer(rep(1:3, cells)), j = rep(n, each = 3L),
  x = as.numeric(rbind(n %% 17L, 3L, -2L)),
  dims = c(3L, cells), dimnames = list(c('g1', 'g2', 'g3'), paste0('cell_', n))
)
stopifnot(inherits(x, 'dgCMatrix'), any(x@x == 0))
saveRDS(x, args[[1L]], version = 3L, compress = 'gzip')
x@x <- x@x + 2
saveRDS(x, args[[2L]], version = 3L, compress = 'gzip')
"""
    paths = [root / "exon.rds", root / "intron.rds"]
    subprocess.run(["Rscript", "--vanilla", "-e", script, *map(str, paths), str(cells)], check=True)
    return paths


def load_io():
    from cellerator import _io, io

    if not hasattr(_io, "_AutoloadSession") or not hasattr(_io, "_read_part"):
        raise unittest.SkipTest("requires a build with autoload and CellShard I/O")
    return io


@unittest.skipUnless(shutil.which("Rscript"), "requires Rscript with the Matrix package")
class AutoloadTest(unittest.TestCase):
    def setUp(self):
        self.io = load_io()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.paths = make_rds_pair(self.root, 64)

    def test_precision_pairing_and_independent_part(self):
        io = self.io
        with io.autoload(self.paths, cache_directory=self.root / "cache") as ds:
            raw = ds.read(0, 0, 2, source_precision=True, timeout=30)
            self.assertEqual(raw.values.dtype, np.dtype("float64"))
            np.testing.assert_array_equal(raw.values, [1, 3, -2, 2, 3, -2])
            self.assertIn(raw.validation, ("slice_verified", "source_verified"))
            part = ds.next_part(timeout=30)
            self.assertIsNotNone(part)
            self.assertEqual(part["layout"], "csr")

            reader = io.read_part(part["path"])
            self.assertEqual(reader.values.dtype, np.dtype("float16"))
            self.assertEqual(reader.shape, (part["count"], 3))
            self.assertEqual(reader.entries, part["entries"])
            self.assertGreaterEqual(reader.packed_slots, reader.entries)
            self.assertTrue(ds.wait(30)["complete"])
            frozen = ds.snapshot()
            self.assertEqual(ds.axis(0, "row", 0, 2, snapshot=frozen), [["g1"], ["g2"]])
            alignment = ds.alignment(0, 1, rows=True, snapshot=frozen)
            self.assertEqual(alignment["pairing"], "ordered")
            self.assertFalse(alignment["corroborated"])
            np.testing.assert_array_equal(alignment["right_rows"], np.arange(64))
            paired = ds.read_paired(0, 1, 0, 2, snapshot=frozen)
            self.assertEqual(len(paired["right_runs"]), 1)
            np.testing.assert_array_equal(paired["right_runs"][0][1].values, [3, 5, 0, 4, 5, 0])
            paired = ds.read_paired(0, 1, 4, 1, snapshot=frozen)
            np.testing.assert_array_equal(paired["right_rows"], [4])
            np.testing.assert_array_equal(paired["alignment"]["right_rows"], [4])
            self.assertEqual(paired["alignment"]["matched"], 64)
            with self.assertRaises((ValueError, BlockingIOError)):
                ds.read_paired(0, 1, 0, 2, require_corroborated=True)

        self.assertEqual(reader.offsets[-1], reader.entries)
        reopened = io.read_part(part["path"])
        np.testing.assert_array_equal(reopened.values, reader.values)

    def test_fixed_sell_geometry(self):
        cache = self.root / "geometry_cache"
        manifests = []
        for height, window in ((8, 32), (16, 64)):
            with self.io.autoload(self.paths[0], cache_directory=cache, packing="sliced_ell",
                                  tune=False, slice_rows=height, sort_window=window) as ds:
                status = ds.wait(30)
                self.assertTrue(status["complete"])
                self.assertEqual(status["trials"], 0)
                schedule = ds.source_info(0)["optimization"]
                self.assertEqual((schedule["slice_rows"], schedule["sort_window"]), (height, window))
                part = ds.next_part(timeout=1)
                self.assertEqual(part["layout"], "sliced_ell")
                manifests.append(status["manifest"])
        self.assertNotEqual(*manifests)
        with self.assertRaises(ValueError):
            self.io.autoload(self.paths[0], slice_rows=16, sort_window=8)

    def test_part_index_width_and_logical_reads(self):
        cache = self.root / "width_cache"
        for layout in ("csr", "sliced_ell"):
            paths = []
            readers = []
            for options, bits in (({}, 16), ({"compact_columns": False}, 32)):
                with self.io.autoload(self.paths[0], cache_directory=cache, packing=layout,
                                      tune=False, **options) as ds:
                    self.assertTrue(ds.wait(30)["complete"])
                    part = ds.next_part(timeout=1)
                    self.assertEqual((part["column_bits"], part["column_base"]), (bits, 0))
                    paths.append(Path(part["path"]))
                batch = self.io.read_part(paths[-1])
                self.assertEqual((batch.column_bits, batch.column_base), (bits, 0))
                self.assertEqual(batch.indices.dtype, np.dtype("uint32"))
                readers.append(batch)
            self.assertLess(paths[0].stat().st_size, paths[1].stat().st_size)
            for field in ("indices", "offsets", "values"):
                np.testing.assert_array_equal(getattr(readers[0], field), getattr(readers[1], field))

    def test_compact_row_metadata_and_logical_reads(self):
        cache = self.root / "row_metadata_cache"
        fields = ("indices", "offsets", "values")
        for layout in ("csr", "sliced_ell"):
            manifests = set()
            reference = None
            sizes = {}
            for maps, offsets in ((False, False), (True, False), (False, True), (True, True)):
                with self.subTest(layout=layout, maps=maps, offsets=offsets):
                    options = dict(cache_directory=cache, packing=layout, tune=False, sort_window=64,
                                   compact_row_maps=maps, compact_row_offsets=offsets)
                    with self.io.autoload(self.paths[0], **options) as ds:
                        status = ds.wait(30)
                        self.assertTrue(status["complete"])
                        manifest = status["manifest"]
                        manifests.add(manifest)
                        part = ds.next_part(timeout=1)
                        live = ds.read(0, 0, part["count"], source_precision=False)
                    on_disk = self.io.read_part(part["path"])
                    sizes[maps, offsets] = Path(part["path"]).stat().st_size
                    map_bits = 0 if layout == "csr" else (8 if maps else 32)
                    map_window = min(64, part["count"]) if layout == "sliced_ell" and maps else 0
                    offset_bits = 16 if offsets else 64
                    geometry = ("row_map_bits", "row_map_window", "row_offset_bits")
                    expected = (map_bits, map_window, offset_bits)
                    self.assertEqual(tuple(part[field] for field in geometry), expected)
                    self.assertEqual(tuple(getattr(on_disk, field) for field in geometry), expected)
                    with self.io.open_collection(manifest) as replay:
                        reopened = replay.read(0, 0, part["count"], timeout=30)
                    if reference is None:
                        reference = on_disk
                    for batch in (on_disk, live, reopened):
                        self.assertEqual(batch.indices.dtype, np.dtype("uint32"))
                        self.assertEqual(batch.offsets.dtype, np.dtype("uint64"))
                        for field in fields:
                            np.testing.assert_array_equal(getattr(batch, field), getattr(reference, field))
            self.assertEqual(len(manifests), 4)
            self.assertLess(sizes[False, True], sizes[False, False])
            if layout == "csr":
                self.assertEqual(sizes[True, True], sizes[False, True])
            else:
                self.assertLess(sizes[True, True], sizes[False, True])

    def test_csr_start_and_explicit_sorted_sell(self):
        mex = self.root / "skewed"
        mex.mkdir()
        (mex / "features.tsv").write_text("".join(f"g{i}\tg{i}\n" for i in range(128)))
        (mex / "barcodes.tsv").write_text("".join(f"cell{i}\n" for i in range(256)))
        counts = tuple(128 if i % 16 == 0 else 2 for i in range(256))
        lines = [f"%%MatrixMarket matrix coordinate real general\n128 256 {sum(counts)}\n"]
        lines += [f"{feature + 1} {cell + 1} 1\n" for cell, count in enumerate(counts)
                  for feature in range(count)]
        (mex / "matrix.mtx").write_text("".join(lines))
        slots = []
        with self.io.autoload(mex, cache_directory=False) as ds:
            self.assertEqual(ds.next_part(timeout=30)["layout"], "csr")
        for window in (256, 0):
            with self.io.autoload(mex, cache_directory=False, packing="sliced_ell",
                                  sort_window=window, tune=False) as ds:
                part = ds.next_part(timeout=30)
                self.assertEqual(part["layout"], "sliced_ell")
                slots.append(self.io.read_part(part["path"]).packed_slots)
        self.assertLess(slots[0], slots[1] // 2)

    def test_close_cancels_waiters(self):
        ds = self.io.autoload(self.paths, cache_directory=self.root / "cache", workers=1)
        outcome = []

        def follow():
            try:
                outcome.append(ds.next_part(after=1 << 60, timeout=30))
            except (ValueError, RuntimeError) as error:
                outcome.append(error)

        waiter = threading.Thread(target=follow)
        waiter.start()
        ds.close()
        waiter.join(timeout=5)
        self.assertFalse(waiter.is_alive())
        self.assertEqual(len(outcome), 1)
        ds.close()
        with self.assertRaises(ValueError):
            ds.snapshot()

    def test_partial_pairing_returns_only_requested_partners(self):
        script = """
path <- commandArgs(trailingOnly = TRUE)[[1L]]
library(Matrix)
x <- readRDS(path)
saveRDS(x[, c(4L, 2L, 1L), drop = FALSE], path, version = 3L, compress = 'gzip')
"""
        subprocess.run(["Rscript", "--vanilla", "-e", script, str(self.paths[1])], check=True)
        with self.io.autoload(self.paths, cache_directory=self.root / "cache") as ds:
            self.assertTrue(ds.wait(30)["complete"])
            pair = ds.read_paired(0, 1, 1, 4, snapshot=ds.snapshot())
            self.assertEqual(pair["alignment"]["pairing"], "partial")
            np.testing.assert_array_equal(pair["right_rows"], [1, -1, 0, -1])
            np.testing.assert_array_equal([run[0] for run in pair["right_runs"]], [0, 2])
            np.testing.assert_array_equal(pair["right_runs"][0][1].values, [4, 5, 0])
            np.testing.assert_array_equal(pair["right_runs"][1][1].values, [6, 5, 0])

    def test_mixed_sources_preserve_requested_cell_and_feature_order(self):
        mex = self.root / "mex"
        mex.mkdir()
        (mex / "matrix.mtx").write_text(
            "%%MatrixMarket matrix coordinate integer general\n3 2 3\n1 1 11\n3 1 13\n2 2 12\n"
        )
        (mex / "features.tsv").write_text("g2\tGene 2\ng3\tGene 3\ng1\tGene 1\n")
        (mex / "barcodes.tsv").write_text("sample_b_1\nsample_b_2\n")
        with self.io.autoload([self.paths[0], mex], cache_directory=self.root / "cache") as ds:
            self.assertTrue(ds.wait(30)["complete"])
            result = ds.read_cells([(1, 0, 2), (0, 0, 1)], feature_source=0)
            self.assertEqual(result["shape"], (3, 3))
            self.assertEqual(result["runs"], ((1, 0, 2), (0, 0, 1)))
            self.assertEqual(result["values"].dtype, np.dtype("float64"))
            logical = np.zeros(result["shape"], result["values"].dtype)
            for i, (start, end) in enumerate(zip(result["offsets"][:-1], result["offsets"][1:])):
                logical[i, result["indices"][start:end]] = result["values"][start:end]
            np.testing.assert_array_equal(logical, [[13, 11, 0], [0, 0, 12], [1, 3, -2]])

    def test_materialize_with_cold_ranges(self):
        portable = self.root / "portable"
        with self.io.autoload(self.paths, cache_directory=self.root / "cache", cache_bytes=0) as ds:
            ds.materialize(portable)
        for source in self.paths:
            source.unlink()
        with self.io.open_collection(portable) as reopened:
            batch = reopened.read(0, 0, 2, require_source_verified=True, timeout=30)
            self.assertEqual(batch.values.dtype, np.dtype("float16"))
            np.testing.assert_array_equal(batch.values, [1, 3, -2, 2, 3, -2])
            batch = reopened.read(1, 0, 2, require_source_verified=True, timeout=30)
            np.testing.assert_array_equal(batch.values, [3, 5, 0, 4, 5, 0])

    def test_default_cache_reuses_committed_parts(self):
        root = self.root / "xdg"
        with mock.patch.dict(os.environ, XDG_CACHE_HOME=str(root)):
            with self.io.autoload(self.paths, tune=False) as first:
                original = first.next_part(timeout=30)
                original_status = first.wait(30)
                self.assertTrue(original_status["complete"])
                self.assertIsNotNone(original)
            with self.io.autoload(self.paths, tune=False) as second:
                reopened = second.next_part(timeout=30)
                reopened_status = second.wait(30)
                self.assertTrue(reopened_status["complete"])
                self.assertIsNotNone(reopened)
        self.assertEqual(original_status["manifest"], reopened_status["manifest"])
        self.assertEqual(original["path"], reopened["path"])
        self.assertTrue(Path(reopened["path"]).is_relative_to(root / "cellerator" / "io"))

    def test_forward_read_with_no_index_budget(self):
        path = self.root / "ordered.mtx"
        path.write_text(
            "%%MatrixMarket matrix coordinate integer general\n"
            "4 3 4\n1 1 9007199254740993\n1 3 0\n3 2 22\n4 1 33\n"
        )
        inputs = [{"path": path, "grouped_axis": "row"}]
        with self.io.autoload(inputs, cache_directory=self.root / "cache", cache_bytes=0) as ds:
            with self.assertRaises(MemoryError):
                ds.read_next(0, 2, max_entries=1, timeout=30)
            first = ds.read_next(0, 2, max_entries=8, timeout=30)
            self.assertEqual((first.first_cell, first.cell_count), (0, 2))
            self.assertEqual(first.values.dtype, np.dtype("int64"))
            np.testing.assert_array_equal(first.values, [2**53 + 1, 0])
            np.testing.assert_array_equal(first.offsets, [0, 2, 2])
            last = ds.read_next(0, 2, max_entries=8, timeout=30)
            self.assertEqual((last.first_cell, last.cell_count), (2, 2))
            np.testing.assert_array_equal(last.values, [22, 33])
            self.assertIsNone(ds.read_next(0, 2, max_entries=8, timeout=30))
        np.testing.assert_array_equal(first.values, [2**53 + 1, 0])


@unittest.skipUnless(importlib.util.find_spec("anndata"), "requires AnnData for independent fixtures")
class AnnDataAutoloadTest(unittest.TestCase):
    def test_h5ad_and_zarr_layers_and_named_annotations(self):
        io = load_io()
        import anndata
        import pandas as pd

        values = np.array([[0, 1], [4, 2], [3, 5]], dtype=np.float32)
        obs = pd.DataFrame({"counts": np.array([3, 6, 8], dtype=np.int32),
                            "group": pd.Categorical(["a", None, "b"], ordered=True)},
                           index=["a", "b", "c"])
        data = anndata.AnnData(values, obs=obs, var=pd.DataFrame(index=["g1", "g2"]))
        data.layers["processed"] = values.astype(np.float64) + 10
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            h5ad, zarr = root / "counts.h5ad", root / "counts.zarr"
            data.write_h5ad(h5ad)
            data.write_zarr(zarr)
            with io.autoload([h5ad, {"path": zarr, "array": "processed"}], cache_directory=root / "cache") as ds:
                self.assertTrue(ds.wait(30)["complete"])
                frozen = ds.snapshot()
                np.testing.assert_array_equal(ds.read(0, 0, 3, snapshot=frozen).values, values)
                np.testing.assert_array_equal(ds.read(1, 0, 3, snapshot=frozen).values, data.layers["processed"])
                for source in (0, 1):
                    with self.subTest(source=source):
                        self.assertEqual(set(ds.annotation_names(source, "row", snapshot=frozen)), {"counts", "group"})
                        counts = ds.read_annotation(source, "row", "counts", 0, 3, snapshot=frozen)
                        np.testing.assert_array_equal(counts["values"], [3, 6, 8])
                        group = ds.read_annotation(source, "row", "group", 0, 3, snapshot=frozen)
                        self.assertEqual(group["values"], ["a", None, "b"])
                        self.assertTrue(group["categorical"] and group["ordered"])
                        np.testing.assert_array_equal(group["validity"], [1, 0, 1])


@unittest.skipUnless(shutil.which("Rscript"), "requires Rscript with the Matrix package")
class NotebookAutoloadTest(unittest.TestCase):
    def test_jupyter_cells_and_standalone_part(self):
        load_io()
        if not importlib.util.find_spec("jupyter_client") or not importlib.util.find_spec("ipykernel"):
            self.skipTest("requires jupyter-client and ipykernel")
        from jupyter_client import KernelManager

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = [str(path) for path in make_rds_pair(root, 160_000)]
            cache, unrelated, proceed = (str(root / name) for name in ("cache", "running", "proceed"))
            kernel = KernelManager(kernel_name="python3", transport="ipc", ip=str(root / "kernel"))
            kernel.start_kernel(cwd=temp, env=dict(os.environ, IPYTHONDIR=str(root / "ipython")))
            try:
                client = kernel.blocking_client()
                client.start_channels()
                try:
                    client.wait_for_ready(timeout=30)

                    def finished(message_id, timeout=45):
                        while True:
                            reply = client.get_shell_msg(timeout=timeout)
                            if reply["parent_header"].get("msg_id") == message_id:
                                self.assertEqual(reply["content"]["status"], "ok", reply["content"])
                                return

                    finished(client.execute(
                        "from pathlib import Path\n"
                        "from cellerator import io\n"
                        "import time\n"
                        f"ds = io.autoload({paths!r}, cache_directory={cache!r}, workers=1)\n"
                    ))
                    # No status, read, or polling calls are made in this cell.
                    running = client.execute(
                        f"before = sorted(str(p) for p in Path({cache!r}).rglob('*.cspack'))\n"
                        f"starting = Path({unrelated!r}).with_suffix('.tmp')\n"
                        "starting.write_text('\\n'.join(before))\n"
                        f"starting.replace({unrelated!r})\n"
                        f"deadline = time.monotonic() + 30\n"
                        f"while not Path({proceed!r}).exists() and time.monotonic() < deadline:\n"
                        "    unrelated_math = sum(i * i for i in range(5000))\n"
                    )
                    deadline = time.monotonic() + 30
                    found = None
                    while time.monotonic() < deadline:
                        if Path(unrelated).exists():
                            before = set(Path(unrelated).read_text().splitlines())
                            # Read in this independent driver process while the Jupyter
                            # kernel is still executing unrelated Python.
                            for path in Path(cache).rglob("*.cspack"):
                                if str(path) in before:
                                    continue
                                try:
                                    from cellerator import io

                                    found = io.read_part(path)
                                except (OSError, RuntimeError, ValueError):
                                    continue
                                break
                        if found is not None:
                            break
                        time.sleep(0.01)
                    Path(proceed).touch()
                    finished(running)
                    self.assertIsNotNone(found, "no newly published part during unrelated kernel execution")
                    self.assertEqual(found.values.dtype, np.dtype("float16"))
                    finished(client.execute(
                        "part = ds.next_part(timeout=30)\n"
                        "assert part is not None\n"
                        "assert io.read_part(part['path']).shape[1] == 3\n"
                        "batch = ds.read(0, 0, 1, timeout=30)\n"
                        "assert batch.values.tolist() == [1, 3, -2]\n"
                        "ds.close()\n"
                    ))
                finally:
                    client.stop_channels()
            finally:
                kernel.shutdown_kernel(now=True)


if __name__ == "__main__":
    unittest.main()

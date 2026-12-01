import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tests.bindings.python.test_autoload import load_io


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def write_zarr_array(path, data, encoding, chunk_shape=None, separator="/"):
    path.mkdir()
    shape = data.shape
    chunk_shape = shape if chunk_shape is None else chunk_shape
    write_json(path / ".zarray", dict(zarr_format=2, shape=shape, chunks=chunk_shape,
                                    dtype=data.dtype.str, compressor=None, fill_value=None,
                                    order="C", filters=None, dimension_separator=separator))
    write_json(path / ".zattrs", {"encoding-type": encoding, "encoding-version": "0.2.0"})
    chunk = path / separator.join("0" for _ in shape)
    chunk.parent.mkdir(parents=True, exist_ok=True)
    chunk.write_bytes(data.tobytes())
    return chunk


def write_zarr(path, matrix):
    path.mkdir()
    write_json(path / ".zgroup", {"zarr_format": 2})
    write_json(path / ".zattrs", {"encoding-type": "anndata", "encoding-version": "0.1.0"})
    for role, labels in zip(("obs", "var"), axes(matrix.shape)):
        group = path / role
        group.mkdir()
        write_json(group / ".zgroup", {"zarr_format": 2})
        write_json(group / ".zattrs", {"encoding-type": "dataframe", "encoding-version": "0.2.0",
                                     "_index": "_index", "column-order": []})
        write_zarr_array(group / "_index", np.asarray(labels, dtype="<U16"), "string-array")
    return write_zarr_array(path / "X", matrix.astype("<i4", copy=False), "array")


def axes(shape):
    return tuple([f"{name}-{i}" for i in range(count)]
                 for name, count in zip(("cell", "gene"), shape))


def write_h5ad(path, matrix):
    import h5py

    def encoding(target, kind, version="0.2.0"):
        target.attrs["encoding-type"] = kind
        target.attrs["encoding-version"] = version

    with h5py.File(path, "w") as handle:
        encoding(handle, "anndata", "0.1.0")
        encoding(handle.create_dataset("X", data=matrix), "array")
        for role, labels in zip(("obs", "var"), axes(matrix.shape)):
            group = handle.create_group(role)
            encoding(group, "dataframe")
            group.attrs["_index"] = "_index"
            group.attrs["column-order"] = np.asarray([], dtype=h5py.string_dtype())
            encoding(group.create_dataset("_index", data=np.asarray(labels, dtype=h5py.string_dtype())),
                     "string-array")


class ZarrAutoloadTest(unittest.TestCase):
    def test_decoded_chunk_uses_declared_workspace(self):
        io = load_io()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            large = root / "large.zarr"
            write_zarr(large, np.full((1024, 512), 7, dtype=np.int32))
            with io.autoload(large, cache_directory=False, cache_bytes=0,
                             workspace_bytes=128 << 20, tune=False) as dataset:
                np.testing.assert_array_equal(dataset.read(0, 0, 1, timeout=10).values,
                                              np.full((1, 512), 7, dtype=np.int32))
            with io.autoload(large, cache_directory=False, cache_bytes=0,
                             workspace_bytes=32 << 20, tune=False) as dataset:
                with self.assertRaises(MemoryError):
                    dataset.read(0, 0, 1, timeout=10)
            small = root / "small.zarr"
            write_zarr(small, np.full((256, 512), 3, dtype=np.int32))
            with io.autoload(small, cache_directory=False, cache_bytes=0,
                             workspace_bytes=32 << 20, tune=False) as dataset:
                self.assertEqual(int(dataset.read(0, 0, 1, timeout=10).values[0, 0]), 3)

    def test_mixed_cache_reopens_and_detects_a_deep_in_place_edit(self):
        io = load_io()
        try:
            import h5py  # noqa: F401
        except ImportError:
            self.skipTest("h5py is required to build the mixed-format fixture")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            zarr, h5ad = root / "counts.zarr", root / "counts.h5ad"
            numbers = np.asarray([[7, 0], [17, 5]], dtype=np.int32)
            chunk = write_zarr(zarr, numbers)
            write_h5ad(h5ad, numbers)
            options = dict(cache_directory=root / "cache", workers=2, tune=False,
                           allow_fp16_conversion=False)
            exports = root / "export"

            def open_complete(expected, *, export=False):
                with io.autoload([h5ad, zarr], **options) as dataset:
                    first = dataset.read(1, 0, 1, timeout=10)
                    self.assertEqual(int(first.values[0, 0]), expected)
                    status = dataset.wait(timeout=10)
                    self.assertTrue(status["complete"], status)
                    self.assertEqual(status["cell_ids_status"], "ok")
                    paths = {}
                    for _ in range(status["parts"]):
                        part = dataset.next_part()
                        path = Path(part["path"])
                        paths[part["source"]] = (path, path.stat().st_ino)
                    self.assertEqual(set(paths), {0, 1})
                    if export:
                        dataset.materialize(exports)
                    return Path(status["manifest"]), paths

            initial = open_complete(7)
            self.assertEqual(open_complete(7, export=True), initial)
            with io.open_collection(exports) as dataset:
                self.assertEqual(dataset.wait(timeout=10)["cell_ids_status"], "ok")
                self.assertEqual(dataset.cell_sources(dataset.cell_id(1, 0)), ((0, 0), (1, 0)))
                self.assertEqual(dataset.read(1, 0, 1).values.tolist(), [7, 0])
            prior_root_time, prior_inode = zarr.stat().st_mtime_ns, chunk.stat().st_ino
            with chunk.open("r+b") as stream:
                stream.write(np.asarray([101], dtype="<i4").tobytes())
            self.assertEqual(chunk.stat().st_ino, prior_inode)
            self.assertEqual(zarr.stat().st_mtime_ns, prior_root_time)
            self.assertNotEqual(open_complete(101)[0], initial[0])
            self.assertTrue(initial[0].is_file())

    def test_private_staging_lifetime(self):
        io = load_io()
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {"TMPDIR": temporary}):
            root = Path(temporary)
            store = root / "counts.zarr"
            write_zarr(store, np.asarray([[7, 0], [17, 5]], dtype=np.int32))
            with io.autoload(store, cache_directory=False, cache_bytes=0, tune=False) as dataset:
                self.assertEqual(int(dataset.read(0, 0, 1, timeout=10).values[0, 0]), 7)
            self.assertEqual(list(root.glob("cellerator-autoload.*")), [])
            with io.autoload(store, cache_directory=False, tune=False) as dataset:
                part = dataset.next_part(timeout=10)
                self.assertIsNotNone(part)
            self.assertEqual(io.read_part(part["path"]).values.tolist(), [7, 0, 17, 5])

    def test_selected_provider_controls_the_directory_stamp(self):
        io = load_io()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = root / "ambiguous"
            chunk = write_zarr(store, np.asarray([[7, 0], [17, 5]], dtype=np.int32))
            # Both directory readers recognize the same input. The Python
            # provider list gives AnnData precedence in automatic mode.
            (store / "matrix.mtx").write_text("%%MatrixMarket matrix coordinate integer general\n2 2 1\n1 1 19\n")
            (store / "features.tsv").write_text("gene-0\ngene-1\n")
            (store / "barcodes.tsv").write_text("cell-0\ncell-1\n")
            options = dict(cache_directory=root / "cache", workers=1, tune=False)

            def working(provider, expected):
                path = store if provider == "auto" else {"path": store, "format": provider}
                with io.autoload(path, **options) as dataset:
                    status = dataset.wait(timeout=10)
                    self.assertTrue(status["complete"], status)
                    first = dataset.read(0, 0, 1, source_precision=False)
                    self.assertEqual(int(first.values[0]), expected)
                    self.assertIsNotNone(dataset.next_part())
                    return status["manifest"]

            before = {provider: working(provider, 7) for provider in ("auto", "anndata")}
            mex = working("matrix_market", 19)
            root_time = store.stat().st_mtime_ns
            with chunk.open("r+b") as stream:
                stream.write(np.asarray([101], dtype="<i4").tobytes())
            self.assertEqual(store.stat().st_mtime_ns, root_time)
            for provider in before:
                with self.subTest(provider=provider):
                    self.assertNotEqual(working(provider, 101), before[provider])
            self.assertEqual(working("matrix_market", 19), mex)

    def test_alias_demands_keep_the_first_physical_owner_on_warm_reopen(self):
        io = load_io()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store, alias = root / "counts.zarr", root / "store-alias"
            write_zarr(store, np.asarray([[7, 0], [17, 5]], dtype=np.int32))
            alias.symlink_to(store, target_is_directory=True)
            inputs = [store, alias] * 8
            options = dict(cache_directory=root / "cache", workers=1, tune=False)
            original = None
            for request in (15, 11, 0, 9):
                with self.subTest(request=request), io.autoload(inputs, **options) as dataset:
                    first = dataset.read(request, 0, 1, timeout=10)
                    self.assertEqual(int(first.values[0, 0]), 7)
                    status = dataset.wait(timeout=10)
                    self.assertTrue(status["complete"], status)
                    self.assertEqual(status["parts"], 1)
                    self.assertEqual(status["ready_sources"], len(inputs))
                    part = dataset.next_part()
                    self.assertEqual(part["source"], 0)
                    path = Path(part["path"])
                    identity = (path, path.stat().st_ino)
                    if original is None:
                        original = identity
                    self.assertEqual(identity, original)
                    cell = dataset.cell_id(request, 0)
                    self.assertEqual(dataset.cell_sources(cell), tuple((source, 0) for source in range(len(inputs))))


if __name__ == "__main__":
    unittest.main()

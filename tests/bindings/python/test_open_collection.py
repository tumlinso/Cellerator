import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cellerator import _io, io


def mex(directory, barcodes, entries):
    directory.mkdir()
    (directory / "barcodes.tsv").write_text("".join(f"{key}\n" for key in barcodes))
    (directory / "features.tsv").write_text("g1\tGene 1\ng2\tGene 2\n")
    (directory / "matrix.mtx").write_text(
        "%%MatrixMarket matrix coordinate integer general\n"
        f"2 {len(barcodes)} {len(entries)}\n"
        + "".join(f"{feature} {cell} {value}\n" for feature, cell, value in entries)
    )
    return directory


@unittest.skipUnless(hasattr(_io, "_collection_sources"), "requires CellShard autoload")
class OpenCollectionTest(unittest.TestCase):
    def test_portable_aliases_share_wide_payload_under_original_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            n = 120_000
            source = root / "counts.mtx"
            with source.open("w") as stream:
                stream.write(f"%%MatrixMarket matrix coordinate integer general\n1 {n} {n}\n")
                stream.writelines(f"1 {i} {i}\n" for i in range(1, n + 1))
            workspace = 64 << 20
            manifest = root / "portable"
            with io.autoload([dict(path=source, grouped_axis="row")] * 16,
                             cache_directory=False, workers=1, tune=False, workspace_bytes=workspace) as ds:
                self.assertTrue(ds.wait(30)["complete"])
                self.assertEqual(ds.cell_id(15, 0), (0, 0))
                ds.materialize(manifest)
            self.assertEqual(len(list(manifest.glob("*.cspack"))), 1)
            with patch.dict(os.environ, TMPDIR=os.fspath(root / "unavailable")):
                with io.open_collection(manifest, workers=1, workspace_bytes=workspace) as ds:
                    status = ds.wait(30)
                    self.assertTrue(status["complete"], status)
                    self.assertEqual([x["error"] for x in status["inputs"]], ["ok"] * 16)
                    self.assertLessEqual(status["managed_bytes"], workspace)
                    np.testing.assert_array_equal(ds.read(15, 0, 1).values, np.arange(1, n + 1))
                    self.assertEqual(ds.cell_sources((0, 0)), tuple((i, 0) for i in range(16)))

    def test_native_symlinks_use_the_target_file_and_its_sidecars(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = mex(root / "counts", ["one", "two"], [(1, 1, 4), (2, 2, 9)])
            dest = root / "portable"
            with io.autoload([source, source], cache_directory=False, tune=False) as ds:
                self.assertTrue(ds.wait(30)["complete"])
                ds.materialize(dest)

            part_target = root / "part-by-content"
            shutil.copyfile(next(dest.glob("*.cspack")), part_target)
            part = root / "selection.cspack"
            part.symlink_to(part_target)
            with io.open_matrix(part) as opened:
                self.assertEqual(opened.shape, (2, 2))
            with io.autoload(part, cache_directory=False, cache_bytes=0) as ds:
                np.testing.assert_array_equal(ds.read(0, 0, 2, timeout=30).values, [4, 9])

            manifest_target = dest / "manifest-by-content"
            (dest / "collection.csbundle").rename(manifest_target)
            (dest / "collection.csbundle.sources").rename(dest / "manifest-by-content.sources")
            link = root / "dataset.csbundle"
            link.symlink_to(manifest_target)
            with io.open_matrix(link, array="1") as opened:
                self.assertEqual(opened.shape, (2, 2))
            with io.open_collection(link) as ds:
                self.assertEqual(ds.wait(30)["sources"], 2)
                self.assertEqual(ds.axis(1, "row", 0, 2), [["one"], ["two"]])
                np.testing.assert_array_equal(ds.read(1, 0, 2).values, [4, 9])

    def test_integer_mex_parts_are_exact_with_or_without_fp16_conversion(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            values = np.array([2**53 + 1, 0, np.iinfo(np.int64).max], dtype=np.int64)
            source = mex(root / "counts", ["one", "two", "three"],
                         [(1, 1, values[0]), (1, 1, values[1]), (2, 2, values[2])])
            for allow_conversion in (True, False):
                with self.subTest(allow_fp16_conversion=allow_conversion):
                    config = dict(cache_directory=root / "cache", tune=False,
                                  allow_fp16_conversion=allow_conversion)
                    with io.autoload(source, **config) as ds:
                        self.assertTrue(ds.wait(30)["complete"])
                        part = ds.next_part(timeout=1)
                        self.assertIsNotNone(part)
                        self.assertEqual(part["layout"], "csr")
                        self.assertEqual(part["count"], 3)
                        packed = io.read_part(part["path"])
                        self.assertEqual(packed.values.dtype, values.dtype)
                        np.testing.assert_array_equal(packed.values, values)
                        np.testing.assert_array_equal(packed.indices, [0, 0, 1])
                        np.testing.assert_array_equal(packed.offsets, [0, 2, 3, 3])
                    with io.autoload(source, **config) as ds:
                        self.assertEqual(ds.next_part(timeout=30)["path"], part["path"])
                        self.assertTrue(ds.wait(30)["complete"])
                        read = ds.read(0, 0, 3, timeout=30)
                        self.assertEqual(read.values.dtype, values.dtype)
                        np.testing.assert_array_equal(read.values, values)
                        cached = ds.read(0, 0, 3, source_precision=False, timeout=30)
                        self.assertEqual(cached.layout, "csr")
                        self.assertEqual(cached.values.dtype, values.dtype)
                        np.testing.assert_array_equal(cached.values, values)
                        if not allow_conversion:
                            ds.materialize(root / "exact")

                    if not allow_conversion:
                        source.rename(root / "counts-away")
                        with io.open_collection(root / "exact") as ds:
                            read = ds.read(0, 0, 3, timeout=30)
                            self.assertEqual(read.values.dtype, values.dtype)
                            np.testing.assert_array_equal(read.values, values)
                            np.testing.assert_array_equal(read.offsets, [0, 2, 3, 3])

    def test_portable_original_ordinals_metadata_and_zero_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            a = mex(root / "a", ["one", "two"], [(1, 1, 3), (2, 1, 0), (2, 2, 5)])
            b = mex(root / "b", ["one", "two"], [(2, 1, 11), (1, 2, 10)])
            empty = mex(root / "empty", [], [])
            inputs = [dict(path=p, capture="capture") for p in (a, a, b)]
            dest = root / "portable"
            with io.autoload(inputs + [empty], cache_directory=False) as ds:
                status = ds.wait(30)
                self.assertTrue(status["complete"], status)
                self.assertEqual([x["error"] for x in status["inputs"]], ["ok"] * 4)
                ds.materialize(dest)

            for path in (a, b, empty):
                path.rename(root / (path.name + "-away"))
            self.assertEqual(len(list(dest.glob("*.cspack"))), 3)
            with io.open_collection(dest) as ds:
                status = ds.wait(30)
                self.assertTrue(status["complete"], status)
                self.assertEqual([x["selection"] for x in status["inputs"]], [0, 1, 2, 3])
                ids = [x["canonical_selection"] for x in status["inputs"]]
                self.assertIn(ids[0], (0, 1))
                self.assertEqual(ids, [ids[0], ids[0], 2, 3])
                self.assertEqual([x["shape"] for x in status["inputs"]], [(2, 2), (2, 2), (2, 2), (0, 2)])
                snap = ds.snapshot()
                self.assertEqual(ds.axis(1, "row", 0, 2, snapshot=snap), [["one"], ["two"]])
                self.assertEqual(ds.axis(3, "column", 0, 2, snapshot=snap), [["g1", "Gene 1"], ["g2", "Gene 2"]])
                pairing = ds.alignment(1, 2, rows=True, require_corroborated=True, snapshot=snap)
                self.assertEqual(pairing["pairing"], "ordered")
                np.testing.assert_array_equal(pairing["right_rows"], [0, 1])
                np.testing.assert_array_equal(ds.read(0, 0, 2).values, [3, 0, 5])
                np.testing.assert_array_equal(ds.read(1, 0, 2).values, [3, 0, 5])
                np.testing.assert_array_equal(ds.read(2, 0, 2).values, [11, 10])
                self.assertEqual(ds.read(3, 0, 0, require_source_verified=True).shape, (0, 2))
                self.assertEqual(status["cache_bytes"], 0)

            manifest = dest / "collection.csbundle"
            program = (
                "import sys\n"
                "from cellerator import io\n"
                "with io.autoload([sys.argv[1]]) as ds:\n"
                "    assert ds.wait(30)['sources'] == 4\n"
                "    assert ds.read(2, 0, 2).values.tolist() == [11, 10]\n"
            )
            subprocess.run([sys.executable, "-c", program, os.fspath(manifest)], check=True)
            with io.open_matrix(manifest, array="0") as alias:
                self.assertEqual(alias.shape, (2, 2))


if __name__ == "__main__":
    unittest.main()

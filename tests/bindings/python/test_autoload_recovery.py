import importlib.util
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

def write_mex(path, first_value):
    path.mkdir()
    (path / "features.tsv").write_text("g1\tG1\tGene Expression\n")
    (path / "barcodes.tsv").write_text(f"{path.name}_1\n{path.name}_2\n")
    (path / "matrix.mtx").write_text(
        "%%MatrixMarket matrix coordinate real general\n"
        f"1 2 2\n1 1 {first_value}\n1 2 1.0\n"
    )
    return path


class AutoloadRecoveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("cellerator._io") is None:
            raise unittest.SkipTest("requires the Cellerator I/O extension")
        from cellerator import _io, io

        if not hasattr(_io, "_AutoloadSession") or not hasattr(_io, "_read_part"):
            raise unittest.SkipTest("requires autoload and CellShard I/O")
        cls.io = io

    def test_failed_materialization_preserves_destination_for_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = write_mex(root / "source", 1e20)
            output = root / "portable"
            with self.io.autoload([source], cache_directory=root / "cache", workers=1, tune=False) as dataset:
                self.assertTrue(dataset.wait(30)["complete"])
                np.testing.assert_array_equal(dataset.read(0, 0, 2).values, [1e20, 1.0])
                for _ in range(2):
                    with self.assertRaises((MemoryError, OverflowError)):
                        dataset.materialize(output)
                    self.assertFalse(output.exists())

    def test_warm_cache_rejects_part_from_another_assay(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = [write_mex(root / "first", 2), write_mex(root / "second", 37)]
            options = dict(cache_directory=root / "cache", workers=1, tune=False)
            with self.io.autoload(sources, **options) as dataset:
                self.assertTrue(dataset.wait(30)["complete"])
                parts = {}
                for _ in sources:
                    part = dataset.next_part(timeout=10)
                    self.assertIsNotNone(part)
                    parts[part["source"]] = part["path"]
                np.testing.assert_array_equal(dataset.read(0, 0, 2, source_precision=False).values, [2, 1])

            shutil.copyfile(parts[1], parts[0])

            with self.io.autoload(sources, **options) as dataset:
                self.assertTrue(dataset.wait(30)["complete"])
                np.testing.assert_array_equal(dataset.read(0, 0, 2).values, [2, 1])
                np.testing.assert_array_equal(dataset.read(0, 0, 2, source_precision=False).values, [2, 1])

    def test_relative_paths_survive_notebook_directory_change(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, value in [("initial", 2), ("changed", 37)]:
                work = root / name
                work.mkdir()
                write_mex(work / "earlier", 5)
                write_mex(work / "selected", value)

            previous = os.getcwd()
            try:
                os.chdir(root / "initial")
                paths = ["earlier"] * 64 + ["selected"]
                with self.io.autoload(paths, cache_directory=root / "cache", workers=1, tune=False) as dataset:
                    os.chdir(root / "changed")
                    self.assertTrue(dataset.wait(30)["complete"])
                    np.testing.assert_array_equal(dataset.read(len(paths) - 1, 0, 2).values, [2, 1])
            finally:
                os.chdir(previous)

    def test_small_disk_budget_keeps_large_catalog_in_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = write_mex(root / "source", 1)
            (source / "barcodes.tsv").write_text("".join(f"barcode_{i:06}\n" for i in range(6000)))
            (source / "matrix.mtx").write_text(
                "%%MatrixMarket matrix coordinate real general\n1 6000 1\n1 1 1.0\n"
            )
            budget = 4096
            cache = root / "cache"
            for _ in range(2):
                with self.io.autoload([source], cache_directory=cache, cache_bytes=budget, workers=1, tune=False) as dataset:
                    progress = dataset.wait(30)
                    self.assertTrue(progress["complete"])
                    self.assertTrue(progress["inputs"][0]["catalog_complete"])
                    self.assertEqual(dataset.axis(0, "column", 5999, 1), [["barcode_005999"]])
                    self.assertLessEqual(progress["cache_bytes"], budget)
                self.assertLessEqual(sum(path.stat().st_size for path in cache.rglob("*") if path.is_file()), budget)


if __name__ == "__main__":
    unittest.main()

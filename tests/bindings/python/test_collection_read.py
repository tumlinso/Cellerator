import tempfile
import unittest
from pathlib import Path

import numpy as np

from cellerator import io


def write_mex(path, features, barcodes, entries):
    path.mkdir()
    (path / "features.tsv").write_text("".join(f"{key}\t{key}\tGene Expression\n" for key in features))
    (path / "barcodes.tsv").write_text("".join(f"{key}\n" for key in barcodes))
    with (path / "matrix.mtx").open("w") as stream:
        stream.write("%%MatrixMarket matrix coordinate integer general\n")
        stream.write(f"{len(features)} {len(barcodes)} {len(entries)}\n")
        for feature, cell, value in entries:
            stream.write(f"{feature} {cell} {value}\n")
    return path


class CollectionReadTest(unittest.TestCase):
    def test_exact_fp16_input_can_be_repacked_with_conversion_disabled(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = write_mex(root / "a", ["g1", "g2"], ["A", "B"], [(1, 1, 4), (2, 2, 0)])
            with io.autoload(a, cache_directory=root / "input", tune=False) as writer:
                first = writer.next_part(timeout=30)
                self.assertIsNotNone(first)
            with io.autoload(first["path"], cache_directory=root / "copy", packing="csr",
                             allow_fp16_conversion=False, tune=False) as copy:
                part = copy.next_part(timeout=30)
                self.assertIsNotNone(part)
                self.assertEqual(part["layout"], "csr")
            np.testing.assert_array_equal(io.read_part(first["path"]).values.view("uint16"),
                                          io.read_part(part["path"]).values.view("uint16"))

    def test_feature_order_and_repeated_occurrences(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = write_mex(root / "a", ["g1", "g2", "g3"], ["A", "B"],
                          [(1, 1, 4), (3, 1, 0), (2, 2, 8)])
            b = write_mex(root / "b", ["g3", "g1", "g2"], ["C", "D"],
                          [(1, 1, 9), (3, 1, 2), (2, 2, 5), (2, 2, 6)])
            other = write_mex(root / "other", ["g1", "g2", "different"], ["E"], [(1, 1, 1)])
            with io.autoload([a, b, other], cache_directory=root / "cache") as dataset:
                progress = dataset.wait(30)
                self.assertTrue(progress["complete"])
                self.assertEqual(progress["inputs"][0]["format"], "matrix_market")
                schedule = progress["inputs"][0]["optimization"]
                self.assertTrue(schedule["enabled"])
                self.assertIn(schedule["packing"], ("sliced_ell", "csr"))
                self.assertGreater(schedule["batch_bytes"], 0)
                snapshot = dataset.snapshot()
                runs = [(1, 0, 2), (0, 0, 2), (1, 0, 1)]
                data = dataset.read_cells(runs, feature_source=0, require_verified=True, snapshot=snapshot)
                self.assertEqual(data["runs"], tuple(runs))
                self.assertEqual(data["revision"], snapshot.revision)
                self.assertEqual(data["shape"], (5, 3))
                self.assertEqual(data["validation"], "source_verified")
                with self.assertRaises(NotImplementedError):
                    dataset.read_cells([(2, 0, 1)], feature_source=0, snapshot=snapshot)
                empty = dataset.read_cells([], feature_source=0, snapshot=snapshot)
                self.assertEqual(empty["shape"], (0, 3))
                np.testing.assert_array_equal(empty["offsets"], [0])

            self.assertEqual(data["values"].dtype, np.dtype("float16"))
            np.testing.assert_array_equal(data["values"], [9, 2, 5, 6, 4, 0, 8, 9, 2])
            np.testing.assert_array_equal(data["indices"], [2, 1, 0, 0, 0, 2, 1, 2, 1])
            np.testing.assert_array_equal(data["offsets"], [0, 2, 4, 6, 7, 9])


if __name__ == "__main__":
    unittest.main()

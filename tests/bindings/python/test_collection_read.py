import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cellerator import io


def write_mex(path, features, barcodes, entries, value_type="integer"):
    path.mkdir()
    (path / "features.tsv").write_text("".join(f"{key}\t{key}\tGene Expression\n" for key in features))
    (path / "barcodes.tsv").write_text("".join(f"{key}\n" for key in barcodes))
    with (path / "matrix.mtx").open("w") as stream:
        stream.write(f"%%MatrixMarket matrix coordinate {value_type} general\n")
        stream.write(f"{len(features)} {len(barcodes)} {len(entries)}\n")
        for feature, cell, value in entries:
            stream.write(f"{feature} {cell} {value}\n")
    return path


class CollectionReadTest(unittest.TestCase):
    def test_exact_fp16_input_can_be_repacked_with_conversion_disabled(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = write_mex(root / "a", ["g1", "g2"], ["A", "B"], [(1, 1, 4), (2, 2, 0)], "real")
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

            self.assertEqual(data["values"].dtype, np.dtype("int64"))
            np.testing.assert_array_equal(data["values"], [9, 2, 5, 6, 4, 0, 8, 9, 2])
            np.testing.assert_array_equal(data["indices"], [2, 1, 0, 0, 0, 2, 1, 2, 1])
            np.testing.assert_array_equal(data["offsets"], [0, 2, 4, 6, 7, 9])

    def test_exact_counts_in_live_and_portable_stacks(self):
        wide = 2**53 + 1
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = write_mex(root / "a", ["g1", "g2"], ["A"], [(1, 1, wide), (2, 1, 0)])
            b = write_mex(root / "b", ["g2", "g1"], ["B"], [(2, 1, -wide), (1, 1, 2049)])
            runs = [(1, 0, 1), (0, 0, 1), (1, 0, 1)]
            expected = [-wide, 2049, wide, 0, -wide, 2049]

            def check_stack(ds, **kwargs):
                result = ds.read_cells(runs, **kwargs)
                self.assertEqual(result["values"].dtype, np.dtype("int64"))
                np.testing.assert_array_equal(result["values"], expected)
                np.testing.assert_array_equal(result["indices"], [0, 1, 0, 1, 0, 1])
                np.testing.assert_array_equal(result["offsets"], [0, 2, 4, 6])

            for enabled in (False, True):
                with self.subTest(allow_fp16_conversion=enabled):
                    options = dict(cache_directory=root / f"cache-{enabled}", tune=False,
                                   allow_fp16_conversion=enabled)
                    portable = root / f"portable-{enabled}"
                    with io.autoload([a, b], **options) as ds:
                        self.assertTrue(ds.wait(30)["complete"])
                        part = ds.next_part(timeout=1)
                        self.assertEqual(part["layout"], "csr")
                        saved = io.read_part(part["path"])
                        self.assertEqual(saved.values.dtype, np.dtype("int64"))
                        np.testing.assert_equal(saved.values,
                                                [wide, 0] if part["source"] == 0 else [-wide, 2049])
                        check_stack(ds)
                        ds.materialize(portable)
                    with io.autoload([a, b], **options) as reopened:
                        self.assertTrue(reopened.wait(30)["complete"])
                        check_stack(reopened, source_precision=True)
                    with io.open_collection(portable) as reopened:
                        self.assertTrue(reopened.wait(30)["complete"])
                        check_stack(reopened, source_precision=True)

    def test_mixed_floating_stack_refuses_integer_rounding(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = write_mex(root / "a", ["g1"], ["A", "B"], [(1, 1, 2**53 + 1), (1, 2, 2**60)])
            b = write_mex(root / "b", ["g1"], ["C", "D"], [(1, 1, 0.1)], "real")
            with io.autoload([a, b], cache_directory=root / "cache",
                             allow_fp16_conversion=False, tune=False) as ds:
                self.assertTrue(ds.wait(30)["complete"])
                with self.assertRaisesRegex(NotImplementedError, "convert the batch exactly"):
                    ds.read_cells([(0, 0, 1), (1, 0, 1)])
                # Row D contains no stored entries and still participates in type selection.
                with self.assertRaisesRegex(NotImplementedError, "convert the batch exactly"):
                    ds.read_cells([(0, 0, 1), (1, 1, 1)])
                data = ds.read_cells([(0, 1, 1), (1, 0, 1)])
                self.assertEqual(data["values"].dtype, np.dtype("float64"))
                np.testing.assert_array_equal(data["values"], [float(2**60), 0.1])
                data = ds.read_cells([(0, 1, 1), (1, 1, 1)])
                self.assertEqual(data["shape"], (2, 1))
                self.assertEqual(data["values"].dtype, np.dtype("float64"))
                np.testing.assert_array_equal(data["offsets"], [0, 1, 1])

    def test_zero_row_runs_validate_bounds_and_keep_anchor_type(self):
        wide = 2**53 + 1
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = write_mex(root / "a", ["g1"], ["A"], [(1, 1, wide)])
            b = write_mex(root / "b", ["other"], ["B"], [(1, 1, 0.1)], "real")
            with io.autoload([a, b], cache_directory=root / "cache",
                             allow_fp16_conversion=False, tune=False) as ds:
                self.assertTrue(ds.wait(30)["complete"])
                runs = [(1, 0, 0), (0, 0, 1), (1, 1, 0)]
                data = ds.read_cells(runs, include_cell_ids=True)
                self.assertEqual(data["runs"], tuple(runs))
                self.assertEqual(data["values"].dtype, np.dtype("int64"))
                np.testing.assert_array_equal(data["values"], [wide])
                np.testing.assert_array_equal(data["cell_ids"], [[0, 0]])

                runs = [(1, 1, 0), (1, 0, 0)]
                empty = ds.read_cells(runs, include_cell_ids=True)
                self.assertEqual(empty["runs"], tuple(runs))
                self.assertEqual(empty["shape"], (0, 1))
                self.assertEqual(empty["values"].dtype, np.dtype("int64"))
                self.assertEqual(empty["cell_ids"].shape, (0, 2))
                self.assertEqual(empty["cell_ids"].dtype, np.dtype("uint64"))
                np.testing.assert_array_equal(empty["offsets"], [0])
                for bad in ((1, 2, 0), (2, 0, 0)):
                    with self.subTest(run=bad), self.assertRaises(ValueError):
                        ds.read_cells([bad])

            missing = root / "unavailable.mtx"
            with io.autoload([a, missing], cache_directory=root / "cache-missing", tune=False) as ds:
                progress = ds.wait(30)
                self.assertTrue(progress["complete"])
                self.assertNotEqual(progress["cell_ids_status"], "ok")
                empty = ds.read_cells([(0, 1, 0)], include_cell_ids=True)
                self.assertEqual(empty["cell_ids"].shape, (0, 2))

    def test_alternating_permuted_sources_keep_indices_and_occurrence_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = write_mex(root / "a", ["g0", "g1", "g2"], ["A"], [(1, 1, 37)])
            b = write_mex(root / "b", ["g2", "g1", "g0"], ["B", "C"],
                          [(1, 1, 7), (1, 1, 9), (2, 1, 0), (3, 2, 13)])
            c = write_mex(root / "c", ["g1", "g2", "g0"], ["D", "E"],
                          [(1, 1, 17), (2, 1, 19), (3, 2, 23)])
            with io.autoload([a, b, c, b], cache_directory=root / "cache", tune=False) as ds:
                self.assertTrue(ds.wait(30)["complete"])
                runs = [(1, 0, 1), (2, 0, 1), (3, 1, 1), (2, 1, 1), (0, 0, 1), (1, 0, 1)]
                data = ds.read_cells(runs, include_cell_ids=True)
                self.assertEqual(data["runs"], tuple(runs))
                np.testing.assert_array_equal(data["values"], [7, 9, 0, 17, 19, 13, 23, 37, 7, 9, 0])
                np.testing.assert_array_equal(data["indices"], [2, 2, 1, 1, 2, 0, 0, 0, 2, 2, 1])
                np.testing.assert_array_equal(data["offsets"], [0, 3, 5, 6, 7, 8, 11])
                np.testing.assert_array_equal(data["cell_ids"], [[1, 0], [2, 0], [1, 1], [2, 1], [0, 0], [1, 0]])

    @unittest.skipUnless(importlib.util.find_spec("anndata"), "requires AnnData for typed fixtures")
    def test_wide_signed_and_narrow_unsigned_counts_share_an_exact_integer_type(self):
        import anndata
        import pandas as pd

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = write_mex(root / "a", ["g1", "g2"], ["A"], [(1, 1, -2**53 - 1)])
            b = root / "b.h5ad"
            data = anndata.AnnData(np.array([[2**32 - 1, 0]], dtype=np.uint32),
                                   obs=pd.DataFrame(index=["B"]), var=pd.DataFrame(index=["g2", "g1"]))
            data.write_h5ad(b)
            with io.autoload([a, b], cache_directory=root / "cache", tune=False) as ds:
                self.assertTrue(ds.wait(30)["complete"])
                result = ds.read_cells([(1, 0, 1), (0, 0, 1)])
                self.assertEqual(result["values"].dtype, np.dtype("int64"))
                np.testing.assert_array_equal(result["values"], [2**32 - 1, 0, -2**53 - 1])
                np.testing.assert_array_equal(result["indices"], [1, 0, 0])
                np.testing.assert_array_equal(result["offsets"], [0, 2, 3])

    @unittest.skipUnless(importlib.util.find_spec("anndata"), "requires AnnData for typed fixtures")
    def test_signed_and_unsigned_64_bit_values_select_signedness_from_counts(self):
        import anndata
        import pandas as pd

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = write_mex(root / "a", ["g1"], ["A", "B"], [(1, 1, -3), (1, 2, 7)])
            b = root / "b.h5ad"
            wide = 2**64 - 1
            data = anndata.AnnData(np.array([[wide], [9]], dtype=np.uint64),
                                   obs=pd.DataFrame(index=["C", "D"]), var=pd.DataFrame(index=["g1"]))
            data.write_h5ad(b)
            with io.autoload([a, b], cache_directory=root / "cache", tune=False) as ds:
                self.assertTrue(ds.wait(30)["complete"])
                signed = ds.read_cells([(0, 0, 1), (1, 1, 1)])["values"]
                unsigned = ds.read_cells([(0, 1, 1), (1, 0, 1)])["values"]
                empty = ds.read_cells([(0, 0, 0), (1, 0, 0)])["values"]
                with self.assertRaisesRegex(NotImplementedError, "convert the batch exactly"):
                    ds.read_cells([(0, 0, 1), (1, 0, 1)])
            np.testing.assert_array_equal(signed, np.array([-3, 9], dtype=np.int64))
            np.testing.assert_array_equal(unsigned, np.array([7, wide], dtype=np.uint64))
            self.assertEqual(signed.dtype, np.dtype("int64"))
            self.assertIsInstance(signed.base, np.ndarray)
            self.assertEqual(unsigned.dtype, np.dtype("uint64"))
            self.assertEqual(empty.dtype, np.dtype("int64"))
            self.assertEqual(empty.shape, (0,))


if __name__ == "__main__":
    unittest.main()

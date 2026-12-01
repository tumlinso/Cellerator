import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cellerator import io
from tests.bindings.python.test_collection_read import write_mex


class DatasetCellIdsTest(unittest.TestCase):
    def test_cells_remain_traceable_after_cache_reopen_and_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            high = 2**53 + 1
            exon = write_mex(root / "exon", ["g1", "g2"], ["a", "b"],
                             [(1, 1, high), (2, 2, 2049)])
            intron = write_mex(root / "intron", ["g2", "g1"], ["b", "a"],
                               [(1, 1, 3), (2, 2, high + 2)])
            options = dict(cache_directory=root / "cache", allow_fp16_conversion=False)
            portable = root / "portable"

            def check(ds):
                progress = ds.wait(timeout=30)
                self.assertTrue(progress["complete"])
                self.assertEqual(progress["cell_ids_status"], "ok")
                pin = ds.snapshot()
                cell = ds.cell_id(0, 0, snapshot=pin)
                self.assertEqual(cell, ds.cell_id(1, 1, snapshot=pin))
                self.assertEqual(ds.cell_sources(cell, snapshot=pin), ((0, 0), (1, 1), (2, 0)))
                self.assertNotEqual(cell, ds.cell_id(1, 0))
                ids = ds.cell_ids(1, 0, 2, snapshot=pin)
                np.testing.assert_array_equal(ids, [[0, 1], [0, 0]])
                self.assertEqual(ids.dtype, np.dtype("uint64"))
                self.assertEqual(ds.cell_ids(0, 0, 0).shape, (0, 2))
                stacked = ds.read_cells([(1, 1, 1), (0, 0, 2), (1, 0, 1)],
                                        include_cell_ids=True, snapshot=pin)
                np.testing.assert_array_equal(stacked["cell_ids"], [cell, cell, (0, 1), (0, 1)])
                self.assertEqual(stacked["values"].dtype, np.dtype("int64"))
                np.testing.assert_array_equal(stacked["values"], [high + 2, high, 2049, 3])
                np.testing.assert_array_equal(stacked["indices"], [0, 0, 1, 1])

            for attempt in range(2):
                with io.autoload([exon, intron, exon], **options) as ds:
                    check(ds)
                    if attempt == 0:
                        ds.materialize(portable)
            exon.rename(root / "moved-exon")
            intron.rename(root / "moved-intron")
            with io.open_collection(portable) as ds:
                check(ds)

    def test_reused_barcodes_and_ambiguous_capture(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = []
            for i, (capture, barcodes) in enumerate([
                    ("A", ["a", "b"]), ("B", ["a", "b"]), (None, ["b", "a"]),
                    ("A", ["a", "c"]), ("A", ["a", "a"])]):
                path = write_mex(root / str(i), ["gene"], barcodes, [(1, 1, 1)])
                inputs.append(dict(path=path, capture=capture))

            def check(ds):
                self.assertTrue(ds.wait(30)["complete"])
                cell = ds.cell_id(0, 0)
                self.assertEqual(ds.cell_sources(cell), ((0, 0), (3, 0)))
                self.assertEqual(len({cell, ds.cell_id(1, 0), ds.cell_id(2, 1),
                                      ds.cell_id(4, 0), ds.cell_id(4, 1)}), 5)

            with io.autoload(inputs, cache_directory=False) as ds:
                check(ds)
                ds.materialize(root / "portable")
            with io.open_collection(root / "portable") as ds:
                check(ds)

    @unittest.skipUnless(importlib.util.find_spec("anndata"), "requires AnnData for H5AD fixtures")
    def test_numeric_obs_names_require_shared_capture(self):
        import anndata

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            exon, intron = root / "exon.h5ad", root / "intron.h5ad"
            first = anndata.AnnData(np.array([[2], [3], [4]], dtype=np.int64))
            second = anndata.AnnData(np.array([[15], [12], [13]], dtype=np.int64))
            second.obs_names = ["2", "0", "1"]
            first.write_h5ad(exon)
            second.write_h5ad(intron)

            def check_unrelated(ds):
                progress = ds.wait(30)
                self.assertTrue(progress["complete"])
                self.assertEqual(progress["cell_ids_status"], "ok")
                cell = ds.cell_id(0, 0)
                self.assertEqual(ds.cell_sources(cell), ((0, 0), (2, 0)))
                self.assertEqual(ds.cell_sources(ds.cell_id(1, 1)), ((1, 1),))
                aliases = ds.alignment(0, 2, rows=True, require_corroborated=True)
                self.assertEqual(aliases["pairing"], "ordered")
                np.testing.assert_array_equal(aliases["right_rows"], [0, 1, 2])
                pairing = ds.alignment(0, 1, rows=True)
                self.assertEqual(pairing["pairing"], "unrelated")
                self.assertIsNone(pairing["right_rows"])
                with self.assertRaisesRegex(ValueError, "unrelated"):
                    ds.read_paired(0, 1, 0, 1)

            options = dict(cache_directory=root / "cache", allow_fp16_conversion=False)
            with io.autoload([exon, intron, exon], **options) as ds:
                check_unrelated(ds)
                ds.materialize(root / "portable")
            with io.autoload([exon, intron, exon], **options) as ds:
                check_unrelated(ds)
            with io.open_collection(root / "portable") as ds:
                check_unrelated(ds)

            with io.autoload([{"path": p, "capture": "capture"} for p in (exon, intron)],
                             **options) as ds:
                self.assertTrue(ds.wait(30)["complete"])
                pairing = ds.alignment(0, 1, rows=True, require_corroborated=True)
                self.assertEqual(pairing["pairing"], "permuted")
                np.testing.assert_array_equal(pairing["right_rows"], [1, 2, 0])
                self.assertEqual(ds.cell_sources(ds.cell_id(0, 0)), ((0, 0), (1, 1)))

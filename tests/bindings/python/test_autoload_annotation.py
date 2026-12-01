"""Read typed and nullable AnnData annotations through the autoload session."""

import importlib.util
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("anndata"), "requires AnnData fixture writer")
class AutoloadAnnotationTest(unittest.TestCase):
    def test_selected_obs_column_preserves_precision_and_missingness(self):
        import anndata as ad
        import pandas as pd
        from cellerator import _io, io

        if not hasattr(_io, "_AutoloadSession"):
            self.skipTest("requires Cellerator autoload")
        obs = pd.DataFrame(
            {"stage": pd.Categorical(["late", "", None], categories=["", "late"], ordered=True),
             "library": pd.array([2**57 + 1, None, 7], dtype="Int64")},
            index=["cell_a", "cell_b", "cell_c"],
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "annotations.h5ad"
            partner = root / "partner.h5ad"
            ad.AnnData(X=np.ones((3, 2), dtype=np.float32), obs=obs).write_h5ad(path)
            shutil.copyfile(path, partner)
            portable = root / "portable"
            inputs = [{"path": source, "capture": "capture_a"} for source in (path, partner)]
            with io.autoload(inputs, cache_directory=root / "cache") as dataset:
                self.assertEqual(dataset.read(0, 0, 1, timeout=30).shape, (1, 2))
                self.assertTrue(dataset.wait(30)["complete"])
                self.assertEqual(set(dataset.annotation_names(0, "row")), {"stage", "library"})
                stage = dataset.read_annotation(0, "row", "stage", 0, 3)
                self.assertEqual(stage["values"], ["late", "", None])
                np.testing.assert_array_equal(stage["validity"], [1, 1, 0])
                self.assertTrue(stage["categorical"] and stage["ordered"])
                library = dataset.read_annotation(0, "row", "library", 0, 2)
                self.assertEqual(library["values"].dtype, np.dtype("int64"))
                np.testing.assert_array_equal(library["values"], [2**57 + 1, 0])
                np.testing.assert_array_equal(library["validity"], [1, 0])
                dataset.materialize(portable)
            path.unlink()
            partner.unlink()
            with io.autoload([portable / "collection.csbundle"], cache_directory=False, cache_bytes=0) as dataset:
                self.assertEqual(dataset.read(0, 0, 1, timeout=30).shape, (1, 2))
                self.assertTrue(dataset.wait(30)["complete"])
                self.assertEqual(dataset.axis(0, "row", 0, 3), [["cell_a"], ["cell_b"], ["cell_c"]])
                alignment = dataset.alignment(0, 1, require_corroborated=True, rows=True)
                self.assertEqual(alignment["pairing"], "ordered")
                self.assertTrue(alignment["corroborated"])
                self.assertEqual(set(dataset.annotation_names(0, "row")), {"stage", "library"})
                stage = dataset.read_annotation(0, "row", "stage", 1, 2)
                self.assertEqual(stage["values"], ["", None])
                np.testing.assert_array_equal(stage["validity"], [1, 0])
                self.assertTrue(stage["categorical"] and stage["ordered"])
                library = dataset.read_annotation(0, "row", "library", 0, 2)
                np.testing.assert_array_equal(library["values"], [2**57 + 1, 0])
                np.testing.assert_array_equal(library["validity"], [1, 0])

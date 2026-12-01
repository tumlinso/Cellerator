"""Exercise the installed I/O wheel with an independent R Matrix fixture.

Set CELLERATOR_RDS_INDEX_TOOL to the built cellerator_rds_access_bench
executable. Only its index-construction command is used.
"""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np


class BackedMatrixTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tool = os.environ.get("CELLERATOR_RDS_INDEX_TOOL")
        if not tool:
            raise unittest.SkipTest("set CELLERATOR_RDS_INDEX_TOOL to run the installed I/O test")

        from cellerator import io, preprocess

        cls.io = io
        cls.preprocess = preprocess
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        root = Path(directory.name)
        cls.path = root / "counts.rds"
        cls.index_path = root / "counts.idx"
        cls.signed_path = root / "signed.rds"
        cls.signed_index_path = root / "signed.idx"
        script = """
args <- commandArgs(trailingOnly = TRUE)
x <- Matrix::sparseMatrix(
    i = c(1L, 3L, 2L, 2L, 3L), j = c(1L, 1L, 4L, 5L, 5L),
    x = c(2, 0, 3, 1, 5), dims = c(3L, 7L)
)
stopifnot(inherits(x, "dgCMatrix"), any(x@x == 0))
saveRDS(x, args[[1L]], version = 3L, compress = "gzip")
x@x[length(x@x)] <- -5
saveRDS(x, args[[2L]], version = 3L, compress = "gzip")
"""
        subprocess.run(
            ["Rscript", "--vanilla", "-e", script, str(cls.path), str(cls.signed_path)],
            check=True,
        )
        for path, index in [(cls.path, cls.index_path), (cls.signed_path, cls.signed_index_path)]:
            subprocess.run(
                [tool, "build", str(path), str(index), "as-is"],
                check=True,
                stdout=subprocess.DEVNULL,
            )
        cls.expected = np.array(
            [[2, 0, 0, 0, 0, 0, 0], [0, 0, 0, 3, 1, 0, 0], [0, 0, 0, 0, 5, 0, 0]],
            dtype=np.float64,
        )

    def test_reuse_and_result_lifetime(self):
        with self.io.open_matrix(self.path, index_path=self.index_path) as counts:
            self.assertEqual(counts.shape, self.expected.shape)
            self.assertEqual(counts.layout, "csc")
            self.assertFalse(counts.closed)
            qc = self.preprocess.qc(counts, batch_cells=2)
            mean, variance = self.preprocess.mean_variance(counts, batch_cells=3)
            again = self.preprocess.qc(counts, batch_cells=4)
            mean_again, variance_again = self.preprocess.mean_variance(counts, batch_cells=1)
        self.assertTrue(counts.closed)

        np.testing.assert_array_equal(qc.cell_total, self.expected.sum(axis=0))
        np.testing.assert_array_equal(qc.cell_detected, np.count_nonzero(self.expected, axis=0))
        np.testing.assert_array_equal(qc.gene_total, self.expected.sum(axis=1))
        np.testing.assert_array_equal(qc.gene_detected, np.count_nonzero(self.expected, axis=1))
        np.testing.assert_array_equal(again.cell_total, qc.cell_total)
        np.testing.assert_allclose(mean, self.expected.mean(axis=1))
        np.testing.assert_allclose(variance, self.expected.var(axis=1, ddof=1))
        np.testing.assert_allclose(mean_again, mean)
        np.testing.assert_allclose(variance_again, variance)

    def test_invalid_arguments_and_close(self):
        with self.io.open_matrix(self.path, index_path=self.index_path) as counts:
            with self.assertRaises((TypeError, ValueError)):
                self.preprocess.qc(counts, batch_cells=0)
            with self.assertRaises((TypeError, ValueError)):
                self.preprocess.mean_variance(counts, batch_cells="bad")

        counts.close()
        with self.assertRaises(RuntimeError):
            self.preprocess.qc(counts)
        with self.assertRaises(RuntimeError):
            self.preprocess.mean_variance(counts)

    def test_native_error_leaves_handle_reusable(self):
        with self.io.open_matrix(self.signed_path, index_path=self.signed_index_path) as counts:
            with self.assertRaisesRegex(ValueError, "batch starting at cell 4"):
                self.preprocess.qc(counts, batch_cells=2)
            mean, variance = self.preprocess.mean_variance(counts, batch_cells=2)
        expected = self.expected.copy()
        expected[2, 4] = -5
        np.testing.assert_allclose(mean, expected.mean(axis=1))
        np.testing.assert_allclose(variance, expected.var(axis=1, ddof=1))


if __name__ == "__main__":
    unittest.main()

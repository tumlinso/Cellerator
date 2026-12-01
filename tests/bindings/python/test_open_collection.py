import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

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

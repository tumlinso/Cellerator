import importlib.util
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np


def write_mex(path, first_value, second_value=1.0):
    path.mkdir()
    (path / "features.tsv").write_text("g1\tG1\tGene Expression\n")
    (path / "barcodes.tsv").write_text(f"{path.name}_1\n{path.name}_2\n")
    (path / "matrix.mtx").write_text(
        "%%MatrixMarket matrix coordinate real general\n"
        f"1 2 2\n1 1 {first_value}\n1 2 {second_value}\n"
    )
    return path


def damage_payload(path):
    with open(path, "r+b") as pack:
        pack.seek(-1, os.SEEK_END)
        old = pack.read(1)[0]
        pack.seek(-1, os.SEEK_END)
        pack.write(bytes([old ^ 1]))


class AutoloadRecoveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("cellerator._io") is None:
            raise unittest.SkipTest("requires the Cellerator I/O extension")
        from cellerator import _io, io

        if not hasattr(_io, "_AutoloadSession") or not hasattr(_io, "_read_part"):
            raise unittest.SkipTest("requires autoload and CellShard I/O")
        cls.io = io

    def test_warm_csr_window_crosses_a_pack_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            genes, cells = 1024, 192
            (source / "features.tsv").write_text("".join(f"g{i}\tG{i}\n" for i in range(genes)))
            (source / "barcodes.tsv").write_text("".join(f"cell{i}\n" for i in range(cells)))
            with (source / "matrix.mtx").open("w") as matrix:
                matrix.write(f"%%MatrixMarket matrix coordinate integer general\n{genes} {cells} {genes*cells}\n")
                matrix.writelines(f"{gene} {cell} {cell}\n" for cell in range(1, cells+1)
                                  for gene in range(1, genes+1))
            with self.io.autoload(source, cache_directory=root / "cache", workers=1, tune=False,
                                  packing="csr", workspace_bytes=128 << 20, cache_bytes=64 << 20) as dataset:
                self.assertTrue(dataset.wait(30)["complete"])
                left, right = dataset.next_part(timeout=1), dataset.next_part(timeout=1)
                self.assertEqual(right["first"], left["count"])
                self.assertGreaterEqual(min(left["count"], right["count"]), 32)
                first = right["first"]-16
                pin = dataset.snapshot()
                dataset.read(0, first, 32, source_precision=False, snapshot=pin)
                batch = dataset.read(0, first, 32, source_precision=False, snapshot=pin)
                np.testing.assert_array_equal(batch.values, np.repeat(np.arange(first+1, first+33), genes))
                np.testing.assert_array_equal(batch.indices, np.tile(np.arange(genes), 32))
                np.testing.assert_array_equal(batch.offsets, np.arange(33)*genes)
                self.assertEqual(batch.counters["backend_reads"], 8)
                self.assertEqual(batch.counters["backend_bytes"], 32*genes*10+2*18*8)
                with (source / "features.tsv").open("a") as features:
                    features.write("changed\tChanged\n")
                with self.assertRaisesRegex(RuntimeError, "stale"):
                    dataset.read(0, first, 32, source_precision=False, snapshot=pin)
                self.assertEqual(dataset.status()["cell_ids_status"], "stale")

    def test_completed_mex_rechecks_invalid_alternatives(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = write_mex(root / "source", 19)
            with self.io.autoload(source, cache_directory=root / "cache", workers=1, tune=False) as dataset:
                self.assertTrue(dataset.wait(30)["complete"])
                pin = dataset.snapshot()
                np.testing.assert_array_equal(dataset.read(0, 0, 2, source_precision=False, snapshot=pin).values,
                                              [19, 1])
                os.mkfifo(source / "matrix.mtx.gz")
                with self.assertRaisesRegex(RuntimeError, "stale"):
                    dataset.read(0, 0, 2, source_precision=False, snapshot=pin)
                self.assertEqual(dataset.status()["cell_ids_status"], "stale")

    def test_failed_materialization_preserves_destination_for_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = write_mex(root / "source", 1e20)
            output = root / "portable"
            with self.io.autoload([source], cache_directory=root / "cache", workers=1, tune=False) as dataset:
                progress = dataset.wait(30)
                self.assertTrue(progress["complete"])
                self.assertEqual(progress["inputs"][0]["error"], "ok")
                self.assertEqual(progress["inputs"][0]["packing_error"], "value_out_of_range")
                np.testing.assert_array_equal(dataset.read(0, 0, 2).values, [1e20, 1.0])
                for _ in range(2):
                    with self.assertRaisesRegex(OverflowError, "FP16 range"):
                        dataset.materialize(output)
                    self.assertFalse(output.exists())
            options = dict(cache_directory=root / "cache", workers=1, tune=False,
                           allow_fp16_conversion=False)
            with self.io.autoload([source], **options) as dataset:
                self.assertTrue(dataset.wait(30)["complete"])
                part = dataset.next_part(timeout=1)
                self.assertIsNotNone(part)
                exact = self.io.read_part(part["path"])
                self.assertEqual(exact.values.dtype, np.dtype("float64"))
                np.testing.assert_array_equal(exact.values, [1e20, 1.0])
                dataset.materialize(output)
            with self.io.open_collection(output) as reopened:
                np.testing.assert_array_equal(reopened.read(0, 0, 2, timeout=30).values, [1e20, 1.0])

    def test_fp16_overflow_keeps_the_published_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = write_mex(root / "source", 65519, -65520)
            with self.io.autoload([source], cache_directory=root / "cache", workers=1, tune=False) as dataset:
                progress = dataset.wait(30)
                self.assertTrue(progress["complete"])
                source_info = progress["inputs"][0]
                self.assertEqual(source_info["packing_error"], "value_out_of_range")
                self.assertEqual(source_info["published_rows"], 1)
                np.testing.assert_array_equal(dataset.read(0, 0, 1, source_precision=False).values, [65504])
                with self.assertRaisesRegex(OverflowError, "FP16 range"):
                    dataset.read(0, 1, 1, source_precision=False)
                np.testing.assert_array_equal(
                    dataset.read(0, 0, 2, require_source_verified=True).values, [65519, -65520])

    def test_payload_damage_retries_original_and_repairs_on_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = write_mex(root / "source", 19)
            options = dict(cache_directory=root / "cache", workers=1, tune=False,
                           allow_fp16_conversion=False)
            output = root / "portable"
            with self.io.autoload([source], **options) as dataset:
                self.assertTrue(dataset.wait(30)["complete"])
                damaged = Path(dataset.next_part(timeout=1)["path"])
            damage_payload(damaged)

            with self.io.autoload([source], **options) as dataset:
                self.assertTrue(dataset.wait(30)["complete"])
                pin = dataset.snapshot()
                recovered = dataset.read(0, 0, 2, require_source_verified=True)
                np.testing.assert_array_equal(recovered.values, [19, 1])
                self.assertGreater(recovered.revision, pin.revision)
                self.assertEqual(dataset.source_info(0, snapshot=pin)["published_rows"], 2)
                self.assertEqual(dataset.source_info(0, snapshot=dataset.snapshot())["published_rows"], 0)
                with self.assertRaisesRegex(OSError, "integrity verification"):
                    dataset.read(0, 0, 2, snapshot=pin)
                np.testing.assert_array_equal(dataset.read(0, 0, 2, source_precision=False).values, [19, 1])
                dataset.materialize(output)

            with self.io.open_collection(output) as dataset:
                np.testing.assert_array_equal(dataset.read(0, 0, 2, timeout=30).values, [19, 1])
            with self.io.autoload([source], **options) as dataset:
                self.assertTrue(dataset.wait(30)["complete"])
                self.assertEqual(dataset.source_info(0)["published_rows"], 2)
                replacement = Path(dataset.next_part(timeout=1)["path"])
                self.assertNotEqual(replacement, damaged)
                self.assertTrue(damaged.is_file())
                np.testing.assert_array_equal(self.io.read_part(replacement).values, [19, 1])

    def test_unpinned_combined_reads_retry_the_whole_request(self):
        for operation in ("stack", "paired"):
            with self.subTest(operation=operation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                sources = [write_mex(root / "left", 19), write_mex(root / "right", 37)]
                shutil.copyfile(sources[0] / "barcodes.tsv", sources[1] / "barcodes.tsv")
                options = dict(cache_directory=root / "cache", workers=1, tune=False,
                               allow_fp16_conversion=False)
                with self.io.autoload(sources, **options) as dataset:
                    self.assertTrue(dataset.wait(30)["complete"])
                    parts = [dataset.next_part(timeout=1), dataset.next_part(timeout=1)]
                damage_payload(next(part["path"] for part in parts if part["source"] == 1))

                with self.io.autoload(sources, **options) as dataset:
                    self.assertTrue(dataset.wait(30)["complete"])
                    pin = dataset.snapshot()
                    if operation == "stack":
                        batch = dataset.read_cells([(0, 0, 2), (1, 0, 2)], include_cell_ids=True)
                        np.testing.assert_array_equal(batch["values"], [19, 1, 37, 1])
                        np.testing.assert_array_equal(batch["cell_ids"], [[0, 0], [0, 1], [0, 0], [0, 1]])
                        self.assertGreater(batch["revision"], pin.revision)
                    else:
                        pair = dataset.read_paired(0, 1, 0, 2)
                        left, right = pair["left"], pair["right_runs"][0][1]
                        np.testing.assert_array_equal(left.values, [19, 1])
                        np.testing.assert_array_equal(right.values, [37, 1])
                        self.assertGreater(left.revision, pin.revision)
                        self.assertEqual(left.revision, right.revision)

    def test_missing_or_damaged_header_keeps_the_healthy_source(self):
        def parts(dataset):
            result = {}
            while (part := dataset.next_part(timeout=1)) is not None:
                result[part["source"]] = Path(part["path"])
            return result

        for damage in ("missing", "truncated", "invalid_magic"):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                sources = [write_mex(root / "left", 19), write_mex(root / "right", 37)]
                options = dict(cache_directory=root / "cache", workers=1, tune=False,
                               allow_fp16_conversion=False)
                with self.io.autoload(sources, **options) as dataset:
                    self.assertTrue(dataset.wait(30)["complete"])
                    before = parts(dataset)
                    healthy = before[1].stat().st_ino
                if damage == "missing":
                    before[0].unlink()
                elif damage == "truncated":
                    before[0].write_bytes(b"")
                else:
                    with before[0].open("r+b") as pack:
                        pack.write(b"damaged!")
                with self.io.autoload(sources, **options) as dataset:
                    self.assertTrue(dataset.wait(30)["complete"])
                    after = parts(dataset)
                    self.assertNotEqual(before[0], after[0])
                    self.assertEqual(after[1].stat().st_ino, healthy)
                    np.testing.assert_array_equal(dataset.read(0, 0, 2).values, [19, 1])
                    np.testing.assert_array_equal(dataset.read(1, 0, 2).values, [37, 1])

    def test_range_retries_once_and_uses_the_remaining_timeout(self):
        native = Mock()
        dataset = self.io.Dataset(native, [])
        error = self.io._CacheInvalidatedError("damaged pack")
        native.read.side_effect = [error, error]
        with patch.object(self.io, "monotonic_ns", side_effect=[0, 4_000_000]):
            with self.assertRaises(self.io._CacheInvalidatedError):
                dataset.read(0, 0, 1, timeout=0.010)
        self.assertEqual([call.args[-2] for call in native.read.call_args_list], [10, 6])

        native.read.reset_mock(side_effect=True)
        native.read.side_effect = error
        with patch.object(self.io, "monotonic_ns", side_effect=[0, 11_000_000]):
            with self.assertRaises(self.io._CacheInvalidatedError):
                dataset.read(0, 0, 1, timeout=0.010)
        native.read.assert_called_once()

    def test_paired_retry_restarts_with_one_pin_and_deadline(self):
        native = Mock()
        dataset = self.io.Dataset(native, [])
        old, fresh = object(), object()
        left, right = object(), object()
        native.snapshot.side_effect = [old, fresh]
        native.alignment_range.side_effect = lambda *_: dict(
            pairing="ordered", left_cells=1, corroborated=True, right_rows=np.array([0], dtype=np.uint64))
        native.read.side_effect = [object(), self.io._CacheInvalidatedError("damaged pack"), left, right]
        with patch.object(self.io, "monotonic_ns", side_effect=[i * 1_000_000 for i in range(6)]):
            result = dataset.read_paired(0, 1, 0, 1, timeout=0.010)
        self.assertIs(result["left"], left)
        self.assertEqual(result["right_runs"], ((0, right),))
        self.assertEqual([call.args[-2:] for call in native.read.call_args_list],
                         [(9, old), (8, old), (6, fresh), (5, fresh)])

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

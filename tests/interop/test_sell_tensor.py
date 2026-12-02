import subprocess
import sys
import unittest

import torch

import cellerator.tensor as ct


def components(dtype=torch.float32, compact=True, scale=1):
    # Physical rows are 2, 0, 3, 1. Row 0 has duplicate columns, row 1
    # contains an explicit zero, and row 3 has no slots at all.
    columns = [3, 0, 65535, 1, 1, 0, 2, 0] if compact else [4, 1, -1, 2, 2, 1, 3, 1]
    return (
        torch.tensor([0, 2, 3, 4], dtype=torch.int64),
        torch.tensor([3, 0, 2], dtype=torch.int32),
        torch.tensor([0, 6, 6], dtype=torch.int32),
        torch.tensor(columns, dtype=torch.uint16 if compact else torch.int32),
        torch.tensor([2, -1, 37, 3, -1, 1, 4, 0], dtype=dtype) * scale,
    )


def descriptor(compact=True):
    return {
        "size": (4, 5),
        "nnz": 7,
        "row_map": torch.tensor([2, 0, 3, 1], dtype=torch.int64),
        "column_base": 1 if compact else 0,
    }


def prepared(dtype=torch.float32, compact=True, scale=1):
    return ct.prepare_sell(*components(dtype, compact, scale), **descriptor(compact))


def reference(dtype=torch.float32, device="cpu", scale=1):
    return torch.tensor(
        [[0, 1, 2, 0, 0], [0, 0, 0, 4, 0], [0, -1, 0, 0, 2], [0, 0, 0, 0, 0]],
        dtype=dtype,
        device=device,
    ) * scale


def wider_packet():
    rows, _, _, old_columns, old_values = components(compact=False, scale=5)
    width = 32
    columns = torch.full((3 * width,), -1, dtype=torch.int32)
    values = torch.zeros((3 * width,), dtype=torch.float32)
    for row, start, count in ((0, 0, 3), (1, 3, 3), (2, 6, 2)):
        stop = row * width + count
        columns[row * width:stop] = old_columns[start:start + count]
        values[row * width:stop] = old_values[start:start + count]
    return ct.prepare_sell(
        rows, torch.tensor([width, 0, width]), torch.tensor([0, 2 * width, 2 * width]),
        columns, values, **descriptor(compact=False),
    )


class SellHostTests(unittest.TestCase):
    def test_import_defers_torch(self):
        subprocess.run(
            [sys.executable, "-c", "import sys; import cellerator.tensor; assert 'torch' not in sys.modules"],
            check=True,
        )

    def test_component_construction_owns_logical_values(self):
        for dtype in (torch.float16, torch.float32):
            for compact in (False, True):
                with self.subTest(dtype=dtype, compact=compact):
                    arrays = components(dtype, compact)
                    options = descriptor(compact)
                    A = ct.sparse_sell_tensor(*arrays, **options)
                    self.assertIsInstance(A, torch.Tensor)
                    self.assertEqual(A.shape, torch.Size((4, 5)))
                    self.assertEqual(A.dtype, dtype)
                    self.assertEqual(A.device, torch.device("cpu"))
                    self.assertFalse(A.requires_grad)
                    self.assertEqual(A.nnz(), 7)
                    self.assertEqual(A.slots(), 8)
                    torch.testing.assert_close(A.slice_row_offsets().to(torch.int64), arrays[0])
                    torch.testing.assert_close(A.slice_widths().to(torch.int64), arrays[1].to(torch.int64))
                    torch.testing.assert_close(A.slice_slot_offsets().to(torch.int64), arrays[2].to(torch.int64))
                    torch.testing.assert_close(A.row_map().to(torch.int64), options["row_map"])
                    self.assertEqual(A.column_slots().numel(), 8)
                    self.assertEqual(A.value_slots().numel(), 8)
                    arrays[4].fill_(99)
                    options["row_map"].fill_(0)
                    torch.testing.assert_close(A.to_dense(), reference(dtype))
                    torch.testing.assert_close(A.t().to_dense(), reference(dtype).t())
                    torch.testing.assert_close(A.T.to_dense(), reference(dtype).t())
                    torch.testing.assert_close(A.mT.to_dense(), reference(dtype).t())
                    torch.testing.assert_close(A.detach().to_dense(), reference(dtype))
                    torch.testing.assert_close(ct.sparse_sell_tensor(A.packet()).to_dense(), reference(dtype))

    def test_rejects_malformed_components(self):
        for overrides in (
            {"nnz": 6},
            {"row_map": torch.tensor([2, 0, 3, 3])},
            {"column_base": 4},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises((ValueError, RuntimeError)):
                    ct.sparse_sell_tensor(*components(), **(descriptor() | overrides))

    def test_empty_matrix(self):
        zero = torch.empty(0, dtype=torch.int32)
        A = ct.sparse_sell_tensor(
            torch.tensor([0], dtype=torch.int32), zero, zero, zero,
            torch.empty(0, dtype=torch.float32), size=(0, 5), nnz=0,
        )
        self.assertEqual(A.to_dense().shape, torch.Size((0, 5)))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA device required")
class SellCudaTests(unittest.TestCase):
    device = torch.device("cuda:0")

    def test_prepare_strided_components_on_cuda(self):
        def strided(component):
            storage = torch.empty((component.numel(), 2), dtype=component.dtype, device=self.device)
            values = storage[:, 0]
            values.copy_(component.to(self.device))
            self.assertFalse(values.is_contiguous())
            return values

        for dtype in (torch.float16, torch.float32):
            for compact in (False, True):
                with self.subTest(dtype=dtype, compact=compact):
                    supplied = list(components(dtype, compact))
                    if not compact:
                        supplied[3] = supplied[3].to(torch.uint32)
                    arrays = tuple(map(strided, supplied))
                    options = descriptor(compact)
                    options["row_map"] = strided(options["row_map"])
                    packet = ct.prepare_sell(*arrays, **options)
                    A = ct.sparse_sell_tensor(packet)
                    self.assertEqual(A.device, self.device)
                    self.assertEqual(A.dtype, dtype)
                    arrays[-1].fill_(99)
                    torch.testing.assert_close(A.to_dense(), reference(dtype, self.device))

    def test_cuda_validation_rejects_malformed_components(self):
        arrays = list(value.to(self.device) for value in components())
        options = descriptor()
        options["row_map"] = options["row_map"].to(self.device)
        for component, invalid in ((1, [3, -1, 2]), (1, [3, 0, 1 << 32]), (2, [0, 5, 6])):
            with self.subTest(component=component, invalid=invalid):
                parts = arrays.copy()
                parts[component] = torch.tensor(invalid, device=self.device, dtype=torch.int64)
                with self.assertRaises((ValueError, RuntimeError)):
                    ct.prepare_sell(*parts, **options)

        for invalid in ([2, 0, 3, 3], [2, 0, 3, 4]):
            with self.subTest(row_map=invalid):
                with self.assertRaises((ValueError, RuntimeError)):
                    ct.prepare_sell(*arrays, **(options | {"row_map": torch.tensor(invalid, device=self.device)}))

        with self.assertRaises((ValueError, RuntimeError)):
            ct.prepare_sell(*arrays, **(options | {"nnz": 6}))

    def test_public_mm_and_torch_backward(self):
        spellings = (
            lambda A, W: torch.mm(A, W),
            lambda A, W: A.mm(W),
            lambda A, W: A @ W,
            lambda A, W: torch.mm(input=A, mat2=W),
        )
        for dtype in (torch.float16, torch.float32):
            A = ct.sparse_sell_tensor(prepared(dtype), device=self.device)
            dense = reference(dtype, self.device)
            for transposed in (False, True):
                for index, multiply in enumerate(spellings):
                    with self.subTest(dtype=dtype, transposed=transposed, spelling=index):
                        W = torch.arange(15, device=self.device, dtype=dtype)
                        W = W.view(3, 5).t() if transposed else W.view(5, 3)
                        W.requires_grad_()
                        G = torch.arange(12, device=self.device, dtype=dtype).view(3, 4).t()
                        self.assertFalse(G.is_contiguous())
                        Y = multiply(A, W)
                        self.assertIs(type(Y), torch.Tensor)
                        self.assertEqual(Y.dtype, dtype)
                        torch.testing.assert_close(Y, dense.mm(W.detach()))
                        Y.backward(G)
                        torch.testing.assert_close(W.grad, dense.t().mm(G))
                        self.assertEqual(W.grad.stride(), W.stride())
            torch.testing.assert_close(A.t().mm(dense), dense.t().mm(dense))

    def test_mm_rejects_unsupported_operands(self):
        A = ct.sparse_sell_tensor(prepared(), device=self.device)
        W = torch.ones((5, 3), device=self.device)
        with self.assertRaises((TypeError, ValueError, RuntimeError)):
            torch.mm(A, W.half())
        with self.assertRaises((TypeError, ValueError, RuntimeError)):
            torch.mm(A, W[:-1])
        with self.assertRaises((TypeError, ValueError, RuntimeError)):
            torch.mm(A, W.cpu())
        with self.assertRaises((TypeError, ValueError, RuntimeError, NotImplementedError)):
            torch.sin(A)
        with self.assertRaises((TypeError, ValueError, RuntimeError)):
            A.requires_grad_()
            torch.mm(A, W)

    def test_device_transfer_and_empty_result(self):
        original = ct.sparse_sell_tensor(prepared())
        A = original.to(self.device, non_blocking=True)
        self.assertIsInstance(A, ct.SellTensor)
        self.assertEqual(A.device, self.device)
        torch.testing.assert_close(A.to_dense(), reference(device=self.device))
        torch.testing.assert_close(A.cpu().to_dense(), original.to_dense())
        W = torch.empty((5, 0), device=self.device, requires_grad=True)
        output = torch.mm(A, W)
        self.assertEqual(output.shape, torch.Size((4, 0)))
        output.sum().backward()
        torch.testing.assert_close(W.grad, torch.empty_like(W))

    def test_streamed_reuse_and_backward_after_close(self):
        packets = [prepared(scale=scale) for scale in (1, 2, 3, 4)]
        # A successor fits only partially until the preceding packet's GPU
        # readers finish. The fixture uses equal, 32-byte-aligned packet sizes.
        budget = packets[0].bytes() + 32
        incoming = ct.batches((packet for packet in packets), device=self.device, arena_bytes=budget)
        A = next(incoming)
        W = torch.ones((5, 3), device=self.device, requires_grad=True)
        main = torch.cuda.current_stream(self.device)
        first_reader = torch.cuda.Stream(device=self.device)
        second_reader = torch.cuda.Stream(device=self.device)
        first_reader.wait_stream(main)
        second_reader.wait_stream(main)
        with torch.cuda.stream(first_reader):
            torch.cuda._sleep(8_000_000)
            Y = torch.mm(A, W)
        with torch.cuda.stream(second_reader):
            repeated = torch.mm(A, W)
        later = [(batch, torch.mm(batch, W)) for batch in incoming]
        incoming.close()
        main.wait_stream(first_reader)
        main.wait_stream(second_reader)

        dense = reference(device=self.device)
        expected = dense.mm(W.detach())
        torch.testing.assert_close(Y, expected)
        torch.testing.assert_close(repeated, expected)
        for scale, (_, output) in enumerate(later, start=2):
            torch.testing.assert_close(output, expected * scale)
        torch.testing.assert_close(A.to_dense(), dense)
        Y.backward(torch.ones_like(Y))
        torch.testing.assert_close(W.grad, dense.t().mm(torch.ones_like(Y)))

    def test_iterator_errors_and_early_close(self):
        packet = prepared()
        W = torch.ones((5, 2), device=self.device)

        def faulty():
            yield packet
            raise ValueError("packet producer failed")

        incoming = ct.batches(faulty(), device=self.device)
        with self.assertRaisesRegex(ValueError, "packet producer failed"):
            list(incoming)
        incoming.close()

        incoming = ct.batches([packet], device=self.device, arena_bytes=32)
        with self.assertRaisesRegex((ValueError, RuntimeError), "(?i)capacity|arena|budget|packet"):
            list(incoming)
        incoming.close()

        incoming = ct.batches([packet, packet], device=self.device)
        A = next(incoming)
        incoming.close()
        torch.testing.assert_close(torch.mm(A, W), reference(device=self.device).mm(W))

    def test_scheduled_batches_preserve_forward_gradient_and_updates(self):
        small = prepared().pin_memory()
        large = wider_packet().pin_memory()
        self.assertTrue(small.is_pinned() and large.is_pinned())
        self.assertEqual(small.pin_memory().bytes(), small.bytes())
        self.assertGreater(large.bytes(), 2 * small.bytes())

        weight = torch.arange(15, device=self.device).view(5, 3).float().div_(16).requires_grad_()
        dense_weight = weight.detach().clone().requires_grad_()
        optimizer = torch.optim.SGD([weight], lr=0.1)
        dense_optimizer = torch.optim.SGD([dense_weight], lr=0.1)
        packets = (small, small, large, small, large)
        batches = ct.batches(packets, device=self.device, arena_bytes=large.bytes(), lookahead=3)

        def step(matrix, weight, optimizer):
            optimizer.zero_grad(set_to_none=True)
            output = torch.mm(matrix, weight)
            output.square().mean().backward()
            optimizer.step()
            return output.detach(), weight.grad.detach().clone(), weight.detach().clone()

        actual = [step(A, weight, optimizer) for A in batches]
        expected = [step(reference(device=self.device, scale=scale), dense_weight, dense_optimizer)
                    for scale in (1, 1, 5, 1, 5)]
        torch.testing.assert_close(actual, expected)

    def test_scheduled_batches_retire_occurrences_and_drain_on_close(self):
        packet = prepared().pin_memory()
        W = torch.ones((5, 3), device=self.device, requires_grad=True)
        batches = ct.batches([packet] * 3, device=self.device, arena_bytes=packet.bytes(), lookahead=2)
        first = next(batches)
        old_output = torch.mm(first, W)
        next(batches)  # Skip one occurrence of the same prepared storage.
        with self.assertRaisesRegex(RuntimeError, "retired or closed"):
            old_output.sum().backward()

        current = next(batches)
        main = torch.cuda.current_stream(self.device)
        first_reader = torch.cuda.Stream(device=self.device)
        second_reader = torch.cuda.Stream(device=self.device)
        first_reader.wait_stream(main)
        second_reader.wait_stream(main)
        with torch.cuda.stream(first_reader):
            torch.cuda._sleep(1_000_000)
            first_result = torch.mm(current, W.detach())
        with torch.cuda.stream(second_reader):
            second_result = current.to_dense()
        batches.close()
        main.wait_stream(first_reader)
        main.wait_stream(second_reader)
        torch.testing.assert_close(first_result, reference(device=self.device).mm(W.detach()))
        torch.testing.assert_close(second_result, reference(device=self.device))
        with self.assertRaisesRegex(RuntimeError, "retired or closed"):
            torch.mm(current, W)

    def test_scheduled_batches_require_prepared_pinned_sequence_and_budget(self):
        packet = prepared()
        with self.assertRaisesRegex(RuntimeError, "require pinned CPU packets"):
            next(ct.batches([packet], device=self.device, arena_bytes=packet.bytes(), lookahead=3))
        pinned = packet.pin_memory()
        with self.assertRaisesRegex(TypeError, "require a finite sequence"):
            next(ct.batches(iter([pinned]), device=self.device, arena_bytes=pinned.bytes(), lookahead=3))
        with self.assertRaisesRegex(RuntimeError, "fixed arena capacity"):
            next(ct.batches([pinned], device=self.device, arena_bytes=pinned.bytes()-1, lookahead=3))

    def test_unsized_stream_can_grow_from_first_packet(self):
        first = prepared()
        wider = wider_packet()
        self.assertGreater(wider.bytes(), 2 * first.bytes())
        W = torch.ones((5, 2), device=self.device)
        expected = reference(device=self.device).mm(W)
        actual = [torch.mm(A, W) for A in ct.batches(iter((first, wider, first)), device=self.device)]
        self.assertEqual(len(actual), 3)
        for result, scale in zip(actual, (1, 5, 1)):
            torch.testing.assert_close(result, expected * scale)


if __name__ == "__main__":
    unittest.main()

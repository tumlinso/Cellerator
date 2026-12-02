"""Measure variable-size SELL allocation in the public Torch training loop."""

import argparse
from collections import deque
from contextlib import nullcontext
import hashlib
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter

import torch

from benchmark import event, nvtx


FEATURES = 8192
OUTPUTS = 256
SLICE_ROWS = 16
ROW_COUNTS = (2048, 4096, 1024, 5120)
PACKET_BYTES = (1975840, 3951648, 987936, 4939552)
INPUT_BUDGET = 2 * max(PACKET_BYTES)
STEP_COUNT = 48
ARMS = ("torch_owned", "fixed", "grow")
FIXTURES = ("repeat", "spike")
COUNTERS = ("allocation.all.allocated", "allocation.all.freed", "num_device_alloc",
            "num_device_free", "num_alloc_retries")
SIZES = ("allocated_bytes.all.current", "reserved_bytes.all.current",
         "allocated_bytes.all.peak", "reserved_bytes.all.peak")


class Matrix:
    """The FP32 packet fixture from variable_staging.cc, in logical row order."""

    def __init__(self, ct, pinned, identity):
        rows = ROW_COUNTS[identity % len(ROW_COUNTS)]
        physical = torch.arange(rows, dtype=torch.int32)
        logical = rows - 1 - physical
        row_offsets = torch.arange(0, rows + 1, SLICE_ROWS, dtype=torch.int32)
        widths = 144 + (torch.arange(rows // SLICE_ROWS, dtype=torch.int32) % 2) * 32
        row_widths = widths[physical // SLICE_ROWS]
        offsets = (torch.cat((torch.zeros(1, dtype=torch.int32), widths[:-1])).cumsum(0)
                   * SLICE_ROWS).to(torch.int32)
        slots = int(widths.sum()) * SLICE_ROWS
        entry = torch.arange(176, dtype=torch.int32)
        occupied = entry < row_widths[:, None]
        valid = entry < (row_widths - physical % 11 * 2)[:, None]
        self.columns = (logical[:, None] * 37 + identity * 131) % (FEATURES - 175 * 13) + entry * 13
        self.values = ((logical[:, None] + 5 * entry + 3 * identity) % 19 - 9).float() / 128
        n = int(valid.sum())
        packed_columns = self.columns.masked_fill(~valid, 65535)[occupied].to(torch.uint16)
        packed_values = self.values.masked_fill(~valid, 0)[occupied]
        prepared = ct.prepare_sell(row_offsets, widths, offsets, packed_columns, packed_values,
                                   size=(rows, FEATURES), nnz=n, row_map=logical)
        self.packet = pinned.pin(prepared, rows, FEATURES, n, SLICE_ROWS, slots)
        assert self.packet.bytes() == PACKET_BYTES[identity % len(PACKET_BYTES)]
        ij = valid.nonzero(as_tuple=True)
        self.oracle_rows = logical[ij[0]].long()
        self.oracle_columns = self.columns[ij].long()
        self.oracle_values = self.values[ij]
        self.rows = rows

    def dense(self, device):
        result = torch.zeros((self.rows, FEATURES), dtype=torch.float32)
        result[self.oracle_rows, self.oracle_columns] = self.oracle_values
        return result.to(device)


def indices(fixture):
    if fixture == "repeat":
        return tuple(i % 8 for i in range(STEP_COUNT))
    small = tuple(i % 3 + 4 * (i // 3 % 2) for i in range(24))
    return small + (3,) + small[:-1]


def ordinary_batches(ct, packets, device, copy, retired, profile, allocation_observations):
    """Hold two input storage leases and issue the next copy from pinned bytes."""
    resident = deque()
    next_upload = 0

    def upload(index):
        before = torch.cuda.memory_stats(device)["num_device_alloc"] if profile else 0
        with nvtx(f"allocation/input_alloc/{index}", profile), torch.cuda.stream(copy):
            packet = packets[index].to(device, non_blocking=True)
        if profile:
            allocation_observations.append({"packet": index,
                                            "device_allocations": torch.cuda.memory_stats(device)["num_device_alloc"]-before})
        resident.append((index, packet))

    for index in range(len(packets)):
        while resident and resident[0][0] < index:
            oldest = resident[0][0]
            if not retired[oldest].query():
                if next_upload > index or len(resident) < 2:
                    # Enqueue available compute before blocking for a future
                    # slot. A demand miss with both slots live must wait.
                    break
                with nvtx(f"allocation/reader_drain/{index}", profile):
                    retired[oldest].synchronize()
            resident.popleft()
        stop = min(index + 2, len(packets))
        while len(resident) < 2 and next_upload < stop:
            upload(next_upload)
            next_upload += 1
        current, packet = resident[index - resident[0][0]]
        if current != index:
            raise RuntimeError("Torch input slots must contain the current packet")
        yield ct.sparse_sell_tensor(packet)
        del packet


def snapshot(device):
    stats = torch.cuda.memory_stats(device)
    return {key: stats[key] for key in (*COUNTERS, *SIZES)}


def metrics(device, before):
    after = snapshot(device)
    return {"before": before, "after": after,
            "delta": {key: after[key] - before[key] for key in COUNTERS}}


def trial(ct, matrices, fixture, arm, device, initial, *, warm=False, profile=False, inspect=False,
          arena_bytes=INPUT_BUDGET, make_batches=None):
    order = indices(fixture)
    order = order*2 if warm else order
    packets = tuple(matrices[i].packet for i in order)
    samples = {}
    large = 3 if fixture == "repeat" else 24
    verification_steps = {0, large-1, large, large+1, STEP_COUNT-1}
    weight = initial.detach().clone().requires_grad_()
    optimizer = torch.optim.SGD([weight], lr=0.1, foreach=False, fused=False)
    compute = torch.cuda.current_stream(device)
    copy = torch.cuda.Stream(device=device)
    retired = [torch.cuda.Event() for _ in order] if arm == "torch_owned" else []
    ends = [event() for _ in order]
    large_forward = event()
    first_begin = event() if make_batches else None
    # The CUDA event handles and the one explicit Torch copy lane precede
    # timing. Cellerator provisions its session-owned staging resources on use.
    for marker in (*retired, *ends, large_forward):
        marker.record(compute)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    before = snapshot(device)
    allocation_observations = []
    with nvtx(f"allocation-torch/{fixture}/{arm}/cold", profile):
        start = perf_counter()
        if first_begin is not None:
            first_begin.record(compute)
        if arm == "torch_owned":
            batches = ordinary_batches(ct, packets, device, copy, retired, profile, allocation_observations)
        elif make_batches is not None:
            batches = make_batches(arm, packets, device, arena_bytes)
        else:
            batches = ct.batches(packets, device=device, arena_bytes=arena_bytes if arm == "fixed" else 0)
        acquisition = []
        large_trace_index = large + (STEP_COUNT if warm else 0)
        try:
            for step in range(len(order)):
                with nvtx(f"allocation/packet/{step}", profile):
                    if warm and step == STEP_COUNT:
                        # Snapshot after submission of the first epoch. No wait is
                        # inserted here, so ready successor work can cross the boundary.
                        torch.cuda.reset_peak_memory_stats(device)
                        before = snapshot(device)
                    acquire = perf_counter()
                    with nvtx(f"allocation/input_stage/{step}", profile):
                        matrix = next(batches)
                    acquisition.append((perf_counter() - acquire) * 1e3)
                    verify = inspect and step in verification_steps
                    if verify:
                        weight_before = weight.detach().clone()
                    optimizer.zero_grad(set_to_none=True)
                    output = torch.mm(matrix, weight)
                    if step == large_trace_index:
                        large_forward.record(compute)
                    output.square().mean().backward()
                    if retired:
                        retired[step].record(compute)
                    optimizer.step()
                    ends[step].record(compute)
                    if verify:
                        samples[step] = (weight_before, output.detach().clone(), weight.grad.detach().clone(),
                                         weight.detach().clone())
                    del output, matrix
            if next(batches, None) is not None:
                raise RuntimeError("batch source returned extra data")
        finally:
            batches.close()
        torch.cuda.synchronize(device)
        wall_ms = (perf_counter() - start) * 1e3
    stream_ms = ends[STEP_COUNT-1].elapsed_time(ends[-1]) if warm else None
    peak_live = max(a.bytes() + b.bytes() for a, b in zip(packets, packets[1:]))
    # The known-layout high water is common to the native routes. Nsight
    # separates their actual device alloc/free events from Torch's counters.
    native_arena = 0 if arm == "torch_owned" else arena_bytes
    if make_batches is None:
        assert max(peak_live, native_arena) <= arena_bytes
    report = {"packets_per_second": 1e3*STEP_COUNT/(stream_ms if warm else wall_ms),
              "large_handoff_forward_ms": ends[large_trace_index-1].elapsed_time(large_forward),
              "large_acquire_ms": acquisition[large_trace_index],
              "torch_memory": metrics(device, before),
              "input_live_bytes": peak_live, "input_arena_bytes": native_arena}
    if make_batches is not None:
        report["first_step_ms"] = first_begin.elapsed_time(ends[0])
        report["input_live_bytes"] = peak_live if arm == "torch_owned" else None
    if allocation_observations:
        report["torch_owned_input_requests"] = allocation_observations
    if warm:
        report["stream_ms"] = stream_ms
    else:
        report["wall_ms"] = wall_ms
    return report, samples


def verify(samples, timeline, matrices, device):
    for step, (weight_before, y, dw, updated) in samples.items():
        dense = matrices[timeline[step]].dense(device)
        weight = weight_before.requires_grad_()
        expected = dense.mm(weight)
        expected.square().mean().backward()
        torch.testing.assert_close(y, expected, rtol=5e-3, atol=1e-6)
        torch.testing.assert_close(dw, weight.grad, rtol=5e-3, atol=1e-6)
        torch.testing.assert_close(updated, weight_before.detach().add(weight.grad, alpha=-0.1),
                                   rtol=5e-3, atol=1e-6)


def ordered_cases(repeat):
    arm_order = ARMS[repeat % 3:] + ARMS[:repeat % 3]
    if repeat // 3 % 2:
        arm_order = tuple(reversed(arm_order))
    fixture_order = FIXTURES if repeat % 2 == 0 else tuple(reversed(FIXTURES))
    return product(fixture_order, arm_order)


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module-dir", type=Path, required=True)
    parser.add_argument("--helper-dir", type=Path, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--trace", action="store_true", help="capture finite cold passes only")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    import cellerator.tensor as ct

    ct.__path__.insert(0, str(args.module_dir))
    from cellerator.tensor._sell import _native

    sys.path.insert(0, str(args.helper_dir))
    import _allocation_pinned as pinned

    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    actual_uuid = f"GPU-{str(properties.uuid).removeprefix('GPU-')}"
    if actual_uuid != args.gpu_uuid:
        raise RuntimeError(f"expected GPU {args.gpu_uuid}, selected {actual_uuid}")
    setup = perf_counter()
    matrices = tuple(Matrix(ct, pinned, i) for i in range(8))
    setup_ms = (perf_counter() - setup) * 1e3
    initial = torch.full((FEATURES, OUTPUTS), 0.0625, device=device, dtype=torch.float32)
    checks = {}
    for fixture, arm in ordered_cases(0):
        _, samples = trial(ct, matrices, fixture, arm, device, initial, inspect=True)
        verify(samples, indices(fixture), matrices, device)
        checks[f"{fixture}/{arm}"] = sorted(samples)
        del samples
    torch.cuda.synchronize(device)
    runs = []
    context = torch.cuda.profiler.profile() if args.trace else nullcontext()
    with context:
        for repeat in range(1 if args.trace else args.repeats):
            for fixture, arm in ordered_cases(repeat):
                cold, _ = trial(ct, matrices, fixture, arm, device, initial, profile=args.trace)
                record = {"fixture": fixture, "arm": arm, "repeat": repeat, "cold": cold}
                if not args.trace:
                    warm, _ = trial(ct, matrices, fixture, arm, device, initial, warm=True)
                    record["warm"] = warm
                runs.append(record)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "gpu_uuid": actual_uuid, "gpu_name": properties.name, "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda, "input_budget_bytes": INPUT_BUDGET,
        "packet_bytes": PACKET_BYTES, "fixtures": {name: indices(name) for name in FIXTURES},
        "pin_and_prepare_ms": setup_ms, "checks": checks, "runs": runs,
        "artifacts": {"adapter_sha256": sha256(_native.__file__), "pin_sha256": sha256(pinned.__file__),
                      "harness_sha256": sha256(__file__)},
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()

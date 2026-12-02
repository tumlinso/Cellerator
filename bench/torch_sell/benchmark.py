"""Qualify eager SELL dispatch and training from prepared in-memory packets."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import resource
import statistics
import subprocess
from time import perf_counter
import warnings

import torch


def align(size):
    return (size + 31) // 32 * 32


class Matrix:
    def __init__(self, rows, features, width, dtype, sample=0):
        self.size = (rows, features)
        self.width = width
        self.nnz = rows * width
        row = torch.arange(rows, dtype=torch.int32)[:, None]
        entry = torch.arange(width, dtype=torch.int32)[None, :]
        self.columns = (
            (row * 37 + sample * 117) % (features - width * 13 + 1) + entry * 13
        ).flatten()
        self.values = (
            ((row + entry + sample * 3) % 17 - 8).to(dtype) / 128
        ).flatten()
        self.crow_indices = torch.arange(0, self.nnz + 1, width, dtype=torch.int32)
        self.components = (
            torch.arange(0, rows + 1, 16, dtype=torch.int32),
            torch.full((rows // 16,), width, dtype=torch.int32),
            torch.arange(0, self.nnz, 16 * width, dtype=torch.int32),
            self.columns.to(torch.uint16),
            self.values,
        )

    def sell(self, ct):
        return ct.prepare_sell(*self.components, size=self.size, nnz=self.nnz)

    def dense(self, device):
        dense = torch.zeros(self.size, dtype=self.values.dtype)
        dense.scatter_(1, self.columns.reshape(-1, self.width).long(), self.values.reshape(-1, self.width))
        return dense.to(device)


class CsrPackets:
    """Prepare aligned Torch CSR components and view them from the arena."""

    def __init__(self, matrices):
        first = matrices[0]
        self.size = first.size
        self.parts = []
        cursor = 0
        for component in (first.crow_indices, first.columns, first.values):
            length = component.numel() * component.element_size()
            self.parts.append((cursor, length, component.dtype))
            cursor += align(length)
        self.packet_bytes = cursor
        self.host = []
        for matrix in matrices:
            packet = torch.zeros(cursor, dtype=torch.uint8)
            fields = matrix.crow_indices, matrix.columns, matrix.values
            for (offset, length, _), field in zip(self.parts, fields, strict=True):
                packet.narrow(0, offset, length).copy_(field.view(torch.uint8))
            self.host.append(packet)

    def bind(self, arena, base):
        fields = [arena.narrow(0, base + offset, length).view(dtype)
                  for offset, length, dtype in self.parts]
        return torch.sparse_csr_tensor(*fields, self.size, check_invariants=False)

    def batches(self, device, budget):
        """Copy the next packet into free bytes; defer overlap until backward finishes."""
        memory = torch.empty(budget, device=device, dtype=torch.uint8)
        copy = torch.cuda.Stream(device=device)
        compute = torch.cuda.current_stream(device)
        ready = [torch.cuda.Event(), torch.cuda.Event()]
        readers = [torch.cuda.Event(), torch.cuda.Event()]
        size = self.packet_bytes
        early = min(size, budget - size)
        deferred = size - early
        starts = [0, budget - size]
        matrices = [self.bind(memory, base) for base in starts]
        scratch = [torch.empty(size, dtype=torch.uint8, pin_memory=True) for _ in ready]

        def upload(source, offset, length, base):
            if length:
                memory.narrow(0, base + offset, length).copy_(
                    source.narrow(0, offset, length), non_blocking=True,
                )

        with torch.cuda.stream(copy):
            scratch[0].copy_(self.host[0])
            upload(scratch[0], 0, size, 0)
            ready[0].record()
        try:
            for index in range(len(self.host)):
                slot = index % 2
                next_slot = 1 - slot
                compute.wait_event(ready[slot])
                successor = index + 1 < len(self.host)
                if successor:
                    if index:
                        ready[next_slot].synchronize()
                    scratch[next_slot].copy_(self.host[index + 1])
                    next_offset = deferred if next_slot else 0
                    with torch.cuda.stream(copy):
                        upload(scratch[next_slot], next_offset, early, starts[next_slot])
                        if not deferred:
                            ready[next_slot].record()
                yield matrices[slot]
                if successor and deferred:
                    readers[slot].record(compute)
                    with torch.cuda.stream(copy):
                        copy.wait_event(readers[slot])
                        remainder_offset = 0 if next_slot else early
                        upload(scratch[next_slot], remainder_offset, deferred, starts[next_slot])
                        ready[next_slot].record()
        finally:
            memory.record_stream(copy)
            memory.record_stream(compute)


def event():
    return torch.cuda.Event(enable_timing=True)


def resident(ct, device, args):
    result, setup = {}, {}
    for dtype, name in [(torch.float16, "f16"), (torch.float32, "f32")]:
        packet = Matrix(1024, 4096, 64, dtype).sell(ct)
        torch.cuda.synchronize(device)
        placement_start = perf_counter()
        matrix = ct.sparse_sell_tensor(packet, device=device)
        torch.cuda.synchronize(device)
        setup[name] = {"one_time_placement_ms": (perf_counter() - placement_start) * 1e3}
        weight = torch.full((4096, 32), 0.125, device=device, dtype=dtype)
        actions = {"routed": lambda: torch.mm(matrix, weight),
                   "unwrapped": lambda: matrix._handle.mm_dispatch(weight, True)}
        torch.testing.assert_close(actions["routed"](), actions["unwrapped"](), rtol=0, atol=0)
        for action in actions.values():
            for _ in range(args.warmup):
                action()
        torch.cuda.synchronize(device)
        records = {key: [] for key in actions}
        for repeat in range(args.repeats):
            order = tuple(actions) if repeat % 2 == 0 else tuple(reversed(actions))
            for label in order:
                action = actions[label]
                start, stop = event(), event()
                start.record()
                begin = perf_counter()
                for _ in range(args.launches):
                    action()
                host_us = (perf_counter() - begin) * 1e6 / args.launches
                stop.record()
                stop.synchronize()
                records[label].append({"host_us": host_us,
                                       "stream_us": start.elapsed_time(stop) * 1e3 / args.launches})
        result[name] = records
    native_command = [args.direct, str(args.warmup), str(args.launches), str(args.repeats)]
    completed = subprocess.run(native_command, text=True, capture_output=True)
    if completed.returncode:
        raise RuntimeError(f"C++ SELL benchmark exited {completed.returncode}\n{completed.stderr}")
    for line in completed.stdout.splitlines():
        entry = json.loads(line)
        result[entry.pop("dtype")].setdefault(entry.pop("route"), []).append(entry)
    return result, setup


@contextmanager
def nvtx(name, active):
    if active:
        torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        if active:
            torch.cuda.nvtx.range_pop()


def train(device, initial, batches, multiply, count, profile=False, inspect=False):
    """Run actual dense weight training and collect stream intervals around input + mm."""
    weight = initial.detach().clone().requires_grad_()
    optimizer = torch.optim.SGD([weight], lr=0.1, foreach=False, fused=False)
    markers = [(event(), event(), event()) for _ in range(count)]
    previous_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    base_device = torch.cuda.memory_allocated(device)
    begin = perf_counter()
    acquired_ms = []
    sample = []
    iterator = iter(batches())
    try:
        for i, (start, forward, finish) in enumerate(markers):
            start.record()
            wait_start = perf_counter()
            with nvtx("next_packet", profile):
                matrix = next(iterator)
            acquired_ms.append((perf_counter() - wait_start) * 1e3)
            optimizer.zero_grad(set_to_none=True)
            with nvtx("forward_mm", profile):
                output = multiply(matrix, weight)
            forward.record()
            with nvtx("backward_and_update", profile):
                output.square().mean().backward()
                optimizer.step()
            finish.record()
            if inspect and i < 2:
                sample.append((output.detach().clone(), weight.grad.detach().clone(), weight.detach().clone()))
            del output, matrix
        try:
            next(iterator)
        except StopIteration:
            pass
        else:
            raise RuntimeError("batch iterator returned extra packets")
    finally:
        if hasattr(iterator, "close"):
            iterator.close()
    torch.cuda.synchronize(device)
    wall_ms = (perf_counter() - begin) * 1e3
    current_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    timing = {
        "wall_ms": wall_ms,
        "steps_per_second": 1e3 * count / wall_ms,
        "next_host_ms": acquired_ms,
        "input_and_forward_ms": [s.elapsed_time(f) for s, f, _ in markers],
        "step_stream_ms": [s.elapsed_time(f) for s, _, f in markers],
        "peak_torch_device_increment_bytes": torch.cuda.max_memory_allocated(device) - base_device,
        "process_host_high_water_bytes": current_peak * 1024,
        "process_host_high_water_increase_bytes": (current_peak - previous_peak) * 1024,
    }
    return timing, sample


def streaming(ct, device, args):
    rows, features, width, outputs = 2048, 8192, 128, 64
    source_start = perf_counter()
    matrices = [Matrix(rows, features, width, torch.float32, sample=i)
                for i in range(args.packets)]
    construction_ms = (perf_counter() - source_start) * 1e3
    setup_start = perf_counter()
    sell_packets = [matrix.sell(ct) for matrix in matrices]
    sell_setup_ms = (perf_counter() - setup_start) * 1e3
    setup_start = perf_counter()
    csr_packets = CsrPackets(matrices)
    csr_setup_ms = (perf_counter() - setup_start) * 1e3
    size = sell_packets[0].bytes()
    budget = align(3 * size // 2)
    if not max(size, csr_packets.packet_bytes) <= budget < 2 * min(size, csr_packets.packet_bytes):
        raise ValueError(f"fixture cannot test partial preload under the same budget {budget}")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Sparse CSR tensor support is in beta state")
        csr_packets.bind(csr_packets.host[0], 0)

    initial = torch.full((features, outputs), 0.0625, device=device, dtype=torch.float32)
    dense = [matrix.dense(device) for matrix in matrices[:2]]
    _, oracle = train(device, initial, lambda: dense, torch.mm, len(dense), inspect=True)
    del dense

    routes = {
        "serial_sell": (lambda: ct.batches(iter(sell_packets), device=device, arena_bytes=size), torch.mm),
        "streamed_sell": (lambda: ct.batches(iter(sell_packets), device=device, arena_bytes=budget), torch.mm),
        "prefetched_csr": (lambda: csr_packets.batches(device, budget), torch.sparse.mm),
    }
    results = {label: {"cold": None, "warm": []} for label in routes}
    for label, (batches, multiply) in routes.items():
        with nvtx(label, args.profile_friendly):
            result, _ = train(device, initial, batches, multiply, args.packets,
                              profile=args.profile_friendly)
        _, sample = train(device, initial, batches, multiply, args.packets, inspect=True)
        for current, reference in zip(sample, oracle, strict=True):
            for observed, expected in zip(current, reference, strict=True):
                torch.testing.assert_close(observed, expected, rtol=5e-3, atol=1e-6)
        results[label]["cold"] = result
    del oracle, sample
    for repeat in range(args.repeats):
        order = tuple(routes) if repeat % 2 == 0 else tuple(reversed(routes))
        for label in order:
            batches, multiply = routes[label]
            with nvtx(label, args.profile_friendly):
                result, _ = train(device, initial, batches, multiply, args.packets, args.profile_friendly)
            results[label]["warm"].append(result)

    # Resident intervals provide a matched compute reference for the input delay estimate.
    # Construct every matrix outside the timed interval with this case's larger resident budget.
    inputs = [ct.sparse_sell_tensor(packet, device=device) for packet in sell_packets]
    torch.cuda.synchronize(device)
    sell_resident = [train(device, initial, lambda: inputs, torch.mm, args.packets)[0]
                     for _ in range(args.repeats)]
    del inputs
    inputs = [csr_packets.bind(packet.to(device), 0) for packet in csr_packets.host]
    torch.cuda.synchronize(device)
    csr_resident = [train(device, initial, lambda: inputs, torch.sparse.mm, args.packets)[0]
                    for _ in range(args.repeats)]
    for label, baseline in [("serial_sell", sell_resident), ("streamed_sell", sell_resident),
                            ("prefetched_csr", csr_resident)]:
        for observed, resident_result in zip(results[label]["warm"], baseline, strict=True):
            observed["incremental_input_and_forward_ms"] = [
                actual - ready for actual, ready in zip(observed["input_and_forward_ms"],
                                                        resident_result["input_and_forward_ms"], strict=True)
            ]
    return {
        "dimensions": {"rows": rows, "features": features, "entries_per_row": width, "output_width": outputs},
        "input_arena_budget_bytes": budget,
        "serial_sell_arena_bytes": size,
        "sell_early_upload_bytes": budget - size,
        "csr_early_upload_bytes": budget - csr_packets.packet_bytes,
        "sell_packet_bytes": size,
        "csr_packet_bytes": csr_packets.packet_bytes,
        "sell_source_packet_total_bytes": size * len(sell_packets),
        "csr_source_packet_total_bytes": csr_packets.packet_bytes * len(csr_packets.host),
        "sell_two_pinned_slots_bytes": 2 * size,
        "csr_two_pinned_slots_bytes": 2 * csr_packets.packet_bytes,
        "synthetic_data_ms": construction_ms,
        "sell_preparation_ms": sell_setup_ms,
        "csr_preparation_ms": csr_setup_ms,
        "correctness": "first two outputs, gradients, and updated weights agree with independent dense training",
        "routes": results,
        "resident_reference": {"sell": sell_resident, "csr": csr_resident},
    }


def summarize(results):
    metrics = {}
    for dtype, routes in results["resident"].items():
        metrics[f"resident_{dtype}_one_time_placement_ms"] = results["resident_setup"][dtype]["one_time_placement_ms"]
        for label, records in routes.items():
            for key in ("host_us", "stream_us"):
                metrics[f"resident_{dtype}_{label}_{key}"] = statistics.median(row[key] for row in records)
    for label, route in results["streaming"]["routes"].items():
        records = route["warm"]
        for key in ("steps_per_second", "peak_torch_device_increment_bytes"):
            metrics[f"{label}_{key}"] = statistics.median(record[key] for record in records)
        for key in ("next_host_ms", "input_and_forward_ms", "incremental_input_and_forward_ms"):
            metrics[f"{label}_{key}"] = statistics.median(
                delay for record in records for delay in record[key][1:]
            )
        metrics[f"{label}_cold_wall_ms"] = route["cold"]["wall_ms"]
    for key in ("sell_preparation_ms", "csr_preparation_ms", "input_arena_budget_bytes"):
        metrics[key] = results["streaming"][key]
    return metrics


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module-dir", type=Path, help="directory of an uninstalled _torch_sell module")
    parser.add_argument("--direct", required=True, help="C++ direct SELL benchmark binary")
    parser.add_argument("--expected-uuid", required=True)
    parser.add_argument("--warmup", type=int, default=24)
    parser.add_argument("--launches", type=int, default=400)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--packets", type=int, default=16)
    parser.add_argument("--profile-friendly", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if min(args.warmup, args.launches, args.repeats) < 1 or args.packets < 2:
        parser.error("counts must be positive and at least two packets are required")

    import cellerator.tensor as ct

    if args.module_dir is not None:
        ct.__path__.insert(0, str(args.module_dir))
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    device_uuid = f"GPU-{str(properties.uuid).removeprefix('GPU-')}"
    if device_uuid != args.expected_uuid:
        raise RuntimeError(f"CUDA selected {device_uuid}, expected {args.expected_uuid}")
    resident_timing, resident_setup = resident(ct, device, args)
    results = {
        "resident": resident_timing,
        "resident_setup": resident_setup,
        "streaming": streaming(ct, device, args),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    from cellerator.tensor._sell import _native

    config = vars(args) | {"torch": torch.__version__, "cuda": torch.version.cuda,
                           "device_name": properties.name, "device_uuid": device_uuid,
                           "artifacts_sha256": {"runner": sha256(args.direct),
                                                "adapter": sha256(_native.__file__),
                                                "harness": sha256(__file__)}}
    for label, data in [("run_config", config), ("results", results), ("metrics", summarize(results))]:
        (args.output_dir / f"{label}.json").write_text(json.dumps(data, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()

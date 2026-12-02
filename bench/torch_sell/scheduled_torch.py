"""Compare fixed-order SELL staging policies in one Torch training loop."""

import argparse
from contextlib import nullcontext
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter

import torch

from allocation_torch import FEATURES, FIXTURES, OUTPUTS, Matrix, indices, sha256, trial, verify


ARMS = ("torch_owned", "fixed", "unequal", "scheduled")
TIGHT_BYTES = 8 << 20


def arena_capacity(order, matrices):
    parity = [max(matrices[i].packet.bytes() for i in order[slot::2]) for slot in (0, 1)]
    return max(TIGHT_BYTES, sum(parity)), parity


def unequal_batches(SellTensor, slots, count):
    for step in range(count):
        yield SellTensor(slots.bind(step))


def cases(repeat, arms, fixtures):
    rotation = repeat % len(arms)
    arm_order = arms[rotation:] + arms[:rotation]
    if repeat // len(arms) % 2:
        arm_order = tuple(reversed(arm_order))
    return product(fixtures if repeat % 2 == 0 else fixtures[::-1], arm_order)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module-dir", type=Path, required=True)
    parser.add_argument("--helper-dir", type=Path, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--trace-copy-hook", type=Path, help="capture separate cold-only Nsight pass; preload this hook")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--fixtures", nargs="+", choices=FIXTURES, default=FIXTURES)
    parser.add_argument("--arena-bytes", type=int, help="override each fixture's fixed capacity")
    parser.add_argument("--lookahead", type=int, default=3, help="additional packets visible to the scheduler")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if args.lookahead < 1:
        parser.error("lookahead must be positive")

    import cellerator.tensor as ct

    ct.__path__.insert(0, str(args.module_dir))
    from cellerator.tensor._sell import SellTensor, _native

    sys.path.insert(0, str(args.helper_dir))
    import _allocation_pinned as pinned
    import _scheduled_slots as slots

    def make_batches(arm, packets, device, budget):
        if arm == "unequal":
            slot_input = slots.UnequalSlots(packets, budget, device.index)
            return unequal_batches(SellTensor, slot_input, len(packets))
        if arm == "scheduled":
            return ct.batches(packets, device=device, arena_bytes=budget, lookahead=args.lookahead)
        return ct.batches(packets, device=device, arena_bytes=budget)

    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    actual_uuid = f"GPU-{str(properties.uuid).removeprefix('GPU-')}"
    if actual_uuid != args.gpu_uuid:
        raise RuntimeError(f"expected GPU {args.gpu_uuid}, selected {actual_uuid}")
    prepare = perf_counter()
    matrices = tuple(Matrix(ct, pinned, i) for i in range(8))
    prepare_ms = (perf_counter() - prepare) * 1e3
    initial = torch.full((FEATURES, OUTPUTS), 0.0625, device=device, dtype=torch.float32)
    budgets = {}
    parity = {}
    for fixture in args.fixtures:
        minimum, parity[fixture] = arena_capacity(indices(fixture), matrices)
        budgets[fixture] = args.arena_bytes if args.arena_bytes is not None else minimum
        if budgets[fixture] < max(m.packet.bytes() for m in matrices):
            parser.error(f"{fixture} capacity is smaller than the largest packet")
        if "unequal" in args.arms and sum(parity[fixture]) > budgets[fixture]:
            parser.error(f"{fixture} needs {sum(parity[fixture])} B for unequal slots")

    def run(fixture, arm, **kwargs):
        return trial(ct, matrices, fixture, arm, device, initial, make_batches=make_batches,
                     arena_bytes=budgets[fixture], **kwargs)

    checks = {}
    for fixture, arm in cases(0, args.arms, args.fixtures):
        _, samples = run(fixture, arm, inspect=True)
        verify(samples, indices(fixture), matrices, device)
        checks[f"{fixture}/{arm}"] = sorted(samples)
        del samples
    torch.cuda.synchronize(device)
    runs = []
    trace = args.trace_copy_hook is not None
    context = torch.cuda.profiler.profile() if trace else nullcontext()
    with context:
        for repeat in range(1 if trace else args.repeats):
            for fixture, arm in cases(repeat, args.arms, args.fixtures):
                cold, _ = run(fixture, arm, profile=trace)
                record = {"fixture": fixture, "arm": arm, "repeat": repeat, "cold": cold}
                if not trace:
                    warm, _ = run(fixture, arm, warm=True)
                    record["warm"] = warm
                runs.append(record)
    result = {
        "gpu_uuid": actual_uuid, "gpu_name": properties.name,
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "input_capacity_bytes": budgets, "unequal_slot_max_bytes": parity, "lookahead": args.lookahead,
        "packet_bytes": [m.packet.bytes() for m in matrices],
        "fixtures": {fixture: indices(fixture) for fixture in args.fixtures},
        "pin_and_prepare_ms": prepare_ms, "checks": checks, "runs": runs,
        "artifacts": {
            "adapter_sha256": sha256(_native.__file__), "pin_sha256": sha256(pinned.__file__),
            "slots_sha256": sha256(slots.__file__), "shared_harness_sha256": sha256(trial.__code__.co_filename),
            "harness_sha256": sha256(__file__),
        },
    }
    if trace:
        result["host_addresses"] = [slots.address(m.packet) for m in matrices]
        result["artifacts"]["memcpy_hook_sha256"] = sha256(args.trace_copy_hook)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

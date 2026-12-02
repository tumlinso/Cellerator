# SELL allocation and growth

The [variable-size staging experiment](variable_staging.md) used 8 MiB
arenas provisioned before timing. This follow-up includes the initial
allocation and the first capacity increase in the timed interval.

The same packed FP32 SELL packets supply every Torch arm. Each packet
includes its slice metadata, uint16 column slots, padding, logical row map,
and alignment. A, B, C, and D occupy 1,975,840, 3,951,648, 987,936, and
4,939,552 bytes. The repeat stream cycles through all four sizes. In the
late-growth stream, D first appears after 24 smaller packets. The remaining
packets use the smaller sizes. Both streams contain 48 packets per pass.

For each packet Torch runs a 256-output projection with `torch.mm`,
backpropagates the mean squared output, and updates the same dense weight
with SGD. The prepacked inputs are pinned before timing. The Torch-owned
arm transfers them through `SellPacket.to(non_blocking=True)` with Torch's
default caching allocator. The other arms use `ct.batches` with a fixed
9,879,104-byte arena or the default growing arena. The growing arena begins
at 3,951,680 bytes and reaches the same capacity at D. The fixed and growing
arms follow the installed staging implementation.

The native control runs the same demand-only copy schedule with upfront
provisioning and with one explicit growth. Both use the native SELL forward
and weight-gradient functions. This keeps transfer ordering fixed at the
growth boundary. A third arm pre-sizes two unequal slots using the maximum
packet size in each slot's parity class, then prefetches one successor.

Torch live input bytes, Torch reserved bytes, and native arena capacity have
separate meanings. Cached segments can serve the SELL input and the model's
dense workspace. The benchmark reports the allocator's total reservation
alongside the dedicated native bytes so those costs are visible.

The Torch cold pass starts after weight and optimizer setup and cache
reset. It includes staging setup, all 48 steps, closing the iterator, and
synchronizing the device. Cache reuse is allowed throughout the pass.
The warm interval is the second half of a continuous 96-packet run with the
same iterator and backing storage. The native cold pass includes input
provisioning and all 48 packets through the last GPU reader. The same trial
then replays with its arena retained, and final arena teardown follows the
two measured passes.

## V100 results, 2026-12-02

The runs used an idle Tesla V100-SXM2-16GB with driver 580.178.04, CUDA
12.9.86 for native code, Torch 2.7.0+cu126, and CPU affinity 20–23. Autobench
was paused, so the checkout's bounded foreground authorization governed
the launches. The selected GPU was checked by UUID with the host benchmark
mutex held. Timing used nine balanced Torch trials and two nine-trial native
blocks. Separate Nsight Systems 2025.3.1 captures counted CUDA calls and
verified every packet's transferred bytes.

The Torch correctness pass compared forward, weight gradient, and SGD
updates against a dense reference at five steps of each arm and fixture,
including the steps around D. The native pass compared forward and weight
gradient for three output channels of four packets per arm against
independent double-precision CPU sums.

### Matched native control

The large-packet handoff spans the preceding final reader through the point
where the next forward can start. Allocation counts exclude teardown. All
18 trials per arm contribute to these medians.

| Route | Cold 48-packet pass | Cold D handoff | Cold input allocations / frees | Warm 48-packet pass | Warm D handoff | Peak input reservation |
|---|---:|---:|---:|---:|---:|---:|
| Fixed arena, demand copy | 57.04 ms | 0.832 ms | 1 / 0 | 56.75 ms | 0.829 ms | 9,879,104 B |
| Growing arena, demand copy | 57.26 ms | 1.047 ms | 2 / 1 | 56.75 ms | 0.829 ms | 9,879,104 B |
| Unequal pre-sized slots, successor prefetch | 39.14 ms | 0.459 ms | 1 / 0 | 38.89 ms | 0.453 ms | 8,891,200 B |

Growth added about 0.22 ms to the median handoff with copy ordering held
fixed. The median release and replacement-allocation calls took 103 µs and
94 µs respectively. Four of the 18 growth trials spent 210–512 ms in the
old arena's release call, and those samples contribute to the results.
All warm passes had zero arena allocations and frees. The unequal-slot arm
also changed copy timing. Its traced input wait over 47 handoffs was 0.49
ms, compared with 19.11 ms for the demand-copy fixed arena. All native arms
copied the same 114,598,400 bytes per pass.

### End-to-end Torch

The Torch handoff spans the previous optimizer step's completion through
completion of D's forward, so it includes one forward. Timings are
unprofiled medians. Warm ranges show the minimum and maximum of nine trials.

| Stream | Input route | Cold 48-step pass | First D through forward | Warm packets/s |
|---|---|---:|---:|---:|
| Repeat | Torch-owned cached | 115.79 ms | 1.630 ms | 433 (390–563) |
| Repeat | Fixed striped arena | 108.10 ms | 0.968 ms | 460 (417–581) |
| Repeat | Growing striped arena | 112.09 ms | 2.104 ms | 441 (414–540) |
| Late growth | Torch-owned cached | 114.58 ms | 1.631 ms | 437 (392–454) |
| Late growth | Fixed striped arena | 106.92 ms | 0.995 ms | 422 (416–466) |
| Late growth | Growing striped arena | 110.34 ms | 2.141 ms | 451 (416–482) |

In the late-growth capture, Torch's allocator acquired two segments during
the first few input uploads, totaling 22 MiB, and used its cache for D. The
growing arena released 3,951,680 bytes and allocated 9,879,104 bytes at D.
The fixed arena finished uploading D about 0.75 ms before the previous SELL
reader finished. Summing the gap from the previous step's last compute
kernel to upload readiness over 47 handoffs gives 19.59 ms for Torch-owned
input, 0 ms for the fixed arena, and 6.54 ms for the growing arena in that
capture. Each arm spent about 19.5 ms actively copying the same payload.
The native control isolates the growth cost with copy ordering held fixed.

All Torch arms had at most 6.60 MiB of live input payload under the two-packet
bound. The measured cold peak reservation increase from the start of the
pass was 70 MiB for Torch-owned input and 57.42 MiB for either staged route,
including shared Torch workspace and any dedicated arena. The reservation
comparison excludes the CUDA context and pre-pass allocations. The native
arena had a dedicated 9.42 MiB cap. Torch allocator segments could also hold
dense workspace, and Torch had no separately enforced physical input cap.
All three Torch arms reported zero new driver allocations from the Torch
allocator over the timed warm interval. The warm throughput ranges overlap.

[Raw timing samples, reduced traces, and build artifact hashes](allocation-v100-2026-12-02.json.gz)

## Reproduce

Configure a Ninja Release build for the target GPU with
`CELLERATOR_ENABLE_CUDA=ON` and `CELLERATOR_ENABLE_TORCH_SELL_PYTHON=ON`.
Use the same Python environment to build and run the Torch adapter. Set
`SELL_BUILD` and `RUN_DIR` to absolute build and measurement paths. These
commands use CUDA under `/usr/local/cuda`.

```sh
mkdir -p "$RUN_DIR"
cmake --build "$SELL_BUILD" --target cellerator_python_torch_sell \
  cellerator_sliced_ell_multiply cellerator_memory_cuda
python bench/torch_sell/build_allocation_pinned.py --build "$SELL_BUILD" \
  --output-dir "$RUN_DIR/pin"
clang++-18 -std=c++20 -O3 -DNDEBUG -I include -isystem /usr/local/cuda/include \
  bench/torch_sell/allocation_native.cc \
  "$SELL_BUILD/src/ops/matrix/libcellerator_sliced_ell_multiply.a" \
  "$SELL_BUILD/libcellerator_memory_cuda.a" \
  -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 \
  -lcudart -ldl -pthread -o "$RUN_DIR/allocation_native"
```

In the admitted GPU environment set `CELLERATOR_BENCH_GPU_UUID` and
`CUDA_VISIBLE_DEVICES` to the selected device UUID. Run from the repository
root. The native timing can be repeated as a separate nine-trial block.

```bash
export PYTHONPATH="$PWD/python"
native_run=("$RUN_DIR/allocation_native")
torch_run=(python bench/torch_sell/allocation_torch.py
  --module-dir "$SELL_BUILD/python/bindings/torch_sell"
  --helper-dir "$RUN_DIR/pin" --gpu-uuid "$CELLERATOR_BENCH_GPU_UUID")
"${native_run[@]}" 9 > "$RUN_DIR/native-timing.jsonl"
"${torch_run[@]}" --repeats 9 --output "$RUN_DIR/torch-timing.json"

profile=(nsys profile --trace=cuda,nvtx --cuda-memory-usage=true
  --sample=none --cpuctxsw=none --cuda-event-trace=false
  --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite)
"${profile[@]}" --output="$RUN_DIR/native-trace" "${native_run[@]}" 1 trace
"${profile[@]}" --output="$RUN_DIR/torch-trace" "${torch_run[@]}" \
  --repeats 1 --trace --output "$RUN_DIR/torch-trace-report.json"
for route in native torch; do
  python bench/torch_sell/allocation_trace.py "$RUN_DIR/$route-trace.sqlite" \
    --output "$RUN_DIR/$route-trace.json"
done
```

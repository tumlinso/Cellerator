# Variable-size SELL staging in Torch

The four routes run the same 48 FP32 training steps on a sequence of pinned
prepared packets. Each step computes a 256-output projection with
`torch.mm(A, W)`, backpropagates its mean squared output, and makes one SGD
update. The repeated stream cycles through four sizes. In the late-large
stream the largest packet D first appears at step 24, counting from zero.
The [allocation experiment](allocation.md) defines the fixture. Its 16-row
slices have stored widths of 144 or 176, equal to the largest stored row
length in each slice. All routes preserve the packet bytes and training
step order.

| Route | Upload policy and input storage |
|---|---|
| Torch managed | Ordinary Torch caching allocator, dedicated copy stream, nonblocking uploads, up to two live packets |
| Current stager | Existing `ct.batches` with one successor and alternating ends |
| Unequal slots | One successor and two disjoint slots sized by the largest packet of each parity |
| Scheduled | `ct.batches(..., lookahead=3)` with whole prepared packets, one dedicated arena, and variable-size placements |

The three arena routes reserve the same input capacity within each matched
stream. The repeat stream uses 8,388,608 bytes. The late-large stream uses
8,891,200 bytes because its largest even- and odd-position packets require
4,939,552 and 3,951,648 bytes. The tighter repeat run uses 6,291,456 bytes and
compares the two arena policies that can run with overlapping slots.
The unequal-slot geometry requires at least 6,915,392 bytes for that stream.
Torch-managed input storage shares the allocator's total reservation with
the dense workspace. Its dedicated input capacity is zero and its allocator
reservation is reported separately from live input bytes.

Every timed trial starts after input packing, pinning, weight initialization,
and CUDA context setup. Cold timing includes route setup, all 48 steps, and
cleanup through device synchronization. First-step timing runs from before
route setup through the first SGD update using GPU events on the compute
stream. The first D handoff starts at the preceding update and ends after D's
forward multiply. Warm timing uses the latter 48 steps of a continuous 96-step
replay with the same iterator and weight. The benchmark checks the forward
output, weight gradient, and SGD update against a dense reference at five
steps per arm and stream, including the first step, first D and its neighbors,
and the final step.

## V100 results

The measurements used a Tesla V100-SXM2-16GB with driver 580.178.04,
CUDA 12.9.86 for native code, Torch 2.7.0+cu126, and CPU affinity 20–23.
Nine trials per arm rotate the order of the routes and streams. A separate
Nsight Systems 2025.3.1 capture records each cold pass. Autobench was paused.
The checkout's bounded foreground authorization governed the runs, with
an idle GPU selected by UUID and the host benchmark lock held.

Cold timings and warm throughput are medians. Warm ranges span the nine
trials. Peak reservation increase counts the dedicated arena and all Torch
device reservations beyond those already present at the start of the cold
pass. The three dedicated arenas were each allocated once per pass.
Torch made zero new driver allocations during every timed warm interval.
All sampled dense-reference checks passed.

| Stream and arena cap | Route | Cold 48 steps (ms) | First step (ms) | First D through forward (ms) | Warm packets/s (range) | Cold peak reservation increase (MiB) |
|---|---|---:|---:|---:|---:|---:|
| Repeat, 8 MiB | Torch managed | 110.32 | 3.62 | 1.62 | 457 (433–590) | 70.00 |
| Repeat, 8 MiB | Current stager | 98.94 | 3.34 | 0.88 | 464 (439–535) | 56.00 |
| Repeat, 8 MiB | Unequal slots | 102.66 | 3.35 | 0.88 | 482 (478–578) | 56.00 |
| Repeat, 8 MiB | Scheduled | 108.41 | 7.30 | 0.88 | 476 (436–599) | 56.00 |
| Late large, 8.48 MiB | Torch managed | 112.86 | 3.65 | 1.61 | 458 (393–515) | 70.00 |
| Late large, 8.48 MiB | Current stager | 105.39 | 3.34 | 0.95 | 464 (402–606) | 56.48 |
| Late large, 8.48 MiB | Unequal slots | 103.30 | 3.36 | 0.88 | 478 (454–558) | 56.48 |
| Late large, 8.48 MiB | Scheduled | 108.21 | 8.10 | 0.89 | 477 (440–562) | 56.48 |
| Repeat, 6 MiB | Current stager | 113.87 | 3.41 | 0.94 | 436 (429–507) | 54.00 |
| Repeat, 6 MiB | Scheduled | 113.85 | 5.50 | 0.88 | 445 (435–509) | 54.00 |

At the matched capacities, all three arenas hid the measured input wait
after fill. The scheduled route took 4–5 ms longer through the first step
than the current stager. This interval includes candidate planning and
per-packet event setup. Warm ranges overlap for every comparison.

At 6 MiB, the scheduled route reduced exposed input wait from 3.93 to
1.58 ms in the trace and finished D's upload 1.51 ms before the prior
SELL reader retired. The current stager finished D 0.60 ms after that
reader. The scheduler placed C in the first 987,936 bytes and D immediately
after it. It copied D's first 1,351,872 bytes while B ran, then ordered the
remaining 3,587,680 bytes after B's final reader. Cold wall time was about
113.9 ms for both and warm throughput ranges overlap. These measurements
establish an earlier input handoff under pressure. End-to-end throughput
improvement remains unverified.

## Address and lifetime checks

The separate Nsight Systems capture logs each H2D call's pinned source and
destination. The reducer checks every packet's complete byte coverage across
its copy segments, one final aligned device span, and H2D completion before
the forward read. It checks every intersection of a copy destination with an
older packet against that packet's final SELL backward reader. Each verified
span includes the packet's logical row map. The fixture retains all pinned
owners for the pass. The capture checks pinned source memory kind and records
host allocation and release calls. Peak live input counts uploaded bytes
from the start of their copy through their final reader, including bytes in
partial future packets. Physical reservation counts the allocator or dedicated
arena capacity independently of that usage. Exposed input wait sums the
positive gap from the previous step's last compute to upload completion and
excludes initial fill.

Every route uploaded 142,259,712 bytes in the 48-step repeat stream and
114,598,400 bytes in the 48-step late-large stream. The segment counts
include initial fill. Positive D readiness lead means that D was ready
before the previous SELL backward reader completed.

| Stream and arena cap | Route | H2D segments | Peak live input (MiB) | H2D active (ms) | Exposed input wait (ms) | First D readiness lead (ms) |
|---|---|---:|---:|---:|---:|---:|
| Repeat, 8 MiB | Torch managed | 48 | 6.60 | 25.03 | 23.45 | −1.43 |
| Repeat, 8 MiB | Current stager | 48 | 6.60 | 24.01 | 0.00 | +0.36 |
| Repeat, 8 MiB | Unequal slots | 48 | 6.60 | 24.18 | 0.00 | +1.64 |
| Repeat, 8 MiB | Scheduled | 94 | 8.00 | 24.46 | 0.00 | +2.66 |
| Late large, 8.48 MiB | Torch managed | 48 | 6.60 | 19.30 | 19.60 | −1.88 |
| Late large, 8.48 MiB | Current stager | 48 | 6.60 | 19.42 | 0.00 | +0.84 |
| Late large, 8.48 MiB | Unequal slots | 48 | 6.60 | 19.62 | 0.00 | +0.92 |
| Late large, 8.48 MiB | Scheduled | 65 | 8.48 | 19.72 | 0.00 | +1.46 |
| Repeat, 6 MiB | Current stager | 59 | 6.00 | 24.32 | 3.93 | −0.60 |
| Repeat, 6 MiB | Scheduled | 94 | 6.00 | 24.18 | 1.58 | +1.51 |

The checked trials used all four predetermined packet sizes. They measure
placement and grouping for a fixed compute order. The native whole-slice
path has separate correctness tests.

[Raw timing samples, reduced traces, and build hashes](scheduled-staging-v100-2026-12-02.json.gz)

## Packed geometry from prepared PBMC3K rows

A CPU check prepared rows 0 through 1023 of the existing PBMC3K raw CSR
fixture in stored logical order. With the established 16-row slice height,
the observed row lengths produced slice widths from 969 to 2815. The
867,087 stored entries occupy 1,466,592 slots including padding. Preparing
one packet requires 8,804,448 bytes. A whole-slice cut at logical row 512
produces spans of 4,500,736 and 4,303,744 bytes, including FP32 values,
16-bit column slots, metadata, aligned padding, and each map. Both children
fit individually in 8 MiB. Their combined sizes defer at least 415,872 bytes
while both would otherwise be live. This check sizes one existing boundary
and uses the input's measured row geometry. [Geometry script](scheduled_geometry.py)

## Reproduce

Use the CUDA Torch SELL build and environment from the
[allocation benchmark](allocation.md#reproduce). Set `SELL_BUILD`,
`RUN_DIR`, and `CELLERATOR_BENCH_GPU_UUID` to an absolute build directory,
an absolute output directory, and the admitted GPU UUID.

```bash
mkdir -p "$RUN_DIR"
cmake --build "$SELL_BUILD" --target cellerator_python_torch_sell
python bench/torch_sell/build_allocation_pinned.py --build "$SELL_BUILD" --output-dir "$RUN_DIR"
python bench/torch_sell/build_allocation_pinned.py --build "$SELL_BUILD" --output-dir "$RUN_DIR" --module scheduled_slots
clang++-18 -std=c++20 -O2 -shared -fPIC -I/usr/local/cuda/include \
  bench/torch_sell/scheduled_memcpy_trace.cc -ldl -o "$RUN_DIR/scheduled_memcpy_trace.so"

export PYTHONPATH="$PWD/python"
run=(python bench/torch_sell/scheduled_torch.py
     --module-dir "$SELL_BUILD/python/bindings/torch_sell"
     --helper-dir "$RUN_DIR" --gpu-uuid "$CELLERATOR_BENCH_GPU_UUID")
pressure=(--arena-bytes 6291456 --arms fixed scheduled --fixtures repeat)
"${run[@]}" --repeats 9 --output "$RUN_DIR/timing.json"
"${run[@]}" --repeats 9 --output "$RUN_DIR/timing-pressure.json" "${pressure[@]}"

capture=(nsys profile --trace=cuda,nvtx --cuda-memory-usage=true
         --sample=none --cpuctxsw=none --cuda-event-trace=false
         --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite
         --env-var="LD_PRELOAD=$RUN_DIR/scheduled_memcpy_trace.so")
for name in trace trace-pressure; do
  arguments=()
  if [[ "$name" == trace-pressure ]]; then arguments=("${pressure[@]}"); fi
  "${capture[@]}" --output="$RUN_DIR/$name" "${run[@]}" "${arguments[@]}" \
    --trace-copy-hook "$RUN_DIR/scheduled_memcpy_trace.so" --output "$RUN_DIR/$name-meta.json"
  python bench/torch_sell/scheduled_trace.py "$RUN_DIR/$name.sqlite" \
    --measures "$RUN_DIR/$name-meta.json" --output "$RUN_DIR/$name-summary.json"
done

fixture_root="${CELLERATOR_DATA_ROOT:-$HOME/data/Cellerator}"
python bench/torch_sell/scheduled_geometry.py \
  "$fixture_root/data/test/reference/pbmc3k_raw.h5ad" \
  --module-dir "$SELL_BUILD/python/bindings/torch_sell" > "$RUN_DIR/geometry.json"
```

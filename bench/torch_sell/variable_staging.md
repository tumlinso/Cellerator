# Variable-size SELL staging on V100

The stream repeats a fixed sequence of four different packet sizes. Its row
counts, per-slice widths, and logical values are known before submission.
Each packet is built with `SlicedEllLayout` and contains FP32 values, uint16
column slots, slice metadata, padded slots, and a physical-to-logical row
permutation. The byte counts below include their actual alignment.

| Packet | Rows | Stored entries | Slots | Bytes |
|---|---:|---:|---:|---:|
| A | 2,048 | 307,218 | 327,680 | 1,975,840 |
| B | 4,096 | 614,428 | 655,360 | 3,951,648 |
| C | 1,024 | 153,610 | 163,840 | 987,936 |
| D | 5,120 | 768,030 | 819,200 | 4,939,552 |

Every arm submits 48 packets in the same compute order. All use one 8 MiB
`StripedBuffer`, one H2D stream, the same pinned fixture, and the same native
`A @ W` and `A.T @ dY` calls. The dense weight and upstream gradient are fixed.
The benchmark runs the native operations through their normal launch interfaces.
It models packet placement and transfer for a prepared stream. Python dispatch,
optimizer updates, and dataset loading are outside the measured workload.

- **Current stager.** Submit through `CudaStaging`, alternating ends and
  admitting one successor after its slot becomes available. Each adjacent
  pair fits in the arena.
- **One-successor control.** Precompute the same placement and successor
  eligibility. Use the same event-based executor as the lookahead arm.
- **Lookahead fixture.** Put B and C next to each other at the far end. During
  B's compute, upload 3,449,024 bytes of D directly to the free span at the
  opposite end. After B's last reader, upload the remaining 1,490,528 bytes
  while C runs. Mirror the placements at the next group so its A fits beside
  the preceding D.

The executable checks each schedule's byte coverage, destination bounds, and
previous readers before launching. A separate correctness pass compares the
forward result and weight gradient for three output channels of every packet
over 12 packets per width and arm against independent logical-row CPU sums.
Compute Sanitizer reported zero errors on the 12-packet, 64-output check.

## Results

The timing run used an idle Tesla V100-SXM2-16GB with NVIDIA driver
580.178.04 and CUDA 12.9. Each throughput value is the median of nine trials
with balanced arm ordering, including initial input fill. Separate Nsight
Systems captures measured the H2D and kernel intervals. Input wait sums the
positive time from the preceding packet's final SELL reader to the next
packet's final H2D completion, across 47 handoffs. The initial fill is
excluded from that sum.

| Dense outputs | Current stager, packets/s | One successor, packets/s | Lookahead, packets/s |
|---|---:|---:|---:|
| 64 | 1,850 | 1,857 | 1,971 |
| 256 | 901 | 904 | 992 |
| 512 | 323 | 323 | 323 |

| Dense outputs | One-successor input wait | Lookahead input wait |
|---|---:|---:|
| 64 | 14.81 ms | 12.72 ms |
| 256 | 5.40 ms | 0 ms |
| 512 | 0 ms | 0 ms |

At 256 outputs, the three one-successor traces exposed 5.38–5.50 ms of
transfer wait. D accounted for that wait, with median handoffs of about 450 µs
in each capture. Lookahead had all 47 post-fill packets ready at the previous
reader's end in each capture. The current stager had 5.53 and 5.62 ms of
exposed transfer in two captures and 15.53 ms in a third that also delayed
readiness for B. The throughput trials are independent of these captures.

All arms uploaded 142,259,712 bytes per pass. The lookahead traces show 60
copies per pass, and the two-packet traces show 48. Summed H2D activity was
approximately 24 ms throughout. At 512 outputs overlapping each successor
already covered the transfer. At 64 outputs B and D still exposed part of
their upload.

[Raw timing samples and reduced traces](variable-staging-v100-2026-12-02.json.gz)

## Reproduce

Build the native CUDA libraries for the target device. The compile command
uses the outputs from a Release build in `$SELL_BUILD`.

```sh
cmake --build "$SELL_BUILD" --target cellerator_execution_streaming_cuda \
  cellerator_sliced_ell_multiply cellerator_memory_cuda
clang++-18 -std=c++20 -O3 -DNDEBUG -I include -isystem /usr/local/cuda/include \
  bench/torch_sell/variable_staging.cc \
  "$SELL_BUILD/src/ops/matrix/libcellerator_sliced_ell_multiply.a" \
  "$SELL_BUILD/src/execution/streaming/libcellerator_execution_streaming_cuda.a" \
  "$SELL_BUILD/src/execution/streaming/libcellerator_execution_streaming.a" \
  "$SELL_BUILD/libcellerator_memory_cuda.a" \
  -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 \
  -lcudart -ldl -pthread -o variable_staging
```

In the admitted GPU environment set `CELLERATOR_BENCH_GPU_UUID` to the selected
device UUID. Use `variable_staging WIDTH 48 9` for throughput. For the trace use
`variable_staging WIDTH 48 1 trace` under `nsys profile --trace=cuda,nvtx
--sample=none --cpuctxsw=none --cuda-event-trace=false
--capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite`.
Reduce the SQLite export using the packet sizes printed by the executable.

```sh
python bench/torch_sell/variable_staging_trace.py trace.sqlite \
  --packet-bytes 1975840 3951648 987936 4939552 \
  --arena-bytes 8388608 --packets 48 --output trace.json
```

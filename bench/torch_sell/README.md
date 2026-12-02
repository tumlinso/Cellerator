# Torch SELL qualification

[Variable-size staging follow-up](variable_staging.md) compares a precomputed
multi-packet schedule with the current stager under one 8 MiB input budget.
[Allocation and growth](allocation.md) measures first use, the arrival of a
larger packet, and replay with the input storage retained.
[Scheduled staging](scheduled_staging.md) compares the automatic placement
policy with the current stager, pre-sized unequal slots, and Torch-managed
storage using the same end-to-end training loop.

`benchmark.py` measures eager resident forward and streamed FP32 training with synthetic, sorted sparse inputs. The native executable measures the same resident shape through the SELL kernel with preallocated output and through public C++ `A.mm(W)` with Torch-owned output. The Python measurements use the public `torch.mm` route and the native Python binding directly. Host time measures enqueue and result ownership. CUDA event spans include any gaps in work submission.

The streamed routes run a forward, dense weight backward, and SGD update for each packet. The first two outputs, gradients, and updated weights agree with a separately built dense reference before warmed timings are accepted. Serial SELL has room for one packet. Asynchronous SELL and CSR use the same device input arena budget. The CSR baseline binds Torch CSR tensors over two alternating slices, copies ready bytes on a separate CUDA stream, and defers the overlapping copy until the current backward finishes. Both prefetched routes can use two reusable pinned host slots.

The input delay estimate subtracts the matching resident route's compute-stream interval from each streamed interval that covers `next()` and forward. It includes host-side work and can be negative when enqueue patterns differ. The raw samples also include host `next()` time. Device memory accounting combines Torch allocator measurements and the separately provisioned native input arena. It excludes the CUDA context and provider allocations outside those owners. Host input and staging bytes are recorded separately from the benchmark process's cumulative RSS high-water mark.

Build `cellerator_python_torch_sell` and `cellerator_sell_direct_bench` in a release configuration with the optional Torch SELL extension enabled. The one-shot Autobench recipe uses the local Torch 2.7 CUDA Python environment and an exclusive V100. Publish the exact binaries from that build as Autobench inputs before running it.

```bash
autobench input import --name torch-sell/cellerator_sell_direct_bench \
  --file "$SELL_BUILD/cellerator_sell_direct_bench"
autobench input import --name torch-sell/_torch_sell.cpython-313-x86_64-linux-gnu.so \
  --file "$SELL_BUILD/python/bindings/torch_sell/_torch_sell.cpython-313-x86_64-linux-gnu.so"
autobench run --file bench/torch_sell/qualification.toml
```

## V100 results, 2026-12-02

Release build for `sm_70` on an idle Tesla V100-SXM2-16GB, NVIDIA driver 580.178.04, Torch 2.7.0+cu126. Autobench returned `workspace_paused`. The checkout's bounded foreground authorization governed the timed run with a host-wide benchmark mutex and verified artifact identities. [Raw samples and build artifact hashes](v100-2026-12-02.json.gz)

Resident forward used 1,024 rows, 4,096 features, 64 entries per row, and 32 outputs. Each number is the median of five blocks of 400 calls after warmup. The C++ allocating and Python paths use Torch-owned results and an input weight with gradients disabled.

| Entry point | FP16 host µs | FP16 stream µs | FP32 host µs | FP32 stream µs |
|---|---:|---:|---:|---:|
| Native kernel, preallocated output | 1.98 | 12.09 | 2.01 | 11.62 |
| Public C++ `A.mm(W)`, allocating | 5.31 | 12.07 | 5.17 | 11.59 |
| Python native binding, allocating | 7.21 | 13.41 | 7.07 | 12.82 |
| Python `torch.mm(A, W)`, allocating | 18.42 | 18.48 | 18.19 | 18.25 |

The Python binding added about 1.9 µs over public C++ for these inputs. The wrapper and Torch dispatch added another 11.1–11.2 µs over the binding. One-time resident placement took 1.95 ms for FP16 and 0.18 ms for FP32, measured in that order.

A separate check used the installed wheel and the two-row matrix in the
[usage example](../../docs/native_data.qmd#torch-sell). For each dtype, 32
warmed eager forward calls produced exactly 32 Torch allocations for fresh
results, with zero growth in reserved device bytes. On the packet's producer
stream, eight captured calls produced eight SELL multiply kernels and zero
copy or memset nodes. This diagnostic covers resident forward on one stream.
Capturing a wait for a packet produced on another, uncaptured stream raised
a CUDA capture dependency error. The public integration targets eager Torch.

Each training pass used 16 FP32 packets with 2,048 rows, 8,192 features, 128 entries per row, and 64 outputs. The shared input cap was 2,361,664 device bytes. It left up to 787,232 early-copy bytes for SELL and 256,288 for CSR when the preceding packet was live. Full prepared host packet storage totaled 24.02 MiB for SELL and 32.13 MiB for CSR. Their two pinned slots held up to 3.00 MiB and 4.02 MiB. Preparation took 23.50 ms for SELL and 23.95 ms for CSR.

| Route | Warm steps/s, median (range) | Cold pass ms | Median host `next()` ms | Estimated input and forward excess ms | Peak incremental device MiB |
|---|---:|---:|---:|---:|---:|
| Serial SELL, one-packet arena | 428 (368–438) | 22.82 | 0.140 | 0.103 | 4.50 |
| Backgrounded SELL | 391 (361–424) | 24.69 | 0.136 | 0.125 | 5.25 |
| Prefetched Torch CSR | 265 (237–282) | 276.05 | 0.904 | 0.847 | 17.37 |

Background staging had lower throughput than serial SELL in all five measured passes for this shape and budget. Both SELL routes completed more steps per second than the measured CSR route. The dense training reference agreed with the first two outputs, gradients, and updated weights of each route. The evidence covers this synthetic workload and one GPU.

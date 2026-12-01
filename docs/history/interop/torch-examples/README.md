# CellShard and LibTorch workload archive

These former examples preserve three pieces of interop work.

- `cellshard_tensor_views.hh` copies materialized CellShard CSR partitions into
  CPU Torch tensors and widens the index arrays. Its copies give the resulting
  tensors independent storage and lifetimes.
- `dense_reduce/` balances batches across supplied developmental-time buckets
  and trains a sparse-input denoising reducer with reconstruction and pairwise
  embedding losses. The native [StateReduce workload](../../../../tests/workloads/state_reduce/)
  retains a sparse reduction regression.
- `quantize.hh` and `quantize_cuda.cu` retain learned per-gene scale and offset,
  pack and unpack examples, and the sparse CUDA training path.

The archived CMake file and small fixtures preserve their former build and test
relationships. The [component ownership guide](../../../development/component-ownership.md#retained-inactive-source)
records the supported native build boundary.

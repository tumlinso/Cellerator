# Python bindings

The `cellerator` distribution targets Python 3.10 or later and depends on
NumPy. The default host wheel includes RDS, Matrix Market/MEX, AnnData
(H5AD and Zarr), CellShard I/O, and preliminary preprocessing. Optional
imports and build features have separate requirements. See the
[wheel configuration](../../pyproject.toml).

| Use | Package and build requirements | Execution boundary |
| --- | --- | --- |
| Cell handles, biological bindings, events and reference dynamics | `cellerator`, without importing Torch or compiled numerical extensions | Python reference composition with caller-defined state and observations |
| Backed matrix I/O and preliminary preprocessing | `cellerator.io` and `cellerator.preprocess`, default host extension `_io` | Open collections with native background workers or single backed matrices. Read into owned NumPy arrays. |
| CPU Product2 | `cellerator.ops`, opt-in host extension `_native` | NumPy FP32 preparation, forward, JVP and VJP |
| Trainable CPU Product2 | `cellerator.torch.product2`, host extension and Torch | CPU FP32 Torch operands, int64 packet indices, first-order gradients |
| Prepared modeling and host expert dispatch adapters | `_modeling_native` and `_conditional_native` from their optional native owners | Explicit prepared native layouts or caller-selected host work |
| CUDA indexed mechanisms | CUDA and `CELLERATOR_ENABLE_TORCH=ON` for compiled `_torch` | Explicit mechanism, capacity and precision contracts |
| Gene tokenization | `CELLERATOR_ENABLE_TOKENIZATION=ON` and compatible Torch/ATen | Can run in a CPU build. Tokenization establishes coordinates and tensor inputs for downstream models |
| CUDA resident operations | CUDA build with the prepared-relation, numerical and memory targets required by the resident portion of `_native` | Forward operations, borrowed views and caller stream lifetime |
| CUDA dispatch and device arrays | `CELLERATOR_ENABLE_FRAMEWORK_CUDA=ON` and `CELLERATOR_ENABLE_FRAMEWORK_CUDA_PYTHON=ON` for `_modeling_cuda` | Torch-independent explicit storage, dispatch and state-code operations |
| ggml conversion | `CELLERATOR_ENABLE_GGML=ON`, compiled `_ggml_native` | Optional pinned CPU block-quantization bridge |

The `torch` and `tokenization` extras both select `torch>=2.7,<2.8`.
Set the necessary CMake features separately. Python extension sources live
in `python/bindings`. Native C++ LibTorch and ATen providers have their own
targets under `src/interop/torch` and the optional components. Check the
[component ownership guide](component-ownership.md) and
[current implementation record](../current_implementation.qmd).

## Modeling without a native extension

A generic `Cell` can bind model-specific information to a shared callable.
Use `DynamicalCell`, `DynamicalModel`, `StepContext`, `StepResult` and
`simulate` where the model has explicit transitions. `FeatureBinding`,
`PreparedAlignment`, `IdentityCodec`, `PredictionQuery` and `Prediction`
provide model-local coordinates and labeled requests. Torch, distributed,
CUDA and ggml integration use explicit adapter imports. See
[neural foundation](../nn_foundation.qmd) and [modeling examples](../biological_framework.qmd).

## Backed matrix I/O

Install the host wheel from the repository root using Clang and its matching
module scanner.

```sh
CMAKE_GENERATOR=Ninja \
CMAKE_ARGS='-DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_CXX_COMPILER_CLANG_SCAN_DEPS=clang-scan-deps-18' \
python -m pip install .
```

For notebook work, `ds = io.autoload(paths)` returns a live session. You
can read a source immediately, follow independently readable parts, trace a
cell ID back to its source rows and export a collection with exact counts.
See the [progressive collection example](io.md#open-a-collection-while-it-is-being-prepared).

```python
from cellerator import io, preprocess

with io.open_matrix("counts.rds", index_path="counts.rds.idx") as counts:
    qc = preprocess.qc(counts)
    gene_mean, gene_variance = preprocess.mean_variance(counts)
```

`open_matrix` opens the file and its existing sidecar. `shape` and `layout`
describe the source matrix. Indexed RDS has features in rows and cells in
columns. Keep the file and sidecar unchanged while the handle is open.

The preprocessing API is **preliminary**. Both operations use seekable,
cell-major sparse input with `float64` values and `int32` indices and offsets.
Each call makes its own pass with the same native reader and reusable input
workspace. Feature statistics scratch is provisioned on first use and reused
on the same handle. The default maximum is 4,096 cells per batch. The reader
reduces the batch size to fit a 64 MiB input buffer target and can read a
single larger cell when necessary. Pass `batch_cells` to change the cell limit.
A handle serves one operation at a time and checks for Python interrupts
periodically between batches. Returned NumPy arrays own their contents and
remain usable after closing the handle.

`qc` reads finite nonnegative counts and returns `cell_total`,
`cell_detected`, `gene_total` and `gene_detected` in source axis order.
`mean_variance` includes implicit zeros and returns per-gene means and sample
variances, with zero variance for one cell and NaNs for an empty cell axis.

In a direct CMake build, enable `CELLERATOR_ENABLE_IO` and
`CELLERATOR_ENABLE_IO_PYTHON` for the backed matrix binding. Enable
`CELLERATOR_ENABLE_PREPROCESS` to include the preliminary consumers through
the binding's private native adapter. See [native matrix I/O](io.md) for
provider options.

## Host Python and Product2

The legacy Product2 extension is selected with `CELLERATOR_ENABLE_PYTHON`
and `CELLERATOR_BUILD_PRODUCT2`.

`Product2Module` keeps the coefficients as parameters and the index buffers
as persistent state. Its CPU FP32 forward supports one first-order backward
for the selected inputs and coefficients. Torch handles parameter updates.

```python
import torch
from cellerator.torch.product2 import Product2Module

op = Product2Module(
    torch.tensor([0.5, 1.25], dtype=torch.float32),
    torch.tensor([0, 1], dtype=torch.int64),
    torch.tensor([1, 2], dtype=torch.int64),
)
x = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32)
op(x).square().mean().backward()
torch.optim.SGD(op.parameters(), lr=1e-3).step()
```

## Optional CUDA indexed-mechanism Torch adapter

`cellerator.prepare_mechanism` uses the native CUDA indexed-mechanism owner.
`MechanismModule` uses that owner through the compiled Torch adapter.
Provide CUDA FP32 coefficients, a `MechanismSpec`, batch and live-forward
capacities and either `f32` or `mixed_f16` arithmetic. Keep the prepared
handle alive through its forward and backward readers and publish updates
through its guarded lifecycle. Confirm `cellerator.mechanisms_available()`
and the build configuration before preparing a handle.

```sh
CMAKE_GENERATOR=Ninja \
CMAKE_ARGS='-DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_CXX_COMPILER_CLANG_SCAN_DEPS=clang-scan-deps-18 -DTorch_DIR=/path/to/libtorch/share/cmake/Torch' \
python -m pip install '.[torch]' \
  --config-settings=cmake.define.CELLERATOR_ENABLE_PYTHON=ON \
  --config-settings=cmake.define.CELLERATOR_BUILD_PRODUCT2=ON \
  --config-settings=cmake.define.CELLERATOR_ENABLE_CUDA=ON \
  --config-settings=cmake.define.CELLERATOR_ENABLE_TORCH=ON
```

Match the Torch and CUDA toolchain when building the compiled adapter. Check
the native target, extension and selected precision together. See the
[developer reference](../developer_reference.qmd) and [Python bindings build](../../python/bindings/torch/CMakeLists.txt).

## Sparse support and model slices

`RankedGeneSlice` and `KaryoplastEventSlice` demonstrate identity-based
routing and gating on controlled fixtures. Prepared entity-to-mechanism
queries are opt-in and consume a supplied discrete route table. Preserve
the owner, structure, route and binding generations. The qualification
includes a long-reuse gain on one ranked route and a dense Torch advantage
on larger stress shapes. See the [sparse support foundation](../sparse_support_foundation.qmd)
and [prepared routing report](https://github.com/tumlinso/Cellerator/blob/94c534fc794fe8cc3e0434e4a50f379401ddbb3c/bench/sparse_support/experiments/prepared_routing/REPORT.md).

## Tokenization and resident CUDA

The tokenizers use ATen and have a separate build from the compiled CUDA
mechanism adapter. Use the ranked-gene or event-stream tokenizer with its
typed input and a `GeneVocabulary`. Resident CUDA arrays expose forward
operations and optional Torch views. Retain their storage and observe the
caller stream and synchronization contract through completion. See
[tokenization](../tokenization.qmd) and [CUDA operations](../framework_cuda.qmd).

`cellerator.adapters.cuda.available()` checks whether `_modeling_cuda`
imports. Device allocation and execution require a usable CUDA context.
`DeviceArray.borrow(..., owner=...)` retains an external allocation owner.
The caller provides its extent, device and ready stream. On the same device,
`on_stream()` orders use on a different stream with an event. Retain any
pinned transfer storage and ticket through completion. See the
[framework CUDA adapter](../../python/cellerator/adapters/cuda.py) and
[extension build](../../cmake/CelleratorFrameworkCUDA.cmake).

## ggml conversion

Use `cellerator.adapters.ggml.available()` before calling the optional
CPU `quantize` and `dequantize` functions. A block sign-and-scale format
has different semantics from a per-feature state encoding with explicit
thresholds. Treat model-weight compression as another numerical choice.
The focused round-trip evidence covers the pinned ggml source. See
[native data](../native_data.qmd) and the [ggml adapter](../../python/cellerator/adapters/ggml.py).

## Build a host Python extension directly

```sh
cmake -S . -B build-cpu -G Ninja \
  -DCMAKE_CXX_COMPILER=clang++-18 \
  -DCMAKE_CXX_COMPILER_CLANG_SCAN_DEPS=clang-scan-deps-18 \
  -DCELLERATOR_ENABLE_CUDA=OFF \
  -DCELLERATOR_ENABLE_PYTHON=ON \
  -DCELLERATOR_ENABLE_TORCH=OFF
cmake --build build-cpu --target cellerator_python_extensions
```

Use the installed wheel to locate extension artifacts. The former Python
AnnData extension route is retired. For backed matrix access, use the
[component ownership record](component-ownership.md#retained-inactive-source)
and [native I/O guide](io.md).

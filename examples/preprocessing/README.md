# Single-cell preprocessing reference

The reference workflow composes native count reductions, feature moments,
and matrix transforms. It applies caller-selected QC thresholds, library
normalization, and Seurat or Cell Ranger variable-feature scoring. The example
uses caller-owned input views and result buffers. The caller chooses which
matrix to select and where to store the result.

Run these commands from the repository root to build both CPU examples.

```sh
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=clang++-18 \
  -DCELLERATOR_ENABLE_CUDA=OFF -DCELLERATOR_BUILD_PREPROCESS_EXAMPLES=ON \
  -DCELLERATOR_BUILD_TESTS=OFF
cmake --build build --target cellerator_preprocess_example cellerator_preprocess_modeling_example
build/examples/preprocessing/cellerator_preprocess_example
build/examples/preprocessing/cellerator_preprocess_modeling_example
```

The examples exercise a small count matrix and a workflow that feeds normalized
expression into a downstream calculation. Set `CELLERATOR_BUILD_TESTS=ON` to
register both examples with CTest. The C++20 interface is
`import cellerator.example.preprocessing;` and is available in the build tree.

Native software can include `Cellerator/ops/reduction/count_statistics.hh` and
`Cellerator/ops/matrix/host_axis_transforms.hh` directly and link
`Cellerator::cpu_numerics`.

[Operation contracts](../../docs/development/preprocess/operations.md) ·
[License](../../docs/licenses/ccell/LICENSE) ·
[Third-party notices](../../docs/licenses/ccell/THIRD_PARTY_NOTICES.md)

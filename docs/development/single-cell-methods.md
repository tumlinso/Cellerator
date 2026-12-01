# Native single-cell workflows

Build preprocessing and RNA velocity as scientific examples from the
Cellerator root. They use native views over caller-owned data and take
explicit result and scratch buffers. Native I/O can materialize file-backed
selections into those views.

| Work | Build selection and entry point |
| --- | --- |
| Reuse host count reductions, feature statistics and transforms | Link `Cellerator::cpu_numerics` from the installed package and include the operation headers. |
| Run a CPU preprocessing workflow | Set `CELLERATOR_BUILD_PREPROCESS_EXAMPLES=ON` and build the preprocessing examples. [Reference recipes](../../examples/preprocessing/) |
| Run CPU RNA velocity | Set `CELLERATOR_BUILD_VELOCITY_EXAMPLE=ON` and build the steady-state, stochastic and selective-precision examples. [CPU reference](../../examples/rna_velocity/reference/) |
| Run the CUDA neighborhood-moments probe | Select CUDA and the target architecture. [Moments example](../../examples/rna_velocity/) |
| Run CUDA routed exact search | Select CUDA and the target architecture before building `Cellerator::neighbors`. [Routed search](../../components/neighbors/README.md) |
| Read backed AnnData | Enable `CELLERATOR_ENABLE_IO`, the AnnData provider and an AnnData++ storage backend. [Native matrix I/O](io.md) |

Use the installed numerical target from a native C++20 consumer:

```cmake
find_package(Cellerator CONFIG REQUIRED)
add_executable(my_app main.cc)
target_link_libraries(my_app PRIVATE Cellerator::cpu_numerics)
```

Include `<Cellerator/ops/reduction/count_statistics.hh>` to accumulate axis
totals or calculate feature moments over dense or compressed views. Include
`<Cellerator/ops/matrix/host_axis_transforms.hh>` for explicit scaling and
log transforms. The recipes show QC filtering, automatic normalization and
highly variable feature selection. Velocity uses explicit neighborhood and
precision choices for its steady-state estimators.
[Host reductions](../../include/Cellerator/ops/reduction/count_statistics.hh) ·
[Host transforms](../../include/Cellerator/ops/matrix/host_axis_transforms.hh) ·
[Preprocessing recipes](preprocess/operations.md) · [Velocity reference](velocity/api.md)

## Build and focused checks {#server-validation}

Use a Clang toolchain and its matching `clang-scan-deps`. The commands below
exercise the CPU examples and check the installed numerical target.

```sh
cmake -S . -B build/single-cell -G Ninja -DCMAKE_CXX_COMPILER=clang++-18 \
  -DCELLERATOR_BUILD_PREPROCESS_EXAMPLES=ON \
  -DCELLERATOR_BUILD_VELOCITY_EXAMPLE=ON \
  -DCELLERATOR_BUILD_TESTS=ON -DCELLERATOR_ENABLE_CUDA=OFF \
  -DCELLERATOR_ENABLE_HARDWARE_PROBE=OFF \
  -DCELLERATOR_ENABLE_IO=OFF -DCMAKE_INSTALL_PREFIX="$PWD/build/methods-install"
cmake --build build/single-cell
ctest --test-dir build/single-cell --output-on-failure \
  -R 'cellerator[-_](preprocess|velocity|single-cell|count_statistics)'
cmake --install build/single-cell
cmake -S tests/single_cell/consumer -B build/method-consumer -G Ninja \
  -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_PREFIX_PATH="$PWD/build/methods-install"
cmake --build build/method-consumer
ctest --test-dir build/method-consumer --output-on-failure
```

For a backed-data check, enable AnnData++ with a storage backend and run
`cellerator-single-cell-anndata` and `cellerator-anndata-read`. The
`CELLERATOR_ENABLE_METHOD_SANITIZERS` option enables instrumentation for
the workflow checks. `CELLERATOR_BUILD_METHOD_QUALIFICATION` selects native
qualification drivers. The Scanpy comparison driver also needs the AnnData
adapter.

For dataset-backed checks, use the documented manifests under
`CELLERATOR_DATA_ROOT`. The original CCell recipes and receipts retain
their source identities. [Toolchain and build reference](../developer_reference.qmd) ·
[Local fixtures](data-fixtures.md) ·
[Original CCell comparison](../../planning/archive/docs/development/single-cell-methods.md) ·
[Preprocessing evidence](../../planning/archive/docs/development/preprocess/validation.md) ·
[Velocity validation](velocity/validation.md)

[Preprocessing contributor notes](../../examples/preprocessing/AGENTS.md) ·
[RNA velocity contributor notes](../../examples/rna_velocity/reference/AGENTS.md) ·
[CCell license](../licenses/ccell/LICENSE) ·
[CCell third-party notices](../licenses/ccell/THIRD_PARTY_NOTICES.md) ·
[Velocity third-party notices](../licenses/velocity/THIRD_PARTY_NOTICES.md)

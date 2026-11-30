# Native single-cell methods

Build the methods you need from the Cellerator root. Each method takes native
views over caller-owned data. Supply result and scratch buffers explicitly.
Use a separate native I/O component when materializing a file-backed selection.

| Method | Build selection | Installed target and interface |
| --- | --- | --- |
| CPU preprocessing | `CELLERATOR_ENABLE_PREPROCESS=ON` | `Cellerator::preprocess`, `import cellerator.preprocess;` |
| CPU RNA velocity | `CELLERATOR_ENABLE_VELOCITY=ON` | `Cellerator::velocity`, `import cellerator.velocity;` |
| CUDA routed exact search | `CELLERATOR_ENABLE_CUDA=ON` and the chosen `CMAKE_CUDA_ARCHITECTURES` | `Cellerator::neighbors`, `<Cellerator/neighbors/exact_search.hh>` |
| Optional backed AnnData | `CELLERATOR_ENABLE_IO=ON`, the AnnData provider, and an AnnData++ storage backend | `Cellerator::io`, `import cellerator.io.anndata;` |

An installed C++20 consumer requests its components by name. The example
below uses both CPU method modules. Set a compatible compiler and module scanner
in the consumer build.
[Installed consumer](../../tests/single_cell/consumer/CMakeLists.txt)

```cmake
find_package(Cellerator CONFIG REQUIRED COMPONENTS preprocess velocity)
add_executable(my_app main.cc)
target_link_libraries(my_app PRIVATE Cellerator::preprocess Cellerator::velocity)
set_target_properties(my_app PROPERTIES CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES ON)
```

```cpp
import cellerator.preprocess;
import cellerator.velocity;

int main() { return 0; }
```

Preprocessing covers QC, filtering, statistics, normalization, log transforms,
scaling, and Seurat or Cell Ranger highly variable gene selection. Velocity
covers deterministic and stochastic steady-state estimation with explicit
neighborhood and precision choices. [Preprocessing operations](preprocess/operations.md) ·
[Velocity API](velocity/api.md) · [Routed search](../../components/neighbors/README.md) ·
[Native matrix I/O](io.md)

## Build and focused checks {#server-validation}

Configure a clean tree with a Clang toolchain and its matching
`clang-scan-deps`. The commands below assume those tools are on `PATH`.
They exercise the CPU methods with the file adapter disabled.
[Toolchain and build reference](../developer_reference.qmd)

```sh
cmake -S . -B build/single-cell -G Ninja -DCMAKE_CXX_COMPILER=clang++ \
  -DCELLERATOR_ENABLE_PREPROCESS=ON -DCELLERATOR_ENABLE_VELOCITY=ON \
  -DCELLERATOR_BUILD_TESTS=ON -DCELLERATOR_ENABLE_CUDA=OFF \
  -DCELLERATOR_ENABLE_IO=OFF -DCMAKE_INSTALL_PREFIX="$PWD/build/methods-install"
cmake --build build/single-cell
ctest --test-dir build/single-cell --output-on-failure \
  -R 'cellerator-(preprocess|velocity|single-cell)-'
cmake --install build/single-cell
cmake -S tests/single_cell/consumer -B build/method-consumer -G Ninja \
  -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_PREFIX_PATH="$PWD/build/methods-install"
cmake --build build/method-consumer
ctest --test-dir build/method-consumer --output-on-failure
```

The installed consumer checks that importing both CPU methods leaves the AnnData
dependency unloaded. For a separate backed-data check, enable AnnData++ with a
storage backend and run `cellerator-single-cell-anndata` and
`cellerator-anndata-read`. For routed search, use the CUDA configuration and
run `cellerator-neighbors-exact-search` under the repository's GPU execution
rules. `CELLERATOR_ENABLE_METHOD_SANITIZERS` enables instrumentation for the
native methods and their build-tree consumers. Native qualification drivers
are optional through `CELLERATOR_BUILD_METHOD_QUALIFICATION`. The Scanpy
comparison driver also needs the AnnData adapter.

For dataset-backed tests or comparisons, use the documented manifests and
`CELLERATOR_DATA_ROOT`. The original CCell comparison recipe and its source
identities are available in the archive. [Local fixtures](data-fixtures.md) ·
[Original CCell comparison](../../planning/archive/docs/development/single-cell-methods.md) ·
[Preprocessing evidence](../../planning/archive/docs/development/preprocess/validation.md) ·
[Velocity validation](velocity/validation.md)

Contributor boundaries and license notices live beside the components.
[Preprocessing ownership](../../components/preprocess/AGENTS.md) ·
[Velocity ownership](../../components/velocity/AGENTS.md) ·
[CCell license](../licenses/ccell/LICENSE) ·
[CCell third-party notices](../licenses/ccell/THIRD_PARTY_NOTICES.md) ·
[Velocity third-party notices](../licenses/velocity/THIRD_PARTY_NOTICES.md)

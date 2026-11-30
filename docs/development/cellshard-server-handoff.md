# CellShard server handoff

Build the CPU `cellshard` executable in the standalone package pinned at
`packages/CellShard`. Its optional Cellerator integration consumes compiled
C++20 modules and static libraries from a separate Cellerator build. Use the
same Clang version, target, C++ ABI and build configuration on both sides.
See the [CellShard build and server guide](https://github.com/tumlinso/CellShard/blob/fc9195517da0e05736f3e8da163d25dd53421cb5/README.md).

## Build the CPU executable

Use Clang 18 with matching `clang-scan-deps`, Ninja, HDF5 and an installed
AnnData++ package with HDF5 enabled. Pass
`-Danndatapp_DIR=/path/to/lib/cmake/anndatapp` to the CellShard configure
when the package is outside CMake's search paths.

```sh
git submodule update --init -- packages/CellShard
cmake -S . -B build/cellerator-host-modules -G Ninja \
  -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Release \
  -DCELLERATOR_ENABLE_CUDA=OFF -DCELLERATOR_ENABLE_MODULES=ON \
  -DCELLERATOR_BUILD_TESTS=OFF -DCELLERATOR_BUILD_NATIVE_DATA_TESTS=OFF \
  -DCELLERATOR_ENABLE_TOKENIZATION=OFF -DCELLERATOR_ENABLE_HARDWARE_PROBE=OFF
cmake --build build/cellerator-host-modules --target cellerator_module
cmake -S packages/CellShard -B build/cellshard-host -G Ninja \
  -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Release \
  -DCELLSHARD_ENABLE_CUDA=OFF -DCELLSHARD_BUILD_INGEST=OFF \
  -DCELLSHARD_ENABLE_PYTHON=OFF -DCELLSHARD_BUILD_TESTS=ON \
  -DCELLSHARD_CELLERATOR_BUILD_DIR="$PWD/build/cellerator-host-modules"
cmake --build build/cellshard-host --target cellshard cellShardCshardTest
ctest --test-dir build/cellshard-host -R '^cellShardCshard' --output-on-failure
```

Keep the producer checkout and build paths stable because the imported
module build artifacts refer to them. After changing Cellerator source or
configuration, rebuild its module before rebuilding the CellShard consumer.
For preloaded matrices and caller-owned read buffers, see [native I/O](io.md).

## Preserve source identity and validate recovery

CellShard owns the canonical archive and its storage and delivery formats.
Derived packs and served generations belong to a particular source and
selection. Preserve that binding when recovering or republishing a generation.
Match source identity and ordered selection before comparing packed and
canonical data. Sparse scalar bytes and dense block fill measure different
costs. A small scalar payload can still require substantial block padding or
conversion for a given consumer. See the [server design record](../../planning/archive/docs/cellshard_behavior.qmd)
and [historical ingest and publication guide](../../planning/archive/docs/ingest_and_runtime.qmd).

For a legacy `.csh5` or `.cspack`, keep a representative fixture with the reader
and revision that can open it. Recover a copy and compare sparse values,
ordered observation and feature IDs, assay row maps, and annotations. The
original handoff preserves the compatibility snapshot, JBC evidence route,
and proposed biological-ID remapping and packing comparisons. AnnData++
owns standalone H5AD and Zarr access. Cellerator's optional buffer adapter
reads backed selections into consumer storage. See the
[original handoff](../../planning/archive/docs/development/cellshard-server-handoff.md)
and [AnnData buffer reads](anndata.md).

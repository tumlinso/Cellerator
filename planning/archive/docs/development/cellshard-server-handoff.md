# CellShard server handoff

The standalone CellShard package is pinned at `packages/CellShard`. Configure
it separately. Its compatibility branch records an exact snapshot of the
retained Cellerator subtree followed by the host build changes.

## Build the CPU executable

Use Clang 18 with matching `clang-scan-deps`, Ninja, HDF5, and a native
AnnData++ package with HDF5 enabled. If AnnData++ is outside the default search
paths, pass `-Danndatapp_DIR=/path/to/lib/cmake/anndatapp` to the CellShard configure.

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

The CLI imports the compiled modules from the producer build and links its
static libraries. Use the same Clang version, target, C++20 flags, and build
configuration in both builds. Keep the producer checkout and build at their
original paths. After changing Cellerator sources, rebuild `cellerator_module`
before building CellShard again.

## Historical source and data recovery handoff

The archived source commit records the Cellerator revision and the exact tree
it captured. For legacy `.csh5` or `.cspack` files, preserve representative
fixtures and the readers needed to recover them. Compare sparse values,
ordered observation and feature IDs, assay row maps, and annotations when
qualifying a recovery. The snapshot also preserves the original JBC evidence.

## Reuse the existing owners

AnnData++ already owns H5AD and Zarr reads, writes, and backed block access.
CellShard delegated H5AD input to it. The optional
[Cellerator AnnData component](anndata.md) reads backed selections into native
host buffers. Keep the specialized 10x, Matrix Market, and Loom importers in
the archive and revisit individual readers when a caller needs them.

Cellerator owns sparse geometry planning, native layouts and execution images,
and routed CUDA search. Evaluate CellShard's byte-cost scoring for Blocked-ELL,
Sliced-ELL bucketing, and compact reorder maps individually against the native
packers when a workload warrants it.

The first candidate to carry forward is reusable packing by biological identity.
Store the assembly, annotation release, and ordered canonical feature IDs with
the packing. Compare them once against the dataset's feature metadata, prepare
a reusable column map when the order differs, and validate sparse topology when
the packing depends on it. The [reference catalog](../../components/annotation/catalogs/README.md#why-this-exists)
supplies the metadata. Binding a dataset to a prepared packing is proposed work.

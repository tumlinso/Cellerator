# Cellerator components

The [biological knowledge component](knowledge/) compiles source-backed
regulatory and complex relationships into reusable native model inputs.

Cellerator gives each optional native component an explicit build owner.
For example, an application using preprocessing and RNA velocity links
`Cellerator::preprocess` and `Cellerator::velocity`. Both operate on
Cellerator views and caller-owned storage. Acquiring a backed H5AD or Zarr
selection uses a separately enabled provider. [Component ownership](../docs/development/component-ownership.md) · [Native matrix I/O](../docs/development/io.md)

The optional Torch adapters use the same numerical contracts. Python modules
live under `python/cellerator/torch/` with compiled entry points under
`python/bindings/torch/`. Native LibTorch integration lives under
`src/interop/torch/`. [Python bindings](../docs/development/python-bindings.md)

Cellerator owns logical geometry, numerical operations, projections, and
local execution. The pinned CellShard package in `packages/CellShard` builds
independently and can consume Cellerator modules. The older charter records an
earlier combined-build arrangement. [Current CellShard handoff](../docs/development/cellshard-server-handoff.md) · [Historical JBC charter](https://github.com/tumlinso/Cellerator/blob/3559d0fe18401b76e6f674e185c42fbaf554b6f9/docs/JBC/CE_JBC_B03_PRIVILEGED_COMPONENT_CHARTER.md)

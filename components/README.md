# Cellerator components

The [biological knowledge component](knowledge/) binds reference identities
and source-backed regulatory and complex relationships to a model's
ordered features. The prepared bindings can guide model construction
before training.

Preprocessing and RNA velocity are [scientific examples](../examples/README.md).
They use native views and caller-owned storage. Reusable reductions, transforms,
and relation operations live with their numerical owners. Acquiring a backed
H5AD or Zarr selection uses a separately enabled provider.
[Component ownership](../docs/development/component-ownership.md) · [Native matrix I/O](../docs/development/io.md)

The optional Torch adapters use the same numerical contracts. Python modules
live under `python/cellerator/torch/` with compiled entry points under
`python/bindings/torch/`. Native LibTorch integration lives under
`src/interop/torch/`. [Python bindings](../docs/development/python-bindings.md)

Cellerator owns logical geometry, numerical operations, projections, and
local execution. The pinned CellShard package in `packages/CellShard` builds
independently and can consume Cellerator modules. The older charter records an
earlier combined-build arrangement. [Current CellShard handoff](../docs/development/cellshard-server-handoff.md) · [Historical JBC charter](https://github.com/tumlinso/Cellerator/blob/3559d0fe18401b76e6f674e185c42fbaf554b6f9/docs/JBC/CE_JBC_B03_PRIVILEGED_COMPONENT_CHARTER.md)

# Cellerator component ownership

Use the owner target for each component your application calls. Single-cell
examples compose native operations with explicit scientific choices.
AnnData++ owns its file and array interfaces, while the Cellerator adapter
delivers backed selections into native buffers.
[Single-cell workflows](single-cell-methods.md) · [Native I/O](io.md)

## Native module hierarchy

| Import or interface | Source owner | Target |
| --- | --- | --- |
| `import cellerator;` | Primary module and its tensor partition | `Cellerator::cellerator` |
| Compressed, COO and block-masked tensor headers | `include/Cellerator/tensor` | `Cellerator::tensor` |
| `import cellerator.knowledge.annotation;` | `components/knowledge/annotation` | `Cellerator::knowledge_annotation` |
| `import cellerator.knowledge.perturbation;` | `components/knowledge/perturbation` | `Cellerator::knowledge_perturbation` |
| Generated biological catalog | `components/knowledge/perturbation` | `Cellerator::knowledge_catalog` |
| `import cellerator.tokenizers;` | `components/tokenization` | `Cellerator::tokenization` |
| `import cellerator.io;` | `components/io` | `Cellerator::io` |
| `import cellerator.io.anndata;` | `components/io/anndata` | `Cellerator::io` |
| `import cellerator.io.rds;` | `components/io/rds` | `Cellerator::io` |
| `import cellerator.nn;` | `components/nn` | `Cellerator::nn` |
| Host count reductions, feature statistics and transforms | `src/ops/reduction` and `src/ops/matrix` | `Cellerator::cpu_numerics` |
| Routed CUDA search headers | `components/neighbors` | `Cellerator::neighbors` |
| `import anndatapp;` | `packages/anndatapp` | `anndatapp::anndatapp` |

For module builds, select `COMPONENTS module` and the optional components your
application imports. The primary module re-exports `:tensor`. Focused headers
expose the same tensor declarations without a named-module dependency.
Component build definitions serve in-tree and installed consumers. Keep
cross-component calls on declared public interfaces and link their owners.
See the [developer reference](../developer_reference.qmd).

## Supported substrate surfaces

Tensor encodings, biological identity and order, borrowed memory, numerical
operations and derivatives, reusable preparation, and execution lifetimes
have shared native owners. Put acquisition, file formats, and tokenizer or
framework integration with their component. Generic binary16 conversion
is independently buildable as `CelleratorBinary16` with target
`Cellerator::binary16`. Knowledge annotation owns reference identities.
Perturbation owns source evidence and the bindings that prepare supported
structure on ordered model axes. A tokenizer uses reference identities
to assign model-local token indices.
[Contributor routing](routing.md) · [Biological knowledge](../../components/knowledge/)

The pinned `packages/` submodules have their own repositories and build
configurations. CellShard's standalone CPU CLI can consume compiled
Cellerator modules from a separate build. See the [CellShard handoff](cellshard-server-handoff.md).

## Retained inactive source

The configure diagnostic names retired options. Use the corresponding
component for new work. See the [retirement definitions](../../cmake/CelleratorRetiredComponents.cmake).

| Former entry | Maintained route or preserved source |
| --- | --- |
| `CELLERATOR_ENABLE_CELLSHARD`, `CELLERATOR_CELLSHARD_SOURCE_DIR`, and installed CellShard component requests | Build the pinned CellShard package independently. The old `include/Cellerator/interop/cellshard` source is excluded from native and SDK header installs. |
| Installed `preprocess` and `velocity` components | Use installed numerical operations or build the scientific recipes from source. [Single-cell workflows](single-cell-methods.md) |
| `CELLERATOR_VELOCITY_BUILD_TESTS`, `src/ops/velocity`, and the old `tests/velocity` suite | Use the CPU reference example and its tests. The Velocity++ integration remains historical. |
| Former `annotation` and `knowledge` packages | Request `knowledge_annotation` or `knowledge_perturbation`. Request `knowledge_catalog` when using a generated catalog. [Biological knowledge](../../components/knowledge/) |
| `CELLERATOR_BUILD_TORCH_EXAMPLES` | See the preserved [CellShard and LibTorch workloads](../history/interop/torch-examples/README.md) and [current binding guide](python-bindings.md). |
| Former `src/preprocess` duplicate | Use the host operations and preprocessing examples. [Duplicate-source retirement record](../../planning/archive/docs/development/preprocess/development.md) |
| Former `cellerator.adapters.anndata` | Use standalone AnnData++ or native `cellerator.io.anndata`. See the [AnnData buffer guide](anndata.md). |

The original tracked CCell methods and umbrella remain in the CCell archive.
The former AnnData++ and Velocity quarantine retains its recorded source
identity. See the [CCell archive branch](https://github.com/tumlinso/CCell/tree/codex/cellerator-native)
and [quarantine snapshot](https://github.com/tumlinso/Cellerator/tree/d7414e7f830fcd25cac585399a0535b72e75ff01/quarantine).

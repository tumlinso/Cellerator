# Cellerator contributor routing

| Change | Owning source | Entry point or reference |
| --- | --- | --- |
| Learned representations, interactions, readouts and objectives | `components/nn` and the relevant numerical operations. Python composition is under `python/cellerator`. | [Native C++ modeling](../native_nn.qmd) and [neural foundation](../nn_foundation.qmd) |
| Optional state, time, histories and population mechanisms | `include/Cellerator/state`, `src/ops/process`, `src/ops/sequence` and `python/cellerator/{modeling,state,events,dynamics,execution,inference}` | [Biological modeling](../biological_framework.qmd) |
| Domain identities, postings and prepared support | `structure`, `geometry/dependency`, `geometry/discovery` and `ops/condition` | `Cellerator::support`, `Cellerator::indexing`, `Cellerator::dependency_geometry` and [regulatory gates](../framework_regulatory_gates.qmd) |
| Arithmetic, derivatives and specialized providers | `src/ops/<family>` with matching public declarations | [Operation families](../operations.qmd) and [native source layout](source-layout-cleanup.md) |
| Packing, physical views and projection maps | `geometry/packing`, `geometry/persistence`, `tensor` and `layout` | [Packed geometry images](packed_geometry_images.md), [layout and execution](../layout_execution.qmd) and [native data](../native_data.qmd) |
| Native sequence and regulatory execution | `components/sequence` and `src/execution/program/sequence` | `Cellerator::sequence` and [native sequence guide](sequence.md) |
| Candidate planning, readiness, binding and submission | `execution/{planning,preparation,program,streaming,tuning,profiling}` with `memory` and `runtime` | `Cellerator::dependency_execution`, `Cellerator::native_data_cuda` and [scheduling](../native_scheduling.qmd) |
| Reference identities and evidence-backed model structure | `components/knowledge` | `Cellerator::knowledge_annotation` and `Cellerator::knowledge_perturbation`. [Biological knowledge](../../components/knowledge/) |
| Preprocessing and RNA velocity recipes | `examples/preprocessing` and `examples/rna_velocity` | [Single-cell workflows](single-cell-methods.md) |
| Routed neighbor search | `components/neighbors` | `Cellerator::neighbors`. [Routed search](../../components/neighbors/README.md) |
| Native matrix and format I/O | `components/io` and the independent `packages/anndatapp` | `Cellerator::io`, `import cellerator.io.anndata;`, `import cellerator.io.rds;` and [native I/O](io.md) |
| CellShard archive and delivery | Independent package pinned at `packages/CellShard` | [CellShard server handoff](cellshard-server-handoff.md) |
| LibTorch and Python adapters | `src/interop/torch`, `python/bindings`, `python/cellerator/adapters` | [Python bindings](python-bindings.md) and [component ownership](component-ownership.md) |
| Compiler implementation and language tooling | Texo | [Texo source](https://github.com/tumlinso/Texo) |
| Sparse matrix multiplication reference | [Matrix operations](../../src/ops/matrix/spmm_reference.cc) | [SpMM reference checks](../../tests/math_reference/CMakeLists.txt) |
| Experiments and examples | `examples`, `tests/workloads` and `bench` | [Research and evidence](../experiments_and_history.qmd) |

A model composes numerical operations and defines biological meaning. Reusable
preparation preserves that model's support, identities and parameter
revisions when it binds a provider. Karyoplast and other model consumers
own their scientific assumptions. GlassHelix owns formal inferability
investigation. Use [scope](../../scope.md) and the [architecture](../architecture.qmd)
to decide whether work belongs in a general Cellerator operator or a
consumer's scientific model.

## Editing and claim rules

Start from a known symbol or CMake target. For example,
`Cellerator::csr_multiply` is an internal CUDA target. Trace its contributing
translation units in the matrix build file, search both its logical and
CMake target names for consumers, and check the owning build configuration
before asserting install or runtime availability. Package version, optional
build flags, native entrypoint and current callers are separate facts.
See the [matrix build](../../src/ops/matrix/CMakeLists.txt) and
[developer reference](../developer_reference.qmd).

Keep formal design, source, compiled availability, numerical correctness,
scientific validity and complete workload performance tied to their own
evidence. Before moving code, check headers, CMake, tests, consumers and
source-bound references. Preserve the original bytes of frozen reports and
give discoveries and negative results an identifiable route. Keep managed
workflow state in Project Control. See the
[repository contributor contract](../../AGENTS.md) and
[current implementation record](../current_implementation.qmd).

## Generate and validate the map

Run these local maintenance commands from the repository root when a
per-path view is needed.

```sh
python tools/maintenance/source_map/generate.py --repo .
python tools/maintenance/source_map/validate.py --repo .
python tools/maintenance/source_map/lifecycle_test.py
```

The default output is `docs/development/source_map/`. Pass the same
`--output` to both commands to keep it elsewhere. The map is a local
generated index. It records source owners, disposition, and evidence
pointers. Validation checks its captured path and content identity, shared
rules and output integrity. Tracked and non-ignored untracked inputs are
included. Ignored data are summarized by counts. The separate recovery
manifest covers actual archived bytes. Regenerate after changing rules
or sources, and classify unresolved paths according to their verified
owner. See the [generator](../../tools/maintenance/source_map/generate.py)
and [validator](../../tools/maintenance/source_map/validate.py).

## Current source migration closure

The active-source cleanup manifest records that cutover's path dispositions.
Run its closure check with the current generated map. It checks the manifest's
destinations and retirement accounting. Historic evidence continues
to reference its original revision and the docs archive records former
paths. See the [active-source manifest](../../planning/active-source-cleanup/source-migrations.json),
[historical closure](https://github.com/tumlinso/Cellerator/blob/94c534fc794fe8cc3e0434e4a50f379401ddbb3c/planning/coherence/archive-disposition.md)
and [documentation archive](../../planning/archive/docs/README.md).

```sh
python tools/maintenance/source_map/validate.py --repo . \
  --migration-manifest planning/active-source-cleanup/source-migrations.json
```

## Local fixture data

Use `CELLERATOR_DATA_ROOT` for external test and benchmark data. Its default
is `~/data/Cellerator`. Follow the
[fixture staging guide](data-fixtures.md) for the expected layout and tracked
manifests.

## Optional C++ retrieval maintenance

The optional ctxpp tool indexes translation units from
`build/ctxpp/compile_commands.json` as selected by `.ctxpp.toml`. Configure
that build with `CMAKE_EXPORT_COMPILE_COMMANDS=ON` and the flags for the
sources you need. Refresh after source paths, include roots or build flags
change. The repository sources remain authoritative for implementation.
See [ctxpp](https://github.com/tumlinso/ctxpp).

```sh
ctxpp scan
ctxpp export > .ctxpp/observer-export.json
```

Check freshness, source coverage and representative lookups before relying
on a new index. Project Control uses the export only for repositories
selected in the operator-managed `PROJECT_CONTROL_CPP_EXPORTS` configuration.
Keep repository context declarations in `.project-context.json`. See the
[retrieval qualification record](../../planning/active-source-cleanup/qualification/retrieval-qualification.json).

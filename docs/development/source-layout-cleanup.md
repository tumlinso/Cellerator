# Native source layout and cleanup

| Source home | Owns |
| --- | --- |
| `structure` | Logical identities, axes, ordering and lookup indices |
| `geometry/dependency`, `geometry/discovery`, and `geometry/packing` | Declared relationships, support discovery, and selection of row and feature groups |
| `state` | Model coordinates, gathers and gradient pullback |
| `tensor` | Numerical encodings, addressing and borrowed views |
| `layout` | Realized order, projection and the maps to recover logical order |
| `memory` | Provisioning, allocations and copies |
| `ops/<family>` | Numerical operations, derivatives and concrete providers |
| `execution/planning` | Legal candidates and measurable cost comparisons |
| `execution/preparation` and `execution/program` | Reusable binding, admission, readiness and execution |
| `execution/streaming`, `execution/tuning` and `execution/profiling` | Fetching, candidate tuning and phase measurement |
| `runtime` | Device sessions, streams, library handles and fleet primitives |
| `interop` | Adaptation to external formats and frameworks |

Keep implementations under `src/` and publish native interfaces under the
matching `include/Cellerator/` path. Keep private implementation headers with
their provider. Give each numerical operation a single CMake owner for its
implementations and supported backends. For an operation's actual callers,
use the [contributor routing guide](routing.md).

## Ordinary CSR multiplication

**View.** Offsets, indices and values already in compressed storage can be
borrowed. An index describes the physical operand order. The relation owner
keeps the original edge identities and any permutation needed to restore
the logical output and gradients. For custom block formats, tensor still
owns encodings, geometry chooses the groups, and layout realizes them in
provided storage. See the [compressed views](../../include/Cellerator/tensor/base/compressed.hh)
and [packed image bindings](packed_geometry_images.md).

**Preparation.** Check dimensions, types, layout, compatibility and
capacity at the provider boundary. The cuSPARSE provider can borrow the
same CSR arrays as the direct kernel if the operands satisfy its contract.
Explicit provisioning owns its descriptors and workspace. Stable bindings
can reuse both. Keep value-only refresh distinct from changed structure,
address, placement or order, and make those changes visible at the provider
boundary. See the [CUDA CSR provider](../../src/ops/matrix/csr_cusparse.cu).

**Execution.** The caller supplies the stream and retains storage through
its last asynchronous use. The ordinary CUDA SpMM, SpMV and vendor provider
compile under the internal `Cellerator::csr_multiply` target. Compare legal
paths at the same numeric precision and plan reuse horizon. Time setup,
reordering, transfer, value refresh, launches and result recovery wherever
the caller pays them, and record peak and retained bytes. Key persistent
evidence by declared structure, backend and policy. Keep current addresses,
readiness and timing observations tied to their actual runs. See the
[matrix build](../../src/ops/matrix/CMakeLists.txt),
[CUDA 12.9 cuSPARSE layouts](https://docs.nvidia.com/cuda/archive/12.9.1/cusparse/storage-formats.html)
and [historical planner input record](../../planning/archive/docs/history/programs/planner_inputs_record.md).

## Consolidating an operation

Trace the owning target and headers through install exports, callers, tests
and examples. Move implementation and dependent references together. Check
the affected build and tests before retiring superseded entry points. Keep
independent oracles and source-bound evidence usable. Retain measured losing
regimes alongside results that support the preferred provider.

Use caller-owned bounded storage during sizing, numerical preparation,
validation, binding and evaluation. Reserve requests within existing capacity
perform zero allocations, copies or transfers. Repeated execution within
capacity performs zero allocations or growth. Source ownership never changes
these requirements. See the [protected C++ style](../../coding_style.md).

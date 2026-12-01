# Native caller-storage API

A steady-state call starts with observations, a neighborhood, and a selected
gene order. For a small check, use one gene with spliced values `[1, 2, 3]`,
unspliced values `[2, 4, 6]`, and identity weights. A through-origin fit with
trimming disabled returns a rate ratio of 2 and zero first-order residuals.
The runnable example shows the complete sizing, preparation, result binding,
and status checks. [Steady-state example](../../../examples/rna_velocity/reference/examples/steady_state.cpp)

## Acquisition, lifetime and validation

1. Bind the spliced, unspliced, and weight matrices using `borrow_matrix`.
   The `AcquiredMatrix` descriptors borrow typed dense or compressed views.
   Prepare any file reads, gathers or conversions outside the numerical call.
   [AnnData buffer reads](../anndata.md)
2. Form an `Input` with the optional gene indices, fit-row mask, and gene mask.
   Null gene indices select every source gene. A nonnull pointer with zero count
   selects none. Repeated indices remain separate selected positions. Masks
   address the corresponding source axes. Results follow requested gene order.
3. Query `preparation_size` for index and `Entry` capacities. Supply
   `PreparationBuffers` and call `prepare` to validate the input and bind a
   borrowed `PreparedInput`. Use `validate(Input)` for a separate check.
   `prepare_unchecked` assumes valid shape, structure, and data while retaining
   capacity diagnostics. Keep the views, topology buffers, and masks alive and
   stable through use. Prepare again when the structural binding changes.

Dense strides count elements and may be signed. CSR and CSC views carry both
integer widths independently. Expression duplicates sum in their stored order
before smoothing or forming elementwise second-order products. The prepared
index records original value positions. The CPU method accepts finite binary16,
FP32, and FP64 inputs. Use `borrow_binary16` when two-byte elements hold IEEE
binary16 bits, including raw `uint16_t` buffers and AnnData++ `Float16`.

`Status` reports a code, location, and required capacity. An `ok` status
reports execution success. Result arrays separately record scientific outcomes
such as insufficient data, singularity, a constant response, or no signal.
A caller supplies the actual allocation extents and enforces nonaliasing.
[Public types and routines](../../../examples/rna_velocity/reference/src/cellerator.examples.rna_velocity.cppm)

## Neighborhood construction

Pass the weights for the intended calculation. For an adjacency input, use
`reference::neighborhood_size` and `prepare_neighborhood` to form the
positive-support, self-loop, row-normalized FP32 CSR used by the reference
example. The sizing result can be an upper bound. Provide values, columns,
offsets, and scratch. The routine reports actual entries, with each positive
source and the destination itself represented once and equally weighted.
Columns and offsets use `size_t`. Capacity errors report required capacity
before writing. [Worked graph and moment conventions](scvelo-foundation.md)

## Workspace and results

Call `workspace_size<T>` with the prepared input, method selection, block
width, and workspace budget. It reports scalar and mask capacities, bytes, and
the effective width. `bind_workspace` borrows the caller arrays and binds
moment, score, and source scratch. Each worker needs independent mutable
workspace. Fixed-width stochastic scratch is independent of total gene count
and uses a supplied per-gene diagnostic for the global selection phase.
`RunOptions::unspliced_second` requests optional second-order unspliced data.

Choose `Workspace<float>` when any input uses binary16, including mixed
storage. The code widens values on read and performs products, accumulation,
and fitting in FP32. FP32 and FP64 inputs can use either available compute
precision. Supply all parameter, mask and status arrays in `BasicFitResult<T>`
or `BasicStochasticFitResult<T>`. Array capacities count elements. Keep inputs,
topology, mutable workspace, and outputs disjoint. The checked binder verifies
supplied extents and descriptor consistency. Allocation provenance belongs
to the caller. [Sensitivity and selective precision](precision.md)

## Free routines and composition

`reference::steady_state` and `reference::stochastic` drive the stages using
caller results. Their `*_into` forms also accept explicit output arrays
with signed row strides and capacities spanning the addressed elements.
The pointer denotes the first logical row. Computation and output types
can be chosen independently as float or double. Invalid strides or
insufficient spans fail before result and velocity writes.

Use `bind_stages` to call moments, fit, scales and emission separately.
Sinks borrow the block results and consume them before workspace reuse.
Lower-level numerical functions assume valid pointers, storage, strides,
options and stage order. CPU reference calls complete synchronously.
Stochastic refinement uses deterministic initialization and gene selection.
It retains usable deterministic results when refinement fails and records the
reason. The fit mask applies to both passes, while predictions cover every
observation. [Fit and fallback equations](scvelo-foundation.md#stochastic-contract)

## Caller-scheduled blocks

Bind shared results once with `bind_stages`, then give each worker a private
workspace using `bind_worker`. Ranges address the prepared gene order.
Assign disjoint ranges within the worker capacities and join workers at the
documented boundaries.

| Method | Stage sequence |
| --- | --- |
| Steady state | Run `process_block` for each range, join, then call `finish` on the coordinator. |
| Stochastic | Run `initialize_block`, join, call `resolve_selection` once, rebind workers, run `process_block`, join, then call `finish`. |

Match the coordinator's `unspliced_second` setting across workers. Rebinding
preserves shared results. Each worker needs an independent sink context or
synchronized access to a shared sink. [Worker block tests](../../../examples/rna_velocity/reference/tests/test_blocks.cpp)

## Custom operations

`steady_state_with` and `stochastic_with` accept a C++ object or a
per-execution `RuntimeOperations` table with caller context. Replacements may
own their own intermediate layout and numerical method. A whole-run method
bypasses all stages. A fused-block method bypasses the separate per-block
operations. A stochastic initialization replacement includes global selection.
Keep intermediates required by retained stages compatible with those stages.

Callbacks declare usable output on failure and own work completion and
resource lifetimes. Preserve an independently callable `reference::` path
for tests and fallback, with the same input view, method options and ordering.
The caller chooses when to invoke it. [Replacement tests](../../../examples/rna_velocity/reference/tests/test_stochastic_customization.cpp) ·
[Validation](validation.md)

## Includes and build boundary

Build the reference with `CELLERATOR_BUILD_VELOCITY_EXAMPLE=ON`. Its
in-tree module is `cellerator.examples.rna_velocity` and the target
is `cellerator_velocity_reference`. AnnData acquisition is optional. Kinetic recovery,
Bayesian fitting, and velocity-graph construction are scientific work outside
the implemented steady-state methods. Device and AVX2 reports in the source
archive describe earlier velocity builds. [Build and run the reference](../single-cell-methods.md) ·
[Source relocation and historical segmentation](../../../planning/archive/docs/development/velocity/segmentation.md)

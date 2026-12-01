# Precision and selected originals

A small change near a trimming threshold can change the fitted gene set. Take
`Ms = [1, 2, 3, 4, 10]` and `Mu = [1, 3, 4.5, 6, 10]`, and fit through
the origin using the upper tail at the 50th percentile. The normalized cutoff
score is 0.75. The observation at the cutoff participates in the baseline fit,
giving a slope of 1.10. Raise the cutoff slightly so that observation drops out.
The slope becomes `124 / 116 ≈ 1.069`. With a minimum slope of 1.08 and a
permissive R² gate, the selection changes. This isolates a discrete fit decision
that can be sensitive even when moment values are close.
[Independent sensitivity cases](../../../examples/rna_velocity/reference/tests/test_precision.cpp)

## Sensitivity to trimming thresholds

Use `validate_sensitivity` to check the options, signed element stride, and
score scratch capacity. The `sensitivity_gene` overloads then take the existing
per-gene initialization fit and both moment columns. With trimming enabled,
supply one scratch element per row, disjoint from the input columns. The fit
mask limits trimming and regression. Prediction and residual norms cover all
rows. No scratch is required for empty inputs.

The diagnostic computes fits with expanded and contracted trimming tails. The
default cutoff perturbation is `0.5 * 2^-11 * max(1, abs(active cutoffs))`.
The report flags changes in status or selection, absolute R² change greater
than 0.05, or prediction change above 10% of the baseline residual L2 norm.
It floors the prediction-change denominator at
`32 * epsilon_compute * max(response L2, baseline prediction L2)`. These
settings can be changed by the caller. A degenerate baseline is unscoreable.
No stress fits run with trimming disabled. The report describes those stress
fits and leaves the source choice to the caller.
[Sensitivity calculation](../../../examples/rna_velocity/reference/src/detail/sensitivity.hh)

Storage and computation have separate types. Binary16 storage uses the FP32
workspace and widens values on read. FP32 and FP64 inputs can use the
applicable compute overload. Choose the output type through the output API.
[Workspace types](api.md#workspace-and-results)

## Selecting original columns

Use a caller-defined source-gene mask to request original data. Supply a
prepared-to-source gene map if needed, prepared-order status storage, and a
source and replacement callback in `Promotion`. Keep the mask and map stable
through both passes. Validate capacities, then call `initialize_promotion`
to reset statuses and the count. Duplicate source genes in different prepared
positions count as separate promotions.

1. Bind the active first-moment block in `ReferenceMoments<T>` and call
   `promote_initial` before fitting it. `replace_reference32` and
   `replace_reference64` recompute only requested moments with the prepared
   weights. A missing original keeps the baseline values and records an
   unavailable status. Unrequested positions keep their original moments.
2. For stochastic refinement, bind the active second-moment block and call
   `promote_second`. Each previously promoted gene must return the same
   original values. If its source becomes unavailable, the call returns
   `PrecisionCode::unavailable` at that prepared position. The fit must
   use a consistent source choice for both passes.

Each `OriginalColumn` borrows acquired spliced and unspliced column pointers
at the first logical observation. The structures store signed **byte**
strides, including zero for a repeated value. The typed `original_column`
helper accepts element strides. The entire addressed stride extent must
fit `ptrdiff_t`. Spliced and unspliced data can independently use FP32 or FP64.
Match the prepared cell order, normalization, and units. The provider handles
sparse materialization or duplicate reduction and keeps the columns valid
through the replacement call. Custom replacements own their workspace.
[Promotion interfaces](../../../examples/rna_velocity/reference/src/cellerator.examples.rna_velocity.cppm)

On a callback failure, earlier positions remain written and the current
position can be partially written. Treat the block status as part of its
result. Replace and refit a block only after choosing the intended originals.
The selective-precision example shows the callback sequence.
[Selective-precision example](../../../examples/rna_velocity/reference/examples/selective_precision.cpp) ·
[Earlier precision evidence](validation.md#historical-source-bound-qualification)

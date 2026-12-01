# Preprocessing reference recipes and buffer contracts

The preprocessing examples use `import cellerator.example.preprocessing;`
with typed Cellerator views. For independent axis and group reductions or
feature moments, use the [host count statistics header](../../../include/Cellerator/ops/reduction/count_statistics.hh)
and link `Cellerator::cpu_numerics`.

Choose a checked entry point when establishing a buffer or numerical contract.
`QcStatus` reports the failure code, its location, and any required capacity.
Trusted entry points require validated shapes, data, strides, alignment,
sparse structure, capacity, and aliasing. The standard numerical reference
uses supplied storage for sizing, validation, preparation, and execution.
[Module interface](../../../examples/preprocessing/src/cellerator.example.preprocessing.cppm)

Capacity and shape checks run before numerical writes when determinable at
entry. A later data-dependent failure can leave outputs and scratch partly
modified. Check the returned status before using results. A failed staged
HVG accumulation invalidates the moments for subsequent merging or scoring.
Clear them and replay after correcting the input.

## Views, arithmetic, and transformations {#normalization-and-transformations}

Dense matrices can use signed element strides. Sparse matrices use canonical
CSR or CSC with independently typed minor indices and major offsets. Stored
zeros contribute the same numerical values as implicit zeros. Materialize an
arbitrary gather before numerical traversal and retain its owner. Sparse
destinations use the source's orientation, indices, and offsets. Checked
transforms validate internal destination overlap and the applicable
source/destination overlap rules. Use the trusted option only when those
preconditions and the value contract are established. [Backed buffer reads](../anndata.md)

| Operation | Contract |
| --- | --- |
| `normalization_factors`, `normalize_into`, `apply_normalization` | Given finite nonnegative counts, scale each nonzero row to a target using its eligible total. The automatic target is the median of positive eligible row totals. An all-zero matrix gives target one, and zero-total rows remain zero. Optional feature exclusion removes a feature from size-factor calculation when it exceeds the chosen fraction of any row's original total. Report row factors, the included-feature mask, and applied target in caller storage. Applying a zero factor leaves the corresponding row unchanged. |
| `log1p_into` | Use natural `log1p` or the supplied base. The transform preserves sparse structure. |
| `scale_into`, `apply_scale` | Estimate feature means and sample standard deviations, optionally over selected rows. Center, scale, and clip as requested. Without centering, implicit zero values can remain implicit. Centering shifts them by the feature mean and requires a dense destination. Respect the operation's separate rules for estimation and application rows. |

Count summaries accept integer input and return unsigned 64-bit detection
counts and FP64 numerical summaries. Floating transforms write FP32 or FP64.
Reductions use FP64. Prepare any necessary conversion and output storage
explicitly. `NormalizationOptions::trusted` also bypasses the per-value
finite/nonnegative scan when the caller already guarantees that contract.

## Quality control, filtering, and statistics

QC computes per-cell and per-feature totals and detected counts, feature means
and dropout, optional logarithmic summaries, named feature-group totals and
percentages, and optional top-feature percentages. QC count data must be finite
and nonnegative. Results keep the source axis order.

Filtering intersects the supplied minimum and maximum bounds on count totals
and detection. The returned mask is aligned to the input axis and can drive
a subsequent selection. Feature statistics return per-feature means and
sample variances over the observation mask. An empty selection produces NaNs.
One observation has zero sample variance by the reference convention.
For staged calculations, initialize partials explicitly and merge them in the
caller's chosen order. [QC interface](../../../examples/preprocessing/src/qc.cppm)

## Highly variable features

Seurat and Cell Ranger score dispersion within mean-expression bins and apply
cutoffs or top-score selection. Seurat reverses the declared input log transform
before calculating counts. Cell Ranger computes dispersion directly on supplied
values. A single-batch top-score rule includes all ties at its cutoff, so the
result can contain more features than requested. In the batched path, order
candidates by selected-batch count, then normalized dispersion, then original
feature order. Output arrays remain in original feature order and include
selected-batch counts and the intersection when requested.

For a larger input, clear caller-owned batch-major moments, accumulate row ranges,
merge worker-local moments, and score the merged result. Each worker owns its
mutable scratch and outputs. Score scratch is a transient byte buffer aligned
for `size_t` and `double`. Keep input, output, and scratch regions disjoint for
the duration of scoring. Combined calls use the same calculation for a single
invocation. [HVG interface](../../../examples/preprocessing/src/hvg.cppm)

The numerical tests cover dense, strided, CSR, and CSC traversal and include
empty inputs, masks, excluded features, and tie ordering. The original
Scanpy 1.11.5 comparison and timing results identify their earlier sources
and tolerance rules. [Native tests](../../../examples/preprocessing/tests/) ·
[Historical qualification](../../../planning/archive/docs/development/preprocess/validation.md)

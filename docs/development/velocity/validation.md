# Validate RNA velocity implementations

## Establish the scientific contract

1. **Match the method.** Record source versions, cell and gene order, expression
   scaling and units, graph preparation, moment equations, fit masks, and
   requested outputs. Record trimming, intercept and slope limits, selection
   gates, fallback, and numerical diagnostics. For kinetic comparisons,
   also pin the objective, time convention, and latent assignments.
2. **Check the calculation independently.** Use hand-computable moments and
   analytic fits, then compare with the pinned scVelo method on representative
   inputs. Cover empty selections, degenerate fits, and cases on either side
   of a threshold. Run the reference directly when testing a replacement.
3. **Measure complete cost.** Match inputs, method, and outputs. Include
   preparation, conversion, allocation, backing reads, and transfer wherever
   the comparison pays them. Record peak memory, numerical scratch, prepared
   storage, retained result sizes, and allocation counts separately.
   [General performance guidance](../../performance_validation.qmd)

## Independent correctness evidence

Compare first moments, raw and corrected second moments, fitted parameters,
residual scales and objective, and requested velocity or residual fields.
Check statuses and gene selections independently of array tolerances.
Require selection agreement away from declared cutoff margins. A mismatch
near a cutoff needs the underlying score, decision margin, and downstream
effect. Use analytic fallback checks when an upstream estimator is undefined.
Include signed-stride, dense, CSR and CSC traversal and logical duplicate
handling. Exercise real backed selection separately from numerical-buffer
tests. [Moment conventions](scvelo-foundation.md) ·
[Current build and focused checks](../single-cell-methods.md#server-validation)

## Reference and custom implementations

Keep the same graph, requested outputs, and fit options when evaluating
a substitution. A blocked, fused, or otherwise rearranged implementation can
change rounding without changing the method. Declare numerical tolerances
before evaluating it. A revised estimator, objective or latent-time rule
requires a scientific comparison appropriate to its own claim.
[Custom operation contracts](api.md#custom-operations)

Record input storage, computation, accumulation, and output types separately.
A same-input backend comparison estimates numerical error after storage
conversion. A comparison with original columns estimates the effect of that
conversion and any compute difference. Run both when evaluating selective
precision. Report branch decisions, nonfinite classifications and original
data availability. [Sensitivity and promotion](precision.md)

## Efficiency evidence

Freeze source, binary, input, seed, thread count, and hardware identities.
Use paired runs and include both workspace scaling and output retention
when reporting a memory result. Compare resident GPU time separately from
transfer, launch, and end-to-end cost. Follow the repository's GPU execution
rules for any device runs. [Repository work contract](../../../AGENTS.md#hardware-and-algorithm-choice)

## Source-bound results {#historical-source-bound-qualification}

The recorded Milestone 2 stochastic comparison used raw-moment
`atol=1e-6, rtol=1e-5`, well-conditioned slope and scale
`atol=1e-5, rtol=1e-4`, gene-scale-adjusted intercept and residual gates,
and a `1e-4` normalized objective limit. Use these as the terms of that
comparison. The receipt documents a narrow source-initialization intercept
exception and retains the strict diagnostic result.
[Stochastic numerical comparison](../../../examples/rna_velocity/reference/tests/results/milestone-2.json) ·
[Independent solver review](../../../examples/rna_velocity/reference/tests/results/milestone-2-solver-review.json)

In three paired fresh-process runs of the recorded stochastic workload
(4,096 cells, 2,048 genes, about 32 neighbors per cell, FP32 expression at 1%
density), median preparation-inclusive incremental peak memory was
690,081,792 bytes for scVelo and 18,214,912 bytes for native streaming.
Both computed velocities and second-order residuals for the same 2,048
refined genes. Cold load through output consumption took a median 2.278 s
and 1.966 s, respectively, with overlapping sample ranges. Normalization,
neighbor discovery, interpreter startup, and imports were outside the timed
comparison. [Stochastic memory and runtime receipt](../../../examples/rna_velocity/reference/benchmarks/results/milestone-2.json)

The earlier Milestone 3 campaign compared scalar, AVX2 and CUDA on matched
stored data, with per-type tolerances and per-gene scaling. The strict source
diagnostic retained an FP32 R² miss of approximately 0.000211 against
an absolute limit of 0.0002. That report and the separate promotion study
also retain source rounding, original-column choice, and measured cost.
The device and package results apply to the earlier source and toolchain
identified by their receipts. Current velocity provides the portable CPU
reference. [Precision matrix](../../../examples/rna_velocity/reference/tests/results/precision-errors.json) ·
[Selective-precision study](../../../examples/rna_velocity/reference/tests/results/selective-precision.json) ·
[Device and package receipt](../../../examples/rna_velocity/reference/tests/results/milestone-3.json)

## Earlier validation details

The full dated guide preserves milestone commands, exact gates, source
exceptions, previous package checks and allocation-instrumentation limits.
Use the focused build guide for the currently supported command path.
[Archived validation guide](../../../planning/archive/docs/development/velocity/validation.md) ·
[Native checks](../single-cell-methods.md#server-validation)

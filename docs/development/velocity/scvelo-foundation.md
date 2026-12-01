# Neighborhood moments and velocity fits

For one gene, take spliced values `S = [2, 4, 8]` and unspliced values
`U = [1, 5, 3]` in the same cell order. Suppose the first cell has a positive
edge of weight 6 to the second cell and no other positive edges. In the
nonrecursive scVelo neighborhood recipe, convert positive entries to ones, set
the diagonal to one, and normalize each row. The first row becomes
`W₀ = [1/2, 1/2, 0]`. Multiplication by `W₀` now averages the first cell and
its neighbor. The original weight 6 has served to determine support. Optional
recursive neighborhoods change this construction.
[scVelo graph preparation](https://github.com/theislab/scvelo/blob/f63c0e70596ced2f1bee8cf07e8ab66037cf86b2/scvelo/preprocessing/neighbors.py#L462) ·
[Cellerator neighborhood preparation](api.md#neighborhood-construction)

## Mathematical objects and distinctions

Use cells as rows in `S` and `U`. Let `W` have destination cells as rows and
source cells as columns. Preserve observation order, selected genes,
normalization, and units. Products inside `W(…)` are elementwise, so smoothing
a product and multiplying two smoothed values are separate calculations.

| Quantity | Expression | First cell |
| --- | --- | --- |
| Means | `Ms = W S`, `Mu = W U` | 3, 3 |
| Raw second and cross moments | `Mss = W(S*S)`, `Mus = W(S*U)`, `Muu = W(U*U)` | 10, 11, 13 |
| Centered moments | `Mss - Ms*Ms`, `Mus - Ms*Mu`, `Muu - Mu*Mu` | 1, 2, 4 |
| scVelo helper with `adjusted=True` | `2*Mss - Ms`, `2*Mus - Mu` | 17, 19 |
| Stochastic fit inputs | `A = 2*Mss - Ms`, `B = 2*Mus + Mu` | 17, 25 |

The centered identities assume normalized weights. Subtracting two large
similar values can lose a small variance, even in FP64. A centered numerical
oracle can detect that loss. The scVelo helper and stochastic fit use
different signs on `Mu` and have different interpretations from the centered
moments. Request `Muu` only if the downstream calculation uses it.
[scVelo moments](https://github.com/theislab/scvelo/blob/f63c0e70596ced2f1bee8cf07e8ab66037cf86b2/scvelo/preprocessing/moments.py#L111) ·
[Stochastic fit](https://github.com/theislab/scvelo/blob/f63c0e70596ced2f1bee8cf07e8ab66037cf86b2/scvelo/tools/velocity.py#L119) ·
[FP64 evidence](../fp64.md)

## Steady-state and kinetic fits

For each gene, the deterministic steady-state fit estimates an effective rate
ratio `r` in `Mu ≈ a + r*Ms` and evaluates velocity as `Mu - r*Ms - a`.
Through the origin, the unweighted slope is `sum(Ms*Mu) / sum(Ms*Ms)`.
When using more options, specify which cells determine the fit, how percentiles
are selected, whether intercepts or slope bounds apply, and how diagnostics
determine selected genes. The upstream trimming score combines values after
gene-wise normalization of each moment input. The effective rate ratio alone
does not determine an independent degradation rate.
[scVelo deterministic fit](https://github.com/theislab/scvelo/blob/f63c0e70596ced2f1bee8cf07e8ab66037cf86b2/scvelo/tools/velocity.py#L62) ·
[Trimming implementation](https://github.com/theislab/scvelo/blob/f63c0e70596ced2f1bee8cf07e8ab66037cf86b2/scvelo/core/_linear_models.py#L59)

The kinetic model instead uses `du/dt = alpha - beta*u` and
`ds/dt = beta*u - gamma*s`. Fitting that model requires a time convention,
abundance scaling, initialization, latent assignments, and a transition
between induction and repression. Positive distinct rates admit closed-form
evolution within a constant-rate phase. Special limits at zero or equal rates
need their own numerical checks. The loss, likelihood, and fitted derivative
answer different questions. A directed velocity graph is a further operation.
It compares velocities to expression displacements along candidate edges.
Specify any centering, transforms, recursion, and probability conversion
separately from the moments weights. The current native method provides the
steady-state fits described here.
[Upstream trajectory equations](https://github.com/theislab/scvelo/blob/f63c0e70596ced2f1bee8cf07e8ab66037cf86b2/scvelo/core/_models.py#L100) ·
[Velocity graph](https://github.com/theislab/scvelo/blob/f63c0e70596ced2f1bee8cf07e8ab66037cf86b2/scvelo/tools/velocity_graph.py#L215)

## Stochastic contract {#stochastic-contract}

Initialize each gene using the deterministic fit. Estimate the first residual
scale `sigma1` from that fit. Estimate `sigma2` from an untrimmed regression
of `B` on `A`. With included fit rows, the final generalized least-squares
fit minimizes `sum((r1/sigma1)^2 + (r2/sigma2)^2)` with

```text
r1 = Mu - r*Ms - offset
r2 = B - r*A - offset2
```

In this objective, percentile exclusions zero the first-order observations
and retain their intercept design row. The second-order observations stay
unchanged. Initial intercept options apply to the initial regressions.
Enabled final intercepts are unconstrained, and an active slope bound triggers
refitting those intercepts at the bounded slope. The optional second-order
output uses the centered expression
`(B - 2*Ms*Mu) - r*(A - 2*Ms*Ms) + 2*offset*Ms - offset2`.

Cellerator applies the fit-row mask to deterministic initialization,
percentile selection, both scale estimates, and the joint fit. Predictions
cover every observation. The default refines deterministically selected genes
and keeps the initial results when none qualify. Enable refit-all explicitly
to recover the upstream fallback, while preserving any explicit gene filter.
If rows are insufficient, scales vanish or become nonfinite, or the joint
fit is singular, keep a usable deterministic estimate and report the reason.
An invalid initial estimate retains its invalid status.
[Reference implementation](../../../examples/rna_velocity/reference/src/detail/scientific.hh) ·
[Upstream generalized least squares](https://github.com/theislab/scvelo/blob/f63c0e70596ced2f1bee8cf07e8ab66037cf86b2/scvelo/tools/optimization.py#L123)

## Concrete memory opportunities

A dense field for `N` cells and `G` genes at `b` bytes per value takes
`b*N*G` bytes. A gene block of width `B` bounds the numerical moment
workspace by `N*B` values per field. That bound sits alongside input,
prepared indices, per-gene results, and retained outputs. Sparse expression
can still produce dense smoothed fields. A sink can consume each requested
block before reuse. Preserve declared rounding, ordering, and output
semantics when comparing fused or blocked versions.

The composed native moments example supplies a separate graph apply and
elementwise primitives. It illustrates which storage can be reused while
leaving neighborhood construction and the estimator explicit. For sparse
expression, coalesce duplicates in each logical source value before forming
its product. At a repeated `S` coordinate, the square is `(a + b)^2`.
Graph edges retain their declared additive behavior when applying supplied
weights. [Native moments workload](../../../examples/rna_velocity/native-neighborhood-moments.md) ·
[Native validation](validation.md)

## Reference and substitution contracts

Keep the reference directly callable, including its nested operations.
A replacement graph apply, moments routine, or fit must declare which
intermediates it consumes and produces, including order, representation,
workspace, and status. Compare substitutions under the same scientific
method. A new objective, approximation, or kinetic estimator needs a
comparison appropriate to that variant.
[Caller-storage stages](api.md#custom-operations) ·
[Source audit and earlier measurements](../../../planning/archive/docs/development/velocity/scvelo-foundation.md)

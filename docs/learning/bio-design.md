---
title: "One shared relation across cells"
---

Suppose an experiment observes the same genes or anchored modules in two
contexts. A model can learn one set of possible influences and give each
cell its own activities at the sending and receiving features. That saves
per-cell relation storage and gives a specific hypothesis about which changes
the model can express. A two-by-two example exposes the hypothesis.

## The shared law

Each declared edge $e$ has a source $i(e)$, target $j(e)$, and shared
trainable weight $w_e$. For cell $b$, let $x_{bi}$ be a source value,
$s_{bi}$ its source activity, and $a_{bj}$ a target activity. Then

$$
q_{bi}=s_{bi}x_{bi},\qquad
v_{bj}=\sum_{e:j(e)=j}w_e q_{b,i(e)},\qquad
y_{bj}=a_{bj}v_{bj}.
$$

The effective relation is $W_b=\operatorname{diag}(a_b) W
\operatorname{diag}(s_b)$, where $W$ sums weights of edges with the same
endpoints. Keep repeated edges distinct when they have distinct parameter
identities. Values and activities can change across evaluations while the
prepared support remains valid.

Ignoring indexes and workspace, FP32 edge values cost $4|E|$ bytes
for one shared relation. Its activities cost $4B(n+m)$ bytes for $B$
cells, $n$ sources and $m$ targets. A route that materializes all
effective edge values also writes $4B|E|$ bytes for those values.
This accounting excludes optimizer state, activations and the work of
producing activities.

## Backward

For output cotangent $\lambda_b$, use $u_b=a_b\odot\lambda_b$,
where $\odot$ denotes elementwise multiplication. The vector–Jacobian
product follows the original logical identities.

$$
\begin{aligned}
\bar{x}_b &= s_b\odot(W^\mathsf{T}u_b), \\
\bar{s}_b &= x_b\odot(W^\mathsf{T}u_b), \\
\bar{a}_b &= \lambda_b\odot v_b, \\
\bar{w}_e &= \sum_b u_{b,j(e)}q_{b,i(e)}.
\end{aligned}
$$

An edge shared across cells receives a contribution from each cell. Repeated
edges with the same endpoints still receive gradients in their own slots.
For example, two repeated edges receive the same local gradient in this law,
while their parameters remain separately addressable. Even a forward product
that evaluates to zero can leave another one of these gradients nonzero.
A learned activity generator receives $\bar{s}_b$ or $\bar{a}_b$ through
the usual chain rule.

## A restriction that can fail

Take the two effective relations

$$
W_1=\begin{pmatrix}1&1\\1&1\end{pmatrix},\qquad
W_2=\begin{pmatrix}1&1\\1&2\end{pmatrix}.
$$

Every nonzero two-by-two block of a fixed $W$ with nonzero row and
column scaling factors retains the ratio

$$
\frac{(W_b)_{11}(W_b)_{22}}{(W_b)_{12}(W_b)_{21}}.
$$

The numerator and denominator contain each row and column scaling factor
once, so the factors cancel. The two examples have ratios $1$ and $2$.
No choice of two-sided activities around a single shared $W$ represents
both. An experiment that can distinguish these two responses can test this
specific restriction. More expressive models can use context-dependent
edge values, several shared relations, or explicit joint interactions.

A biological interpretation also depends on the coordinate system, assay
and objective. A model can use ATAC-informed activities when those data are
available to the declared experiment. Activities trained on RNA can serve
as learned predictors of context, with their correspondence to measured
chromatin an independent empirical question. Scaling ambiguities among
the shared weights and activities can leave the factors underdetermined.
[Scientific questions and identifiability](../architecture.qmd#scientific-questions-and-identifiability)

## Complete-cost comparison

The historical lifecycle benchmark compared the same law in a prepared
Cellerator relation and a Torch expression that materialized per-cell edge
values in forward. Both used the same declared support, inputs, activities,
shared coefficients, mean-square loss and Adam settings. It checked outputs,
gradients and one update before timing. The shared-batch fixture saved
iteration time and cost more to prepare. The small counter-regime favored
the Torch materialized path for both setup and iteration. The recorded
measurements include input and target transfer, loss, backward and optimizer
publication. Native reserved bytes were unavailable to the Torch allocation
counters, and checkpoint rebuild was outside this comparison.
[Lifecycle benchmark](https://github.com/tumlinso/Cellerator/blob/main/bench/learning/shared_support_lifecycle.py) · [Archived qualification](https://github.com/tumlinso/Cellerator/blob/main/planning/archive/docs/learning/bio-evidence/README.md)

For a new efficiency claim, compare with a conventional implementation of
the same factorized law, including its transpose and sampled weight
gradient. A comparison against independently trainable weights per cell
would instead test another model family. A predictive or causal claim needs
its own experiment and an appropriately expressive baseline.
[Performance and validation](../performance_validation.qmd)

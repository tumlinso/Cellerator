---
title: "Joint discovery of modular supports and cellular flow"
---

Estimating a cell’s dynamics requires deciding which inputs drive a response,
which outputs share a mechanism, and which variables change the strength of
that mechanism. The proposed method tests small changes to those dependency
sets and refits the affected laws jointly. Its first test is a constructed
system where the correct answer depends on how the trajectories were observed.
The proposal dates to 16 November 2026 and has no implementation or measured
results. Cellerator is the proposed home for reusable discovery and fitting.
CCell defines the atlas question, observation assumptions, and adequacy tests.
[CCell’s compact-flow formulation](https://github.com/tumlinso/CCell/blob/62438b8b1b76b798009745a6d7c8a66370d3b859/docs/research/compact-flow-methods.md) ·
[Atlas direction](https://github.com/tumlinso/CCell/blob/62438b8b1b76b798009745a6d7c8a66370d3b859/docs/research/atlas-quality-direction.md) ·
[Assessment methods](https://github.com/tumlinso/CCell/blob/62438b8b1b76b798009745a6d7c8a66370d3b859/docs/research/atlas-quality-methods.md)

## A first experiment that could reject the design

Hide this law from the fitting procedures. Generate independent trajectories
with known forcing $u$ and an explicit model of how states are measured.

$$
\dot a=-\alpha a,\qquad
\dot b=-\beta b+\gamma q(z)a,\qquad
\dot z=-\lambda(z-u).
$$

Here $a$ participates in a mechanism that contributes to $\dot b$. The variable
$z$ modulates that contribution. Use a nonconstant $q$ and a nonzero $\gamma$.
With variation in $a$ at overlapping values of $z$, a change in the slope of
the response to $a$ distinguishes the conditioned law from an additive
effect of $z$. In a confounded arm choose $z(0)=a(0)$ and force
$u(t)=(1-\alpha/\lambda)a(t)$ so that $z(t)=a(t)$. An additive law
$v(z)=\gamma zq(z)$ then has the same response along the observed paths.
Make that additive function representable by the comparison family. A
method that confidently identifies a conditioning role in both arms fails
this challenge. Inspect the rank of the retained and candidate weak columns
under each experiment. A narrow observed domain can leave distinct laws
observationally equivalent.

Give the same discovery data, observation assumptions, arity, and search
budget to shared-support weak regression, differentiable group-sparse fitting,
and the proposed residual search. Choose the weak test functions and budgets
before the final challenge. Split whole trajectories or biological units.
Report held-out dynamical error at matching horizons, coverage of the
challenge domain, false and missed support where truth is defined, and search
and training cost. Where laws are observationally equivalent, score their
responses and whether the method reports the ambiguity.

Include a centered product whose individual inputs have no marginal signal
under balanced independent sampling. A search that screens only singleton
effects can discard both inputs. Test calibrated Poisson observations, then
incorrect exposure and overdispersion as separate misspecification controls.
Include an unobserved condition with and without informative history, a rare
regime, and a stable technical artifact. For a model that blends local laws,
check for a spurious equilibrium where the local drifts cancel. A method
should report which interactions it searched and which operating regimes it
can support.

## What is learned

One starting family has a baseline $d$ and possibly overlapping mechanisms.

$$
f(x,c)=d(x,c)+\sum_m B_m\,a_m(x_{C_m},c)
         \sum_k w_{mk}(z_m)\,\phi_{mk}(x_{P_m};\theta_{mk}).
$$

$P_m$ names participant inputs. Nonzero rows of $B_m$ determine which outputs
the mechanism contributes to. $C_m$ supplies the inputs to the activity
function $a_m$. The normalized $w_{mk}$ blend local approximations inside a
mechanism. The mechanism may have multiple outputs and may share participants
with other mechanisms. Fix scale and sign conventions for the factors and charge
complexity in gates, latent state, observation calibration and local regions as
well as coefficients. An otherwise compact flow can rely on an expensive
context model. [Cellular geometry](../cellular_geometry.qmd)

## A concrete learning loop

1. Reserve independent discovery, calibration and final challenge units. Define
   the admissible state and observation model. Linked trajectories admit weak
   constraints along each path. Independently sampled population snapshots
   require their own population-level observation and evolution assumptions.
2. Fit a small baseline and initial mechanisms. With support fixed, alternate
   state or context inference with joint fitting of coefficients and gates.
   Keep uncertainty or posterior moments when nonlinear features require them.
3. Generate a bounded batch of candidate participants, outputs, conditioning
   inputs or regions. Draw on residual patterns, known relations and a fixed
   budget of diverse joint candidates. Score a jointly initialized interaction
   when a product initialized at zero would give all its factors zero gradient.
4. Refit with each serious addition. Compare additive context, coefficient
   modulation, context shared across outputs, local regions and alternative
   observation explanations. Try removing or merging whole mechanisms and
   refitting. Choose among these fits on the calibration units.
5. Freeze the fit and evaluate the final challenge once. Check absolute adequacy,
   rare-regime performance and transfer. Report equivalent explanations where
   the data leave them open. Specimen-level resampling measures stability under
   the specified procedure and can reproduce a stable assay artifact.

## Conditional residual pursuit

Let $b=A\theta+r$ be the weighted least-squares fit to weak dynamical
constraints with fixed state, features, and weights. Take $W$ positive
definite on the retained evidence rows. For a proposed block $Z$, let
$Z_\perp=(I-P_A^W)Z$, where $P_A^W$ is the $W$-orthogonal projection onto
the column span of $A$. With unpenalized active coefficients and a ridge
penalty $\mu\lVert\beta\rVert^2$ on the new block, $\mu>0$, the reduction
in the minimized objective $\lVert b-A\theta-Z\beta\rVert_W^2+
\mu\lVert\beta\rVert^2$ is

$$
s_Z = (Z_\perp^\mathsf{T}Wr)^\mathsf{T}
      (Z_\perp^\mathsf{T}WZ_\perp+\mu I)^{-1}
      (Z_\perp^\mathsf{T}Wr).
$$

Eliminating the active coefficients gives a small solve in the proposed block.
A diagonal or specimen-block covariance model allows streaming residual and
Gram products. Maintain an active-design factorization and generate candidate
blocks on demand. Use residual sketches to propose shared output support, then
check candidates using direct scores and independent transfer. Dense covariance,
state refits, or different penalties change the solve. Treat a score under
frozen assumptions as a way to rank proposals. Restricted arity, bounded search
and adequate excitation are part of the cost and coverage claims.

## Discovering conditioning variables

For a current mechanism $\phi_m(x_P)$, compare the existing model, a model
with an additive term $v(z)$, and a model that also includes
$q(z)\phi_m(x_P)$. Project the new block against the retained design and the
additive basis for $z$ before scoring it. This tests what modulation explains
after the additive effect has been fitted. Report its advantage over the
additive model on independent units with enough variation in $x_P$ at comparable
values of $z$.

Start with a small linear or spline basis. Where several outputs need similar
residual context, compare a shared latent condition with assay effects and
additional local laws. Include the cost of inferring that condition. The
declared activity law controls what execution may omit. A sigmoid is positive
for finite real arguments. Omitting its small contributions approximates the
sigmoid law. A model can explicitly define a thresholded law and the
derivatives or estimators used for that law. A
smooth gate with compact support can certify zero contribution and the
derivatives covered by its contract over its inactive region. Biological absence
requires separate evidence. [Regulatory gates](../framework_regulatory_gates.qmd)

## Preventing nonlinear observation noise from becoming structure

Weak integration reduces the need to estimate derivatives at individual
measurements. Nonlinear features still require an observation model. For
$Y_j\mid x_j\sim\operatorname{Poisson}(s x_j)$ with known or independently
calibrated exposure $s>0$, the falling factorial $(Y_j)_p$ gives

$$
\mathbb{E}[(Y_j)_p/s^p\mid x_j]=x_j^p.
$$

Thus $Y(Y-1)/s^2$ estimates $x^2$, whereas $Y^2/s^2$ has an additional
measurement term. Conditional independence across channels gives mixed moments
through products of corrected factors. For a Gram entry involving two powers
of the same state, use the combined degree. Estimating $x^4$ from $(Y)_4/s^4$
differs from squaring the estimated $x^2$. Cross-products with the response
also need the joint observation model.

Corrected sample Gram matrices can be indefinite. Specify the estimating
equations, their uncertainty, and their solver before using any projection
score on corrected statistics. Incorrect exposure, overdispersion and correlated
capture change the moments. For nonlinear gates with uncertain states, use
posterior integration or test a stated approximation. Computing a gate at
the posterior mean generally differs from averaging the gate itself.

## Serious alternative: differentiable structured sparsity

Fit coefficients and group-sparse selectors jointly over a moderate
overcomplete support. This can explore combinations a greedy search misses.
Price dormant evaluations, surrogate derivatives and gate regularization.
Refit and revalidate if discretizing selectors changes the computation.
Residual pursuit limits repeated evaluation to smaller blocks and depends on the
coverage of its proposals. The same fixtures should establish where each
approach works. Weak regression, hard-concrete selectors and separate regime
discovery supply established comparisons.
[Weak SINDy](https://arxiv.org/abs/2005.04339) ·
[Learning sparse neural networks through L0 regularization](https://arxiv.org/abs/1712.01312) ·
[Hybrid-SINDy](https://arxiv.org/abs/1808.03251)

## Source and design evidence

Cellerator has bounded proposal generation, staged support publication, and a
declared biased dormant derivative sampler. These can inform an implementation
of the proposed search. A retained structure can preserve occurrence maps
across compatible fits. A changed gate, inferred state, observation
calibration, or data split may invalidate the actual design statistics. Price
statistic construction, retuning, and invalidation alongside the solves.
[Proposal generator](https://github.com/tumlinso/Cellerator/blob/d04b9d94acbf6f73eab958af8a49db4cc32380c4/include/Cellerator/geometry/discovery/proposal_discovery.hh) ·
[Support lifecycle](https://github.com/tumlinso/Cellerator/blob/d04b9d94acbf6f73eab958af8a49db4cc32380c4/include/Cellerator/geometry/dependency/adaptive_support.hh) ·
[Derivative sampler](https://github.com/tumlinso/Cellerator/blob/d04b9d94acbf6f73eab958af8a49db4cc32380c4/include/Cellerator/ops/condition/derivative_sampling.hh)

The earlier design brief draws on KDA revision
`277c79b8cdd1d13c34a0dfd132b8bb504bcb5afc` and KernelBender revision
`2e19a747a3be2abfb12243db809a3e85ae8b5d42` for selective refinement and
reuse of sufficient statistics. [Original proposal at the previous published revision](https://github.com/tumlinso/Cellerator/blob/d04b9d94acbf6f73eab958af8a49db4cc32380c4/docs/research/learning-modular-flow.md) ·
[Original research brief at the previous published revision](https://github.com/tumlinso/Cellerator/blob/d04b9d94acbf6f73eab958af8a49db4cc32380c4/docs/research/ccell/draft.md)

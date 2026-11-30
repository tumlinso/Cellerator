# Conditional computation across cells

Can a shared model learn cellular behavior that also makes its future
computation cheaper? A differentiated cell might retain a small accessible
set, express overlapping mechanisms with its neighbors, and share a long
history with its daughters. Those properties could reduce scoring, arithmetic,
communication and storage together. A transient stimulus could instead open
many programs at once, scatter work into small batches, or overload one expert.
The [worked chapter](../../docs/biological_framework.qmd) follows one event
through the pieces Cellerator already has.

In Karyoplast, the shared “genome” means one trainable parameter set. The
model chooses its state variables, law, observations and objectives. Cellerator
is the proposed home for reusable model components, state and history
representations, derivatives, grouping, placement and residency. A population
application such as Cytoplast supplies the world's causal rules, deployment
limits and scheduling objectives. Its original charter also assigns it numerical
execution. Implementing the reusable layer once would let other cell models use it.
[Cellerator scope](../../scope.md#what-belongs-here) ·
[Karyoplast definitions](https://github.com/tumlinso/Karyoplast/blob/d5c5b8ac22f3ec6b4d992810bb9cc871aace9b6e/README.md) ·
[Cytoplast charter](https://github.com/tumlinso/Cytoplast/blob/f8495678f663fca70eb0195f16589d4cab724ea8/README.md)

## Which work can a model omit?

| Question | Existing foothold and proposed extension |
|---|---|
| Can inherited accessibility limit learned scoring? | A fork can share accessibility bits until the first write. Reverse postings identify candidate interactions and a CUDA gate compacts supplied occurrences. The ordinary learned expert bank still requests a logit for every expert. Score just the permitted candidates, specify their normalization, and give uncertain biological priors an explicit route to discover additional connections. Measure the always-active regulator as part of the cost. [Regulatory gates](../../docs/framework_regulatory_gates.qmd) · [Expert router](../../python/cellerator/adapters/torch.py) |
| What can be compiled across cells? | Store stable participants, their roles, the inputs that decide eligibility, and inverse mappings once. A learned interactor can read several overlapping participants jointly. The sequence executor already reuses a coordinate-to-element map while regulatory weights change. A trainable TF–element–gene law would also need a contract for state-dependent effects and backward. Publishing newly learned edges changes the support. [Joint law](../../docs/factorized_interactions.qmd) · [Prepared sequence operation](../../include/Cellerator/execution/program/sequence/README.md) |
| When can a cell sleep? | An identity-addressed trace evolves exactly between impulses under its exponential law. Updates touch selected entities, while storage spans all entities and channels. A predictive wake time must also admit earlier external messages, requested observations and endogenous transitions. A model can interpret `YIELD`, `FORK` or `DIE` as explicit effects. Suspending execution alone supplies no evolution law. [Trace implementation](../../include/Cellerator/ops/sequence/event_memory.hh) · [Timed population effects](../../python/cellerator/execution/population.py) |
| Which history is worth reading or sharing? | Ordered occurrence indexes can select recent events by identity and time. Feeding retrieved events directly to attention would avoid constructing all pairs. An unrestricted discovery path must define its attention weights and cost. Sharing ancestral history or KV segments requires identical causal inputs, positions, masks, conditioning, stochastic choices and parameter versions for the reused prefix. A shared prefix in training must receive the sum of descendant gradients. Checkpoint-and-delta reconstruction must replay event order and random state. [Event learning](../../docs/sparse_support_foundation.qmd) · [Current branch semantics](../../python/cellerator/events/trajectory.py) |
| Can sparse observations yield a cheaper likelihood? | For fully observed Poisson counts, the log likelihood adds count-dependent corrections on nonzeros and subtracts the sum of **all** predicted rates. For rates `lambda[c,g] = scale[c] * rate[g]` on a fully observed rectangle, the latter is the product of two sums. A general predictor or irregular observation mask can still require evaluating each observed rate. Preserve the baseline gradient and the distinction between measured zeros and missing entries. This is a proposed numerical operation. |

## From selected work to a population workload

A biological communication relationship can be directional. A scheduler could
exploit traffic along those links while preserving the model's recipients,
message times and individual outputs. Placement must price both moving an
activation to a resident expert and moving the exact weight revision to the
cell. A demand predictor can prefetch a likely expert. A miss must still run
the model's actual selection. Continuous batching, hot replicas and asynchronous
transport must respect readiness and the separate lifetimes of cell state,
execution weights, gradients and optimizer state. FrameShift's durable
logical resume supplies only part of a numerical checkpoint.
[Native scheduling](../../docs/native_scheduling.qmd) ·
[Dispatch and transfer](../../docs/distributed_execution.qmd) ·
[FrameShift qualification](https://github.com/tumlinso/FrameShift/blob/659ce1e2e618d96f8f46f69dd67bdc8ff691ef5e/docs/implementation-status.md)

GPU candidates include packing ragged rows by expert, quantizing a shared
input once for compatible experts, evaluating packed weights directly, using
indexed KV rows and grouped-query attention, or sharing Gated DeltaNet chunk
work across compatible value channels. Recurrent state retention, graph
capture, specialization and the choice of SIMT or Tensor Cores depend on
actual shapes, reuse and precision. The Cellerator dispatch plan currently
originates on the host, and grouped linear calls cuBLAS per nonempty segment.
Strata's Q2_0 inference experiment has its own evidence and numerical scope.
[CUDA operations](../../docs/framework_cuda.qmd) ·
[Strata expert experiment](https://github.com/tumlinso/Strata/blob/751bf2354a646ccb6016a6617107b4e8db5def9a/docs/EXPERTDEC.md)

## What would distinguish correlated savings?

1. Compare exhaustive and indexed evaluation of **the same declared model**.
   Fix observations, causal order, parameters, routing and random choices.
   Compare labeled outputs, state transitions and requested gradients,
   including derivative-only work, repeated uses and ties.
2. Replay those selections with equal capacity and deployment constraints.
   Withhold or shuffle lineage and locality hints among independently ready
   cells. Record scored candidates, used participant values, batch sizes,
   bytes transferred, waits, peak storage and time through backward. Price
   discovery, preparation, invalidation and replay over the real reuse interval.
3. When a proposed restriction changes the model itself, test held-out
   predictive quality separately. Include rare cell states and transitions
   where an inherited working set ceases to be useful. A reduction in the
   number of active edges alone establishes neither accuracy nor speed.
   [Evidence and comparison design](../../docs/performance_validation.qmd)

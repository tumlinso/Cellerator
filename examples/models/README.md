# `models`

The [Karyoplast submodule](Karyoplast/) holds the research design for a learned
model of cellular development in which many cells share one set of parameters.

## Developmental time from expression

How much does a supplied cell–cell graph improve prediction of observed
developmental time from sparse expression? The two native CUDA variants share
one modeling question and the same sparse expression inputs.

- The [expression baseline](developmental_time/developmentalTime.hh) takes
  Blocked-ELL or sliced-ELL cell-by-gene batches and learns one scalar time per
  cell with a Huber loss. The Blocked-ELL stem supports Tensor Core-capable
  sparse matrix multiplication.
- The [graph-conditioned variant](developmental_time_trajectory/developmentalTimeTrajectory.hh)
  additionally accepts directed edges in batch row order, with optional weights.
  It aggregates hidden features over the supplied graph and adds smoothness and
  directed-order penalties to the supervised objective.

Supply expression with the same feature order across batches and a time label
aligned to every training or evaluation row. Use a consistent time scale for
the labels, Huber threshold, and directed-order margin. The inference entry
points return one prediction in input row order. For a held-out comparison,
evaluate both variants on the same biological holdout and construct graph
directions from information available at inference. Interpret the score as
prediction of the supplied label, and assess lineage or developmental mechanism
with independent evidence.

The [expression](../../tests/developmental_time_runtime_test.cu) and
[graph-conditioned](../../tests/developmental_time_trajectory_runtime_test.cu)
regressions exercise train, evaluate, and infer with constructed data. Build the
`developmentalTimeRuntimeTest` and `developmentalTimeTrajectoryRuntimeTest`
targets in a CUDA build. A held-out comparison on biological data remains open.

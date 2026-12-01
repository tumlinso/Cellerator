# Trajectory assembly regression

The workload takes records with supplied times and feature vectors. It plans
future time windows on the host, scores candidate edges on the GPU, and prunes
and assembles the resulting graph into a principal tree and a supernode DAG.

`trajectoryCompileTest` checks the interface. `trajectoryRuntimeTest` uses six
constructed records to check the fork, root paths, collapsed chains, and time
slabs. Reusable graph operations live under
[`ops/relation/graph`](../../../include/Cellerator/ops/relation/graph).
The workload headers retain their installed `Cellerator/examples/trajectory/`
paths.

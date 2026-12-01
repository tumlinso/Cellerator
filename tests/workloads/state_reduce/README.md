# Sparse state reduction regression

This CUDA workload encodes Blocked-ELL or sliced-ELL expression into a compact
embedding and reconstructs expression with a factorized decoder. Its loss
weights zero and nonzero entries separately and can encourage graph-linked
rows to embed near each other.

`stateReduceRuntimeTest` exercises CUDA training and inference on a constructed
two-state batch. The model header retains its installed
`Cellerator/examples/models/state_reduce/stateReduce.hh` path.

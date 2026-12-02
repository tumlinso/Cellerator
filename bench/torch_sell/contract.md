# SELL multiplication and packet residency

The workload uses a fixed, rank-two SELL input and a trainable dense
weight. Both operands have the same FP16 or FP32 scalar type. Forward computes
`A @ W` in logical row order. The weight derivative computes `A.T @ dY`.
Both reductions accumulate in FP32. Every stored entry contributes, including
duplicate coordinates. The padding code contributes nothing.

The prepared packet owns the numerical values that a later backward pass can
read. A CUDA reader leases a device range only while work using those bytes is
outstanding. Reusing the range can therefore overlap with other transfers and
preserve the value of a retained tensor. The native operation takes a prepared
matrix view, dense strides, caller-supplied output and the consumer stream.

The independent reference sums stored entries into a dense matrix before
multiplication. Qualification covers empty and reordered rows, both index
widths, FP16 and FP32, strided dense inputs, concurrent readers and delayed
backward after arena reuse. Compare CUDA output and gradients to this reference
at the precision of the operands. A synchronous CPU wrapper probe is evidence
for dispatch coverage only.

Measure resident dispatch against the same native operation and compare bounded
streaming with serial SELL and correctly prefetched Torch CSR. Report first-use
preparation, stream wait, host and GPU timings, retained bytes, and the number of
overlapping bytes. Allocate a single idle GPU per foreground run. The two paths
must preserve numerical results before comparing timings.

The kernel workflow used the KDA agent entrypoint at revision `277c79b`,
KernelBender's lifetime guidance at `2e19a747`, KernelWiki at `542ed702`,
and the host CUDA skill's Torch and Volta guides. The [qualification
record](README.md) lists the measured workload and conditions.

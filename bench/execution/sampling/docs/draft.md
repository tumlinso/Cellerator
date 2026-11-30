# Progressive atlas block sampling pilot

Use one declared panel of exonic counts. Normalize each cell by its full exon
library size, apply log1p with a fixed scale of 10,000, and divide by log1p of
that same scale. The panel coordinates lie in [0, 1]. A query assigns known
nonnegative weights to blocks and distributes each block's mass equally among
its cells. Regional and focal queries use independently frozen supports and
weights. The first pass tests this blockwise constant family.

Compare a full-support scalar FP64 reference, progressive sampling without
replacement, and changed-weight replay with exact block summaries from prior
progressive reads. Preserve the full-support reference and the sample trace.
The tuner sees the permitted block bounds and sampled data. Evaluate actual
error against the saved reference after each decision. Use a joint 95% bound
over the declared checkpoints and panel coordinates, with 0.02 RMS and 0.05
sentinel thresholds. If the bound does not reach the target, show the work and
the error at the budget or at full support.

Start with synthetic adversarial and structured data, the embryo 6 smoke
fixture, and at most two further exon RDS files. Measure compressed input and
decoded bytes, index construction and validation, summary builds and reads,
and elapsed time. Include an unchanged-read-budget control when comparing
changed-weight replays. Keep the reference out of the summary cache. Use the
CPU for the independent scalar oracle and qualify optional CUDA block folds on
both devices when host access is available. GPU measurements cover the
declared operation and include transfers when reporting end-to-end time.

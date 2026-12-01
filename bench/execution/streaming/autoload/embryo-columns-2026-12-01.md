# Compact spool columns on embryo 25, 2026-12-01

Per-part U16 columns reduced the size of the matched files by **33%**.
The same-handle requests returned U32 feature ordinals and spent
**26–28% less time inside Dataset.read** on this workload, including
native widening. The full shuffled pass, including the reduction and
hashing, improved by 10–12%.

## Files and logical results

The original exon and intron RDS files are under
`/mnt/block/embryo/velocity/embryo_exon_intron_rds`. We requested the
first 32,768 cells per assay in 64 batches of 1,024 cells. The logical
passes checked 64,073,703 stored entries against the independent R
oracle. Returned caches always held FP16 values, U32 feature ordinals
and U64 relative offsets. Every measured cached window had zero
original gzip decode.

The physical accounting matches every part by source, first row, row
count, entries and padded slots. In each layout, 1,020 files cover the
prefix. The final intron part extends 32 rows past it, yielding
64,107,275 stored entries across the covering files. Sizes below are
OS file sizes in decimal MB. They include the part envelopes.

| Fixed layout | Physical slots | Wide files, MB | Compact files, MB | Saved |
| --- | ---: | ---: | ---: | ---: |
| CSR | 64,107,275 | 385.601 | 257.386 | 33.25% |
| Sliced-ELL, 16-row slices, 256-row sort windows | 82,437,424 | 496.172 | 331.297 | 33.23% |

Every compact part selected U16. Per-part bases ranged from 0 to 31,
with 1,019 nonzero bases in each layout. The reduction in file bytes
matched two bytes per stored column slot. Wide on the current wheel
matched the previous wheel's part sizes exactly. The benchmark also
checks the automatic fallback against the returned ordinals. With
65,537 possible features, a synthetic span of 65,535 compacted in
CSR and fell back to U32 in Sliced-ELL, which reserves one code for
padding. Both layouts used U32 at span 65,536. [Row-address study](embryo-row-indices.md)

## Read and build times

Each current-wheel number is the median of two serial runs. We reversed
layout order, column-policy order within each layout, and manifest vs
original-path reopen order on the second rotation. Compare wide and
compact within the current wheel
`a095f0405752483b9b18d3fbef6b073c49d1b5d33be581356d42d8c300e0957e`.
The four previous-wheel cases from
`0c5a322d08f141f12acedde1d5290015bfe1313ca1f45d7019e0f2a9f26ce951`
are preserved in the raw results.

| Fixed layout and columns | Same-handle wall, s | Request-only sum, s | Request p95, ms | Primed manifest wall / request-only, s |
| --- | ---: | ---: | ---: | ---: |
| CSR U32 | 1.699 | 0.643 | 11.8 | 1.609 / 0.588 |
| CSR base + U16 | 1.534 | 0.475 | 9.2 | 1.501 / 0.437 |
| Sliced-ELL U32 | 1.869 | 0.819 | 15.0 | 1.768 / 0.750 |
| Sliced-ELL base + U16 | 1.637 | 0.587 | 10.9 | 1.549 / 0.529 |

The same handle replay starts after both assays have prefix coverage.
Background work still has a tail to build. Request-only stops when the
public API returns the arrays, so it includes native widening. Wall
also charges a NumPy FP64 reduction and per-window oracle hashing. The
primed manifest excludes opening and the first pass used to prepare that
handle. Original-path reopen setup took 89–93 ms across these groups.
Open plus pass on that route improved from 1.753 to 1.589 s for CSR and
from 1.912 to 1.692 s for Sliced-ELL.

| Fixed layout and columns | First raw batch, s | Forward pass wall, s | Launch through prefix coverage, s |
| --- | ---: | ---: | ---: |
| CSR U32 | 2.258 | 5.531 | 22.304 |
| CSR base + U16 | 2.260 | 5.468 | 21.857 |
| Sliced-ELL U32 | 2.281 | 5.522 | 23.248 |
| Sliced-ELL base + U16 | 2.255 | 5.378 | 22.100 |

The first request reads 1,024 cells from the original RDS before the
cache can serve the range. The forward pass begins after the initial
input probes and overlaps verification and packing. Launch through
coverage includes this pass and the remaining wait for the spool. It
charges work necessary to make the prefix available to the user. It
does not quantify total build time for the rest of the two assays.

Runs used Xeon E5-2698 v4 cores 28–35, four native workers, 512 MiB of
managed workspace and a 4 GiB cache quota, with caches under `/tmp`.
The host page cache followed ordinary activity. The two rotations
establish a scoped CPU comparison of this prefix and batch schedule.
[Harness](embryo.py) · [R oracle](embryo_oracle.py) · [Raw measurements](embryo-columns-2026-12-01.json.gz)

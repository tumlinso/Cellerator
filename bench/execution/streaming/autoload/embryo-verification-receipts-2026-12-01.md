# Verification receipts on embryo 25, 2026-12-01

On an already-used live handle, verification receipts made the
repeated workloads **3.5–4.5× faster**. A previously unseen read on
a restored handle still cost about as much as before. Both wheels
read the same number of whole part payloads and returned the same
FP16 values, U32 ordinals and U64 logical offsets.

## Setup and first restored request

The harness reuses the compact-gene embryo 25 CSR and sorted
Sliced-ELL caches from the [live-read benchmark](embryo-live-reads-2026-12-01.md).
It opens the original RDS paths and waits for the restored quotas
to become quiescent. Each workload takes eight first-call samples
from eight independently restored handles. Each first-call timer
starts after the handle becomes ready and stops as the arrays return.
The host page cache is already warm. Opening the live handle and
waiting for readiness took around 102–114 ms at the medians across
the cases. That setup is outside the timings below.

Before used wheel SHA-256
`2fd4ca64a16509974df9539a747eee46516b7915b8184957299a625d80b02f90`.
After used wheel SHA-256
`aa8b37279cfb8445caeedc01d1599bbed5d070ef932715cdcd280a3d29ae8244`.
Runs were pinned to Xeon E5-2698 v4 cores 28–35, with four native
workers and 512 MiB of managed workspace per handle. The after run
reversed workload and initial layout order.

| First request after restore | CSR before / after, ms | SELL before / after, ms |
| --- | ---: | ---: |
| One cell, beginning the hot workload | 0.494 / 0.479 | 0.634 / 0.631 |
| Same single cell, beginning the scattered workload | 0.478 / 0.485 | 0.622 / 0.633 |
| 1,024 cells, beginning the sequential scan | 5.376 / 5.439 | 6.656 / 6.854 |
| 1,024 cells, beginning the shuffled scan | 6.473 / 6.528 | 8.256 / 8.270 |

These are medians. The same range's first read used 15 read syscalls
for one cell, 171 for the first sequential window and 210 for the
first shuffled window on both wheels, including the process counter
sampling calls.

A separate instrumented smoke used newly published parts from small
MEX fixtures. The first live read after the publisher completed took
one payload read, zero digest calls and one structural validation for
both fixed CSR and fixed Sliced-ELL. The writer had seeded verification
for those files in the live handle.

## Repeated reads within the receipt lifetime

For each layout and workload the harness keeps one restored handle
open, verifies two full passes against ordered slices of the R
reference, and measures eight complete passes. This checks both
first accesses and already-used payloads. Every timed cohort finishes
within 7.2 seconds of its first request, inside the 60-second
verification interval. These times cover native authentication and
decode as applicable, array allocation, and the complete public API
return. Hashing stays outside the timed passes.

| Fixed layout and workload | Before call p50 / p95, µs | After call p50 / p95, µs | Before / after total median, ms |
| --- | ---: | ---: | ---: |
| CSR hot singles | 397 / 494 | 86 / 96 | 52.30 / 12.67 |
| CSR scattered singles | 393 / 464 | 98 / 140 | 51.83 / 15.02 |
| CSR sequential scan | 6,507 / 7,672 | 1,469 / 1,716 | 414.22 / 94.82 |
| CSR shuffled scan | 6,703 / 7,976 | 1,520 / 2,070 | 425.50 / 98.26 |
| SELL hot singles | 509 / 608 | 104 / 113 | 67.55 / 14.85 |
| SELL scattered singles | 529 / 658 | 110 / 124 | 68.99 / 15.44 |
| SELL sequential scan | 8,283 / 9,771 | 1,850 / 2,095 | 529.20 / 119.45 |
| SELL shuffled scan | 8,324 / 10,097 | 1,953 / 2,408 | 537.89 / 126.51 |

The hot and scattered workloads each make 128 whole-part visits.
The scan traverses 1,033 part occurrences over 64 requests.
Native counters report the same logical payload byte totals on both wheels.
On the repeated paths, Linux process counters measured fewer read
syscalls and less read traffic from framing and metadata.

| Repeated workload | Read syscalls before / after | CSR process read MB before / after | SELL process read MB before / after |
| --- | ---: | ---: | ---: |
| Hot singles | 1,666 / 386 | 34.884 / 32.743 | 44.653 / 42.513 |
| Scattered singles | 1,666 / 383 | 34.493 / 32.353 | 43.830 / 41.690 |
| Sequential or shuffled scan | 13,431 / 1,062 | 277.990 / 260.702 | 352.850 / 335.562 |

Every reported sample read zero storage-device bytes. The kernel
process read bytes in the table are `rchar`. The catalog's logical
payload bytes are identical before and after. The two count different
parts of the work. The per-request trace, total wall scatter and
setup times are in the raw results.

[Harness](embryo_receipts.py) · [Raw measurements](embryo-verification-receipts-2026-12-01.json.gz)

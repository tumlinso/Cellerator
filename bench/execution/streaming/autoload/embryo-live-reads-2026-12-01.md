# Live cached reads on embryo 25, 2026-12-01

A scattered one-cell read took **0.43 ms for CSR** and **0.54 ms
for sorted Sliced-ELL** at the median. The loader read and verified
a whole part to return each cell. Delivering the same 128
nearby cells as 16 contiguous windows was **5.7× faster**.
Grouping scattered cells through the collection API saved 8% of
wall time while reading the same part payloads.

The [stage profile](embryo-live-stages-2026-12-01.md) measures where
those requests spent their time and cross-checks the checksum cost
against sampled CPU cycles.

## What ran

The retained caches cover the first 32,768 cells per assay from the
original embryo 25 exon and intron RDS files. Each cache stores
compact gene indices and wide row metadata. The fixed SELL variant
uses 16-row slices and 256-row sort windows. The benchmark reopens
each original input collection once and waits for its cache quota to
leave the handle quiescent. It keeps both handles open through eight
rotations of the workloads. Layout order alternates and each workload
appears once at each position. The CPU runs used Xeon E5-2698 v4 cores
28–35, four native workers and 512 MiB of managed workspace per handle.
The installed wheel SHA-256 was
`2fd4ca64a16509974df9539a747eee46516b7915b8184957299a625d80b02f90`.

Opening the original paths took 101 ms for CSR and 100 ms for SELL.
The handles were quiescent after 142 and 131 ms, respectively. All
timed requests use those same handles. Before timing, the script
matches complete 1,024-cell windows against the independent R
reference and checks every workload's slices and order against those
arrays. This includes repeated rows and the exact list passed to
the grouped API. The timed requests return FP16 values, U32 feature
ordinals and U64 offsets with source verification. The timer excludes
hashing and covers a full return into host arrays.

## Latency

Call p50 and p95 pool the requests from the eight rotations. Total
p50 summarizes full workload wall time across rotations, with p95
and minimum showing the scatter. With eight repeats the nearest-rank
total p95 is the observed maximum. Grouped calls carry more rows per
call. Their whole workload time is the comparable number.

| Workload | CSR call p50 / p95, µs | SELL call p50 / p95, µs | CSR total p50 / p95 [min], ms | SELL total p50 / p95 [min], ms |
| --- | ---: | ---: | ---: | ---: |
| 128 scattered singles | 425 / 520 | 537 / 649 | 56.20 / 59.81 [54.16] | 70.31 / 74.01 [67.50] |
| Same scattered cells, four grouped calls | 12,829 / 14,253 | 16,210 / 18,086 | 51.79 / 56.22 [50.14] | 64.62 / 70.16 [63.38] |
| Eight hot singles repeated 16 times | 403 / 491 | 508 / 605 | 53.66 / 57.34 [52.33] | 67.32 / 71.64 [65.45] |
| Four hot eight-cell windows repeated 16 times | 583 / 851 | 670 / 1,167 | 35.14 / 39.22 [34.62] | 44.55 / 47.98 [43.57] |
| 128 nearby cells as singles | 404 / 505 | 501 / 626 | 52.45 / 55.21 [52.05] | 63.99 / 68.60 [63.40] |
| Same nearby cells as 16 eight-cell windows | 511 / 852 | 609 / 1,077 | 9.26 / 9.77 [8.96] | 11.23 / 12.22 [11.09] |
| Sequential 1,024-cell windows | 6,822 / 8,820 | 8,567 / 11,047 | 443.55 / 466.80 [433.71] | 556.62 / 599.63 [540.13] |
| Same 1,024-cell windows shuffled | 6,923 / 9,260 | 8,616 / 11,082 | 452.29 / 477.49 [440.72] | 569.29 / 590.36 [548.83] |

## Part traffic and returned bytes

The harness walks the actual intersecting part ranges in the live
inventory. It checks read counts and payload bytes against the native
counters on every direct call. Payload MB are decimal and include
the checked contents of each visited part. A repeated visit counts
again. Output MB sum the returned arrays, including one terminal
offset per reply. The ratios divide checked payload bytes by those
output bytes. For grouped `read_cells` the harness calculates payload
from the ordered runs and the same inventory. Its public result
reports array and verification information.

| Workload | Entries per full workload | Part visits / distinct parts | Output MB | CSR payload MB / ratio | SELL payload MB / ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 scattered singles | 129,087 | 128 / 126 | 0.777 | 32.351 / 41.7× | 41.688 / 53.7× |
| Same scattered cells, four grouped calls | 129,087 | 128 / 126 | 0.776 | 32.351 / 41.7× | 41.688 / 53.8× |
| Eight hot singles repeated 16 times | 152,192 | 128 / 8 | 0.915 | 32.741 / 35.8× | 42.510 / 46.4× |
| Four hot eight-cell windows repeated 16 times | 472,064 | 96 / 6 | 2.837 | 21.905 / 7.7× | 28.173 / 9.9× |
| 128 nearby cells as singles | 126,487 | 128 / 23 | 0.761 | 32.218 / 42.3× | 40.350 / 53.0× |
| Same nearby cells as 16 eight-cell windows | 126,487 | 23 / 23 | 0.760 | 5.761 / 7.6× | 7.286 / 9.6× |
| Sequential or shuffled 1,024-cell windows | 64,073,703 | 1,033 / 1,020 | 384.967 | 260.702 / 0.68× | 335.562 / 0.87× |

All 128 workload repeats reported zero storage-device read bytes in
`/proc/self/io`. The process read counters still recorded 34.49 MB
CSR and 43.83 MB SELL on scattered singles. Both the scalar and grouped
scattered workloads took 1,666 read syscalls per repeat, with
`rchar` matching within one byte for each layout. Nearby coalescing
reduced the same count from 1,666 to 301. Sequential and shuffled scans
each used 13,431 read syscalls and recorded 277.99 or 352.85 MB of
`rchar` for CSR or SELL. The raw record includes file-stat sums and
the process I/O deltas. The storage and payload counters measure
different work even though the OS already has the pages.

Run [embryo_live.py](embryo_live.py) with the retained [row-format benchmark](embryo-row-formats-2026-12-01.md)
output as `--row-run`, the [R extraction](embryo_oracle.py) as `--oracle`,
and an `--output` path. `--emit-workloads` writes the exact request
plans for a separate profiler. [Raw measurements](embryo-live-reads-2026-12-01.json.gz)

## Interactive reads while the spool is growing

A separate run started a fresh four-worker handle for each fixed layout on
cores 10–17. Once the first 1,024 cells of both assays were cached and
verified, each of 24 visits paused for 125 ms and then read one cell,
expanded to 16 adjacent cells and repeated both calls. Queries alternated
between assays. Each result matched a slice of a window checked against the
independent R hashes. Below, p95 is the nearest-rank value across the 24
visits. Times cover the public read call, including decoded output allocation.

| Cached request | CSR median / p95, ms | Sorted Sliced-ELL median / p95, ms |
| --- | ---: | ---: |
| Single cell after the pause | 1.26 / 1.61 | 1.46 / 1.98 |
| Expand to 16 cells | 1.18 / 2.13 | 1.47 / 2.89 |
| Revisit the single cell | 1.10 / 1.44 | 1.40 / 1.85 |
| Revisit all 16 cells | 1.12 / 2.05 | 1.44 / 2.78 |

During those visits the CSR handle published another 12,672 assay rows
and the Sliced-ELL handle another 12,160. Both handles remained live with
unfinished source ranges. A single cell still cost one whole part on
every visit, including the repeat. Its median payload was 221,188 bytes
for CSR and 297,928 for Sliced-ELL. The ready foreground ranges incurred
zero source gzip decode. This is one fresh session per layout and a
different part population from the quiescent-prefix study.
[Harness](embryo_live_tail.py) · [Raw calls](embryo-live-tail-2026-12-01.json.gz)

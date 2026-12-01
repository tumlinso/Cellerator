# Local row addresses in the embryo 25 spool

This study projects field sizes from the original wide-row format.
The [I/O guide](../../../../docs/development/io.md) documents the subsequent
opt-in encodings for the row maps and logical entry prefix.

The two assays have 136,743 cells each. The 1,020 measured parts that
cover the first 32,768 cells per assay hold 65,568 rows and 64,107,275
stored entries. The final intron part extends 32 cells beyond the
requested prefix. The maxima per part were 128 rows, 87,023 stored entries
and 118,272 padded Sliced-ELL slots. CSR and 16-row Sliced-ELL with
256-row sorting windows used the same cell boundaries. These parts
total 385,600,674 bytes for CSR and 496,171,680 for Sliced-ELL. The
model reconstructs both byte totals from their layouts and confirms
the cell offsets against the saved RDS sidecars.

## Row positions and entry offsets

The part header already supplies the source cell origin, `rows.first`.
In CSR, a cell's position within the part identifies its row. There is
no row ID to store alongside each gene.
The Sliced-ELL forward and inverse maps currently store two 32-bit
part-relative row positions per cell. Reducing both fields to 16 bits
saves `2 maps × 2 bytes × 65,568 rows = 262,272 bytes` with these part
boundaries. For larger parts, sorting within bounded windows permits a
local row position for each map entry. At position `i` use the containing
window's first position `floor(i/window_rows) * window_rows` as its
origin and store the distance to the mapped position. Both directions
use the same origin because a row can move only within its window.
The writer would record the window size so an independent reader can
derive the same origin. A 256-cell window needs just one byte per
position, even if the complete pack has millions of cells. If sorting
is disabled, both maps are the identity and could be implicit. A row
start in physical slice `s` is already derivable as
`min(s * slice_rows, rows.count)`, including the terminal row, so the
explicit slice row starts can be reconstructed when binding a consumer
that expects the array. [Row order](../../../../include/Cellerator/layout/sliced_ell_pack.hh)

The CSR prefix and Sliced-ELL logical prefix count stored entries.
They need their own width choice. Keep the existing part and read its
prefix as short where its total fits, or use a wider prefix. For a
further reduction, make a group begin every 32 logical rows. If
`P` is the current part-relative prefix, store `P[32*g]` once for group
`g`, then recover an interior start with
`P[32*g] + uint16_delta`. Group zero's base is zero. At each subsequent
group boundary the base itself is the requested start. Store only
the interior deltas actually present in a partial final group, and
recover the terminal `P[rows.count]` from the part's entry count.
For `r` rows and `g = ceil(r/32)` groups this takes
`4*(g-1) + 2*(r-g)` bytes when the bases fit in 32 bits and the
interior deltas fit in 16 bits. A group can span over 65,535 entries
including its last row because the next group begins from a new base.
If any stored delta exceeds 65,535, a practical fallback is a wider
part-relative prefix. [Current prefix lookup](../../../../components/io/native/pack.cc)

A Sliced-ELL slot start counts padding as well as true entries. The
same approach can use a base every two slices and encode the
intervening start relative to it. One observed part needed a wider
slot start with this spacing. Current files include all starts
explicitly. [Sliced-ELL binding layout](../../../../include/Cellerator/tensor/base/sliced_ell_binding.cuh)

| Field | Current bytes | Projected bytes with existing part boundaries |
| --- | ---: | ---: |
| Logical entry prefix in either layout | 532,704 | 183,344 with a per-part 16/32-bit choice |
| Logical entry prefix in either layout | 532,704 | 131,154 with 32-row groups |
| Both Sliced-ELL row maps | 524,544 | 262,272 with 16-bit window-relative positions |
| Both Sliced-ELL row maps | 524,544 | 131,136 with 8-bit positions in the measured 256-cell sort windows |
| Sliced-ELL slice row starts | 20,472 | 0 with implicit regular starts |
| Sliced-ELL padded-slot starts | 16,392 | 8,218 with two-slice groups and one wide fallback |

These are field-size projections. Across every possible 32-row group
origin in the full assays, including beyond the measured prefix, the
maximum distance to the last interior row start is 47,505 entries in
exon and 53,285 in intron. Both fit. The projected 131 KB in the
measured parts is 52 KB smaller than selecting
16 or 32 bits for the whole part. The implicit slice-row starts and
two-slice slot groups remain projections. All of these choices can be
made inside the existing packs.

## Native replay

The implementation added the 32-row entry-prefix groups and window-local
row maps as experimental options. Its 256-row sort windows use a byte
per map entry. Each setting wrote 1,020 matching parts with compact
gene indices throughout. CSR entry-prefix encoding saved 401,550
actual file bytes. In Sliced-ELL, row maps saved 393,408 bytes,
entry prefixes saved 401,550 bytes, and both saved 794,958 bytes.

The native benchmark selected 48 evenly spaced parts per assay from
the persisted spool. It verified that the two sources, part boundaries,
layouts, entry counts, gene bases and padded slots matched. It then
loaded the authenticated payloads and checked exact FP16 value bits,
canonical U32 gene ordinals and U64 logical offsets for both replay
ranges. The timing calls `native::read_rows` with preallocated
output buffers. It includes decoding row metadata and restoring the
canonical gene ordinals. File access, file validation, allocations
and output comparison occur outside the timed interval.

One CPU ran 11 alternating paired rounds in each of two reversed
configuration orders. Each sweep reads all 96 parts or one seeded
interior cell from each part. Whole-part sweeps return 6,035,835
entries. Single-cell sweeps return 94,699 entries. The Xeon E5-2698 v4
host was pinned to logical CPU 28 after the public read benchmark
finished. Values below are medians in microseconds per request. The
percentage is the median of the round-by-round candidate to baseline
ratios, so it can differ from the ratio of the two absolute medians.

| Candidate | Whole part, baseline → candidate | Median change | Single cell, baseline → candidate | Median change |
| --- | ---: | ---: | ---: | ---: |
| CSR entry prefixes | 25.510 → 25.736 µs | +0.51% | 0.990 → 1.014 µs | +2.04% |
| Sliced-ELL row maps | 27.648 → 27.564 µs | −0.26% | 1.129 → 1.130 µs | +0.20% |
| Sliced-ELL entry prefixes | 28.123 → 28.736 µs | +0.17% | 1.121 → 1.125 µs | +0.45% |
| Both Sliced-ELL options | 27.552 → 27.602 µs | +0.23% | 1.123 → 1.130 µs | +0.70% |

This isolates the memory-resident reader on this corpus. The larger
single-cell CSR shift is approximately 24 ns per request, and the
other median changes are below one percent. [Raw native timings](embryo-row-replay-2026-12-01.json.gz)

## Reproduce

Use the wide-writer baseline JSON from `embryo.py --embryo 25 --cells
32768 --mode csr --mode sorted-sell --part-inventory --no-compact-columns` with the original
exon and intron RDS files. Supply the corresponding verified
`.rdsidx` files in exon, intron order. Existing indexes can be reused.
To build indexes explicitly, use
`cellerator_rds_access_bench build SOURCE INDEX as-is`. The script
checks source identity and index CRC, then
cross-checks every part's entries, padded slots and final byte total.

```sh
python bench/execution/streaming/autoload/embryo_row_indices.py baseline.json exon.rdsidx intron.rdsidx
```

For the in-memory pass, retain the caches from `embryo_rows.py --keep-cache`.
Use an I/O build with the native provider enabled, and pass the paths to
the baseline and candidate `collection.csbundle` files for a layout.

```sh
cmake --build BUILD --target cellerator_embryo_row_replay_bench
taskset -c 28 BUILD/components/io/cellerator_embryo_row_replay_bench BASELINE_MANIFEST CANDIDATE_MANIFEST
```

# Compact row metadata on embryo 25, 2026-12-01

The largest file saving was **794,958 bytes (0.240%)** for sorted
Sliced-ELL with compact maps and offsets together. Twelve matched
rotations did not establish a read-time improvement. Individual
format switches moved the median paired request sum by under 6 ms.
Using both SELL switches together increased it by 8–9 ms, about
1.5–1.7% of the baseline. Every full paired range includes faster
and slower runs.

## Physical files

The benchmark requests the first 32,768 cells per assay from the
original embryo 25 exon and intron RDS files. Each pass reads 64
windows of 1,024 cells and 64,073,703 stored entries. Verifying both
routes against the independent R extraction covers the FP16 values,
U32 feature ordinals and U64 logical offsets. All timed requests
returned source-verified data with zero original gzip decode.

All modes use compact gene indices and disable tuning. Sorted
Sliced-ELL uses 16-row slices and 256-row sort windows. The baseline
stores U64 row offsets and U32 SELL maps. The variants use U16 entry
deltas within 32-row groups and U8 window-relative maps. Each
variant matches its baseline's 1,020 covering part files by source,
first row, row count, entries and padded slots. The last intron part
extends 32 rows past the requested prefix. The counts below are
OS file sizes including the envelopes.

| Fixed layout | Row storage | File bytes | Saved bytes | Saved |
| --- | --- | ---: | ---: | ---: |
| CSR | Baseline | 257,386,124 | — | — |
| CSR | Compact offsets | 256,984,574 | 401,550 | 0.156% |
| Sorted Sliced-ELL | Baseline | 331,296,832 | — | — |
| Sorted Sliced-ELL | Compact maps | 330,903,424 | 393,408 | 0.119% |
| Sorted Sliced-ELL | Compact offsets | 330,895,282 | 401,550 | 0.121% |
| Sorted Sliced-ELL | Both | 330,501,874 | 794,958 | 0.240% |

Every selected offset-compact part used U16, and every selected
map-compact part used U8. This agrees with the projections on
these part ranges. [Row-address study](embryo-row-indices.md)

## Cached query times

Each cache was built once from the original RDS files under a 384 MiB
CSR or 480 MiB SELL quota, with four native workers and 512 MiB of
managed workspace. The quotas let both assays reach the prefix and
stop background work shortly afterward. The original handles stayed
open. We verified and primed those handles and the independent
manifest handles, then cycled the six configurations through every
order position twice over 12 rotations. Original and manifest order
alternated between rotations. Every iteration delivered the same
shuffled windows in the same order.

Runs used Xeon E5-2698 v4 cores 28–35, one OpenBLAS/OMP thread, and
temporary caches under `/tmp`. The host page cache followed ordinary
activity. The wheel SHA-256 was
`2fd4ca64a16509974df9539a747eee46516b7915b8184957299a625d80b02f90`.
Request time includes native decode into the returned arrays. Wall also
includes the measurement loop and verification-state checks. R hashing,
cache building and handle priming are charged separately.

| Layout and row storage | Same-handle wall / request sum, ms | Primed manifest wall / request sum, ms |
| --- | ---: | ---: |
| CSR baseline | 422.4 / 421.7 | 415.7 / 415.0 |
| CSR compact offsets | 421.9 / 421.1 | 411.7 / 411.0 |
| Sorted Sliced-ELL baseline | 533.9 / 533.2 | 525.5 / 524.8 |
| Sorted Sliced-ELL compact maps | 536.9 / 536.1 | 523.0 / 522.3 |
| Sorted Sliced-ELL compact offsets | 531.0 / 530.3 | 537.8 / 537.1 |
| Sorted Sliced-ELL both | 541.7 / 540.9 | 532.7 / 532.0 |

Absolute medians above summarize each configuration. The paired
differences below compare each variant with its layout baseline in
the same rotation. They need not equal the differences between the
absolute medians. Negative differences favor the compact variant.

| Compared with layout baseline | Original handle median [IQR], ms | Original range, ms | Manifest median [IQR], ms | Manifest range, ms |
| --- | ---: | ---: | ---: | ---: |
| CSR compact offsets | −2.25 [−7.48, +1.86] | −32.52 to +24.43 | −4.01 [−11.37, +0.66] | −29.06 to +28.65 |
| Sorted SELL compact maps | +2.01 [−7.15, +17.42] | −20.83 to +23.08 | −2.00 [−26.66, +3.50] | −48.60 to +29.89 |
| Sorted SELL compact offsets | −5.67 [−8.41, −1.27] | −21.91 to +10.94 | −2.61 [−11.33, +15.14] | −53.93 to +19.57 |
| Sorted SELL both | +8.83 [−4.97, +23.18] | −15.19 to +31.01 | +7.73 [−13.56, +12.83] | −48.06 to +32.92 |

The single cold builds delivered the first original-precision batch
in 2.21–2.31 s, reached prefix coverage in 20.41–21.44 s and reached
the quota in 21.38–22.26 s. Manifest opening plus the priming oracle
pass took 1.76–1.98 s. These preparation times precede the rotated
samples. They provide scope and do not estimate a repeated build
effect for each metadata choice.

Run [embryo_rows.py](embryo_rows.py) with the original RDS directory
as `--root`, a 32,768-cell independent reference from [embryo_oracle.py](embryo_oracle.py)
as `--oracle`, and an `--output` path. Its default 12 rotations record
each request and the matched part sizes. [Raw rotated measurements](embryo-row-formats-2026-12-01.json.gz)

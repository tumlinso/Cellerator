# Autoload foreground check, 1 December 2026

The input was the first 256 embryo 25 cells from each exon and intron MEX
matrix, with all 49,585 features and 414,700 stored entries. The intron
extract reverses cell and gene order. A control declares the same numbers as
Matrix Market real values, so both versions write FP16. The integer fixture
exercises the change from FP16 to exact int64. Both builds returned 49,635
entries with a count sum of 69,321 for the measured stack. The separate
correctness suite exercises counts outside the exact FP16 and FP64 integer ranges.

| Median elapsed, ms | FP16 control before | FP16 control after | Integer before | Integer after |
|---|---:|---:|---:|---:|
| Open to first 32 source-precision cells | 11.96 | 12.20 | 10.55 | 10.30 |
| Open to observed background completion | 166.06 | 166.31 | 165.20 | 159.43 |
| Repeat 32 cells, source precision | 2.121 | 2.231 | 1.117 | 0.286 |
| Repeat 32 cells, working precision | 0.125 | 0.123 | 0.126 | 0.259 |
| Stack four 16-cell ranges across assays | 3.653 | 3.829 | 3.779 | 3.976 |

The exact integer parts totaled 4,153,640 bytes versus 1,665,440 previously.
Working-precision reads took longer in every integer pair. Default
source-precision reads became faster in every integer pair. The unchanged
FP16 path showed a 5% increase in median source-precision reads and a
5% increase in median stack time. Stack time went in both directions across
paired rounds. This check is too small to resolve those effects reliably.
Optional IDs on the new integer stack measured 3.857 ms. That call always ran
after the ordinary stack, so their difference is unsuitable for estimating ID cost.

## Reproduce

Six fresh processes per build and input field, alternating version order.
Each process uses a new application cache, fixed CSR, two background workers,
128 MiB workspace, 64 MiB cache, and disabled tuning. Linux page cache was
left warm. For repeated reads the table summarizes the median of six
per-process medians, each from 25 calls after a warm-up. Completion uses the
public wait method with 10 ms polling. Pack bytes count the published matrix
files. The run excludes installations, fixture creation, full-atlas load,
cold-device timings and sustained tuner activity.

```sh
taskset -c 4-9 /home/tumlinson/Software/miniconda3/bin/python \
  bench/execution/streaming/autoload/cell_id_replay.py \
  /mnt/block/embryo/velocity/embryo_exon_intron_mtx/embryo_25 \
  /tmp/cellerator-io-csr-start/installed /tmp/cellerator-io-exact-ids/installed
```

Baseline and candidate wheel SHA-256 digests:

```text
1116a7fd069c6ee0842535559cd27232fd8f2281eb72d129d5d11fe758976bb5  baseline
c869d3cf9d480c47e646696297a10d864d798d6f4c9b09c2a798a3a92d2cf645  candidate
```

[Harness](cell_id_replay.py) · [Individual process results](cell-id-replay-2026-12-01.jsonl)

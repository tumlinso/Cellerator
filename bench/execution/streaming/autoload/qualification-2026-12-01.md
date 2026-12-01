# Autoload CPU qualification, 2026-12-01

The installed Linux CPU wheels were built with Clang 18.1.3. Measurements used Python 3.13.11, NumPy 2.2.6, R 4.5.2 and Matrix 1.7.4 on a Xeon E5-2698 v4. The runner was pinned to CPUs 28–35 on socket 1, with four native workers, 64 MiB of managed workspace, 128 MiB of cache, and one OpenBLAS/OMP thread. Runs were serial in each campaign. No device work was submitted.

Each generated corpus contains 12,288 cells across two inputs and 1,024 possible features. The two workloads use RDS/RDS and RDS/MEX. Each session requested 24,576 cell occurrences and checked 1,290,642 stored entry occurrences. Work includes a forward pass, a background completion barrier, and a shuffled pass. The caller timed a NumPy FP64 reduction and returned completion timings. The oracle and prepared manifest replay followed the timed workload. A cold session starts with an empty application cache. A warm session reopens the original paths in a fresh process with the prior persistent cache. The Linux page cache remained in its ordinary state. Each table cell is a median of three runs.

## Fixed and adaptive delivery

All four policies use the same frozen wheel `46d1e46c9f40b1185e0fd1931771ad41c4616a0b51061a24c82cadc64fbfa829` in a single 48-case campaign with rotated mode order. `sell` uses 16-row slices in source order. `sorted-sell` uses 16-row slices and 256-row sort windows. Latencies are milliseconds. Storage and managed memory are decimal MB.

| Workload | Mode | Cold first batch | Cold foreground p95 | Cold fixed work | Warm fixed work | Prepared replay from cold build | Spool MB | Peak managed MB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rds | sell | 18.91 | 68.34 | 1245.85 | 269.62 | 163.00 | 42.34 | 42.62 |
| rds | sorted-sell | 18.82 | 60.67 | 885.68 | 58.54 | 28.39 | 4.77 | 42.62 |
| rds | csr | 18.93 | 61.11 | 848.16 | 51.70 | 24.52 | 3.98 | 42.62 |
| rds | adaptive | 18.54 | 28.73 | 1985.15 | 56.94 | 41.32 | 4.57 | 42.62 |
| mixed | sell | 19.46 | 60.53 | 1179.42 | 269.56 | 166.86 | 42.34 | 42.66 |
| mixed | sorted-sell | 19.40 | 60.78 | 871.45 | 68.22 | 29.07 | 4.77 | 42.66 |
| mixed | csr | 19.60 | 61.49 | 874.71 | 55.44 | 25.11 | 3.98 | 42.66 |
| mixed | adaptive | 19.44 | 27.72 | 2148.72 | 67.15 | 39.76 | 4.77 | 42.66 |

Every measured session passed the independent value and occurrence oracle and reopened both source selections through the prepared manifest. Every measured warm run reused existing committed part paths. The controlled skew favors sorted SELL and CSR. Adaptive row-length screening reduces padding and storage versus unsorted SELL, and the cold adaptive session pays for extra trials. This campaign establishes the measured behavior for these files, host and budgets.

## Effect of the warm-cache gate

The closest before-gate adaptive wheel was `b5e0b9b383c83d21b3a5849cabb2acf1d995a39d3bbb893d28b1193f5bcaf9d1`. The after-gate wheel reuses a complete cache without replaying original inputs for optimizer trials. Counts are sums across three runs. The after-gate samples in this table are from the earlier adaptive-only rerun, held separately from the primary same-wheel comparison.

| Workload | Warm before ms | Warm after ms | Warm source trials before → after | Warm runtime trials before → after | Cold source trials / promotions | Cold runtime matched pairs / promotions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rds | 121.54 | 58.18 | 66 → 0 | 3 → 0 | 47 / 1 | 18 / 0 |
| mixed | 151.82 | 59.71 | 38 → 0 | 3 → 0 | 115 / 2 | 24 / 3 |

The raw archive contains 120 cases across the primary comparison and the earlier build and gate comparisons with individual phase/counter samples, accepted or rejected work, padding, peak process RSS, managed memory, and request-level source statistics. SHA-256 `36cb58a6d32b92100a3d77db64ced0109cc803ba7b3c03878ea4c8161815deac`. [Raw compressed measurements](qualification-2026-12-01.json.gz)

## Independent H5AD check

The after-gate wheel passed PBMC3k on all 2,700 cells, 32,738 features and 2,286,884 stored entries. A temporary versioned H5AD copy preserved the legacy CSR arrays and the original barcode and gene IDs from `pbmc3k_raw.h5ad`, SHA-256 `89a96f1beaa2dd83a687666d3f19a4513ac27a2a2d12581fcd77afed7ea653a1`. The independent h5py 3.16.0 oracle checked original FP32 values and native manifest replay against NumPy-rounded FP16 values for sorted SELL, CSR, and adaptive. The one adaptive check published 21 parts, used 16.74 MB of cache, attempted 21 source trials, and promoted one. [PBMC3k check](pbmc.py)

## Cold RDS CPU sample

One separate diagnostic execution used the after-gate wheel and the same two 6,144-cell RDS inputs, ranges, workspace, cache budget, consumer, and CPU affinity as the timing campaign. Fixture creation and the independent oracle were outside the sampling command. `perf record -e cycles:u -F 199` captured 330 user-space samples with zero lost. The sampled cycle shares included zlib `inflate_fast` at 65.57%, zlib `crc32_z` at 0.93%, native part reading at 3.65%, native part writing at 1.31%, and the named SELL row sorter at 0.26%. Inlined and unsymbolized work prevents a complete packing attribution. Samples show active user-space CPU work. File wait and fsync latency are outside these cycle shares.

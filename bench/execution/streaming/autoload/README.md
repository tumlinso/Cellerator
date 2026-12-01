# Autoload delivery qualification

Run this CPU comparison from the Cellerator workspace. The Python interpreter must have the candidate Cellerator wheel and NumPy installed. Fixture construction uses R and its `Matrix` package. Set `bench_python` to the absolute path of that interpreter.

```sh
autobench run --project . --include 'bench/execution/streaming/autoload/**' \
  --expected-seconds 240 --kill-seconds 900 --wait-seconds 30 -- \
  "$bench_python" bench/execution/streaming/autoload/qualify.py --cache-mib 128 --consumer --require-warm
```

The generated inputs include two gzip RDS matrices and a mixed RDS and MEX collection. Both have a reproducible, skewed sparse row-length distribution. Static FP16 CSR, static Cellerator Sliced-ELL in source order, static Sliced-ELL with 16-row slices and 256-row sort windows, and adaptive mode receive the same input lists, budgets, ranges, and shuffled rereads. The layout modes apply to the FP16 RDS packs. The integer MEX source uses exact int64 CSR in every mode. Each round rotates the mode order. Cold sessions start with an empty application cache. Warm sessions reopen the same cache in a fresh process. `--require-warm` requires an existing part to be reused. Linux page-cache state follows ordinary activity across runs. Use `--fixtures-only` to check fixture construction independently.

The harness measures session launch to first usable batch, foreground request p95, and fixed-work elapsed time through a sequential pass and a shuffled reread. The latter includes any wait for the background build at the transition. `--consumer` adds a NumPy reduction and feeds its measured elapsed time back to the dataset. The independent entry and row-order oracle runs after measurement. It checks every requested occurrence and independently reopens each published part. Cache status, optional padding slot counts, logical and storage I/O counters, and peak process RSS accompany each sample. Process I/O counters include delivery, background work, and cache operations. Managed workspace figures come from the dataset status.

Each sample separately reopens the prepared manifest through the native provider, selects both persisted sources, and verifies a shuffled read pass. This exercises the manifest handoff separately from opening the original paths with a warm cache. Use `--live-replay` for a correctness run that opens a published part immediately after the first batch. That option adds work to the measured foreground sequence.

The output contains one JSON record per run followed by medians grouped by workload, mode, and cache condition. Preserve raw runs alongside the medians when evaluating trial overhead, coverage, or the significance of a difference.

`pbmc.py` is a separate correctness check using the local PBMC3k fixture. It requires h5py and accepts `--path`; otherwise it resolves the file through `CELLERATOR_DATA_ROOT`. The script copies the legacy sparse arrays into a temporary versioned H5AD file and retains the original barcode and gene identifiers. Direct reads and FP16 native replay are compared with the original fixture arrays.

`embryo.py` compares verified indexed RDS with fixed and adaptive spools
using an original exon and intron pair. See the [embryo receipt](embryo-2026-12-01.md)
for the full embryo 13 and prefix embryo 25 workloads. Supply the original
RDS directory with `--root`, and optionally pass a fingerprint file from
[`embryo_oracle.py`](embryo_oracle.py) with `--oracle`.

For `--mode indexed`, build the `cellerator_rds_access_bench` CMake target
and pass the executable with `--index-builder`. The cold indexed route
charges the builder subprocesses and sidecar creation before the first read.
It also reports that time separately as `index_build_s`. The warm route
reuses the sidecars. Both indexed sessions read with a zero cache budget.
The earlier receipt measured first availability during an in-session scan,
so its indexed first-read time has a different boundary.

Add `--same-handle --require-idle-resume` to replay the cached prefix on
the original open dataset and check that its unfinished tail progresses
after the read burst. Repeat with `--manifest-first` to reverse the
order of the two subsequent reopen routes. Cached replay checks that
the requested windows incur zero original gzip decode.
`--observe-idle-tuning` checks whether adaptive trials resume after a
separate cached request once the measured routes are complete.
`--primed-manifest` adds a second shuffled pass at the manifest's stored
precision after its first verified pass.

For storage-width comparisons, `--part-inventory` records the size of
each file that covers the tested prefix, including any last part that
straddles its boundary. It reads each part back and checks the public
U32 indices. On wheels with column packing controls, pass
`--compact-columns` or `--no-compact-columns` to select the writer policy.
[Embryo 25 comparison](embryo-columns-2026-12-01.md) · [Offline row-address study](embryo-row-indices.md)

`embryo_rows.py` builds one cache per row-metadata configuration and
rotates same-handle and primed-manifest reads after all builds are quiet.
The [row-format receipt](embryo-row-formats-2026-12-01.md) records the
matched file sizes, query times and paired scatter.

`embryo_live.py` times scattered singles, nearby windows, grouped
requests and scans on those retained autoload handles. The
[live-read receipt](embryo-live-reads-2026-12-01.md) records latency,
part visits, returned bytes and process read counters.

`embryo_receipts.py` times the first request on restored embryo handles
and repeats the same workloads within the verification interval.
The [verification receipt benchmark](embryo-verification-receipts-2026-12-01.md)
records both phases and the process I/O deltas.

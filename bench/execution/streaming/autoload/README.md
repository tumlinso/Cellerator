# Autoload delivery qualification

Run this CPU comparison from the Cellerator workspace. The Python interpreter must have the candidate Cellerator wheel and NumPy installed. Fixture construction uses R and its `Matrix` package. Set `bench_python` to the absolute path of that interpreter.

```sh
autobench run --project . --include 'bench/execution/streaming/autoload/**' \
  --expected-seconds 240 --kill-seconds 900 --wait-seconds 30 -- \
  "$bench_python" bench/execution/streaming/autoload/qualify.py --cache-mib 128 --consumer --require-warm
```

The generated inputs include two gzip RDS matrices and a mixed RDS and MEX collection. Both have a reproducible, skewed sparse row-length distribution. Static FP16 CSR, static Cellerator Sliced-ELL in source order, static Sliced-ELL with 16-row slices and 256-row sort windows, and adaptive mode receive the same input lists, budgets, ranges, and shuffled rereads. Each round rotates the mode order. Cold sessions start with an empty application cache. Warm sessions reopen the same cache in a fresh process. `--require-warm` requires an existing part to be reused. Linux page-cache state follows ordinary activity across runs. Use `--fixtures-only` to check fixture construction independently.

The harness measures session launch to first usable batch, foreground request p95, and fixed-work elapsed time through a sequential pass and a shuffled reread. The latter includes any wait for the background build at the transition. `--consumer` adds a NumPy reduction and feeds its measured elapsed time back to the dataset. The independent entry and row-order oracle runs after measurement. It checks every requested occurrence and independently reopens each published part. Cache status, optional padding slot counts, logical and storage I/O counters, and peak process RSS accompany each sample. Process I/O counters include delivery, background work, and cache operations. Managed workspace figures come from the dataset status.

Each sample separately reopens the prepared manifest through the native provider, selects both persisted sources, and verifies a shuffled read pass. This exercises the manifest handoff separately from opening the original paths with a warm cache. Use `--live-replay` for a correctness run that opens a published part immediately after the first batch. That option adds work to the measured foreground sequence.

The output contains one JSON record per run followed by medians grouped by workload, mode, and cache condition. Preserve raw runs alongside the medians when evaluating trial overhead, coverage, or the significance of a difference.

`pbmc.py` is a separate correctness check using the local PBMC3k fixture. It requires h5py and accepts `--path`; otherwise it resolves the file through `CELLERATOR_DATA_ROOT`. The script copies the legacy sparse arrays into a temporary versioned H5AD file and retains the original barcode and gene identifiers. Direct reads and FP16 native replay are compared with the original fixture arrays.

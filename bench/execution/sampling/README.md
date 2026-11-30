# Progressive atlas sampling probe

The opt-in target `cellerator_atlas_sampling` compares full-support evaluation,
progressive sampling, and changed-weight replay over the same source and panel.
See the [experiment contract](docs/draft.md).

```sh
cmake -S . -B build-atlas-sampling/cpu -G Ninja \
  -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Release \
  -DCELLERATOR_ENABLE_CUDA=OFF -DCELLERATOR_ENABLE_IO=ON \
  -DCELLERATOR_IO_ENABLE_ANNDATA=OFF -DCELLERATOR_IO_ENABLE_MATRIX_MARKET=OFF
cmake --build build-atlas-sampling/cpu --target cellerator_atlas_sampling
build-atlas-sampling/cpu/bench/execution/sampling/cellerator_atlas_sampling \
  synthetic build-atlas-sampling/example 32 100000
```

Use `rare` for a planted outlier or pass a gzip RDS count matrix in place of
`synthetic`. The output directory must be new. The remaining positional
arguments are block rows, maximum cells, CUDA device, an optional existing
RDS index path, and seed. For a CUDA fold, build with CUDA enabled and select
the device index within the admitted process. The fold test compares each
block sum with the CPU and records kernel and transfer counters.

`reference.tsv` holds scalar FP64 answers and `weights.tsv` records the
exact query definitions. The tuner derives each stop from the sampled
prefix and a simultaneous confidence bound. `trace.tsv` records the bound
and the error against the saved answer after each look. Both direct and warm
replay use the same logical permutation, with exact cache hits removed from
the warm arm. `summary.tsv` stores only blocks read by the first progressive
query. `exact_summary.tsv` is the stronger control built during the exact
pass. Both are loaded back into the same immutable source session.

`run.tsv` records index preparation and cache construction and retrieval
separately. The source counters count gzip input requests, including
read-ahead and repeated ranges, and decoder output. The operating-system
cache can already be warm after preparing the index and running the reference.
A block-size sweep preserves the uniform regional query. Focal and reweighted
queries use the recorded block boundaries for their own run.

## Fresh-block check

Build `cellerator_atlas_fresh_check` from the same CPU configuration. Pass
an RDS source, its existing index, and a new output directory. The probe uses
the same uniform regional mean and eight feature columns. It freezes the
estimate from 16 randomly drawn blocks and takes a probability sample from
the remaining blocks. The fractional tail is read exactly.

The empirical check uses the difference from the fresh estimate plus twice
its estimated standard error. The confidence bound instead inverts the
Bernoulli Chernoff inequality for the bounded normalized values and divides
the failure budget across coordinates and planned looks. The stored FP64
reference is used for subsequent evaluation.
[Hoeffding's comparison for sampling without replacement](https://www.cs.rpi.edu/academics/courses/spring06/random/hoefding.pdf)

The probe compares 32-cell blocks with 512-cell windows. It records positive
hits separately for rare column 37 and a fixed-look hypergeometric majority
test for column 6917. The first seed at each size continues through the
confidence-bound checks. Add `--coalesced` to predeclare the first fit and
audit blocks, read them in one ordered request, and use the audit values
after freezing the fit. That variant records up to two audit looks for a
10% empirical relative margin on column 6917.

## Audit-directed refinement

Build `cellerator_atlas_refine` from the same configuration. Use the exact
archive from a 32-cell-block run on the same source to make a small bound
catalog. The `make` step checks the archive against the saved regional
reference and uses its exact block means. The cost of obtaining those means
belongs to the first use. The refinement run validates the catalog against
the source identity and checks every window it reads against the catalog.

```sh
cmake --build build-atlas-sampling/cpu --target cellerator_atlas_refine
refine=build-atlas-sampling/cpu/bench/execution/sampling/cellerator_atlas_refine
"$refine" make "$rds_source" "$exact_run_dir" "$new_catalog"
"$refine" "$rds_source" "$rds_index" "$new_catalog" "$new_result_dir"
```

The pilot checks the uniform regional means of columns 6917 and 37 in 512-cell
windows. All routes share 16 fit windows, the exact tail, and 16 fresh windows.
One route checks up to eight source neighbors of positive audit windows. Its
unread values retain the full range. The catalog route sums the intervals of
unread windows, using a one-byte bin for the common mean and an absence bit
for the rare mean. A single source-ordered wave resolves the remaining possible
rare support. Both means must have a worst-case relative error at most 10%
for the run to certify. This criterion is conditional on the catalog and the
unchanged source, and requires no probabilistic stopping bound.

`trace.tsv` gives cumulative source requests and intervals per seed and route.
`windows.tsv` gives the selected windows at each step. `setup.tsv` records
the reused index and catalog sizes. Each route's read total includes the
shared fit and audit. Compare those totals with `exact_compressed_bytes` in
the exact archive. The full block-mean archive is a separate replay control
for compatible queries and serves those queries without fetching raw data.

## Online evidence with a held-out reference

The embryo 26 online probe accepts the source and a seek index. It builds
the common and rare means, within-wave variances, and positive-window counts
from fetched values. The index contains the seek information needed for RDS
access. Account for building it separately when it is missing. Run the online
trace before preparing the values for the reference comparison.

```sh
cmake --build build-atlas-sampling/cpu --target \
  cellerator_atlas_online cellerator_atlas_randomization_reference
bench=build-atlas-sampling/cpu/bench/execution/sampling
"$bench/cellerator_atlas_online" "$rds_source" "$rds_index" "$new_online_dir"
"$bench/cellerator_atlas_randomization_reference" "$rds_source" "$rds_index" "$new_reference_dir"
```

The sampler shuffles all full-window IDs, sorts each sealed wave for I/O,
and restores the draw order for inference. It reads the short tail exactly.
The first wave assigns 16 windows to the fit and 16 to the first check.
Subsequent waves audit the estimate from the accumulated sample using a
fresh random subset of the remainder. The empirical rule requires at least
two positive windows in both the fit and new sample. It combines the gap to
the conditional audit estimate with twice its finite-population standard
error and compares the result with a 10% relative tolerance. This margin is
a stopping heuristic. The distribution-free rule inverts two betting tests
for each gene and divides the 5% failure budget across genes and tails. Its
coverage accounts for repeated looks under the stated sampling design.
[Without-replacement betting confidence sequences](https://doi.org/10.1093/jrsssb/qkad009)

`trace.tsv` records both stop decisions and cumulative work at each look.
Each seed is traced through 96 windows for comparison. The first seed also
records the later looks and the cost of reaching the census. `windows.tsv`
records both the logical draw rank and the physical slot in each wave. The
separate reference process makes an ordered full pass for evaluation, then
simulates equally large uniform samples of complete windows and individual
cells. `truth.tsv` gives the exact variance ratio between the designs,
`matches.tsv` gives fixed-look errors, and `policy.tsv` checks first-stop
agreement across 512 further window permutations on this fixed source.

## Rare-hit follow-up

The optional `cellerator_atlas_rare_adaptive` target measures a single
hit-directed follow-up at the 10% relative-error target for column 37. It
reads 24 random full windows and the exact tail first, and uses the observed
positive values to fit separate predictors based on source proximity, stored
entries per cell, or an optional table of existing cell-state labels. The
label table has columns `barcode` and `state`. The probe verifies every
barcode against the RDS column names and records the name read cost.

```sh
cmake --build build-atlas-sampling/cpu --target cellerator_atlas_rare_adaptive
rare=build-atlas-sampling/cpu/bench/execution/sampling/cellerator_atlas_rare_adaptive
"$rare" live "$rds_source" "$rds_index" "$live_dir" "$routing_tsv"
"$rare" replay "$rds_source" "$rds_index" "$replay_dir" "$routing_tsv"
"$rare" bands "$rds_source" "$rds_index" "$bands_dir"
"$rare" bands-replay "$rds_source" "$rds_index" "$bands_replay_dir" "$exact_window_tsv"
```

The first mode fixes 16 target windows before drawing 24 fresh random audit
windows from the complement. The band mode spends 48 targets on source bands
of up to 12 consecutive physical windows. Targets and audit share one sorted
read. A one-wave uniform sample uses the same number of windows as each
mode. The live modes build evidence from their own reads. The replay modes
use a separately ordered exact read or saved exact window means and record
agreement across 512 new seeds.

`trace.tsv` gives the observed contribution, the predicted total before the
random audit, and two estimates after the audit. The first expands observed
audit totals to the complement. The second sums the predictor over the
complement and expands the audited prediction errors. Both estimators are
unbiased over uniform audit draws conditional on the fitted predictor and
target plan. The reported 95% upper bound applies to the count of positive
windows in the complement. An audit with zero hits can still miss substantial
expression. `windows.tsv` records the input role of each selected window, and
`setup.tsv` records the seek index, optional routing input, and replay costs.

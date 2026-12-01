# Discovering programs and testing neighbor placement

This CPU pilot asks two questions about sparse normalized expression. Can a
pair of visible genes nominate a useful tile of hidden genes? Once a focal
cell's program activity is known, does choosing particular reference cells
improve its prediction? The first question has planted ground truth. The
second uses the original observations.

The [blind tile experiment](blind_domain/README.md) removes the supplied
active-cell context and tests whether discovery keeps a planted state signal
while leaving out an equally rare technical signal.

**The most promising discovery rule in this run used the tile width in the
statistical test itself.** Let one discovery embryo nominate 16 target genes
for a candidate pair and score their agreement in a second embryo. Reverse the
roles and average. Within a supplied context covering 10% of the cells, this
ranked the planted pair first among 120 candidates. All six edited genes
appeared in its selected panel. At 2% prevalence, the same rule picked the
same unrelated pair on both the planted and sham data.

## Material and controls

The fixture has 6,000 annotated mouse embryonic fibroblasts in four specimens
from one batch, with 49,585 assayed genes. The hybrid study fits on embryos 44
and 46 and evaluates on 45 and 47, one embryo at each developmental stage per
split. Inputs, targets and normalization genes have disjoint IDs. Discovery
starts with log-normalized exon expression using a fixed exposure panel. The
unedited experiment also reverses the specimen split. These observations test
developmental fibroblast states. Testing a disease fibrosis program remains open.
[Fixture preparation](biological_prepare.R) and [unedited study](biological.md).

The hybrid study tries all 120 pair products from sixteen visible genes against
7,666 target genes detected in at least five training cells. It removes the
additive effects of the visible features from each product and scales it to
unit training RMS. Target scales use training cells and a standard-deviation
floor of 0.15. An edit links the first input pair, Sbno1 and Brd4, to a block
of six jointly varying target genes. The gene names identify the synthetic
relationship. They carry no inferred regulatory direction.

Within each specimen and editable subset, a single row permutation aligns
the target block's mean with the pair value. This preserves each edited
gene's normalized values, zero frequency and the joint distribution inside
the block. Relationships with other features can change. The sham permutes
the same six-gene profiles randomly within the same cells. Each held-out
embryo receives its own edit. All target selection, scaling and prediction
coefficients come from the discovery embryos. The editable subsets are the
top 100%, 10% or 2% of a separate four-gene visible score within each
specimen. The local calculation is given that context, including its
prevalence. Discovering the context is a distinct experiment.
[Hybrid mechanism](hybrid.R) and [gene identities](evidence/hybrid_features.tsv).

## Discovery and transfer

The pooled score for a pair is the sum of squared associations across all
targets. The specimen-transfer alternative uses within-embryo partial
correlations after removing additive effects. For each pair it evaluates the
signed product of the two embryos' correlations on the 16 strongest targets
from each embryo in turn. Equal correlations at the selection boundary share
the remaining slots. The winning pair emits the 16 targets with the largest
signed products. The score and the final gene list are learned before scoring
either held-out embryo. This alternative was tried after inspecting the pooled
results. It needs a fresh cohort or a fresh plant before generalization.

| Planted fraction | Search scope | Pooled pair rank | Pooled top-16 hits given true pair | Transfer pair rank | Hits in winning transfer tile |
|---:|---|---:|---:|---:|---:|
| 100% | All cells | 1 | 6 | 1 | 6 |
| 10% | All cells | 38 | 1 | 4 | 0 |
| 10% | Supplied context | 11 | 6 | 1 | 6 |
| 2% | All cells | 42 | 0 | 4 | 0 |
| 2% | Supplied context | 103 | 0 | 33 | 0 |

At 10% in the supplied context, the winning transfer tile reduced mean squared
error over its sixteen targets by 0.0435 and 0.0569 in embryos 45 and 47,
relative to the same visible additive predictor. Neither the untouched nor
the sham control recovered an edited gene in the winning tile. At 2%, only 30
cells per discovery embryo were in the supplied context. Giving the regression
the correct pair **and** six correct targets still improved held-out MSE by
0.267 and 0.180. Blind nomination lost that predictive relationship upstream of
sketching. Holding a target out here hides its entire gene column from the
visible predictors, including for entries that are zero.
[Exact and oracle results](evidence/hybrid_exact.tsv) and [blindly selected tiles, including both controls](evidence/hybrid_tiles.tsv).

## How much target sketching buys

For each width of 32, 128 or 512 buckets, five independent signed tables
compress the target axis. Five fixed seeds repeat the experiment. Rank every
candidate pair by the mean squared bucket norm. For the predeclared planted
pair, decode target IDs by median signed bucket value, then rescore 64
candidates exactly and retain 16. The figure shows the range across seeds.
[Recovery figure](evidence/readout.png) and [all sketch results](evidence/hybrid_sketch.tsv).

At 128 buckets the common plant recovered all six targets on every seed.
At the same width the 10% local plant recovered a median of one after replay,
even though its exact top 16 contained all six. The finite-data calculation
explains why the width is a consequential choice. If the true pair has exact
score vector $s$ on $G$ targets, the single-table RMS collision error,
averaged in mean square over gene IDs and random hashes, is
$\sqrt{(1-1/G)\lVert s\rVert_2^2/b}$ for width $b$. For the common
plant this predicted 0.166 and the measured median table RMS was 0.166.
For the 10% local plant the corresponding values were both 0.459. The
weakest edited gene stood only 0.067 above the local exact top-16 cutoff,
compared with 0.318 in the common plant. This finite-data calculation describes
the typical error across targets. Individual inclusion decisions depend on
each target's margin. Biological sampling uncertainty and genome-wide
input-pair recall require separate experiments.

On the 3,000 discovery cells, the common plant's 128-bucket route used 640
target channels. Constructing the projections took a median 124 ms. A pass
with those projections already available, including exact replay for 64
candidate outputs, took 18 ms. The corresponding exact sparse pass was 93 ms.
For this shape two compatible uses would amortize preparation at these
medians. These are foreground FP64 R measurements with one OpenBLAS thread,
three fixed-order repeats, shared
input preparation recorded separately, and exact top-64 rescoring for one
pair on the sketch route. Timings cover this bounded 120-pair return pass.
GPU throughput remains unmeasured.
[Execution measurements](evidence/hybrid_execution.tsv) and [run conditions](evidence/hybrid_run.tsv).

## What this suggests for Cellerator

| Mechanism | Pilot evidence and likely owner |
|---|---|
| Let one specimen nominate a panel and another score it | Keep the masked objective, specimen roles, candidate identity, target list and optional active context with [neighbors](../../README.md). A panel-sized readout made a measurable difference at 10%. A single plant does not establish an optimal panel size. |
| Reuse a projected target block | The primitive is an ordinary signed reduction followed by matrix products. The direct sparse product remains a reference route. Numerical work belongs with [matrix operations](../../../../include/Cellerator/ops/matrix). Reuse requires the same target IDs, masks, residual definition and normalized values. Measure preparation as well as application. |
| Place sources and allow zero borrowing | The real-data rule beat the matched shuffle in four of four all-cell comparisons and beat the activity-and-depth baseline in two of four. Keep the focal predictor available. Weighted application can use [relation operations](../../../../include/Cellerator/ops/relation). |
| Order focal tiles by shared reference reads | In the real-data arm, reordering fixed edges reduced distinct source rows per 16-cell batch by 22.6% in aggregate. Keep IDs and permutation maps with [layout](../../../../include/Cellerator/layout/projection). This count is a reuse opportunity awaiting a device measurement. |

## Reproduce

Run from the checkout root with R, Matrix, ripgrep and the local fixture files.

```sh
experiment=components/neighbors/experiments/program_discovery
fixture=/tmp/cellerator-fibro-pilot.rds
results=/tmp/cellerator-fibro-results
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
Rscript --vanilla "$experiment/biological_prepare.R" "$fixture"
Rscript --vanilla "$experiment/biological_neighbors.R" "$fixture" "$results"
Rscript --vanilla "$experiment/hybrid.R" "$fixture" "$results"
Rscript --vanilla "$experiment/readout.R" "$results"
```

The hybrid width sweep sketches exact scores by associativity. Its timed runs
also build the per-cell sketches from edited observations, contract those and
check every pair and bucket against the first order. Maximum discrepancy was
below $8.0\times10^{-15}$. An independent dense residual/correlation
calculation reproduced the transfer tile and both held-out gains for the
10% and 2% supplied contexts. The unedited arm independently checks masking
and scalar pooling. The numeric evidence and plot can be regenerated without
compiling the library.

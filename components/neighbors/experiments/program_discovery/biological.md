# Neighbor placement in embryonic fibroblasts

Four local mouse embryos supplied 1,500 cells each with the atlas label
`Fibroblasts`. Embryos 44 and 45 are E13.0 and 46 and 47 are E13.25. All
four belong to experimental batch `run_13`. The source consists of one exon
count RDS per specimen under
`/mnt/block/embryo/velocity/embryo_exon_intron_rds` and the associated cell and
gene annotation CSVs. The separate H5AD file at
`/mnt/block/core_sn_healthy_cleaned_updated.h5ad` failed HDF5 opening. Its
superblock declares a file length of 26,004,699,651 bytes and the file has
10,836,218,880 bytes. This run concerns developmental fibroblasts within one
batch. A fibrosis-specific activation test requires a disease dataset.

## Prediction experiment

Each embryo was scored using the other embryo at its developmental stage as
reference. The assay used sixteen fixed ECM/fibroblast genes to infer activity
and retrieve neighbors. Another sixteen fixed matrix and contractile genes
were hidden jointly. The normalization factor uses an ordinal quarter of the
full gene axis after excluding the 32 panel genes. Incrementing the test cells'
hidden Acta2 counts changed their labels and left visible expression and the
normalization factors identical.

Activity is the mean of the sixteen visible log-normalized values after
standardizing them on the two reference embryos. The baseline predicts each
target from natural cubic splines of activity and log exposure, plus their
linear interaction, fit within the reference at the same stage. A second
focal-only predictor adds the original sixteen visible features with a ridge
penalty. The neighbor alternative finds the 32 reference cells nearest in the
sixteen standardized visible features and adds half of their similarity-weighted
target residual to the baseline. All predictors use the same held-out entries,
including observed zeros. Eight shuffles preserve the edge weights and shuffle
the residual vectors within the reference specimen's activity and depth rank
strata. A scalar weighted sum independently checks the first pooled vector.

## Observed error

Values are mean squared error on the log-normalized scale. Each row averages
sixteen target genes and 1,500 query cells. The shuffle column averages eight
draws.

| Held-out embryo | Stage mean | Program baseline | Focal ridge | Neighbors | Matched shuffle |
|---|---:|---:|---:|---:|---:|
| 44 | 0.70477 | 0.68733 | 0.68731 | 0.69079 | 0.69338 |
| 45 | 0.71773 | 0.70616 | 0.70917 | 0.70964 | 0.71207 |
| 46 | 0.77718 | 0.76374 | 0.76144 | 0.76199 | 0.76861 |
| 47 | 0.77877 | 0.76025 | 0.75672 | 0.75840 | 0.76656 |
| Mean | 0.74461 | 0.72937 | 0.72866 | 0.73021 | 0.73515 |

Ordered placement improved on its shuffled control in every embryo. Borrowing
also improved on the program baseline in two embryos. The fixed borrowing
coefficient raised mean error by 0.11% relative to the program baseline.
Within cells above the reference activity quartile, mean error was 0.81971
with neighbors, 0.81683 with the baseline and 0.82268 with shuffles.
Across all cells, Postn benefited by 0.84% from borrowing relative to the
program baseline, and the focal ridge improved it by 1.46%. Acta2 error rose
by 0.98% with borrowing. These are descriptive results for one held-out
specimen design, a fixed panel, and one neighborhood rule. The benchmark
supports testing optional borrowing on held-out predictions.

## Tile readout

The same edge list can be evaluated in physical batches of 16 focal cells.
Deduplicating reference rows within each batch gives 157,294 reference row
loads for file order across the four embryos. Sorting queries by nearest
reference ID gives 121,761, a 22.6% reduction at identical edges and weights.
Each reference row here covers sixteen target residuals. The counts estimate
reuse within a tile, before instruction costs, block occupancy, cache effects
or traffic for offsets, weights, inputs and outputs. Their throughput awaits
a native measurement. The focal cell ID remains the semantic row key.

## Reproduce

Run from the checkout root with R, Matrix and ripgrep.

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript --vanilla \
  components/neighbors/experiments/program_discovery/biological_prepare.R \
  /tmp/cellerator-neighbors-fibroblasts.rds
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript --vanilla \
  components/neighbors/experiments/program_discovery/biological_neighbors.R \
  /tmp/cellerator-neighbors-fibroblasts.rds /tmp/cellerator-neighbors-bio-out
```

The fixture contains sparse exon counts `X`. The prediction script computes
its disjoint-exposure normalization once before evaluating any neighbor rule.
It emits per-gene losses and per-embryo tile counts into the supplied output
directory. R model fitting and search serve as reference calculations.
Screened neighbor relations and query identities belong at the neighbors
boundary. Deduplicated tile plan preparation belongs with layout, and
weighted application belongs with reusable relation operations.

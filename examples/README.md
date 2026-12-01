# Scientific examples

## Preprocessing

The [preprocessing workflows](preprocessing/) demonstrate QC filtering,
normalization, scaling and Seurat or Cell Ranger feature selection.
The recipes compose native views, caller-owned buffers and reusable numerical
operations. [Build and validation](../docs/development/single-cell-methods.md)

## RNA velocity

The [CPU RNA velocity reference](rna_velocity/reference/) implements
deterministic and stochastic steady-state fits, with bounded feature blocks
and selective precision. [Build and validation](../docs/development/single-cell-methods.md)

How closely does a deterministic RNA velocity fit agree with scVelo when
Cellerator computes the neighborhood moments? The [RNA velocity example](rna_velocity/)
reuses a prepared cell-neighbor graph to aggregate spliced and unspliced
expression for each cell and gene. The [scVelo reference harness](ports/scvelo/probes/native_moments/)
checks the moments and the downstream fit against the original method on the
same inputs. Its [fixture results](ports/scvelo/docs/native-moments-probe.md#first-probe-result)
cover pancreas, dentate gyrus, and a CellRank slice.

## Developmental time

The [native developmental-time models](models/) predict a scalar time from
sparse expression. The trajectory-aware version can also use a supplied graph
to share information between cells and penalize inconsistent time ordering.
Both have numerical tests on constructed inputs. A held-out comparison on
cells with observed developmental stages remains open.

The [Karyoplast research design](models/Karyoplast/) describes a longer-term
model of development in which cells share learned parameters.

## Regulatory knowledge

The [PBMC and TAL1 examples](regulatory_knowledge/) use compiled biological
relationships to predict held-out RNA measurements and to evaluate alternative
complex members. Each model supplies the arithmetic and shares one prepared
structure across its inputs.

## Mouse embryo atlas

The [mouse embryo atlas](atlas/) starts with observed developmental stages
and somite counts. It includes a resumable downloader for two independent
time courses and a native example that reports gene detection by sample.

## Contributing an example

Start with a scientific question, identify the observations or simulation
that supply its inputs, and show how to interpret the output. Keep API checks
with their [test suites](../tests/) and performance experiments with their
[benchmarks](../bench/).

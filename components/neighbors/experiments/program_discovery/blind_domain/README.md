# Can a tile find its own cells?

A tile can be useful on just one part of a population. We tested whether sparse
normalized expression could reveal both the genes in a tile and the cells that
should open it. We planted two equally rare, equally strong signals in real mouse
embryonic fibroblast measurements. One followed a hidden combination of gene
expression values. The other followed sequencing exposure. Only the evaluator
knew the assignments.

**At 10% prevalence, blind discovery could preserve the state-linked signal
while excluding its technical twin. Recovery varied greatly with the plant.
At 2%, every small-training-set experiment missed the state signal.** Even
when a route captured every planted entry, some expression outside its boundary
still helped predict a separately hidden gene.

![Retention of positive state and technical increments across the single-tile and several-tile experiments](evidence/retention.png)

## What “inside” means

The unit is **one gene in one cell**. A planted entry is retained when the method
selects its gene *and* opens a tile containing it for that cell. A cell can carry
both signals and legitimately open a state tile with no technical genes in it.
We count positive injected increments separately from the six possible locations
in each active cell. Many of the six locations contain zero injected material.
Other genes in these data can have real predictive relationships. Their biological
status is unknown even when a learner chooses them in preference to the plant.

## The blind experiment

- The first comparison uses 1,500 fibroblasts per embryo. Embryos 44 and 46
  supply training measurements. Embryos 45 and 47 each supply 1,500 unseen
  cells. Each split contains both developmental stages. The four embryos
  come from one experimental batch. The different edits reuse those specimens.
- The learner sees 64 anonymous normalized expression inputs and 512 possible
  outputs. A disjoint set of genes supplies a visible sequencing exposure.
  Selection of feature pools uses training detection rates. Discovery starts
  from log-normalized expression. The underlying counts stay intact.
- The generator picks two expression cues and builds a noisy state score from
  their joint high ranks. A separate noisy score follows exposure. Within each
  embryo it assigns exactly the same number of cells to each signal. Both panels
  receive permutations of the **same six-gene profiles**, paired baseline values
  and sparse increments. The two distributions match exactly within each donor,
  both inside and outside the inserted support. The remaining 500 columns are
  original normalized measurements. Technical exposure is visible to the
  learners in this test. Unknown technical factors can be harder to separate.
- Each matched case has a sham. It shuffles the state panel across cells within
  the embryo while preserving the entire technical panel, its placement, and
  all visible inputs. Both positive entries and zeros of all candidate target
  genes stay hidden for query cells throughout fitting and routing.
- The learner receives the training matrix and a separate query file containing
  only visible inputs, exposure, donor and anonymous cell ID. It chooses the
  genes, rule and threshold from the training specimens. It receives no active
  cells, target identities, driver features, scores or prevalence. The bounded
  candidate axis contains the planted genes by design. Searching all 49,585
  assayed genes remains a separate problem.

[Fixture generator](fixture.R) · [within-specimen checks](evidence/matches.tsv) · [count data preparation](../biological_prepare.R)

## Which decisions transferred?

The **cell-cues-first** learner tries one- and two-feature regions, removes
smooth effects of visible exposure, and lets each training embryo nominate
genes and score the other's nominations. It tests its best rule on separate
training rows before admitting a tile. The frozen query gate reads at most two
visible genes. The **genes-first** learner proposes small gene panels from
co-expression that recurs after depth adjustment. It then learns which visible
features and pair interactions predict panel activity across training embryos.
A multi-output ridge regression supplies a simpler reference, with and without
treating exposure as a nuisance. All four procedures can decline a tile.
[Cell cues first](learn.R) · [genes first](module_first.R) · [ridge](baseline.R)

For the first three 10% plants, the cell-cues-first search captured 0%, 100%
and 0% of positive state increments, respectively. It included zero technical
increments in all three. The successful fit selected six state genes and one
original gene. It opened for 393 of 3,000 query cells, including all 300 state
cells. This retained **1,155 of 1,155** positive state entries and **0 of 1,155**
matched technical entries. The genes-first search captured 799 entries (69%)
in that same case, opening for 277 of the 300 state cells and 60 additional cells.
Depth-adjusted ridge captured 53% and opened 2,853 cells. On a different plant,
ridge that could exploit depth admitted 112 of 939 technical entries. The adjusted
procedures also excluded the technical panel in the sham runs.
[Per-specimen cell and entry counts](evidence/domain.tsv) · [selected gene panels](evidence/panels.tsv)

At 2% there were only 30 active cells per training embryo. All four methods
captured zero state entries in each of the initial three plants. A diagnostic
given the two driver identities, their combination and training labels could
still locate 75–92% of the affected held-out cells, using a training-fitted
threshold. The diagnostic demonstrates how much routing information was in the
visible measurements. A blind learner still had to discover what to use.
[Diagnostic code](oracle.R) · [oracle cell counts and spike recovery](evidence/oracle.tsv)

### Would several eligible tiles help?

After observing that a single winner could favor an original panel, we allowed
the genes-first method up to eight distinct panels. Each panel needed its own
positive cross-specimen validation margin. We suppressed near duplicates and
measured the union of cell-by-gene locations actually requested. Three fresh
plant seeds provided paired comparisons of budgets 1, 4 and 8 on the same cells.

| State prevalence | Positive state entries retained by seed, for all three budgets | Technical entries retained |
|---|---|---|
| 10% | 807/995, 884/1,186, 242/1,014 | 0/3,195 |
| 2% | 0/205, 0/247, 0/201 | 0/653 |

At 10% the three first-choice panels found five, four and three of the six
program genes, respectively. Their routes reached 270, 296 and 149 of the
300 state cells per plant. Additional qualifying panels raised logical
tile calls from 1,230 to 3,890 across the three runs without adding a planted
state entry. These extra calls cover original measurements that may be useful
for other questions. At most two panels qualified in any matched run.
This tests increasing the output budget with that nomination and acceptance
rule. Physical traffic, latency and GPU execution remain unmeasured.
[Several-tile results](evidence/bank.tsv) · [union scorer](evaluate_bank.R)

### Would more examples reveal the 2% program?

We kept the genes-first algorithm fixed and made three fresh 2% plants.
For each plant, we sampled 1,500 training cells per donor and also fit on the
full 6,000 per donor. The smaller draw was blind to the state labels and nested
in the larger draw. Each donor contributed 29–35 affected training cells in
the smaller draws and exactly 120 in the larger ones. The matched query cells,
gene IDs, expression matrices and planted increments were identical across
each pair of fits. The larger cohort determined fixture feature eligibility
once, before subsetting.

Both training sizes retained **0 of 605** positive state entries and **0 of
605** technical entries in the three matched plants combined. The larger fits
opened a tile in 66 of 180 state-active cell presentations, up from 39.
Those extra openings selected other genes. In all six seed-by-size comparisons
the matched and sham fits chose the same panel and the same cell mask.
Increasing training cells alone did not rescue this screen.
[Training-size comparison](evidence/scale.tsv) · [paired runner](scale.R)

## What belongs outside?

We ran a second test on the frozen tiles. For each of the twelve planted
reporter genes, we first predicted its value from visible expression and depth.
We then let a separate training-fitted predictor also read the other genes in
the selected tile. Each reporter's own value was excluded from its reads. On
held-out cells we could measure what an actual read contributed, including in
cells that the router had closed.

For the tile that retained all 1,155 state increments, reading its peers lowered
mean squared error on the six state reporters by **0.080 and 0.130** in opened
cells in embryos 45 and 47. Forced reads in *closed* cells still lowered error
by **0.019 and 0.010**. These are absolute changes in squared log-normalized
expression. The route concentrated the value of a read. Its edge located the
synthetic increase while leaving some genuine measurement predictability outside.
Some of that predictability is expected because the synthetic panels reuse
internally correlated empirical profiles even at baseline.
[Read-value audit](evidence/read_value.tsv) · [scoring computation](evaluate.R)

For real data we would keep three distinct records. The tiled domain records
the cell and gene coordinates the model chose to use. A technical explanation
requires evidence from the technical measurements. Everything else can remain
in the original sparse observations as unresolved. A way to qualify an exclusion
is to occasionally open a sample of skipped tiles and use independently hidden
reporters to estimate the lost predictive value. Sample both rejected panels
and closed cells, including rare contexts, and report uncertainty by specimen.
That gives a claim about a specified task and loss tolerance. The hybrid ground
truth here describes synthetic RNA increments. Inferring a causal role in
differentiation would require a biological outcome that tests that role.

## Reproduce

From the checkout root, with R, Matrix and the local embryo source data:

```sh
study=components/neighbors/experiments/program_discovery
Rscript --vanilla "$study/biological_prepare.R" /tmp/fibro-original.rds
sh "$study/blind_domain/run.sh" /tmp/fibro-original.rds /tmp/fibro-blind-results
Rscript --vanilla "$study/blind_domain/scale.R" /tmp/fibro-scale /tmp/fibro-scale/scale.tsv
```

The script runs the frozen learners on matched and sham cases, then scores their
predictions separately. Use the optional third argument `single` or `bank` for one
phase. Generated fixtures, per-cell masks and model outputs stay in the specified
directory. The checked-in evidence contains per-specimen aggregates, selected
anonymous gene IDs and the readout figure. This is a CPU discovery probe with
one BLAS thread per process and at most three seeds processed concurrently.
The separate training-size comparison uses up to two concurrent fits.

An early run started before the genes-first fitter's pooled-donor adjustment
was frozen. The reported single-tile and several-tile comparisons were rerun
end to end with the final fitter. Independent calculations checked the paired
profile distributions, frozen gate replay, union of requested coordinates,
and the read-value calculation with each reporter hidden.

# A time-labelled mouse embryo atlas

The atlas follows mouse development across observed collection stages. The first
example asks how many cells express a specified gene in each staged sample.
The somite window provides an early cross-study test because somite counts
give an independent anatomical measure of development. Both the original
specimen labels and the counts used to calculate each fraction are inspectable.

## Get the published expression data

From the Cellerator root, run:

```sh
export ATLAS_DATA_ROOT=/mnt/block/embryo
ATLAS_SCOPE=full bash examples/atlas/download.sh
```

`full` selects the Cambridge time course, the Guangzhou cell annotations, and
all 37 Guangzhou count matrices from E1.5 through E19.0 (39 files, 111.63 GB).
Use `ATLAS_SCOPE=somite` for the Cambridge archive plus the Guangzhou annotations
and E8.5, E9.0, and E9.5 matrices (5 files, 33.36 GB). Cambridge distributes
its time course in a single archive. Changing from `somite` to `full` reuses
the files already present. The existing Qiu data stay at their source location.
[Pinned file inventory](sources.tsv) · [Cambridge archive](https://bioinformatics.stemcells.cam.ac.uk/rlh60/Supplemental/ExtendedMouseAtlas/) · [Guangzhou release](https://ngdc.cncb.ac.cn/omix/release/OMIX014646)

The downloader prints the current file, transferred bytes, total bytes and
percentage to stderr, including when output is redirected. Interrupt with
Ctrl-C and rerun the same command to resume. Complete files are checked against
the published lengths and file signatures where applicable. Cambridge also
publishes an MD5. An unchanged verified file is skipped on subsequent runs.

| Variable | Meaning |
|---|---|
| `ATLAS_DATA_ROOT` | Destination containing `cambridge/`, `guangzhou/`, and the local `velocity/` directory. Defaults to `/mnt/block/embryo`. |
| `ATLAS_SCOPE` | `somite` (default) or `full`. |
| `ATLAS_STUDIES` | Comma-separated selection from `cambridge`, `guangzhou`, and `mela`. Defaults to `cambridge,guangzhou`. |
| `ATLAS_PROGRESS_SECONDS` | Interval between byte updates. Defaults to 10 seconds. |
| `ATLAS_ATTEMPTS` | Consecutive attempts without progress before reporting a file incomplete. Defaults to 4. |

Use `ATLAS_SCOPE=full bash examples/atlas/download.sh --list` to preview the
selection offline.

Guangzhou files are fetched in 4 MiB ranges. If a response ends early
(curl exit 18), the downloader checks the returned range and retains its
received bytes. The next request begins at the new offset. A mismatched
range leaves the existing prefix intact.

### MELA

After the first E8.5 replicate finishes, fetch the full processed Mouse
Embryonic Lineage Atlas release and the authors' supplementary tables with

```sh
ATLAS_DATA_ROOT=/mnt/block/embryo ATLAS_STUDIES=mela ATLAS_SCOPE=full \
  bash examples/atlas/download.sh
```

The script checks an existing `mela/E8.5-R1.h5td` against Zenodo's MD5 and
resumes its own interrupted transfers from `.part` files. The full selection
contains 16 per-embryo H5TD files spanning E7.5 through E10.0, the combined
trees, five combined CSVs, and five supplementary tables (83.80 GB total).
The supplementary tables are pinned to the authors' Git revision and checked
against their Git blob hashes. Use `--list` to print the selected paths.
[Zenodo v2](https://zenodo.org/records/23088914) · [Authors' download page](https://mela.wi.mit.edu/download/)

## Run the native example

Build from the Cellerator root with Clang 18+, Ninja, CMake 3.28+ and HDF5.

```sh
cmake -S . -B build/atlas -G Ninja \
  -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Release \
  -DCELLERATOR_ENABLE_CUDA=OFF -DCELLERATOR_ENABLE_IO=ON \
  -DCELLERATOR_IO_ENABLE_RDS=OFF -DANNDATAPP_ENABLE_ZARR=OFF \
  -DCELLERATOR_BUILD_TESTS=OFF
cmake --build build/atlas --target cellerator_atlas
bash examples/atlas/prepare.sh qiu embryo_13 > build/atlas/specimens.tsv
build/atlas/cellerator_atlas build/atlas/specimens.tsv ENSMUSG00000030699 ENSMUSG00000001493
```

In the local exon counts, **Tbx6 is detected in 143 of 12,870 nuclei** in
`embryo_13`. Meox1 is detected in 402. The embryo had 14 somites and was
assigned to E8.75. An ID absent from the source feature axis yields
`measured=no` and `detecting_cells=NA`. A measured gene with zero detections
yields a numeric zero. The example scans bounded blocks, keeps source assays
separate, and counts a cell once for each gene with a positive count.

Omit `embryo_13` to select the twelve Qiu specimens spanning E8.75 to E9.5.
`ATLAS_SCOPE=full bash examples/atlas/prepare.sh qiu` lists all 74.
`ATLAS_QIU_MEX_ROOT` can point at an alternate directory of `embryo_*/exon/`
MEX sources. The [Qiu specimen table](qiu_specimens.tsv) joins publication
Table 1 to the local observation metadata by embryo ID. The number of nuclei
matches both exon and intron matrix headers for every specimen. Local
`embryo_1` and `embryo_12` both carry the day E8.5, while the paper records
0 and 12 somites in the E8.0–E8.5 bin. Each nucleus inherits the stage of its
source embryo. [Qiu et al.](https://www.nature.com/articles/s41586-024-07069-w) · [Supplementary tables](https://media.springernature.com/full/springer-static/esm/art%3A10.1038%2Fs41586-024-07069-w/MediaObjects/41586_2024_7069_MOESM4_ESM.xlsx)

## Add the other studies

- **Guangzhou.** After downloading a stage, run
  `bash examples/atlas/prepare.sh guangzhou E9.0 > build/atlas/guangzhou.tsv`.
  Each H5AD represents a stage cohort. The emitted rows identify that unit and
  report somites as unavailable. The shared CSV contains cell and library IDs,
  anatomy and stage. Check the actual feature identifiers before comparing
  gene detections. The default uses the H5AD feature index. Set
  `ATLAS_GUANGZHOU_FEATURE_COLUMN` if a named text column in `var` carries
  the desired identifiers. Pass the resulting TSV to the same executable.
  [Release and stage files](https://ngdc.cncb.ac.cn/omix/release/OMIX014646)
- **Cambridge.** Run `bash examples/atlas/prepare.sh cambridge` to unpack
  the authors' raw count archive and cell/gene metadata into
  `cambridge/counts_release/`. This is the data preparation boundary for the
  combined matrix. Before making per-embryo comparisons, match the matrix
  barcodes to the cell table, retain the original collected stage, somite
  count and dissection, and establish which samples belong to the same
  embryo. The release includes the earlier Pijuan-Sala cells. The authors
  distinguish original, transferred, and collapsed stages. Using the
  collapsed field merges E9.5 with E9.25. [Cambridge release](https://marionilab.github.io/ExtendedMouseAtlas/) · [Study methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC10906099/) · [Authors' stage-processing code](https://github.com/rosshandler/EmbryoTimecourse2020/blob/master/analysis/H_integrate_embryos/integrate_embryos.R)

The next integration test is to withhold a whole embryo and its libraries, map
its cell states from expression, and compare its observed somite count with
those of the reference embryos supplying matches. The detection table gives
a baseline for shared gene coverage before fitting that reference.

## Revisit read alignment when it changes the comparison

The first example uses each study's published quantification. Matching an
Ensembl ID reconciles a feature name. The counts still depend on the gene
annotation, handling of introns and multimapping reads, UMI deduplication,
and whether the assay sampled cells or nuclei. An expression-space integration
also leaves those original counting decisions in force.

For a later raw-read comparison, select overlapping embryos, quantify against
one versioned mouse genome and gene annotation, and generate like-for-like
exonic and intron-inclusive count layers using each assay's barcode and UMI
rules. Keep the published counts beside the new counts and retain the original
cell and specimen links. Compare gene detection and held-out stage matches
under both quantifications before expanding to the full series.

| Study | Published quantification and route back to reads |
|---|---|
| Qiu | sci-RNA-seq3 nuclei, STAR 2.6.1d, mm10 / GENCODE VM12. Local exon and intron matrices are separate. [GEO methods](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM7124720) · [GSE228590](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE228590) · [Early specimens, GSE186069](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE186069) |
| Cambridge | The E8.5–E9.5 extension used Cell Ranger 3.1.0, mouse reference 1.2.0, mm10 / Ensembl 92. [Extension, E-MTAB-11763](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-11763) · [Earlier atlas, E-MTAB-6967](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-6967) |
| Guangzhou | 10x whole-cell counts, STAR 2.7.6a / GENCODE vM21. [mdCLA methods](https://www.nature.com/articles/s41556-026-01971-3) · [Developmental series reads, CRA003171](https://ngdc.cncb.ac.cn/gsa/browse/CRA003171) |

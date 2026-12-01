# Learning with published regulatory structure

These examples use the same native knowledge catalog for two questions.
The PBMC example fits the expression of held-out target genes. The TAL1
example asks how a model can share computation across alternative members
of a molecular complex.

After fetching the TAL1 selection, build both examples in the host build.
The PBMC example also needs the HDF5 development library and the pinned
PBMC3K count matrix under `CELLERATOR_DATA_ROOT`. The fixture uses legacy
H5AD compound feature and barcode records. Its reader is local to this example.
[Catalog setup](../../components/knowledge/) · [PBMC fixture manifest](../../tests/live/fixture/pbmc3k_quantitative_v1.json)

```sh
cmake -S . -B build/knowledge -DCELLERATOR_KNOWLEDGE_BUILD_EXAMPLES=ON
cmake --build build/knowledge --target cellerator_knowledge_tal1 cellerator_knowledge_pbmc
build/knowledge/components/knowledge/cellerator_knowledge_tal1
build/knowledge/components/knowledge/cellerator_knowledge_pbmc
```

## PBMC target prediction

Each cell contributes its own expression vector. The inputs are transcription
factor RNA measurements. The targets are disjoint genes that receive at least
one bound TRRUST link. Taking `log1p` of each count independently keeps target
counts out of the input transform. A reproducible split assigns 2,160 cells to
training, 270 to validation and 270 to testing. Both axes require detection
in at least 108 training cells. All genes listed as human TRRUST regulators
are excluded from the target axis.

The model predicts `bias + W*x + U*(V*x)`. TRRUST fixes the coordinates of the
structured matrix `W`. Its weights and the rank-four residual are trainable.
The model declares its ordered regulator and target axes. A checked projection
borrows the bound relation for forward application and both gradients. Each
curated weight index also identifies the source assertions for that pair.
Source modes stay attached to the assertions. Expression across cells also
reflects cell state and unobserved factors, so the fitted weights describe the
prediction objective. The control rewires the same numbers of incoming and
outgoing links under a separate support identity and trains on the same cells.
Its held-out error measures how
much the identities of the linked partners help on this particular panel.

With the April 2018 TRRUST release, 755 assertions bind to **653 distinct
pairs** across 124 regulators and 275 targets. There are 34,100 possible
pairs on those axes. Including the residual and target biases gives 2,524
trainable values. The degree-preserving control replaces 561 of the 653
pairs. Both runs use 60 full-batch Adam updates and select the checkpoint
with the lowest validation loss.

| Support | Best update | Validation MSE | Test MSE |
|---|---:|---:|---:|
| Curated | 57 | 0.1273600 | 0.1306228 |
| Degree-preserving shuffle | 59 | 0.1275947 | 0.1308197 |

The test difference is 0.0001969 on one PBMC sample and one shuffle. This
experiment qualifies the training path. Testing biological conservation
across atlases requires independent samples and evidence withheld from the
model. The [host cost comparison](../../bench/knowledge/) checks a different
question using equal numerical work on the full human support.

## TAL1 alternative members

The nuclear TAL1 core complex has two individual protein entries and three
defined sets. For this example the model assigns each alternative a weight,
sums weighted activities within each set, then multiplies the five role
values. The source specifies membership. The model supplies this scoring
function. An explicit sum over all twelve combinations checks the factorized
value and its derivatives with respect to activities and weights. Protein
activities in this exact numerical test are supplied fixture values.
[Reactome TAL1 core complex](https://reactome.org/content/detail/R-HSA-8956524)

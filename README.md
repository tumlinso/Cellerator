# Cellerator

**A computational framework for learning cellular dynamics.**

Cellerator makes biological state, dynamics, observations, events, and
interactions computationally expressible. It aims to represent biological
structure directly and organize computations around a system's identities,
relationships, conditional activity, and geometry. The framework includes its
own native numerical machinery, specialized operations, and layouts; dense
tensor APIs are one option among several.

The [cellular geometry definition](cellular_geometry.md) explains the central
shortcut: constrain possible dependencies and the context needed to determine
their conditions, then exploit that structure throughout learning, layout,
and execution.

Cellerator can compose with PyTorch for learned modules, autograd, and familiar
training workflows. Torch is optional integration infrastructure, not the
definition or limit of the framework. Cellerator supports model-native dense,
sparse, ragged, relational, event-based, and hybrid state, including specialized
native execution. Consumer projects own their scientific hypotheses and
application-specific biological interpretation.

The biological modeling chapter follows a timed change in one cell through
eligible interactions, gradients, and a remote transfer. It also shows a
static RNA-to-ATAC readout. [Biological modeling](docs/biological_framework.qmd)

The optional [single-cell methods](docs/development/single-cell-methods.md)
provide native preprocessing and RNA velocity over caller-owned arrays.
The [scientific examples](examples/) use prepared cell-neighbor graphs for
RNA velocity and sparse expression models for developmental time.
The [native I/O component](docs/development/io.md) reads selected H5AD, Zarr,
RDS, and Matrix Market data into Cellerator buffers.
C++ and CUDA builds require C++20 or newer; the normal CMake/Ninja package build
exports named modules. See the [developer reference](docs/developer_reference.qmd)
for build commands and the [implementation record](docs/current_implementation.qmd)
for qualification status.

The language compiler and its source, build/install integration, public API,
tools, resources, tests, examples, and documentation are maintained in
[Texo](https://github.com/tumlinso/Texo). Cellerator remains focused on
biological modeling and learning, numerical operations and derivatives,
cellular geometry planning, layout, and execution preparation/runtime.

For an executable example of a persistent cell, changing inputs, observations,
and an emitted event stream, see
[`trajectory_experiment.py`](tests/framework/scenarios/trajectory_experiment.py).
The [framework examples index](tests/framework/scenarios/README.md) links additional
state, interaction, stochastic, Torch, population, and inference examples.

The library is early and not near complete. Native operations, Python/Torch
adapters, sparse indexing and support, tokenization, layout work, and execution
experiments have different interfaces and evidence. A source file is not by
itself a supported package capability. See the dated
[implementation record](docs/current_implementation.qmd) for current
boundaries and evidence.

## Start here

- [Getting started](docs/getting_started.qmd): install and exercise a current
  CPU operation.
- [Biological framework](docs/biological_framework.qmd): state, dynamics,
  observations, events, interactions, and composition.
- [Architecture](docs/architecture.qmd): product boundaries, core concepts,
  and current versus proposed source organization.
- [Scope](scope.md): what belongs in Cellerator and what remains with Torch,
  scientific consumers, or adjacent libraries.
- [Cellular geometry](cellular_geometry.md): the scientific and computational
  rationale for specializing around cellular dependencies and their conditions.
- [Native model authoring](docs/native_nn.qmd) covers typed models, parameter
  ownership, and reusable operations.
- [Optional ggml quantization](docs/native_data.qmd#optional-ggml-quantization)
  covers the separately enabled CPU block-quantization bridge.
- [Operations](docs/operations.qmd): current operation families and their
  maturity.
- [Layout and execution](docs/layout_execution.qmd): identity, support,
  routing, layout, preparation, and runtime boundaries.
- [Native sequence](docs/development/sequence.md) covers packed sequence,
  predicate operations, and regulatory execution.
- [Biological knowledge](components/knowledge/) covers reference annotation
  and source-backed structure for model construction.
- [Scientific examples](examples/README.md) include preprocessing and RNA
  velocity reference workflows.
- [Experiments and history](docs/experiments_and_history.qmd): execution-field,
  tokenization, and source-bound records.
- [Python bindings](docs/development/python-bindings.md): import surfaces and
  optional native build requirements.
- [Developer reference](docs/developer_reference.qmd): source/build entry
  points and validation commands.
- [Implementation style](docs/development/implementation_style.md): maintained
  contributor conventions.

Karyoplast, Cytoplast, and Blastback motivate demanding reusable capabilities
for learned cellular dynamics, interacting populations, and reconstruction
from incomplete observations. They remain independent scientific consumers.
AnnData, Scanpy, and RAPIDS-singlecell remain important upstream tools for
established single-cell analysis.

The name joins “cell” and “accelerator.”

# Biological dynamics scenarios

These small numerical systems demonstrate ways to compose the new packages.
Every biological label and rate below is an invented example; running the code
does not validate a biological hypothesis.
Examples using `torch.nn.Module` or Torch collectives require the optional
PyTorch dependency. The native conditional-dispatch example also requires its
optional compiled extension.

Run from the repository root with the source package:

```sh
PYTHONPATH=python python tests/framework/scenarios/trajectory_experiment.py
PYTHONPATH=python python tests/framework/scenarios/trajectory_training.py
PYTHONPATH=python python tests/framework/scenarios/cellular_ai.py
PYTHONPATH=python python tests/framework/scenarios/sparse_regulation.py
PYTHONPATH=python python tests/framework/scenarios/spatial_population.py
PYTHONPATH=python python tests/framework/scenarios/extracellular_coupling.py
PYTHONPATH=python python tests/framework/scenarios/inheritance.py
PYTHONPATH=python python tests/framework/scenarios/stochastic_history.py
PYTHONPATH=python python tests/framework/scenarios/reaction_network.py
PYTHONPATH=python python tests/framework/scenarios/shared_learned_dynamics.py
PYTHONPATH=python python tests/framework/scenarios/coupled_population.py
PYTHONPATH=python python tests/framework/scenarios/observation_inference.py
PYTHONPATH=python python tests/framework/scenarios/scheduled_experts.py
# Requires the optional native conditional extension build:
PYTHONPATH=python python tests/framework/scenarios/scheduled_native_experts.py
PYTHONPATH=python python tests/framework/scenarios/response_precision.py
PYTHONPATH=python python tests/framework/scenarios/distributed_experts.py
```

`trajectory_experiment.py` records observations and events as inputs change.
`trajectory_training.py` trains shared Torch dynamics over ragged private cell
states in explicit truncated-gradient windows.
`cellular_ai.py` composes sparse gene-addressed state, gated interactions,
cell-specific observations, and cell-to-cell signals in one illustrative CPU
model.
`sparse_regulation.py` makes a state change select gated relations from a
sparse interaction graph. `spatial_population.py` builds local neighbor
interactions and a graph-diffusion step. `extracellular_coupling.py` exchanges
amounts between cell identities and finite environment compartments.
`inheritance.py` shows caller-specified daughter-state partition and reset rules.
`reaction_network.py` simulates identity-addressed discrete species counts
with sparse reaction hazards and a separate noisy observation.
`stochastic_history.py` runs
caller-defined stochastic channels and records event history plus observed
states. `shared_learned_dynamics.py` uses the optional Torch adapter to apply
one trainable rule to two independent cell states. `coupled_population.py`
routes a signal between cells and suspends/resumes the recipient.
`observation_inference.py` weights hidden-rate candidates under a supplied
observation score.

The scheduled-expert example connects explicit selected work to topology
estimates, exact parameter revisions, and a CPU callback, then commits results
to their original cells. The native conditional example uses the optional
compiled CPU dispatch adapter while preserving exact expert revisions and
original cell ownership. The response-precision example tests state overrides
against supplied finite response probes. The distributed-expert example shows
the optional Torch adapter in its single-process mode; a multi-process CPU
Gloo test is described in the
[distributed dispatch guide](../../../docs/distributed_execution.qmd#optional-torch-collective).

These scripts illustrate a composition route from caller-defined state changes
to active sparse relations and then to explicitly selected and physically
planned work. Cellerator does not infer event-to-expert meanings or biological
assumptions. Numerical choices, measurements, and interventions remain
explicit Python inputs so callers can replace them with their own formulation.

Additional subsystem references:

- [Modeling trajectory and state vocabulary](../../../docs/biological_framework.qmd)
- [Revisioned conditional execution](../../../docs/distributed_execution.qmd)
- [Native conditional planning and scheduling](../../../docs/native_scheduling.qmd)
- [Revision-pinned CUDA parameter transfer](../../../docs/distributed_execution.qmd#revision-pinned-parameter-transfer)
- [Worklist regulatory gates](../../../docs/framework_regulatory_gates.qmd)
- [Native CUDA runtime](../../../docs/framework_cuda.qmd), with focused V100
  numerical checks; see the linked validation report for scope and limits
- [Incremental sparse invalidation](../../../docs/incremental_cellular.qmd)
- [Cell and environment coupling](../../../docs/cellular_coupling.qmd)
- [Sparse stochastic reaction networks](../../../docs/reaction_networks.qmd)
- [Native sparse relation attention](../../../docs/framework_cuda.qmd#sparse-relation-attention)
- [Native grouped linear operations](../../../docs/framework_cuda.qmd#grouped-linear)
- [Packed-state embedding bags](../../../docs/framework_cuda.qmd#packed-state-embedding-bags)
- [Training independent trajectories](../../../docs/nn_foundation.qmd#trajectory-training)
- [Response-sensitive precision](../../../docs/native_data.qmd#response-sensitive-state-precision)

# CPU RNA velocity reference

The reference example fits deterministic steady-state velocity and optionally
refines the fit using second-order neighborhood moments. It also demonstrates
selective precision. Inputs are signed-stride dense, CSR, or CSC Cellerator
views. FP16 input storage widens at evaluation, and callers choose FP32 or FP64
arithmetic according to the numerical contract. Callers provide topology,
workspace, result buffers, and worker synchronization.

Configure the root build with `CELLERATOR_BUILD_VELOCITY_EXAMPLE=ON`.
Use `CELLERATOR_ENABLE_CUDA=OFF` for a host build. Build and run the
`cellerator_velocity_steady_state_example`,
`cellerator_velocity_stochastic_example`, or
`cellerator_velocity_selective_precision_example` executable. Build-tree
consumers link `cellerator_velocity_reference` and import
`cellerator.examples.rna_velocity` with C++20 and the matching Clang scanner.
[Method API](../../../docs/development/velocity/api.md) ·
[Selective precision](../../../docs/development/velocity/precision.md)

With `CELLERATOR_BUILD_TESTS=ON`, run
`ctest --test-dir <build> -R '^cellerator-velocity-' --output-on-failure`.
`CELLERATOR_BUILD_METHOD_QUALIFICATION=ON` also builds the native qualification
drivers. Historical scripts and receipts retain their original source paths
and apply to the revisions they identify.
[Qualification history](../../../docs/development/velocity/validation.md)

The reference source derives from CCell. The [license](../../../docs/licenses/ccell/LICENSE)
and [third-party notices](../../../docs/licenses/velocity/THIRD_PARTY_NOTICES.md)
record the provenance.

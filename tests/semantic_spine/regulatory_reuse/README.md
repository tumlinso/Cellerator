# Regulatory relation reuse tests

The signed test network has four regulators, five genes, and nine edges.
The CUDA test checks forward application and transpose accumulation against
the independent CPU oracle. It reuses one prepared topology across two
value generations and checks that rejecting a stale generation leaves the
output untouched.

Configure the root build with `CELLERATOR_BUILD_SEMANTIC_SPINE_V1=ON`.
Build and run `ceSemanticSpineReferenceFixture` to check the CPU oracle.
With CUDA enabled, build `ceSemanticSpineDemo` and run it on a selected
device. Pass `--require-sm70` for the original Volta acceptance check.
[Original acceptance contract](../../../planning/semantic-spine-v1/04_VALIDATION_AND_DEMO.md)

To reproduce the sealed planning-package checks with their original paths
and hashes, use the [package at revision 30ec292d](https://github.com/tumlinso/Cellerator/tree/30ec292d/planning/semantic-spine-v1).

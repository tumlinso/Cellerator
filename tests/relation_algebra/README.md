# Biological relation examples

This host-only example constructs and validates six biological scenarios using
Cellerator's public typed-relation and execution-lifetime contracts. It does
not execute a kernel, parse or store a dataset, or depend on a framework
adapter.

- Sparse state embedding: gene-feature to latent-state relation apply.
- Regulatory propagation: directed regulator to target-gene propagation.
- Transition/transport: identity-preserving state transition.
- Hierarchy incidence: forward incidence pooling and transpose broadcast.
- Multimodal relations: distinct RNA and ATAC sources with one destination.
- Perturbation delta propagation: immutable response structure with a
  generation-checked mutable delta value plane.

Build `biological_relations_example` in a configured host or CUDA build tree.
Run CTest with `-R '^biological_relations_example$'` when tests are enabled.
To compile and run it directly with the C++20 compiler baseline, use:

```bash
clang++-18 -std=c++20 -Wall -Wextra -Werror -pedantic -Iinclude \
    tests/relation_algebra/biological_relations.cc \
    -o build/biological_relations_example
build/biological_relations_example
```

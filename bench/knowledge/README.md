# Prepared regulatory relation costs

Use the full human TRRUST support from a generated knowledge catalog.
Both paths receive identical FP32 weights, deterministically generated
observations, and output cotangents at batch widths 1 and 32. The Cellerator
path uses native relation apply and transpose. The dense path expands the
same weights into a zero-filled matrix and uses single-threaded OpenBLAS
SGEMV or SGEMM. Both evaluate weight gradients only for the bound edges
with the same native support contraction. An independent FP64 loop checks
all three outputs before timing.

The calculation covers one forward and backward pass with fixed weights
and reports initial sizing, allocation, axis binding, projection and weight fill once.
Dense expansion is additional one-time work. Repeated times include the
sparse scalar-forward gather and scatter for the larger batch. Retained
bytes count caller arrays and distinguish temporary binding capacity,
shared arrays, provider-specific arrays, and batch scratch. Static catalog
bytes, third-party internal memory, source retrieval, code generation,
and optimizer updates lie outside the intervals. The benchmark exercises
the regulatory branch underlying the PBMC example with controlled numeric
inputs.

Enable `CELLERATOR_KNOWLEDGE_BUILD_BENCHMARK` when configuring a host build
with a selected knowledge snapshot. Build `cellerator_knowledge_cost` and use
`--check` for a correctness-only run. The one-shot Autobench recipe uses
Clang 18 and the host OpenBLAS development package. Generate the catalog with
the current tool so the source uses the perturbation namespace. From the
repository root, set `generated` to that catalog directory and freeze the two
generated inputs through Autobench.

```sh
autobench input import --project "$PWD" --name knowledge-cost/catalog.cc \
  --file "$generated/catalog.cc" --non-executable
autobench input import --project "$PWD" --name knowledge-cost/Cellerator/knowledge/generated.hh \
  --file "$generated/Cellerator/knowledge/generated.hh" --non-executable
autobench run --project "$PWD" --file bench/knowledge/cost.toml
```

The CPU timing packet pins its process to one logical CPU. It reports the
median and range over seven interleaved samples, each consisting of 32
passes per provider.

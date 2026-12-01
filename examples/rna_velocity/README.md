# RNA velocity neighborhood moments

Spliced and unspliced RNA counts vary between nearby cells. In this example a
weighted neighbor graph estimates the local means, variances, and covariance
of those two quantities for each gene in each focal cell. Cellerator prepares
the sparse graph once and reuses it for both expression fields, their squares,
and their product. The scVelo harness then feeds the native means into the
same deterministic velocity fit and compares the fitted coefficients,
residuals, and selected velocity genes. The pinned scVelo checkout contains
the pancreas and dentate-gyrus slices used here. [Probe design](native-neighborhood-moments.md)

## Build

From the repository root, initialize the reference checkout if needed. Use
Clang 18 or later, Ninja, and a CUDA toolchain with a compatible host compiler.
The build helper records source hashes, build flags, and executable hashes in
`ce_native_probe_build_manifest.json`. Set the architecture to match the GPU
you will use. The default is `70` for V100.

```sh
git submodule update --init examples/ports/scvelo
python3 tests/native_numeric/build_probe.py \
    --build /tmp/cellerator-rna-velocity-build \
    --cuda-root /path/to/cuda-12.9
```

## Compare with scVelo

Use a Python environment with the dependencies in the pinned scVelo
[project file](../ports/scvelo/pyproject.toml), including `setuptools-scm`
for version discovery from source. Run the command below with one GPU
available to the process. The native executable uses the first visible
device. The command runs the analytic self-test and the two scVelo fixtures
bundled in the reference checkout.

```sh
PYTHONDONTWRITEBYTECODE=1 \
NUMBA_CACHE_DIR=/tmp/cellerator-rna-velocity-numba \
MPLCONFIGDIR=/tmp/cellerator-rna-velocity-mpl \
python3 examples/ports/scvelo/probes/native_moments/harness.py \
    --native /tmp/cellerator-rna-velocity-build/ceNativeNeighborhoodMoments \
    --build-info /tmp/cellerator-rna-velocity-build/ce_native_probe_build_manifest.json \
    --cellerator-root "$PWD" \
    --output /tmp/cellerator-rna-velocity-results \
    --mode correctness \
    --only scvelo-pancreas-100 \
    --only scvelo-dentategyrus-100 \
    --warmups 0 --repeats 1
```

The harness writes the numerical acceptance limits, input provenance, native
results, and comparison metrics under the output directory. Start with
`summary.json` and the per-dataset comparison reports. Keep the optional
synthetic timing runs separate from claims about the biological datasets.
[Reference harness and recorded results](../ports/scvelo/docs/native-moments-probe.md)

For the additional CellRank fixture, add `--only cellrank-200` and
`--cellrank-root /path/to/CellRank`. The checkout supplies both the
reference calculation and `tests/_ground_truth_adatas/adata_200.h5ad`.

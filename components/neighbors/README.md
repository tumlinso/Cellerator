# Cellerator Neighbors

The [program discovery pilot](experiments/program_discovery/README.md) tests
masked prediction, cross-specimen feature selection and source placement on
local embryonic fibroblasts.
The [blind tile experiment](experiments/program_discovery/blind_domain/README.md)
tests whether a learned panel and cell gate can retain a state-linked signal
while excluding an equally rare technical signal.

CUDA builds provide routed search through `Cellerator::neighbors`. Request
the `neighbors` component from an installed Cellerator package and include
headers under `Cellerator/neighbors`.

Forward-neighbor search owns index/query lifecycle, routing,
caller-facing search configuration, and result semantics for CellShard-backed
matrices.

Exact search owns the reusable CUDA top-`k` routines for shard-local routed
segment scans and compact device-side result merges. Task-specific policy
such as forward-time routing stays above that layer.

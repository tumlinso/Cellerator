# Sparse-support evaluation intake

Start with an already tokenized ranked record or event. The CPU intake
preserves its external identities, calculates exact candidate views from
supplied topology, and can write a hash-checked raw bundle. NumPy is its
runtime dependency. The caller supplies tokenization, biological meaning and
provenance. [Source and public imports](../../bench/sparse_support/evaluation/__init__.py)

## Python API

This example uses two directed edges in reverse of their canonical sort
order. The ranked record queries gene -3. The event record queries entity 0
and falls inside its cell's supplied time window.

```python
from bench.sparse_support.evaluation import prepare_events, prepare_ranked

topology = dict(edge_ids=[9, -2], source_entity_ids=[0, -3],
                destination_entity_ids=[7, 7])

ranked = prepare_ranked(
    **topology, cell_ids=[10], gene_ids=[-3], rank_positions=[2],
    token_ids=[88],
)
events = prepare_events(
    **topology, cell_ids=[-4], entity_ids=[0], occurrence_ids=[-20],
    event_ordinals=[71], timestamps=[8.5], timestamp_windows={-4: (8, 9)},
)

assert ranked.arrays["candidate_edge_ids"].tolist() == [-2]
assert ranked.arrays["native_candidate_edge_ids"].tolist() == [1]
assert events.arrays["candidate_edge_ids"].tolist() == [9]
assert events.arrays["native_candidate_edge_ids"].tolist() == [2]
assert events.arrays["native_event_ordinals"].tolist() == [0]
```

External IDs are opaque signed 64-bit values. Negative and zero IDs are
valid, and edge and token/occurrence IDs must be unique within their domains.
The canonical edge order is sorted by external ID. The arrays
`edge_ids`, `native_edge_ids` and `native_edge_ordinals` align at
`[-2, 9]`, `[1, 2]` and `[0, 1]` in this example.
`edge_input_index` maps that order back to the caller's original order.
Native cell and entity arrays have corresponding external ID maps. Query
arrays carry both the external and native cell, entity and record IDs.
Each native positive ID is local to this bundle's mapping. An adaptive
adapter must extend a retained mapping or allocate a new identity namespace
when rebuilding it. Resorting after insertion can otherwise renumber
existing entities and edges. [Mapping and array definitions](../../bench/sparse_support/evaluation/inputs.py)

## Windows, roles and capacities

The intake groups records by cell and preserves the caller's order within
each cell. `query_input_indices` and `query_record_ids` identify original
records, including repeats of the same entity. A ranked record preserves
its supplied rank separately from its position. An event record preserves
its supplied ordinal, even if another record repeats it or has a lower
one. `native_event_ordinals` uses the monotonic per-cell position instead.
The example maps event ordinal 71 to native position 0.

Event position windows use half-open ranges in per-cell caller order.
Timestamp windows independently use half-open time ranges and preserve
record order. Records must pass both windows when both are supplied.
Choose and record a scale before mapping supplied timestamps to the native
temporal ABI's integer time units. If the model needs a different
definition of a window, the adapter must express it explicitly.

`query_role="source"` retrieves source postings, `"destination"` retrieves
destination postings, and `"either"` computes their deduplicated union.
Candidate output uses `candidate_offsets` and `candidate_edge_ids` in
logical edge order. Optional `active_conditions` requires the cell to meet
every condition attached to an edge. The bundle keeps condition participants,
structural candidates and condition-eligible candidates in separate arrays.
A native runner also needs the owning relation and structure epoch, role
labels, and valid prepared views.

`CapacityLimits` can bound edges, query records, candidate items per view,
and declared condition participants. Crossing a bound raises
`CapacityExceeded` with resource, capacity and required count. With no
provided bounds, arrays grow with the number of records and incidences.
[Public preparation contract](../../bench/sparse_support/evaluation/inputs.py) ·
[Exactness and capacity tests](../../tests/sparse_support/test_evaluation_inputs.py)

## Raw-bundle/runner adapter

`write_raw_bundle` writes into an empty directory. The
`cellerator.scaled_sparse_fixture_bundle.v1` manifest provides file names,
dtypes, shapes, byte counts and SHA-256 digests. `load_raw_bundle` checks those
descriptors. The existing packed benchmark reader can load selected arrays
under the same schema. An execution adapter must then choose its fields,
supply missing relation and epoch metadata, and apply the correct backend
readiness and ownership contracts. In this schema,
`source_entity_id` and `participant_entity_id` name the directed
source and destination endpoints. The manifest's `metadata.evaluation`
records mode, provenance, windows and aggregate counts. [Fixture
format](../../bench/sparse_support/scaled_fixtures.md) · [Existing
reader](../../bench/sparse_support/packed_training_benchmark.py)

From the repository root, use the CLI for a NumPy archive and a JSON spec.
Topology keys are `edge_ids`, `source_entity_ids` and
`destination_entity_ids`. Ranked keys are `cell_ids`, `gene_ids`,
`rank_positions` and optional `token_ids`. Event keys are `cell_ids`,
`entity_ids`, `occurrence_ids`, `event_ordinals`, with optional
`timestamps` and `event_values`. Both modes accept a cell universe and
targets. Put role, conditions, provenance, capacities and any event
windows in the JSON spec. Use string keys for opaque numeric IDs in JSON.

```sh
python -m bench.sparse_support.evaluation prepare-ranked \
  --input-npz ranked_arrays.npz --spec-json ranked_spec.json \
  --output bundle/ranked-cohort
python -m bench.sparse_support.evaluation prepare-events \
  --input-npz event_arrays.npz --spec-json event_spec.json \
  --output bundle/event-cohort
```

## Retained mechanism catalog

`python -m bench.sparse_support.evaluation catalog` prints the 15-family
catalog, including source, status, evidence and measured scope. It
covers reverse and temporal indexes, condition worksets, support proposals
and deltas, latent gates, sparse SIMT, CE-GEO N64, indexed shared values,
CSR and bitmap retrieval, ordered posting concatenation, counted flat
conditions, shared pair-condition caching and the parallel workset probe.
The width-64 CE-GEO consumer is a physical realization. The logical input
model retains its own widths. [Mechanism catalog](../../bench/sparse_support/evaluation/families.json)

## Evidence boundary

CPU checks cover identity, exact candidates, sparse storage shape and raw
bundle compatibility. The catalog records GPU qualification separately for
each measured workload. Learned-support quality and scientific validity
depend on the supplied problem and data. Preserve the results from both
winning and losing backends when comparing a new workload. [Evaluation
tests](../../tests/sparse_support/test_evaluation_inputs.py) ·
[Benchmark protocol](../../bench/sparse_support/README.md)

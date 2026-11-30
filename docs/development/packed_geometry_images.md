# Packed geometry images

A packing image stores physical records and the maps needed to recover their
logical order. Choose the reader by format, validate the host image, then bind
the projection the operation consumes.

| Image | Borrowed view |
| --- | --- |
| `CPK1` | `validate_persistent_packing_payload_host` checks the combined plan, row order, records, tiles and value plane against the expected compatibility. `rebind_persistent_packing_payload` can map the validated view onto an equal-sized copy already placed on a device. |
| `CPE2` | `validate_execution_image_v2_host` checks the image and its projection catalog. Prebind the chosen directory entry at the host or copied base. A typed projection provider validates or activates its own records and binds the expected value plane. A `CPK1` compatibility section keeps the original encoding. |

See the [CPK1 reader](../../include/Cellerator/layout/packing/persistence/persistent_packing_payload.hh),
[CPE2 reader](../../include/Cellerator/geometry/persistence/execution_image_v2.hh),
and [projection provider contract](../../include/Cellerator/execution/preparation/provider_projection.hh).

`CellPackingBinding` associates a validated CPK1 view with logical axes,
physical order and runtime value identities. It borrows the original arrays.
Separate bindings can share immutable maps. For CPK1 the embedded values have
projection-local order. For a CPE2 projection with a separate value plane,
supply the generation, order and readiness expected by that provider. Keep
the image, any offset replica, and the numerical values in their declared
placement through the last asynchronous reader. Copying an image, rebinding
its addresses, and waiting for its values are distinct steps. See the
[binding contract](../../include/Cellerator/execution/preparation/cell_packing_binding.hh)
and [layout and execution](../layout_execution.qmd).

To apply feature weights and reduce rows directly from a CPK1 payload, use
`make_persistent_feature_weighted_row_reduction_view`. The path consumes the
validated records and tiles without rebuilding CSR or Blocked ELL. For other
block-masked consumers, `geometry::bind_packed_row_records` and
`geometry::bind_row_masked_tiles` borrow the masks, offsets and values. A
supplied feature-block offset replica must match the validated plan and source
placement. See the [direct reduction binding](../../include/Cellerator/layout/packing/persistence/persistent_packing_payload.hh)
and [packed tensor views](../../include/Cellerator/layout/packing/persistence/packed_tensor_views.hh).

## How a packing plan becomes an image

Suppose sampled rows are `A,C`, `A,C` and `B`, and the feature blocks can
hold two columns. Separate blocks for A and C cost four row-to-block
references across the first two rows. Grouping A with C reduces these to two.
B needs one reference either way. On large inputs the MinHash/LSH stage
nominates candidates from sampled support. The packing optimizer scores
proposed moves exactly under its configured objective on the evaluation
support. A sample and exact scoring serve different purposes. The former
limits the search, while the latter keeps a candidate from being accepted on
a similarity estimate alone. See the [candidate finder](../../include/Cellerator/geometry/discovery/gene_candidate_discovery.hh)
and [packing optimizer](../../include/Cellerator/geometry/packing/optimizer.hh).

The frozen plan records feature permutation and inverse, feature-to-block
and local offset, block widths and axis identity. Applying it to the full
partition produces block records. Bounded local row ordering can improve
nearby reuse, and lowering makes row-masked tiles while preserving the row
recovery map. An output or gradient can therefore return to the same cell
and feature. Compare against ordinary CSR, SELL, or low-sharing paths when
co-occurrence is weak or reuse is short. Optimizing feature groups and row
order together remains a research question. See the
[packing design and bounded evidence](../../planning/archive/docs/cellpack_cp_bp.qmd).

## Interpret the statistics

The versioned `row_active_block_references` objective measures a physical
surrogate. Occupancy, imbalance, padding and reuse characterize execution.
Admissible biological dependencies require model or scientific evidence.
Supply cold sidecar information for statistics that need module, transpose,
cross-partition, activation or quantization data. Treat unavailable statistics
as unknown. Keep canonical storage distinct from a replaceable execution image
when comparing regeneration costs. See the [cellular geometry definition](../../cellular_geometry.md),
[physical geometry view](../../include/Cellerator/layout/cell_packing_geometry.hh),
[storage design history](../../planning/archive/docs/storage_distribution_and_interop.qmd)
and [source-bound image replay record](../../planning/archive/docs/history/programs/image_replay_validation.md).

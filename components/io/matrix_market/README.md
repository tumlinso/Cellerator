# Matrix Market and MEX

Set `CELLERATOR_ENABLE_IO=ON` and link `Cellerator::io`.
`CELLERATOR_IO_ENABLE_MATRIX_MARKET` defaults to `ON`. Use
`import cellerator.io;` to open a general coordinate `.mtx` or single-member
`.mtx.gz` file. Integer values use signed 64-bit storage, real values use
binary64, and pattern entries use unit bytes. The provider chooses index and
offset widths independently from the header bounds. Source entries retain
their order within each group, including duplicates and explicit zeros.

## Numeric access

Set `OpenOptions::grouped_axis` to `Axis::row` for CSR or `Axis::column` for
CSC. The selected axis must be nondecreasing in the source. `open_mex`
selects grouped columns, assigns feature and cell roles, and preserves
caller-provided axis IDs.

Set `allow_provisional` to read whole groups directly with `read_next_into`.
The result describes the actual range written. Empty groups occupy positions
and offsets. A successful short read can leave one pending group for the
next call. Only the published range of the destination holds a result.
If the pending group exceeds the supplied destination, `Status::capacity`
reports its exact entry count in the result and the caller can retry. If a
group exceeds the context's `WorkerOptions::group_entries` bound, the context
reports the first entry count beyond that bound and terminates. Open a new
context with a larger bound to retry the stream. Text records must fit the
64 KiB scanner buffer.

Use successful results marked `slice_verified` according to the consumer's
provisional policy. Reaching EOF verifies the record count and gzip trailer.
Subsequent successful results and `Status::end` report `source_verified`.
A late source or format error invalidates earlier provisional results.

`build_matrix_market_index` verifies an ordered source and publishes a new
sidecar. Pass that pathname through `OpenOptions::index_path` to obtain
`prepare`, `read_into`, and `major_lengths`. Keep the original source and
sidecar immutable during open sessions. The sidecar stores a prefix count
and byte position per group. Gzip sidecars also store restart checkpoints
with a caller-selected minimum spacing. Plain files use ordinary byte seeks.

## MEX axis tables

Open the containing directory with `open_mex`. A directory supplies a matrix,
`features.tsv` or legacy `genes.tsv`, and `barcodes.tsv`, each plain or gzip.
Use `axis_requirements` and `read_axis_into` to size and fill caller-owned
text and offsets. The first query on each axis verifies its record count
against the matrix. Later queries use the verified source stamp. Missing
fields are represented by the row's field count. A present empty field has
equal adjacent byte offsets. All supplied fields, including position and
feature-type columns, retain their source order and raw text.

The buffered scanner, coordinate tokenization, and grouped counting follow
the former CellShard ingest implementation at `1843c8e` (Apache-2.0).
[Buffered scanning](../../../packages/CellShard/include/CellShard/ingest/internal/scan.cuh)
and [coordinate ingest](../../../packages/CellShard/include/CellShard/ingest/internal/mtx/mtx_reader.cuh)
record the source designs.

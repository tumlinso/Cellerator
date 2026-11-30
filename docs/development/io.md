# Native matrix I/O

Build the optional `Cellerator::io` component with `CELLERATOR_ENABLE_IO=ON`.
The provider options below default to `ON` within I/O. Set a provider option
to `OFF` to omit that format and its dependencies.

| Provider | Build option | Selection |
| --- | --- | --- |
| AnnData++ | `CELLERATOR_IO_ENABLE_ANNDATA` | Backed H5AD or Zarr, using `X` or a named layer |
| RDS | `CELLERATOR_IO_ENABLE_RDS` | Indexed gzip `Matrix::dgCMatrix`, with an explicit sidecar |
| Matrix Market | `CELLERATOR_IO_ENABLE_MATRIX_MARKET` | Ordered general coordinate files and MEX directories |

Installed consumers request `find_package(Cellerator CONFIG REQUIRED COMPONENTS io)`
and link `Cellerator::io` with C++20 modules and compiler extensions disabled.
Use `import cellerator.io.anndata;` and `import cellerator.io.rds;` for the
format-specific APIs in `cellerator::io::anndata` and `cellerator::io::rds`.
The AnnData provider requires AnnData++ 1.2.1 for the
fixed-rank prepared transfer path. Omit `OpenOptions::array` to select the
AnnData `X` slot. A supplied key selects a layer.

## Open, provision, and read

An `io::Matrix` owns one open selection. Prepare one `io::ReadContext` per
worker and call `source()` for its borrowed descriptor. File, worker, and
destination lifetimes remain separate. Drain every callback before closing or
replacing a worker or its matrix. A retained plan belongs to the open
generation that prepared it.

On a seekable source, call `prepare` on a dense rectangle or a sparse
major-axis range with its complete minor axis. The result contains exact
byte requirements for the destination arrays. Pass the plan and host buffers
to `read_into`. For a signed-stride dense destination supply the allocation
that covers the entire addressed span. The returned matrix view borrows the
destination. Use `bind_dense` or `bind_compressed` to recover an existing
typed Cellerator view. Read status governs whether a destination is usable.

For ordered Matrix Market, pass the grouped axis in `OpenOptions` and set
`allow_provisional` to read forward from the original file. Call
`read_next_into` with a maximum major count and the destination capacity.
It delivers complete groups and can return a shorter range. During the first
pass, successful batches are provisional until the terminal `end` status
verifies the file. A late parse, order, or trailer failure invalidates that
provisional generation. Build an explicit sidecar with
`build_matrix_market_index` for verified seekable reads. See the
[Matrix Market provider contract](../../components/io/matrix_market/README.md).

`open_mex` opens the feature-by-cell matrix and the feature and barcode files.
Read their available fields separately through `axis_requirements` and
`read_axis_into`. The row offsets index fields and the field offsets index
text bytes. The text span contains only field bytes. A supplied empty field
has an ordinal and equal adjacent offsets. MEX axis positions and
caller-supplied axis identities are distinct. AnnData and RDS metadata remain
accessible through their format-specific interfaces.

## Stream and measure

Bind a cell-major compressed source with `FetchQueue::prepare_io`.
Use `fetch` for seekable ranges or `fetch_next` for a forward source. A
forward consumer advances by the returned range, including when it is
shorter than requested. Occurrence mapping preserves logical rows and
repeated cells when seekable reads are coalesced or reordered. SELL packing
continues to require explicit precision policy.

Supply a `FetchClock` for phase times. Set `record_source_counters` to collect
sizing, length-query, and payload statistics separately. Counter bits specify
which measurements are available. Gzip input and decoded bytes include decoder
work such as replay. AnnData++ reports logical backend bytes and read calls.
Remote wire bytes and provider time are independent counters. Output sizes
and queue, packing, and read times are in the fetched batch.

Enable `FetchTuner` on a prepared queue and feed completed consumer windows
after releasing their tickets. Compare the same logical work within the same
provisioned budget. A copy schedule hook can apply a threshold to later CUDA
copies. The queue uses one worker job at a time and up to two slots.

In numeric mode the RDS provider charges a conservative 1 MiB per worker for
its fixed decoder workspace. AnnData++ workers reserve the supplied scratch
allowance. Backend memory outside those reservations depends on the library.
In particular, the fixed-rank bridge avoids per-block C++ planning vectors
while Zarr can still allocate inside its storage backend.

## Standalone serving

The independent CellShard process can preload a selected matrix using
`Cellerator::io` and publish a verified generation on its local socket. Its
client adapter supplies an `io::Source` and receives into buffers owned by the
client. See the [CellShard usage guide](https://github.com/tumlinso/CellShard/blob/fc9195517da0e05736f3e8da163d25dd53421cb5/README.md).

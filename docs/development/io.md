# Native matrix I/O

Build native I/O with `CELLERATOR_ENABLE_IO=ON`. AnnData, RDS, Matrix
Market and the progressive session are enabled by default within I/O.
Enable the native CellShard adapter when the application needs to open or
publish CellShard storage. Each provider has its own link target.

| Provider | Build option | Selection |
| --- | --- | --- |
| AnnData++ | `CELLERATOR_IO_ENABLE_ANNDATA` | Backed H5AD or Zarr, using `X` or a named layer |
| RDS | `CELLERATOR_IO_ENABLE_RDS` | Indexed gzip `Matrix::dgCMatrix`, with an explicit sidecar |
| Matrix Market | `CELLERATOR_IO_ENABLE_MATRIX_MARKET` | Ordered general coordinate files and MEX directories |
| CellShard | `CELLERATOR_IO_ENABLE_NATIVE` | A published CSR or FP16 Sliced-ELL part, a selected source in a collection, or an optimized bucketed Sliced-ELL `.csh5` |

Installed consumers request `find_package(Cellerator CONFIG REQUIRED COMPONENTS io)`
and link `Cellerator::io` with C++20 modules and compiler extensions disabled.
Use `import cellerator.io.anndata;` and `import cellerator.io.rds;` for the
format-specific APIs in `cellerator::io::anndata` and `cellerator::io::rds`.
The AnnData provider requires AnnData++ 1.2.1 for the
fixed-rank prepared transfer path. Omit `OpenOptions::array` to select the
AnnData `X` slot. A supplied key selects a layer.

The AnnData provider accepts the pinned backend's versioned H5AD and local
Zarr encodings. For example, an older H5AD with an unversioned root, a
`h5sparse_format` group and compound `obs` and `var` datasets reports
`unsupported`. The stage and detected provider appear in `source_info`.
See the [AnnData++ H5AD encoding contract](../../packages/anndatapp/docs/h5ad.md).

The [Python binding](python-bindings.md#backed-matrix-io) keeps a matrix open
across calls and provisions its native worker and batch storage on demand.

## Open a collection while it is being prepared

The [source-local component description](../../components/io/autoload/README.md)
records the intended behavior for a user opening related files.

The Python wheel includes all four I/O providers. In Jupyter, keep the
returned dataset in a variable. Native workers can continue scanning files,
identifying axes and publishing parts while subsequent cells run.

```python
from cellerator import io

ds = io.autoload(["exon.rds", "intron.rds"], cache_directory="atlas-cache")
batch = ds.read(0, 0, 128, source_precision=True, timeout=30)
print(batch.shape, batch.values.dtype, batch.validation)
```

`read` counts cells, including for a features-by-cells source. Its default
preserves the source value type. A `slice_verified` result has passed the
checks available for that slice. A later source or gzip-trailer failure
invalidates the provisional generation. Pass `require_source_verified=True`
when the result requires whole-source verification. With a zero timeout,
a request for pending data raises `BlockingIOError`. Reading ready data
still takes the time required to transfer it.
Keep source files and directory-backed arrays immutable for the session.

Use `ds.read(source, first, count, source_precision=False)` for cell-major
CSR rows at the cache's working precision. Integer and Boolean inputs keep
their source dtype. Floating inputs use FP16 by default. To cache floating
values exactly, including counts held in a double-valued R matrix, open the
dataset with `allow_fp16_conversion=False`.
If a finite value is outside the working FP16 range, packing stops at that
row and reports `"value_out_of_range"` in the input's `packing_error`.
A working read that includes the value and a portable export raise
`OverflowError`. The original precision and the valid cached prefix remain
available.

Once the source is ready and the whole requested range is published, the
live handle reads its committed parts directly, including while a worker
is preparing a later range or saving metadata. A handle reopened on the
original paths also checks that the cached parts belong to those inputs.
For local Zarr, background work validates the store tree before attaching
a reusable cache. Direct reads can start while this check runs.
For each immutable local pack, the live handle can reuse checksum and
structure verification for up to 60 seconds. Requests of up to 32 rows
can read just their encoded offsets, indices, and values during this interval,
including across pack boundaries. Each selected CSR section must fit within
512 KiB and half of its part's payload. Reads covering an entire CSR part of
at least 512 KiB can transfer its columns and values directly into the output.
Other large ranges retain the whole-part staging buffer. Reuse requires
matching file identity, size, and timestamps. Each
cached transfer checks the selected rows. Publication or complete verification
starts the interval. Repeated reads do not extend it. A new handle starts
without these records, and an independent `io.read_part(path)` checks the
whole pack every time.
If stored bytes change without any visible filesystem change, the next
full checksum is the point at which the digest will detect it.
Successive cached reads take priority over speculative work.
Background building and tuning resume automatically between bursts. Use
`source_precision=True` (the default) for values at their original precision.

If a cached part fails verification, a fresh read can use the unchanged
original source. A read pinned to the damaged part reports an integrity
error. The next exclusive cache reopen keeps healthy prefixes and can
rebuild affected ranges. Standalone parts and portable collections report
the integrity error when the original source is unavailable.

```python
progress = ds.wait(timeout=30)
pin = ds.snapshot()
if all(item["catalog_complete"] for item in progress["inputs"]):
    pairing = ds.alignment(0, 1, rows=True, snapshot=pin)
    if pairing["pairing"] in ("ordered", "permuted", "partial"):
        paired = ds.read_paired(0, 1, 0, 128, snapshot=pin)
```

The catalog compares complete identifiers, checks uniqueness and retains
ordinal maps. An ordered match across distinct sources is inferred unless
capture evidence corroborates it. Specify `{"path": path, "capture": id}`
when the capture is known. A partial match carries `-1` for missing partners.
Observation axes whose identifiers are all decimal digits require a shared
capture to pair across distinct sources. This covers positional labels,
including subsets and permutations. Exact aliases pair by source row.
Conflicting capture IDs or duplicate keys prevent automatic pairing. Assays
keep their own values and feature axes.

Once the cell axes are resolved, `ds.cell_id(source, row)` names a cell
by its earliest occurrence in the ordered inputs. `ds.cell_sources(id)`
returns every corresponding source and zero-based cell position. A complete
match of unique barcode sets can establish identity across files in different
orders. A shared capture ID also permits matching the common barcodes of
partially overlapping assays. Ambiguous capture evidence keeps groups
separate. Duplicate identifiers prevent automatic matching across those axes.
The IDs survive reopening the same ordered collection, including a materialized
export. Reordering the inputs can change the IDs. A request made before
identity discovery finishes raises `BlockingIOError`. Check
`ds.status()["cell_ids_status"]` for `"ok"` independently of pack progress.
If the barcode catalog exceeds the workspace budget, this status reports
`"capacity"`. A portable export keeps the original source ordinals and cell
positions. Keep the ordered input list if you also need the original filenames.

```python
cell = ds.cell_id(0, 42)
observations = ds.cell_sources(cell)  # e.g. ((0, 42), (1, 17))
```

For row stacking across sources, `ds.read_cells([(source, first, count), ...],
feature_source=0, snapshot=pin)` returns CSR in source 0's feature
order. It retains requested occurrences, duplicate entries and stored zeros.
An empty run contributes no rows or dtype to the result. A stack containing
only empty runs uses the feature source's dtype.
Use `include_cell_ids=True` to receive one ID per output row. Uniform integer
inputs retain their dtype. Mixed integer inputs widen to a common integer
type when their ranges fit. Mixed floating and integer inputs require exact
representation of each count in the common output dtype. Incompatible
combinations raise an error. For floating inputs, `source_precision=True`
requests their original precision from the available sources.
Each other input needs the same uniquely identified features. A permutation
is applied to its indices. Read dissimilar feature sets separately or use
`read_paired` for matched observations across assays.

`ds.next_part(timeout=30)` yields the next committed path and its source
and row range. Another process can call `io.read_part(path)` immediately.
Sliced-ELL stores its physical ordering with the part, so a logical read
recovers the original cell order. The default `packing="auto"` starts new
caches in CSR. Integer and other source-exact non-FP16 parts use CSR even
when Sliced-ELL is requested. For FP16 parts the tuner can select Sliced-ELL using
measured reads. Set `packing="csr"` to keep CSR throughout. Reopening an
existing cache reuses its parts and can restore its saved schedule.
`tune=False` fixes the starting schedule. For a fixed, length-sorted
Sliced-ELL layout, use `packing="sliced_ell", slice_rows=16, sort_window=256,
tune=False`. Python's default budgets are four
workers, 512 MiB of managed workspace and 4 GiB of cache. The Python arrays
returned to the application own their storage separately.

Automatic packing uses the lowest feature ordinal stored in each part as a
base. CSR stores 16-bit differences when the largest difference is at most
65,535. Sliced-ELL allows up to 65,534 because it reserves 65,535 for a
padding slot. A larger span uses 32-bit ordinals for that part. A feature
number above 65,535 can still fit if the other features in the part are
nearby. The feature axis and cell order are preserved throughout.

`ds.next_part()` and `io.read_part(path)` expose `column_bits` and
`column_base`. Logical pack reads return the original 32-bit feature
indices. Pass `compact_columns=False` to autoload to use 32-bit indices
throughout a newly built cache. Existing 32-bit parts and manifests remain
readable. Cache identities distinguish packing and precision policies.
For a physical Sliced-ELL view of a compact part, native callers pass
`bind_sell` a buffer of `part.slots` 32-bit indices. The view borrows
that buffer and the other arrays in the part for its lifetime.

Two optional row encodings can be tried independently while keeping
compact gene indices. `compact_row_maps=True` encodes Sliced-ELL's row
permutations within each sort window. A window of up to 256 cells uses
one byte per position, and up to 65,536 cells uses two. In source order
the identity map is implicit. `compact_row_offsets=True` stores a base
every 32 logical cells and a 16-bit distance to each interior row start.
If a distance overflows, that part keeps its full-width offsets. Both
options default to false. Logical reads still return source-order cells
and 64-bit CSR offsets. The part reports its actual encodings through
`row_map_bits`, `row_map_window` and `row_offset_bits`.

`ds.status()` reports coverage, verification, errors and tuning activity.
In live status, each source's `optimization` reports its selected layout,
the byte targets and row coalescing for future bundles, the current trial
and how many paired windows it has collected. A snapshot pins published
data while live tuning can continue.
A cache can cover only part of a source. To hand off every source, call
`ds.materialize("atlas-export")` with a new destination directory. Reopen
all of its selections with `io.open_collection("atlas-export")`. Source
ordinals, aliases, empty sources and the committed manifest revision are
available to the new process. A portable selection retains the dtype of its
parts. Selection readers share the pinned manifest and metadata catalog
within the session workspace. Previously published FP16 parts still read as
FP16. Recovering higher precision from an older lossy cache requires the
original input. Call
`ds.close()` to join the workers. A `with` block provides the same cleanup.

On AnnData sources, `ds.annotation_names(i, "row")` lists observation
columns. `ds.read_annotation(i, "row", name, first, count)` retrieves the
selected values and their missingness. Use `"column"` for variables.
For MEX or RDS identifiers, `ds.axis(i, axis, first, count)` returns the
source fields in order.

## Select native modules

An application that reads RDS and wants progressive CellShard publication
can build with the RDS, native and autoload options, then select just its
consumer targets.

```cmake
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Cellerator CONFIG REQUIRED COMPONENTS io_rds io_native io_autoload)
target_link_libraries(reader PRIVATE Cellerator::io_rds Cellerator::io_native Cellerator::io_autoload)
```

```cpp
import cellerator.io.rds;
import cellerator.io.native;
import cellerator.io.autoload;

namespace io = cellerator::io;
namespace al = cellerator::io::autoload;

io::Status first_part(const char *file, al::Part *out) {
    const al::Provider providers[]{al::rds_provider()};
    const al::Input inputs[]{{file}};
    al::Options options{.providers=providers, .provider_count=1, .workers=2,
                        .workspace_bytes=128u << 20, .cache_bytes=512u << 20};
    al::Dataset dataset;
    const auto status = dataset.open(inputs, 1, options);
    if (status != io::Status::ok) return status;
    return dataset.next_part(0, 30000, out);
}
```

The session copies its input descriptors at open. C++ can supply an
executor through `Options::submit`, use joinable pthreads, or specify zero
workers and advance with `step()`. To read into application memory,
`prepare` sizes a batch and its scratch allocation, then `read` fills the
provided buffers. The optional `io_common` target supplies the shared matrix
interface. The `io` umbrella links the configured providers for format
dispatch. Matching Clang consumers can import installed prebuilt modules.
Set `Cellerator_IO_REQUIRE_PREBUILT_MODULES=ON` to require them, or
`Cellerator_IO_REBUILD_MODULES=ON` to compile the installed interfaces locally.
Declare strict C++20 with `CMAKE_CXX_STANDARD` or `Cellerator_IO_CXX_STANDARD`
to select matching prebuilt modules. For a target-local C++23 consumer, set
`Cellerator_IO_CXX_STANDARD=23` before `find_package` and set the target
standard to C++23. The installed I/O and AnnData++ interfaces are then
compiled in that mode.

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

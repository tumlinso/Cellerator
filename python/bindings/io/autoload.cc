#include <Cellerator/io/autoload.hh>
#include <Cellerator/io/autoload_providers.hh>
#include <Cellerator/io/collection_read.hh>
#ifdef CELLERATOR_IO_PYTHON_NATIVE
#include <Cellerator/io/native.hh>
#endif

#include <pthread.h>
#include <stdlib.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace io = cellerator::io;
namespace autoload = io::autoload;

py::array autoload_cell_ids(autoload::Dataset &, const autoload::CellRun *, size_t, uint64_t,
                            autoload::Snapshot, bool skip_empty = false);
py::dict read_collection_cells(autoload::Dataset &, py::sequence, size_t, bool,
                               const autoload::Snapshot *, bool, bool);
py::list autoload_annotation_names(autoload::Dataset &, size_t, io::Axis, autoload::Snapshot);
py::dict autoload_annotation(autoload::Dataset &, size_t, io::Axis, const char *, io::Range, autoload::Snapshot);

namespace {

struct CacheInvalidated {
    const char *what() const noexcept { return "cached autoload part failed integrity verification"; }
};

const char *status_name(io::Status status) noexcept {
    switch (status) {
    case io::Status::ok: return "ok";
    case io::Status::invalid_argument: return "invalid_argument";
    case io::Status::unsupported: return "unsupported";
    case io::Status::capacity: return "capacity";
    case io::Status::not_ready: return "not_ready";
    case io::Status::end: return "end";
    case io::Status::stale: return "stale";
    case io::Status::invalid_data: return "invalid_data";
    case io::Status::io_error: return "io_error";
    case io::Status::value_out_of_range: return "value_out_of_range";
    case io::Status::cache_invalidated: return "cache_invalidated";
    }
    return "unknown";
}

// Only the Python calling thread translates native outcomes into exceptions.
void check(io::Status status, const char *action) {
    if (status == io::Status::ok) return;
    PyObject *type = PyExc_RuntimeError;
    switch (status) {
    case io::Status::invalid_argument:
    case io::Status::invalid_data: type = PyExc_ValueError; break;
    case io::Status::capacity: type = PyExc_MemoryError; break;
    case io::Status::not_ready: type = PyExc_BlockingIOError; break;
    case io::Status::unsupported: type = PyExc_NotImplementedError; break;
    case io::Status::io_error: type = PyExc_OSError; break;
    case io::Status::value_out_of_range: type = PyExc_OverflowError; break;
    case io::Status::cache_invalidated: throw CacheInvalidated{};
    default: break;
    }
    if (status == io::Status::value_out_of_range)
        PyErr_Format(type, "%s: a finite value is outside the FP16 range", action);
    else PyErr_Format(type, "%s: %s", action, status_name(status));
    throw py::error_already_set();
}

const char *path_text(py::handle value) {
    if (value.is_none()) return nullptr;
    char *text;
    Py_ssize_t length;
    if (PyBytes_AsStringAndSize(value.ptr(), &text, &length) < 0) throw py::error_already_set();
    if (__builtin_memchr(text, '\0', size_t(length))) throw py::value_error("embedded null in input");
    return text;
}

py::object decoded_path(const char *text) {
    if (!text[0]) return py::none();
    auto value = py::reinterpret_steal<py::object>(PyUnicode_DecodeFSDefault(text));
    if (!value) throw py::error_already_set();
    return value;
}

py::ssize_t extent(uint64_t n) {
    if (n > uint64_t(PTRDIFF_MAX)) check(io::Status::capacity, "NumPy dimension");
    return py::ssize_t(n);
}

const char *layout_name(io::Layout layout) noexcept {
    return layout == io::Layout::csr ? "csr" : layout == io::Layout::csc ? "csc" : "dense";
}

const char *format_name(io::Format format) noexcept {
    switch (format) {
    case io::Format::anndata: return "anndata";
    case io::Format::rds: return "rds";
    case io::Format::matrix_market: return "matrix_market";
    case io::Format::native: return "native";
    case io::Format::automatic: return "undetermined";
    }
    return "undetermined";
}

const char *packing_name(autoload::Packing packing) noexcept {
    return packing == autoload::Packing::sliced_ell ? "sliced_ell" : packing == autoload::Packing::csr ? "csr" : "auto";
}

py::object optimization_info(const autoload::OptimizationInfo &o) {
    using namespace py::literals;
    if (!o.revision) return py::none();
    const char *decision = "unchanged";
    switch (o.decision) {
    case autoload::TuningDecision::unchanged: break;
    case autoload::TuningDecision::trial: decision = "trial"; break;
    case autoload::TuningDecision::promoted: decision = "promoted"; break;
    case autoload::TuningDecision::restored: decision = "restored"; break;
    case autoload::TuningDecision::incomparable: decision = "incomparable"; break;
    case autoload::TuningDecision::over_budget: decision = "over_budget"; break;
    }
    const char *trial = nullptr;
    switch (o.trial_knob) {
    case autoload::tune_layout: trial = "layout"; break;
    case autoload::tune_workers: trial = "workers"; break;
    case autoload::tune_batch: trial = "batch_bytes"; break;
    case autoload::tune_bundle: trial = "bundle_bytes"; break;
    case autoload::tune_lookahead: trial = "lookahead"; break;
    case autoload::tune_coalesce: trial = "coalesce_rows"; break;
    }
    const auto &s = o.schedule;
    const bool sell = s.layout == autoload::TuningLayout::sliced_ell;
    return py::dict("enabled"_a=o.enabled, "revision"_a=o.revision, "decision"_a=decision,
        "trial"_a=trial, "paired_windows"_a=o.paired_windows, "packing"_a=sell ? "sliced_ell" : "csr",
        "slice_rows"_a=sell ? s.slice_rows : 0u, "sort_window"_a=sell ? s.sort_window : 0u,
        "coalesce_rows"_a=s.coalesce_rows, "batch_bytes"_a=s.batch_bytes, "bundle_bytes"_a=s.bundle_bytes,
        "seed_sort_window"_a=o.seed_sort_window, "spool_write_ns_per_byte"_a=o.spool_write_ns_per_byte);
}

const char *validation_name(io::Validation validation) noexcept {
    return validation == io::Validation::source_verified ? "source_verified" : "slice_verified";
}

const char *stage_name(autoload::Stage stage) noexcept {
    switch (stage) {
    case autoload::Stage::pending: return "pending";
    case autoload::Stage::opening: return "opening";
    case autoload::Stage::ready: return "ready";
    case autoload::Stage::complete: return "complete";
    case autoload::Stage::failed: return "failed";
    }
    return "unknown";
}

const char *pairing_name(autoload::Pairing pairing) noexcept {
    switch (pairing) {
    case autoload::Pairing::pending: return "pending";
    case autoload::Pairing::unrelated: return "unrelated";
    case autoload::Pairing::ordered: return "ordered";
    case autoload::Pairing::permuted: return "permuted";
    case autoload::Pairing::partial: return "partial";
    case autoload::Pairing::conflict: return "conflict";
    }
    return "unknown";
}

py::dict alignment_result(const autoload::Alignment &info, py::handle rows) {
    using namespace py::literals;
    return py::dict("pairing"_a=pairing_name(info.pairing), "generation"_a=info.generation,
        "revision"_a=info.revision, "matched"_a=info.matched, "left_cells"_a=info.left_cells,
        "right_cells"_a=info.right_cells, "corroborated"_a=info.corroborated, "right_rows"_a=rows);
}

py::dtype dtype(io::ScalarType scalar) {
    switch (scalar) {
    case io::ScalarType::boolean: return py::dtype("bool");
    case io::ScalarType::i8: return py::dtype::of<int8_t>();
    case io::ScalarType::u8: return py::dtype::of<uint8_t>();
    case io::ScalarType::i16: return py::dtype::of<int16_t>();
    case io::ScalarType::u16: return py::dtype::of<uint16_t>();
    case io::ScalarType::i32: return py::dtype::of<int32_t>();
    case io::ScalarType::u32: return py::dtype::of<uint32_t>();
    case io::ScalarType::i64: return py::dtype::of<int64_t>();
    case io::ScalarType::u64: return py::dtype::of<uint64_t>();
    case io::ScalarType::f16: return py::dtype("float16");
    case io::ScalarType::f32: return py::dtype::of<float>();
    case io::ScalarType::f64: return py::dtype::of<double>();
    case io::ScalarType::invalid: break;
    }
    check(io::Status::unsupported, "scalar type");
    return py::dtype();
}

struct FreeStorage {
    void *data = nullptr;
    FreeStorage() = default;
    FreeStorage(const FreeStorage &) = delete;
    FreeStorage &operator=(const FreeStorage &) = delete;
    ~FreeStorage() { free(data); }

    void reserve(size_t bytes, size_t alignment) {
        if (bytes && posix_memalign(&data, alignment, bytes))
            check(io::Status::capacity, "allocate native scratch");
    }
};

struct ReadBatch {
    py::array values;
    py::object indices = py::none();
    py::object offsets = py::none();
    io::MatrixView view{};
    io::ReadCounters counters{};
    autoload::Completion completion{};
    size_t packed_slots = 0;
    uint32_t column_base = 0;
    unsigned column_bits = 0;
    unsigned row_map_bits = 0, row_offset_bits = 0;
    uint32_t row_map_window = 0;
    uint64_t source_generation = 0, first_cell = 0, cell_count = 0;
    bool completion_reportable = false;

    ReadBatch() = default;
    ReadBatch(const io::ReadPlan &plan, io::MatrixInfo info) {
        if (info.layout == io::Layout::dense) {
            values = py::array(dtype(info.value),
                {extent(plan.block.rows.count), extent(plan.block.columns.count)});
        } else {
            const auto majors = info.layout == io::Layout::csr ? plan.block.rows.count : plan.block.columns.count;
            if (majors >= uint64_t(PTRDIFF_MAX)) check(io::Status::capacity, "sparse offsets");
            values = py::array(dtype(info.value), extent(plan.entries));
            indices = py::array(dtype(info.index), extent(plan.entries));
            offsets = py::array(dtype(info.offset), extent(majors + 1));
        }
    }

    io::Destination destination() {
        io::Destination result;
        result.buffers.values = values.mutable_data();
        result.buffers.value_bytes = size_t(values.nbytes());
        if (indices.is_none()) {
            result.backing = {result.buffers.values, result.buffers.value_bytes,
                uint32_t(values.itemsize()), {cellerator::memory::domain::host}};
        } else {
            auto idx = py::reinterpret_borrow<py::array>(indices);
            auto off = py::reinterpret_borrow<py::array>(offsets);
            result.buffers.indices = idx.mutable_data();
            result.buffers.index_bytes = size_t(idx.nbytes());
            result.buffers.offsets = off.mutable_data();
            result.buffers.offset_bytes = size_t(off.nbytes());
        }
        return result;
    }
};

class Session {
    class Call {
    public:
        explicit Call(Session &session) : session_(session) {
            pthread_mutex_lock(&session_.mutex_);
            const bool available = !session_.closing_;
            if (available) ++session_.active_;
            pthread_mutex_unlock(&session_.mutex_);
            if (!available) throw py::value_error("autoload dataset is closed");
        }
        Call(const Call &) = delete;
        Call &operator=(const Call &) = delete;
        ~Call() {
            pthread_mutex_lock(&session_.mutex_);
            if (!--session_.active_) pthread_cond_broadcast(&session_.idle_);
            pthread_mutex_unlock(&session_.mutex_);
        }
    private:
        Session &session_;
    };

public:
    Session(py::tuple inputs, unsigned workers, size_t workspace_bytes, uint64_t cache_bytes,
            py::object cache_directory, autoload::Packing packing, bool tune, bool allow_fp16,
            unsigned slice_rows, unsigned sort_window, bool adaptive_seed, bool compact_columns,
            bool compact_row_maps, bool compact_row_offsets) {
        const size_t count = inputs.size();
        if (!count || count > SIZE_MAX / sizeof(autoload::Input)) throw py::value_error("expected input paths");
        FreeStorage storage;
        storage.data = calloc(count, sizeof(autoload::Input));
        if (!storage.data) check(io::Status::capacity, "allocate source descriptors");
        auto *sources = static_cast<autoload::Input *>(storage.data);
        for (size_t i = 0; i < count; ++i) {
            auto input = py::cast<py::tuple>(inputs[i]);
            if (input.size() != 6) throw py::value_error("invalid input specification");
            sources[i] = {path_text(input[0]), {.format = py::cast<io::Format>(input[5]), .array = path_text(input[1]),
                .index_path = path_text(input[2]), .grouped_axis = py::cast<io::Axis>(input[4])}, path_text(input[3])};
        }
        const autoload::Provider providers[] = {
#ifdef CELLERATOR_IO_PYTHON_ANNDATA
            autoload::anndata_provider(),
#endif
#ifdef CELLERATOR_IO_PYTHON_RDS
            autoload::rds_provider(),
#endif
#ifdef CELLERATOR_IO_PYTHON_MATRIX_MARKET
            autoload::matrix_market_provider(),
#endif
#ifdef CELLERATOR_IO_PYTHON_NATIVE
            autoload::native_provider(),
#endif
            {}
        };
        const autoload::Options options{.providers = providers,
            .provider_count = sizeof(providers) / sizeof(*providers) - 1, .workers = workers,
            .workspace_bytes = workspace_bytes, .cache_bytes = cache_bytes,
            .cache_directory = path_text(cache_directory), .packing = packing, .tune = tune,
            .allow_fp16_conversion = allow_fp16, .slice_rows = slice_rows, .sort_window = sort_window,
            .adaptive_seed = adaptive_seed, .compact_columns = compact_columns,
            .compact_row_maps = compact_row_maps, .compact_row_offsets = compact_row_offsets};
        io::Status result;
        {
            py::gil_scoped_release release;
            result = dataset_.open(sources, count, options);
        }
        check(result, "open autoload dataset");
    }

    ~Session() {
        // Python keeps `self` alive during calls. Native workers hold no Python
        // references and can join even during interpreter teardown.
        dataset_.close();
        pthread_cond_destroy(&idle_);
        pthread_mutex_destroy(&mutex_);
    }

    void close() {
        py::gil_scoped_release release;
        pthread_mutex_lock(&mutex_);
        if (closing_) {
            while (!closed_) pthread_cond_wait(&idle_, &mutex_);
            pthread_mutex_unlock(&mutex_);
            return;
        }
        closing_ = true;
        pthread_mutex_unlock(&mutex_);
        dataset_.cancel();
        pthread_mutex_lock(&mutex_);
        while (active_) pthread_cond_wait(&idle_, &mutex_);
        pthread_mutex_unlock(&mutex_);
        dataset_.close();
        pthread_mutex_lock(&mutex_);
        closed_ = true;
        pthread_cond_broadcast(&idle_);
        pthread_mutex_unlock(&mutex_);
    }

    void cancel() {
        Call call(*this);
        py::gil_scoped_release release;
        dataset_.cancel();
    }

    py::dict status() {
        using namespace py::literals;
        Call call(*this);
        autoload::Progress p;
        {
            py::gil_scoped_release release;
            p = dataset_.status();
        }
        return py::dict("generation"_a=p.generation, "revision"_a=p.revision, "parts"_a=p.parts,
            "cache_bytes"_a=p.cache_bytes, "trials"_a=p.trials, "promotions"_a=p.promotions,
            "rejected_trials"_a=p.rejected_trials, "sources"_a=p.sources, "ready_sources"_a=p.ready_sources,
            "finished_sources"_a=p.finished_sources, "managed_bytes"_a=p.managed_bytes,
            "peak_managed_bytes"_a=p.peak_managed_bytes, "active_workers"_a=p.active_workers,
            "worker_limit"_a=p.worker_limit, "complete"_a=p.complete, "cancelled"_a=p.cancelled,
            "manifest"_a=decoded_path(p.manifest_path), "cell_ids_status"_a=status_name(p.cell_ids_status),
            "runtime_workers"_a=p.runtime_workers,
            "runtime_lookahead"_a=p.runtime_lookahead, "trial_workers"_a=p.trial_workers,
            "trial_lookahead"_a=p.trial_lookahead, "runtime_trials"_a=p.runtime_trials,
            "runtime_pairs"_a=p.runtime_pairs, "runtime_promotions"_a=p.runtime_promotions,
            "runtime_rejected"_a=p.runtime_rejected, "matched_completion_pairs"_a=p.matched_completion_pairs);
    }

    py::dict source_info(size_t source, const autoload::Snapshot *snapshot) {
        using namespace py::literals;
        Call call(*this);
        autoload::SourceInfo info;
        io::Status result;
        {
            py::gil_scoped_release release;
            result = dataset_.source_info(source, &info, snapshot ? *snapshot : autoload::Snapshot{});
        }
        check(result, "inspect source");
        const auto &m = info.matrix;
        return py::dict("stage"_a=stage_name(info.stage), "error"_a=status_name(info.error),
            "packing_error"_a=status_name(info.packing_error),
            "format"_a=format_name(info.format),
            "generation"_a=m.generation, "shape"_a=py::make_tuple(m.rows, m.columns),
            "layout"_a=layout_name(m.layout), "row_axis"_a=m.row_axis.role == io::AxisRole::cells ? "cells" :
                m.row_axis.role == io::AxisRole::features ? "features" : "unspecified",
            "column_axis"_a=m.column_axis.role == io::AxisRole::cells ? "cells" :
                m.column_axis.role == io::AxisRole::features ? "features" : "unspecified",
            "published_rows"_a=info.published_rows, "catalog_complete"_a=info.catalog_complete,
            "validation"_a=validation_name(info.validation), "optimization"_a=optimization_info(info.optimization));
    }

    autoload::Snapshot snapshot() {
        Call call(*this);
        py::gil_scoped_release release;
        return dataset_.snapshot();
    }

    ReadBatch read(size_t source, uint64_t first, uint64_t count, bool source_precision,
                   bool verified, uint64_t wait_ms, const autoload::Snapshot *snapshot) {
        Call call(*this);
        autoload::ReadOptions options{.require_source_verified = verified,
            .source_precision = source_precision, .wait_ms = wait_ms};
        if (snapshot) options.snapshot = *snapshot;
        autoload::PreparedRead prepared;
        io::Status result;
        {
            py::gil_scoped_release release;
            result = dataset_.prepare(source, {first, count}, options, &prepared);
        }
        check(result, "prepare autoload read");
        ReadBatch batch(prepared.plan, prepared.info);
        auto destination = batch.destination();
        FreeStorage scratch;
        scratch.reserve(prepared.scratch_bytes, 32);
        {
            py::gil_scoped_release release;
            result = dataset_.read(prepared, destination, scratch.data, prepared.scratch_bytes,
                                   &batch.view, &batch.counters);
        }
        check(result, "read autoload range");
        batch.completion = {prepared.generation, prepared.revision, prepared.source, prepared.cells.count,
            batch.view.entries, 0, prepared.cells.first, prepared.schedule_epoch, prepared.schedule_arm,
            prepared.source_precision, prepared.part != 0, batch.view.validation};
        batch.source_generation = prepared.info.generation;
        batch.first_cell = prepared.cells.first;
        batch.cell_count = prepared.cells.count;
        batch.completion_reportable = true;
        return batch;
    }

    py::object read_next(size_t source, uint64_t max_cells, size_t max_entries, uint64_t wait_ms) {
        Call call(*this);
        constexpr size_t limit = size_t(PTRDIFF_MAX) / sizeof(uint64_t);
        if (max_cells >= limit || max_entries > limit) check(io::Status::capacity, "forward read buffers");
        if (!max_cells) throw py::value_error("max_cells must be positive");
        // The source is allowed to be opening. Supply 64-bit aligned capacity
        // and bind the actual scalar types when the provider returns its block.
        py::array_t<uint64_t> values(extent(max_entries)), indices(extent(max_entries));
        py::array_t<uint64_t> offsets(extent(max_cells + 1));
        io::Destination destination{{values.mutable_data(), indices.mutable_data(), offsets.mutable_data(),
            size_t(values.nbytes()), size_t(indices.nbytes()), size_t(offsets.nbytes())}};
        ReadBatch batch;
        io::Status result;
        autoload::Snapshot snapshot;
        autoload::SourceInfo info;
        {
            py::gil_scoped_release release;
            result = dataset_.read_next(source, max_cells, destination, &batch.view, wait_ms, &batch.counters);
            snapshot = dataset_.snapshot();
            if (result == io::Status::ok) (void)dataset_.source_info(source, &info, snapshot);
        }
        if (result == io::Status::end) return py::none();
        check(result, "read next source block");
        const auto &view = batch.view;
        if (view.layout == io::Layout::dense) check(io::Status::unsupported, "dense forward source");
        const auto cells = view.layout == io::Layout::csc ? view.block.columns : view.block.rows;
        const auto array = [](io::ScalarType scalar, uint64_t n, const void *data, py::handle owner) {
            auto element = dtype(scalar);
            return py::array(element, {extent(n)}, {element.itemsize()}, data, owner);
        };
        batch.values = array(view.value, view.entries, view.values, values);
        batch.indices = array(view.index, view.entries, view.indices, indices);
        batch.offsets = array(view.offset, cells.count + 1, view.offsets, offsets);
        batch.completion = {snapshot.generation, snapshot.revision, source, cells.count, view.entries, 0};
        batch.source_generation = info.matrix.generation;
        batch.first_cell = cells.first;
        batch.cell_count = cells.count;
        return py::cast(static_cast<ReadBatch &&>(batch));
    }

    py::dict read_cells(py::sequence runs, size_t feature_source, bool require_verified,
                        const autoload::Snapshot *snapshot, bool source_precision, bool include_cell_ids) {
        Call call(*this);
        return read_collection_cells(dataset_, runs, feature_source, require_verified,
                                     snapshot, source_precision, include_cell_ids);
    }

    py::object next_part(uint64_t after, uint64_t wait_ms) {
        using namespace py::literals;
        Call call(*this);
        autoload::Part part;
        io::Status result;
        {
            py::gil_scoped_release release;
            result = dataset_.next_part(after, wait_ms, &part);
        }
        if (result == io::Status::not_ready || result == io::Status::end) return py::none();
        check(result, "follow autoload parts");
        return py::dict("sequence"_a=part.sequence, "revision"_a=part.revision,
            "source"_a=part.source, "source_generation"_a=part.source_generation,
            "first"_a=part.rows.first, "count"_a=part.rows.count, "entries"_a=part.entries,
            "bytes"_a=part.bytes, "layout"_a=packing_name(part.packing), "packing"_a=packing_name(part.packing),
            "dtype"_a=dtype(part.value), "column_bits"_a=part.column_bits, "column_base"_a=part.column_base,
            "row_map_bits"_a=part.row_map_bits, "row_offset_bits"_a=part.row_offset_bits,
            "row_map_window"_a=part.row_map_window,
            "validation"_a=validation_name(part.validation), "path"_a=decoded_path(part.path));
    }

    void materialize(py::bytes path) {
        Call call(*this);
        const char *filename = path_text(path);
        io::Status result;
        {
            py::gil_scoped_release release;
            result = dataset_.materialize(filename);
        }
        check(result, "materialize autoload dataset");
    }

    void observe(const ReadBatch &batch, uint64_t elapsed_ns) {
        Call call(*this);
        if (!batch.completion_reportable) throw py::value_error("completion requires a live dataset read");
        auto completion = batch.completion;
        completion.elapsed_ns = elapsed_ns;
        io::Status result;
        {
            py::gil_scoped_release release;
            result = dataset_.observe(completion);
        }
        check(result, "report completed batch");
    }

    py::array cell_ids(size_t source, uint64_t first, uint64_t count, const autoload::Snapshot *snapshot) {
        Call call(*this);
        const autoload::CellRun run{source, {first, count}};
        return autoload_cell_ids(dataset_, &run, 1, count, snapshot ? *snapshot : dataset_.snapshot());
    }

    py::tuple cell_sources(uint64_t source, uint64_t row, const autoload::Snapshot *snapshot) {
        Call call(*this);
        const auto pin = snapshot ? *snapshot : dataset_.snapshot();
        const autoload::CellId id{source, row};
        size_t count = 0;
        io::Status status;
        {
            py::gil_scoped_release release;
            status = dataset_.cell_sources(id, nullptr, 0, &count, pin);
        }
        check(status, "size cell provenance");
        py::array_t<autoload::CellId> rows(extent(count));
        auto *data = rows.mutable_data();
        {
            py::gil_scoped_release release;
            status = dataset_.cell_sources(id, data, count, &count, pin);
        }
        check(status, "read cell provenance");
        py::tuple result(count);
        for (size_t i = 0; i < count; ++i) result[i] = py::make_tuple(data[i].source, data[i].row);
        return result;
    }

    py::list read_axis(size_t source, io::Axis axis, uint64_t first, uint64_t count,
                       const autoload::Snapshot *snapshot) {
        Call call(*this);
        const auto revision = snapshot ? *snapshot : autoload::Snapshot{};
        io::AxisRequirements sizes;
        io::Status result;
        {
            py::gil_scoped_release release;
            result = dataset_.axis_requirements(source, axis, {first, count}, &sizes, revision);
        }
        check(result, "size axis selection");
        if (sizes.rows >= size_t(PTRDIFF_MAX) || sizes.fields >= size_t(PTRDIFF_MAX))
            check(io::Status::capacity, "axis offsets");
        py::array_t<uint64_t> rows(extent(sizes.rows + 1)), fields(extent(sizes.fields + 1));
        py::array_t<char> bytes(extent(sizes.text_bytes));
        auto *r = rows.mutable_data();
        auto *f = fields.mutable_data();
        auto *text = bytes.mutable_data();
        io::AxisBuffers buffers{r, sizes.rows + 1, f, sizes.fields + 1, text, sizes.text_bytes};
        io::AxisRequirements used;
        {
            py::gil_scoped_release release;
            result = dataset_.read_axis(source, axis, {first, count}, buffers, &used, revision);
        }
        check(result, "read axis selection");
        py::list out;
        for (size_t i = 0; i < used.rows; ++i) {
            py::list row;
            for (size_t field = r[i]; field < r[i+1]; ++field) {
                auto value = py::reinterpret_steal<py::object>(
                    PyUnicode_DecodeUTF8(text + f[field], extent(f[field+1] - f[field]), "surrogateescape"));
                if (!value) throw py::error_already_set();
                row.append(value);
            }
            out.append(row);
        }
        return out;
    }

    py::list annotation_names(size_t source, io::Axis axis, const autoload::Snapshot *snapshot) {
        Call call(*this);
        return autoload_annotation_names(dataset_, source, axis,
                                         snapshot ? *snapshot : autoload::Snapshot{});
    }

    py::dict read_annotation(size_t source, io::Axis axis, py::bytes name,
                             uint64_t first, uint64_t count, const autoload::Snapshot *snapshot) {
        Call call(*this);
        return autoload_annotation(dataset_, source, axis, path_text(name), {first, count},
                                   snapshot ? *snapshot : autoload::Snapshot{});
    }

    py::dict alignment(size_t left, size_t right, bool corroborated, bool rows,
                       bool features, const autoload::Snapshot *snapshot) {
        Call call(*this);
        autoload::Alignment info;
        const auto revision = snapshot ? *snapshot : dataset_.snapshot();
        const auto axis = features ? io::AxisRole::features : io::AxisRole::cells;
        io::Status result;
        {
            py::gil_scoped_release release;
            result = dataset_.alignment(left, right, corroborated, &info, nullptr, 0, axis, revision);
        }
        if (result != io::Status::not_ready) check(result, "inspect axis alignment");
        py::object mapped = py::none();
        if (rows && info.matched && (!corroborated || info.corroborated)) {
            py::array_t<uint64_t> indices(extent(info.left_cells));
            auto *data = indices.mutable_data();
            {
                py::gil_scoped_release release;
                result = dataset_.alignment(left, right, corroborated, &info, data, size_t(indices.size()), axis, revision);
            }
            check(result, "read axis alignment");
            mapped = indices;
        }
        return alignment_result(info,mapped);
    }

    py::dict alignment_range(size_t left, size_t right, bool corroborated, uint64_t first,
                             uint64_t count, const autoload::Snapshot *snapshot) {
        Call call(*this);
        autoload::Alignment info;
        const auto revision = snapshot ? *snapshot : dataset_.snapshot();
        const io::Range range{first,count};
        io::Status result;
        {
            py::gil_scoped_release release;
            result = dataset_.alignment_range(left,right,corroborated,range,&info,nullptr,0,
                io::AxisRole::cells,revision);
        }
        if (result != io::Status::not_ready) check(result, "inspect axis alignment");
        py::object mapped = py::none();
        if (info.matched && (!corroborated || info.corroborated)) {
            py::array_t<uint64_t> rows(extent(count));
            auto *data = rows.mutable_data();
            {
                py::gil_scoped_release release;
                result = dataset_.alignment_range(left,right,corroborated,range,&info,data,size_t(rows.size()),
                    io::AxisRole::cells,revision);
            }
            check(result, "read axis alignment range");
            mapped = rows;
        }
        auto out = alignment_result(info,mapped);
        out["first"] = first;
        out["count"] = count;
        return out;
    }

private:
    autoload::Dataset dataset_;
    pthread_mutex_t mutex_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t idle_ = PTHREAD_COND_INITIALIZER;
    size_t active_ = 0;
    bool closing_ = false, closed_ = false;
};

#ifdef CELLERATOR_IO_PYTHON_NATIVE
ReadBatch read_part(py::bytes path) {
    namespace native = io::native;
    const char *filename = path_text(path);
    native::PartInfo info;
    io::ReadPlan plan;
    io::Status result;
    {
        py::gil_scoped_release release;
        result = native::read_part_info(filename, &info);
    }
    check(result, "inspect cached part");
    FreeStorage payload;
    payload.reserve(info.bytes, native::part_alignment);
    const size_t capacity = info.bytes;
    {
        py::gil_scoped_release release;
        result = native::read_part(filename, &info, payload.data, capacity);
        if (result == io::Status::ok)
            result = native::read_rows_requirements(info, payload.data, capacity, info.rows, &plan);
    }
    check(result, "prepare cached rows");
    const io::MatrixInfo matrix{.layout = io::Layout::csr, .value = info.value,
        .index = io::ScalarType::u32, .offset = io::ScalarType::u64};
    ReadBatch batch(plan, matrix);
    auto destination = batch.destination();
    {
        py::gil_scoped_release release;
        result = native::read_rows(info, payload.data, capacity, info.rows, destination.buffers, &batch.view);
    }
    check(result, "read cached rows");
    batch.completion = {info.source_generation, info.revision, size_t(info.source),
        info.rows.count, batch.view.entries, 0};
    batch.source_generation = info.source_generation;
    batch.first_cell = info.rows.first;
    batch.cell_count = info.rows.count;
    batch.packed_slots = info.layout == native::PartLayout::csr ? batch.view.entries : info.slots;
    batch.column_base = info.column_base;
    batch.column_bits = info.compact_columns ? 16u : 32u;
    batch.row_map_window = info.row_window;
    batch.row_map_bits = info.layout == native::PartLayout::csr ? 0u : !info.compact_row_maps ? 32u
        : !info.row_window ? 0u : info.row_window <= 256 ? 8u : 16u;
    batch.row_offset_bits = info.compact_row_offsets ? 16u : 64u;
    return batch;
}
#endif

} // namespace

void check_autoload_status(io::Status status, const char *action) {
    check(status, action);
}

py::array autoload_cell_ids(autoload::Dataset &ds, const autoload::CellRun *runs, size_t count,
                            uint64_t rows, autoload::Snapshot snapshot, bool skip_empty) {
    static_assert(sizeof(autoload::CellId) == 2*sizeof(uint64_t));
    if (rows > PTRDIFF_MAX/sizeof(autoload::CellId)) check(io::Status::capacity, "cell IDs");
    if (skip_empty && !rows) return py::array_t<uint64_t>(
        py::array::ShapeContainer{py::ssize_t{0}, py::ssize_t{2}});
    py::array_t<autoload::CellId> ids(extent(rows));
    auto *data = ids.mutable_data();
    io::Status status = io::Status::ok;
    {
        py::gil_scoped_release release;
        uint64_t offset = 0;
        for (size_t i = 0; i < count && status == io::Status::ok; ++i) {
            const auto &run = runs[i];
            if (skip_empty && !run.cells.count) continue;
            if (run.cells.count > rows-offset) { status = io::Status::invalid_argument; break; }
            status = ds.cell_ids(run.source, run.cells, data ? data+offset : nullptr, run.cells.count, snapshot);
            offset += run.cells.count;
        }
        if (status == io::Status::ok && offset != rows) status = io::Status::invalid_argument;
    }
    check(status, "read dataset cell IDs");
    return ids.attr("view")(py::dtype::of<uint64_t>()).attr("reshape")(extent(rows), 2);
}

py::dtype autoload_dtype(io::ScalarType scalar) {
    return dtype(scalar);
}

void bind_autoload(py::module_ &m) {
    py::register_local_exception<CacheInvalidated>(m, "_CacheInvalidatedError", PyExc_OSError);
    PYBIND11_NUMPY_DTYPE(autoload::CellId, source, row);
    py::enum_<autoload::Packing>(m, "_Packing")
        .value("auto", autoload::Packing::automatic).value("sliced_ell", autoload::Packing::sliced_ell)
        .value("csr", autoload::Packing::csr);
    py::enum_<io::Axis>(m, "_Axis")
        .value("auto", io::Axis::unspecified).value("row", io::Axis::row).value("column", io::Axis::column);
    py::enum_<io::Format>(m, "_Format")
        .value("auto", io::Format::automatic).value("anndata", io::Format::anndata)
        .value("rds", io::Format::rds).value("matrix_market", io::Format::matrix_market).value("native", io::Format::native);
    py::class_<autoload::Snapshot>(m, "Snapshot")
        .def_readonly("generation", &autoload::Snapshot::generation).def_readonly("revision", &autoload::Snapshot::revision)
        .def_readonly("parts", &autoload::Snapshot::parts).def_readonly("sources", &autoload::Snapshot::sources)
        .def_readonly("complete", &autoload::Snapshot::complete);
    py::class_<ReadBatch>(m, "ReadBatch")
        .def_readonly("values", &ReadBatch::values).def_readonly("indices", &ReadBatch::indices)
        .def_readonly("offsets", &ReadBatch::offsets)
        .def_property_readonly("shape", [](const ReadBatch &b) {
            return py::make_tuple(b.view.block.rows.count, b.view.block.columns.count);
        })
        .def_property_readonly("layout", [](const ReadBatch &b) { return layout_name(b.view.layout); })
        .def_property_readonly("validation", [](const ReadBatch &b) { return validation_name(b.view.validation); })
        .def_property_readonly("entries", [](const ReadBatch &b) { return b.view.entries; })
        .def_readonly("first_cell", &ReadBatch::first_cell).def_readonly("cell_count", &ReadBatch::cell_count)
        .def_readonly("packed_slots", &ReadBatch::packed_slots)
        .def_readonly("column_base", &ReadBatch::column_base)
        .def_readonly("column_bits", &ReadBatch::column_bits)
        .def_readonly("row_map_bits", &ReadBatch::row_map_bits)
        .def_readonly("row_offset_bits", &ReadBatch::row_offset_bits)
        .def_readonly("row_map_window", &ReadBatch::row_map_window)
        .def_property_readonly("counters", [](const ReadBatch &b) {
            using namespace py::literals;
            return py::dict("valid"_a=b.counters.valid, "backend_reads"_a=b.counters.backend_reads,
                "backend_bytes"_a=b.counters.backend_bytes, "encoded_bytes"_a=b.counters.encoded_bytes,
                "decoded_bytes"_a=b.counters.decoded_bytes, "wire_bytes"_a=b.counters.wire_bytes,
                "provider_ns"_a=b.counters.provider_ns);
        })
        .def_property_readonly("generation", [](const ReadBatch &b) { return b.completion.generation; })
        .def_readonly("source_generation", &ReadBatch::source_generation)
        .def_property_readonly("revision", [](const ReadBatch &b) { return b.completion.revision; })
        .def_property_readonly("source", [](const ReadBatch &b) { return b.completion.source; });
    py::class_<Session>(m, "_AutoloadSession")
        .def(py::init<py::tuple, unsigned, size_t, uint64_t, py::object, autoload::Packing, bool, bool,
                      unsigned, unsigned, bool, bool, bool, bool>())
        .def("close", &Session::close).def("cancel", &Session::cancel)
        .def("status", &Session::status).def("source_info", &Session::source_info)
        .def("snapshot", &Session::snapshot).def("read", &Session::read).def("read_cells", &Session::read_cells)
        .def("read_next", &Session::read_next)
        .def("read_axis", &Session::read_axis).def("alignment", &Session::alignment)
        .def("cell_ids", &Session::cell_ids).def("cell_sources", &Session::cell_sources)
        .def("alignment_range", &Session::alignment_range)
        .def("annotation_names", &Session::annotation_names).def("read_annotation", &Session::read_annotation)
        .def("next_part", &Session::next_part).def("materialize", &Session::materialize)
        .def("observe", &Session::observe);
#ifdef CELLERATOR_IO_PYTHON_NATIVE
    m.def("_read_part", read_part);
#endif
}

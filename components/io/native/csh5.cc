#include "csh5.hh"

#include <CellShard/io/csh5/archive_source.hh>
#include <Cellerator/io/buffers.hh>
#include <Cellerator/tensor/base/sliced_ell_layout.hh>

#include <pthread.h>
#include <stdlib.h>
#include <sys/stat.h>

namespace cellerator::io::detail {
namespace {

using ::cellshard::serve::ArchivePartition;
using ::cellshard::serve::ArchiveRowBytes;
using ::cellshard::serve::ArchiveSource;
using ::cellshard::serve::TextTable;
using tensor::base::sliced_ell_invalid_col;

pthread_mutex_t archive_lock = PTHREAD_MUTEX_INITIALIZER;

struct ArchiveGuard {
    explicit ArchiveGuard(bool enabled) noexcept : enabled(enabled) {
        if (enabled) pthread_mutex_lock(&archive_lock);
    }
    ~ArchiveGuard() { if (enabled) pthread_mutex_unlock(&archive_lock); }
    bool enabled;
};

struct ArchiveFile {
    ArchiveSource archive;
    MatrixInfo info;
    size_t max_workspace = 0;
    bool parallel = false;
    uint8_t verification = uint8_t(Status::not_ready);
};

struct ArchiveWorker {
    const ArchiveFile *file;
    void *scratch;
    size_t scratch_bytes;
    ArchivePartition part{};
    uint32_t loaded = UINT32_MAX;
    pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
};

struct WorkerGuard {
    explicit WorkerGuard(ArchiveWorker &worker) noexcept : lock(worker.lock) { pthread_mutex_lock(&lock); }
    ~WorkerGuard() { pthread_mutex_unlock(&lock); }
    pthread_mutex_t &lock;
};

Status failed_verification(const ArchiveFile &file) noexcept {
    const auto status = Status(__atomic_load_n(&file.verification, __ATOMIC_ACQUIRE));
    return status == Status::ok || status == Status::not_ready ? Status::ok : status;
}

uint32_t column(const ArchiveRowBytes &row, unsigned slot) noexcept {
    uint32_t out;
    __builtin_memcpy(&out, row.indices + size_t(slot)*sizeof(out), sizeof(out));
    return out;
}

uint32_t partition_at(const uint64_t *offsets, uint32_t count, uint64_t row) noexcept {
    uint32_t lo = 0, hi = count;
    while (hi-lo > 1) {
        const uint32_t mid = lo + (hi-lo)/2;
        if (row < offsets[mid]) hi = mid;
        else lo = mid;
    }
    return lo;
}

Status load(ArchiveWorker &worker, uint32_t part, ReadCounters *count) noexcept {
    if (worker.loaded == part) return Status::ok;
    const auto &file = *worker.file;
    const auto &archive = file.archive;
    const auto bytes = archive.metadata().partition_input_bytes[part];
    const auto required = ArchiveSource::partition_workspace(bytes);
    if (!required || required > worker.scratch_bytes) return Status::capacity;
    worker.loaded = UINT32_MAX;
    uint64_t read_bytes = 0;
    ArchiveGuard guard(!file.parallel);
    const auto ok = archive.read_partition_into(part, worker.scratch, worker.scratch_bytes,
                                               &worker.part, &read_bytes);
    if (count && read_bytes) { ++count->backend_reads; count->backend_bytes += read_bytes; }
    if (!ok) return archive.unchanged() ? Status::invalid_data : Status::stale;
    worker.loaded = part;
    return Status::ok;
}

// A visitor sees rows in canonical order, including empty rows. The prepared
// partition view and storage belong to the worker, so callbacks run serially.
template<class Visit>
Status scan_rows(ArchiveWorker &worker, Range range, ReadCounters *counters, Visit visit) noexcept {
    WorkerGuard guard(worker);
    if (const auto failed = failed_verification(*worker.file); failed != Status::ok) return failed;
    const auto &archive = worker.file->archive;
    if (counters) counters->valid = backend_reads_valid | backend_bytes_valid;
    if (!archive.unchanged()) return Status::stale;
    if (!range.count) return Status::ok;
    const auto &metadata = archive.metadata();
    const uint64_t *offsets = metadata.partition_rows;
    uint32_t part = partition_at(offsets, metadata.partition_count, range.first);
    const uint64_t stop = range.first + range.count;
    for (uint64_t row = range.first; row < stop; ++part) {
        const auto status = load(worker, part, counters);
        if (status != Status::ok) return status;
        const uint64_t end = offsets[part+1] < stop ? offsets[part+1] : stop;
        for (; row < end; ++row) {
            ArchiveRowBytes slice;
            if (!worker.part.row(uint32_t(row - offsets[part]), &slice)) return Status::invalid_data;
            if (!visit(row-range.first, slice)) return Status::invalid_data;
        }
    }
    return archive.unchanged() ? Status::ok : Status::stale;
}

Status csh5_prepare(void *context, Block block, ReadPlan *out, ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    if (!out) return Status::invalid_argument;
    auto &worker = *static_cast<ArchiveWorker *>(context);
    const auto &info = worker.file->info;
    ReadPlan initial;
    const auto admission = plan_block(info, block, 0, &initial);
    if (admission != Status::ok) return admission;
    uint64_t entries = 0;
    const auto status = scan_rows(worker, block.rows, counters, [&](uint64_t, const ArchiveRowBytes &row) {
        for (unsigned j = 0; j < row.slots; ++j) {
            const auto idx = column(row, j);
            if (idx == sliced_ell_invalid_col) continue;
            if (idx >= info.columns || entries == UINT64_MAX) return false;
            ++entries;
        }
        return true;
    });
    return status == Status::ok ? plan_block(info, block, entries, out) : status;
}

Status csh5_read(void *context, const ReadPlan &plan, Destination destination, MatrixView *out,
                 ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    if (!out) return Status::invalid_argument;
    *out = {};
    auto &worker = *static_cast<ArchiveWorker *>(context);
    const auto &info = worker.file->info;
    const auto admit = check_destination(info, plan, destination);
    if (admit != Status::ok) return admit;
    auto *offsets = static_cast<uint64_t *>(destination.buffers.offsets);
    auto *indices = static_cast<uint32_t *>(destination.buffers.indices);
    auto *values = static_cast<unsigned char *>(destination.buffers.values);
    uint64_t cursor = 0;
    offsets[0] = 0;
    const auto status = scan_rows(worker, plan.block.rows, counters, [&](uint64_t i, const ArchiveRowBytes &row) {
        for (unsigned j = 0; j < row.slots; ++j) {
            const auto idx = column(row, j);
            if (idx == sliced_ell_invalid_col) continue;
            if (idx >= info.columns || cursor == plan.entries) return false;
            indices[cursor] = idx;
            __builtin_memcpy(values + size_t(cursor)*2, row.values + size_t(j)*2, 2);
            ++cursor;
        }
        offsets[i+1] = cursor;
        return true;
    });
    if (status != Status::ok) return status;
    if (cursor != plan.entries) return Status::invalid_data;
    if (const auto failed = failed_verification(*worker.file); failed != Status::ok) return failed;
    const bool verified = Status(__atomic_load_n(&worker.file->verification, __ATOMIC_ACQUIRE)) == Status::ok;
    *out = make_view(info, plan, destination,
                     verified ? Validation::source_verified : Validation::slice_verified);
    return Status::ok;
}

Status csh5_lengths(void *context, Range range, uint64_t *lengths, size_t capacity,
                    ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    auto &worker = *static_cast<ArchiveWorker *>(context);
    const auto &info = worker.file->info;
    if (range.count > capacity) return Status::capacity;
    if (!range_fits(range, info.rows) || (range.count &&
        (!lengths || uintptr_t(lengths) % alignof(uint64_t)))) return Status::invalid_argument;
    return scan_rows(worker, range, counters, [&](uint64_t i, const ArchiveRowBytes &row) {
        uint64_t length = 0;
        for (unsigned j = 0; j < row.slots; ++j) {
            const auto idx = column(row, j);
            if (idx == sliced_ell_invalid_col) continue;
            if (idx >= info.columns) return false;
            ++length;
        }
        lengths[i] = length;
        return true;
    });
}

const TextTable *axis_table(const ArchiveSource &archive, Axis axis) noexcept {
    return axis == Axis::row ? &archive.observation_ids() :
        axis == Axis::column ? &archive.metadata().feature_ids : nullptr;
}

size_t label_bytes(const TextTable &table, uint64_t row) noexcept {
    const auto first = table.offsets[row], last = table.offsets[row+1];
    return size_t(last-first) - (last != first && table.data[last-1] == '\0');
}

Status csh5_axis_requirements(void *context, Axis axis, Range range, AxisRequirements *out,
                             ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    const auto &archive = static_cast<ArchiveWorker *>(context)->file->archive;
    const auto *table = axis_table(archive, axis);
    if (!out || !table) return Status::invalid_argument;
    if (!table->offsets) return Status::unsupported;
    if (!range_fits(range, table->count)) return Status::invalid_argument;
    if (const auto failed = failed_verification(*static_cast<ArchiveWorker *>(context)->file);
        failed != Status::ok) return failed;
    if (!archive.unchanged()) return Status::stale;
    size_t bytes = 0;
    for (uint64_t row = range.first; row < range.first+range.count; ++row) bytes += label_bytes(*table, row);
    *out = {size_t(range.count), size_t(range.count), bytes};
    return Status::ok;
}

Status csh5_axis_read(void *context, Axis axis, Range range, AxisBuffers out, AxisRequirements *used,
                     ReadCounters *counters) noexcept {
    if (!used) return Status::invalid_argument;
    const auto requirements = csh5_axis_requirements(context, axis, range, used, counters);
    if (requirements != Status::ok) return requirements;
    const auto capacity = check_axis_buffers(*used, out);
    if (capacity != Status::ok) return capacity;
    const auto &archive = static_cast<ArchiveWorker *>(context)->file->archive;
    const auto &table = *axis_table(archive, axis);
    size_t bytes = 0;
    out.row_offsets[0] = out.field_offsets[0] = 0;
    for (uint64_t i = 0; i < range.count; ++i) {
        const uint64_t row = range.first + i;
        const auto length = label_bytes(table, row);
        if (length) __builtin_memcpy(out.text + bytes, table.data + table.offsets[row], length);
        bytes += length;
        out.row_offsets[i+1] = i+1;
        out.field_offsets[i+1] = bytes;
    }
    return archive.unchanged() ? Status::ok : Status::stale;
}

void close_file(void *state) noexcept {
    auto *file = static_cast<ArchiveFile *>(state);
    ArchiveGuard guard(!file->parallel);
    delete file;
}

void close_worker(void *state) noexcept {
    auto *worker = static_cast<ArchiveWorker *>(state);
    free(worker->scratch);
    pthread_mutex_destroy(&worker->lock);
    delete worker;
}

Status open_worker(void *state, WorkerOptions options, void **out, Source *source) noexcept {
    auto &file = *static_cast<const ArchiveFile *>(state);
    const auto bytes = options.scratch_bytes < file.max_workspace ? options.scratch_bytes : file.max_workspace;
    if (!bytes && file.info.rows) return Status::capacity;
    auto *scratch = bytes ? malloc(bytes) : nullptr;
    if (bytes && !scratch) return Status::capacity;
    ArchiveWorker *worker;
    try { worker = new ArchiveWorker{&file, scratch, bytes}; }
    catch (...) { free(scratch); return Status::capacity; }
    *out = worker;
    *source = {worker, file.info, {file.parallel, 0, bytes}, csh5_prepare, csh5_read, nullptr,
               csh5_lengths, csh5_axis_requirements, csh5_axis_read};
    return Status::ok;
}

constexpr Provider csh5_provider{close_file, open_worker, close_worker};

} // namespace

Status open_csh5(const char *path, OpenOptions options, uint64_t generation, File *out) noexcept {
    if (!path || !*path || !out || !generation || options.index_path || options.array ||
        options.grouped_axis != Axis::unspecified) return Status::invalid_argument;
    struct stat status;
    if (stat(path, &status)) return Status::io_error;
    if (!S_ISREG(status.st_mode)) return Status::unsupported;
    ArchiveFile *file;
    try { file = new ArchiveFile{}; }
    catch (...) { return Status::capacity; }
    ArchiveGuard guard(true);
    auto &archive = file->archive;
    if (!archive.open(path)) { delete file; return Status::unsupported; }
    if (!archive.read_numeric_metadata()) { delete file; return Status::invalid_data; }
    archive.read_observation_ids();
    const auto &metadata = archive.metadata();
    for (uint32_t i = 0; i < metadata.partition_count; ++i) {
        const auto bytes = ArchiveSource::partition_workspace(metadata.partition_input_bytes[i]);
        if (bytes > file->max_workspace) file->max_workspace = bytes;
    }
    file->parallel = ArchiveSource::independent_workers();
    auto row = options.row_axis, column = options.column_axis;
    if (row.role == AxisRole::unspecified) row.role = AxisRole::cells;
    if (column.role == AxisRole::unspecified) column.role = AxisRole::features;
    file->info = {metadata.rows, metadata.feature_count, generation, row, column,
                  Layout::csr, ScalarType::f16, ScalarType::u32, ScalarType::u64, metadata.entries};
    *out = {file, &csh5_provider, file->info};
    return Status::ok;
}

Status verify_csh5(void *state, void *context, const bool *stopping) noexcept {
    auto &file = *static_cast<ArchiveFile *>(state);
    auto &worker = *static_cast<ArchiveWorker *>(context);
    const auto &metadata = file.archive.metadata();
    uint64_t total = 0;
    Status status = Status::ok;
    for (uint32_t p = 0; p < metadata.partition_count; ++p) {
        if (stopping && __atomic_load_n(stopping, __ATOMIC_ACQUIRE)) return Status::end;
        WorkerGuard guard(worker);
        status = load(worker, p, nullptr);
        if (status == Status::capacity) return Status::end;
        uint64_t entries = 0;
        if (status != Status::ok) break;
        if (!worker.part.validate_entries(metadata.feature_count, &entries) ||
            entries != metadata.partition_entries[p] || __builtin_add_overflow(total, entries, &total)) {
            status = Status::invalid_data;
            break;
        }
    }
    if (!file.archive.unchanged()) status = Status::stale;
    if (status == Status::ok && total != metadata.entries) status = Status::invalid_data;
    __atomic_store_n(&file.verification, uint8_t(status), __ATOMIC_RELEASE);
    return status;
}

} // namespace cellerator::io::detail

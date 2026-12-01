#include "bundle.hh"
#include "collection.hh"
#include "parts.hh"

#include <Cellerator/io/autoload_annotation_store.hh>
#include <Cellerator/io/autoload_catalog.hh>
#include <Cellerator/io/buffers.hh>
#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <sys/stat.h>

namespace cellerator::io::detail {
namespace {

using native::ManifestEntry;
using native::PartInfo;

struct BundleFile {
    MatrixInfo info;
    ManifestEntry *parts = nullptr;
    size_t count = 0, maximum_bytes = 0;
    uint64_t row_base = 0, revision = 0;
    char directory[4096]{};
    char manifest[4096]{};
    autoload::Catalog catalog;
    uint8_t verification = uint8_t(Status::not_ready);

    ~BundleFile() { free(parts); }
};

struct BundleWorker {
    const BundleFile *file;
    void *payload = nullptr;
    size_t loaded = SIZE_MAX;
    pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

    ~BundleWorker() { pthread_mutex_destroy(&lock); free(payload); }
};

struct WorkerGuard {
    explicit WorkerGuard(BundleWorker &worker) noexcept : lock(worker.lock) { pthread_mutex_lock(&lock); }
    ~WorkerGuard() { pthread_mutex_unlock(&lock); }
    pthread_mutex_t &lock;
};

void close_file(void *p) noexcept { delete static_cast<BundleFile *>(p); }
void close_worker(void *p) noexcept { delete static_cast<BundleWorker *>(p); }

bool split_path(const char *path, BundleFile *file, char *leaf) noexcept {
    size_t slash = 0;
    for (size_t i = 0; path[i]; ++i) if (path[i] == '/') slash = i+1;
    const auto length = __builtin_strlen(path+slash);
    if (!length || length >= native::manifest_path_capacity ||
        slash >= sizeof(file->directory)) return false;
    __builtin_memcpy(file->directory, path, slash);
    if (leaf) __builtin_memcpy(leaf, path+slash, length+1);
    return true;
}

bool selector_number(const char *&input, uint64_t *out) noexcept {
    uint64_t result = 0;
    const char *start = input;
    for (; '0' <= *input && *input <= '9'; ++input) {
        const unsigned digit = unsigned(*input-'0');
        if (result > (UINT64_MAX-digit)/10) return false;
        result = result*10+digit;
    }
    *out = result;
    return input != start;
}

bool selector(const char *input, uint64_t *out, uint64_t *revision) noexcept {
    if (!selector_number(input, out)) return false;
    if (!*input) return true;
    return *input++ == '@' && selector_number(input, revision) && *revision && !*input;
}

void sift(ManifestEntry *entries, size_t count, size_t root) noexcept {
    const auto value = entries[root];
    while (root < count/2) {
        size_t child = root*2+1;
        if (child+1 < count && entries[child].part.rows.first < entries[child+1].part.rows.first)
            ++child;
        if (value.part.rows.first >= entries[child].part.rows.first) break;
        entries[root] = entries[child];
        root = child;
    }
    entries[root] = value;
}

void sort_ranges(ManifestEntry *entries, size_t count) noexcept {
    for (size_t i = count/2; i; --i) sift(entries, count, i-1);
    for (size_t i = count; i > 1;) {
        const auto first = entries[0];
        entries[0] = entries[--i];
        entries[i] = first;
        sift(entries, i, 0);
    }
}

size_t find_part(const BundleFile &file, uint64_t row) noexcept {
    size_t first = 0, end = file.count;
    while (first < end) {
        const size_t middle = first+(end-first)/2;
        const auto range = file.parts[middle].part.rows;
        if (row >= range.first+range.count) first = middle+1;
        else end = middle;
    }
    return first;
}

void part_path(const BundleFile &file, const ManifestEntry &entry, char *path) noexcept {
    const auto prefix = __builtin_strlen(file.directory);
    __builtin_memcpy(path, file.directory, prefix);
    __builtin_memcpy(path+prefix, entry.path, __builtin_strlen(entry.path)+1);
}

Status load(BundleWorker &worker, size_t i) noexcept {
    if (worker.loaded == i) return Status::ok;
    const auto &file = *worker.file;
    const auto &entry = file.parts[i];
    char path[4096+native::manifest_path_capacity];
    part_path(file, entry, path);
    PartInfo on_disk;
    worker.loaded = SIZE_MAX;
    auto status = native::read_part(path, &on_disk, worker.payload, file.maximum_bytes);
    if (status != Status::ok) return status;
    if (!native::detail::same_part(entry.part, on_disk)) return Status::stale;
    worker.loaded = i;
    return Status::ok;
}

Status subranges(BundleWorker &worker, Range range, Buffers *buffers, uint64_t cap,
                 uint64_t *entries, Validation *validation, uint64_t *lengths = nullptr) noexcept {
    WorkerGuard guard(worker);
    const auto &file = *worker.file;
    const auto checked = Status(__atomic_load_n(&file.verification, __ATOMIC_ACQUIRE));
    if (checked != Status::not_ready && checked != Status::ok && checked != Status::end) return checked;
    uint64_t remaining = range.count, row = range.first+file.row_base, written = 0, n = 0;
    size_t i = find_part(file, row);
    *validation = Validation::source_verified;
    if (buffers) static_cast<uint64_t *>(buffers->offsets)[0] = 0;
    while (remaining) {
        if (i == file.count) return Status::not_ready;
        const auto current = i++;
        const auto &entry = file.parts[current];
        const auto &part = entry.part;
        if (row < part.rows.first) return Status::not_ready;
        const auto count = part.rows.first+part.rows.count-row;
        const Range sub{row, count < remaining ? count : remaining};
        if (!sub.count) continue;

        ReadPlan plan;
        Status status;
        if (buffers || lengths || worker.loaded == current) {
            status = load(worker, current);
            if (status != Status::ok) return status;
            status = native::read_rows_requirements(part, worker.payload, part.bytes, sub, &plan);
        } else {
            char path[4096+native::manifest_path_capacity];
            part_path(file, entry, path);
            status = native::read_rows_requirements(path, part, sub, &plan);
        }
        if (status != Status::ok) return status;
        if (buffers) {
            if (n > cap || plan.entries > cap-n) return Status::stale;
            auto *offsets = static_cast<uint64_t *>(buffers->offsets)+written;
            MatrixView view;
            const auto prior = offsets[0];
            Buffers out{
                buffers->values ? static_cast<uint16_t *>(buffers->values)+n : nullptr,
                buffers->indices ? static_cast<uint32_t *>(buffers->indices)+n : nullptr,
                offsets, plan.value_bytes, plan.index_bytes, plan.offset_bytes};
            status = native::read_rows(part, worker.payload, part.bytes, sub, out, &view);
            offsets[0] = prior;
            if (status != Status::ok) return status;
            for (uint64_t j = 1; j <= sub.count; ++j) offsets[j] += n;
        }
        if (lengths) {
            for (uint64_t j = 0; j < sub.count; ++j) {
                ReadPlan one;
                status = native::read_rows_requirements(part, worker.payload, part.bytes, {row+j, 1}, &one);
                if (status != Status::ok) return status;
                lengths[written+j] = one.entries;
            }
        }
        if (part.validation == Validation::slice_verified) *validation = part.validation;
        if (__builtin_add_overflow(n, plan.entries, &n)) return Status::capacity;
        remaining -= sub.count;
        written += sub.count;
        row += sub.count;
    }
    *entries = n;
    return Status::ok;
}

Status prepare(void *context, Block block, ReadPlan *out, ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    auto &worker = *static_cast<BundleWorker *>(context);
    const auto &info = worker.file->info;
    ReadPlan plan;
    auto status = plan_block(info, block, 0, &plan);
    if (status != Status::ok) return status;
    uint64_t entries = 0;
    Validation validation;
    status = subranges(worker, block.rows, nullptr, 0, &entries, &validation);
    return status == Status::ok ? plan_block(info, block, entries, out) : status;
}

Status read(void *context, const ReadPlan &plan, Destination destination, MatrixView *out,
            ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    if (!out) return Status::invalid_argument;
    auto &worker = *static_cast<BundleWorker *>(context);
    const auto &info = worker.file->info;
    auto status = check_destination(info, plan, destination);
    if (status != Status::ok) return status;
    uint64_t entries = 0;
    Validation validation;
    status = subranges(worker, plan.block.rows, &destination.buffers, plan.entries, &entries, &validation);
    if (status != Status::ok) return status;
    if (entries != plan.entries) return Status::stale;
    *out = make_view(info, plan, destination, validation);
    return Status::ok;
}

Status lengths(void *context, Range range, uint64_t *lengths, size_t capacity,
               ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    auto &worker = *static_cast<BundleWorker *>(context);
    if (!range_fits(range, worker.file->info.rows) || (range.count && !lengths)) return Status::invalid_argument;
    if (range.count > capacity) return Status::capacity;
    uint64_t entries = 0;
    Validation validation;
    return subranges(worker, range, nullptr, 0, &entries, &validation, lengths);
}

AxisRole axis_role(Axis axis) noexcept {
    return axis == Axis::row ? AxisRole::cells :
        axis == Axis::column ? AxisRole::features : AxisRole::unspecified;
}

Range axis_range(const BundleFile &file, Axis axis, Range range) noexcept {
    if (axis == Axis::row) range.first += file.row_base;
    return range;
}

Status axis_requirements(void *context, Axis axis, Range range, AxisRequirements *out,
                         ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    const auto &file = *static_cast<BundleWorker *>(context)->file;
    const auto role = axis_role(axis);
    if (role == AxisRole::unspecified || !range_fits(range, axis == Axis::row ? file.info.rows : file.info.columns))
        return Status::invalid_argument;
    const auto &part = file.parts[0].part;
    if (part.source >= file.catalog.source_count()) return Status::unsupported;
    const auto generation = file.catalog.source_generation(part.source, role, file.revision);
    if (generation && generation != part.source_generation) return Status::stale;
    return file.catalog.requirements(part.source, role, axis_range(file, axis, range), out, file.revision);
}

Status read_axis(void *context, Axis axis, Range range, AxisBuffers buffers,
                 AxisRequirements *out, ReadCounters *counters) noexcept {
    AxisRequirements required;
    const auto status = axis_requirements(context, axis, range, &required, counters);
    if (status != Status::ok) return status;
    const auto &file = *static_cast<BundleWorker *>(context)->file;
    return file.catalog.read_axis(file.parts[0].part.source, axis_role(axis),
        axis_range(file, axis, range), buffers, out, file.revision);
}

Status annotation_schema(void *context, Axis axis, AxisBuffers buffers,
                         AxisRequirements *out) noexcept {
    const auto &file = *static_cast<BundleWorker *>(context)->file;
    if (axis_role(axis) == AxisRole::unspecified || !out) return Status::invalid_argument;
    const auto &part = file.parts[0].part;
    char path[4096];
    if (!autoload::annotation_store_path(path, sizeof(path), file.manifest, part.source, axis))
        return Status::capacity;
    return autoload::stored_annotation_schema(path, part.source_generation, buffers, out);
}

Status annotation(void *context, Axis axis, const char *name, Range range, AnnotationBuffers buffers,
                  AnnotationRequirements *out) noexcept {
    const auto &file = *static_cast<BundleWorker *>(context)->file;
    if (axis_role(axis) == AxisRole::unspecified || !out ||
        !range_fits(range, axis == Axis::row ? file.info.rows : file.info.columns))
        return Status::invalid_argument;
    const auto &part = file.parts[0].part;
    char path[4096];
    if (!autoload::annotation_store_path(path, sizeof(path), file.manifest, part.source, axis))
        return Status::capacity;
    return autoload::stored_annotation(path, part.source_generation, name, axis_range(file, axis, range),
        buffers, out);
}

Status open_worker(void *state, WorkerOptions options, void **context, Source *out) noexcept {
    if (!context || !out) return Status::invalid_argument;
    const auto *file = static_cast<BundleFile *>(state);
    if (file->maximum_bytes > options.scratch_bytes) return Status::capacity;
    BundleWorker *worker = nullptr;
    try { worker = new BundleWorker{file}; } catch (...) { return Status::capacity; }
    if (::posix_memalign(&worker->payload, native::part_alignment, file->maximum_bytes)) {
        delete worker;
        return Status::capacity;
    }
    *context = worker;
    const bool have_catalog = file->catalog.source_count() != 0;
    *out = {worker, file->info, {true, 0, file->maximum_bytes}, prepare, read, nullptr, lengths,
        have_catalog ? axis_requirements : nullptr, have_catalog ? read_axis : nullptr,
        file->manifest[0] ? annotation_schema : nullptr, file->manifest[0] ? annotation : nullptr};
    if (have_catalog) {
        const auto &part = file->parts[0].part;
        if (file->catalog.source_generation(part.source, AxisRole::cells, file->revision) == part.source_generation)
            out->capture_id = file->catalog.capture_id(part.source, file->revision);
    }
    return Status::ok;
}

constexpr Provider provider{close_file, open_worker, close_worker};

Status attach(BundleFile *file, OpenOptions options, uint64_t generation, File *out) noexcept {
    const auto &first = file->parts[0].part;
    uint64_t end = file->row_base, records = 0;
    bool complete = true;
    for (size_t i = 0; i < file->count; ++i) {
        const auto &part = file->parts[i].part;
        if (part.rows.first < end || part.source_generation != first.source_generation ||
            part.row_axis != first.row_axis || part.column_axis != first.column_axis ||
            part.columns != first.columns ||
            __builtin_add_overflow(records, part.entries, &records)) return Status::invalid_data;
        if (part.rows.first != end) complete = false;
        end = part.rows.first+part.rows.count;
        if (part.bytes > file->maximum_bytes) file->maximum_bytes = part.bytes;
    }
    auto row = options.row_axis;
    auto column = options.column_axis;
    if (row.role == AxisRole::unspecified) row.role = AxisRole::cells;
    if (column.role == AxisRole::unspecified) column.role = AxisRole::features;
    if (!row.id) row.id = first.row_axis;
    if (!column.id) column.id = first.column_axis;
    file->info = {end-file->row_base, first.columns, generation, row, column,
        Layout::csr, ScalarType::f16, ScalarType::u32, ScalarType::u64, records, complete};
    *out = {file, &provider, file->info};
    return Status::ok;
}

Status cleanup(BundleFile *file, Status status) noexcept {
    delete file;
    return status;
}

Status load_catalog(BundleFile &file) noexcept {
    char sidecar[4096+sizeof("catalog.ceio")];
    const size_t length = __builtin_strlen(file.directory);
    __builtin_memcpy(sidecar, file.directory, length);
    __builtin_memcpy(sidecar+length, "catalog.ceio", sizeof("catalog.ceio"));
    struct stat stats{};
    if (::stat(sidecar, &stats)) return errno == ENOENT ? Status::ok : Status::io_error;
    if (!S_ISREG(stats.st_mode)) return Status::invalid_data;
    return file.catalog.load(sidecar, 128u*1024u*1024u);
}

} // namespace

Status open_part(const char *path, OpenOptions options, uint64_t generation, File *out) noexcept {
    if (!path || !out || !generation || options.index_path || options.array ||
        options.grouped_axis != Axis::unspecified)
        return Status::invalid_argument;
    BundleFile *file = nullptr;
    try { file = new BundleFile{}; } catch (...) { return Status::capacity; }
    file->parts = static_cast<ManifestEntry *>(calloc(1, sizeof(ManifestEntry)));
    if (!file->parts) return cleanup(file, Status::capacity);
    if (!split_path(path, file, file->parts[0].path))
        return cleanup(file, Status::invalid_argument);
    auto status = native::read_part_info(path, &file->parts[0].part);
    if (status != Status::ok) return cleanup(file, status);
    file->count = 1;
    file->row_base = file->parts[0].part.rows.first;
    status = attach(file, options, generation, out);
    if (status != Status::ok) return cleanup(file, status);
    return Status::ok;
}

Status open_manifest(const char *path, OpenOptions options, uint64_t generation, File *out) noexcept {
    if (!path || !out || !generation || options.index_path ||
        options.grouped_axis != Axis::unspecified) return Status::invalid_argument;
    uint64_t selection = 0, revision = 0, required_revision = 0;
    if (options.array && !selector(options.array, &selection, &required_revision)) return Status::invalid_argument;
    size_t count = 0;
    auto status = native::read_manifest(path, &revision, nullptr, 0, &count);
    if (status != Status::ok) return status;
    if (required_revision && revision != required_revision) return Status::stale;
    if (!count) return Status::not_ready;
    BundleFile *file = nullptr;
    try { file = new BundleFile{}; } catch (...) { return Status::capacity; }
    if (!split_path(path, file, nullptr)) return cleanup(file, Status::invalid_argument);
    const auto path_bytes = __builtin_strlen(path);
    if (path_bytes >= sizeof(file->manifest)) return cleanup(file, Status::capacity);
    __builtin_memcpy(file->manifest, path, path_bytes+1);
    if (count > SIZE_MAX/sizeof(ManifestEntry) ||
        !(file->parts = static_cast<ManifestEntry *>(calloc(count, sizeof(ManifestEntry)))))
        return cleanup(file, Status::capacity);
    status = native::read_manifest(path, &revision, file->parts, count, &count);
    if (status != Status::ok) return cleanup(file, status);
    if (required_revision && revision != required_revision) return cleanup(file, Status::stale);
    if (options.array) {
        status = native::detail::collection_source(path, revision, selection, &selection);
        if (status != Status::ok) return cleanup(file, status);
    } else selection = file->parts[0].part.source;
    for (size_t i = 0; i < count; ++i) {
        const auto &part = file->parts[i].part;
        if (part.source != selection) {
            if (!options.array) return cleanup(file, Status::invalid_argument);
            continue;
        }
        file->parts[file->count++] = file->parts[i];
    }
    if (!file->count) return cleanup(file, Status::not_ready);
    sort_ranges(file->parts, file->count);
    file->revision = revision;
    status = load_catalog(*file);
    if (status != Status::ok) return cleanup(file, status);
    status = attach(file, options, generation, out);
    if (status != Status::ok) return cleanup(file, status);
    return Status::ok;
}

Status verify_bundle(void *state, void *context, const bool *stopping) noexcept {
    auto &file = *static_cast<BundleFile *>(state);
    auto &worker = *static_cast<BundleWorker *>(context);
    Status status = Status::ok;
    for (size_t i = 0; i < file.count; ++i) {
        if (stopping && __atomic_load_n(stopping, __ATOMIC_ACQUIRE)) return Status::end;
        WorkerGuard guard(worker);
        const auto loaded = load(worker, i);
        if (loaded != Status::ok) { status = loaded; break; }
        if (file.parts[i].part.validation != Validation::source_verified) status = Status::end;
    }
    __atomic_store_n(&file.verification, uint8_t(status), __ATOMIC_RELEASE);
    return status;
}

} // namespace cellerator::io::detail

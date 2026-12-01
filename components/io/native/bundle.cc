#include "bundle.hh"
#include "collection.hh"
#include "parts.hh"

#include <Cellerator/io/autoload_annotation_store.hh>
#include <Cellerator/io/autoload_catalog.hh>
#include <Cellerator/io/buffers.hh>
#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

namespace cellerator::io::detail {
namespace {

using native::ManifestEntry;
using native::PartInfo;

constexpr size_t receipt_count = 4;

struct PartReceipt {
    const ManifestEntry *entry = nullptr;
    native::detail::Verification verification{};
};

struct BundleCollection {
    char manifest[4096]{};
    size_t directory_bytes = 0;
    uint64_t revision = 0;
    ManifestEntry *parts = nullptr;
    native::CollectionSource *sources = nullptr;
    size_t part_count = 0, source_count = 0, bytes = 0;
    bool has_source_table = false;
    autoload::Catalog catalog;
    BundleCollection *next = nullptr;

    ~BundleCollection() { free(parts); free(sources); }
};

struct BundlePayload {
    void *data = nullptr;
    size_t capacity = 0;
    const ManifestEntry *loaded = nullptr;
};

struct BundleSlot {
    BundlePayload own{}, *payload = &own;
    pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

    ~BundleSlot() { pthread_mutex_destroy(&lock); }
};

struct BundleReplaySlot : BundleSlot {
    const ManifestEntry *selection = nullptr;
    BundleReplaySlot *next = nullptr;
    // The slot lock protects receipts, including during shared scratch use.
    PartReceipt receipts[receipt_count]{};
};

} // namespace

struct BundleSet {
    size_t bytes = 0, metadata = sizeof(BundleSet), payload_bytes = 0, charged = sizeof(BundleSet);
    size_t max_inputs = 0, groups = 0, largest_payload = 0;
    unsigned char *workspace = nullptr;
    BundleCollection *collections = nullptr;
    BundleReplaySlot *slots = nullptr;
    BundlePayload shared{};
    pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER, shared_lock = PTHREAD_MUTEX_INITIALIZER;

    ~BundleSet();
};

namespace {

struct BundleFile {
    MatrixInfo info;
    const ManifestEntry *parts = nullptr;
    size_t count = 0, maximum_bytes = 0;
    uint64_t row_base = 0;
    const BundleCollection *collection = nullptr;
    BundleCollection *owned_collection = nullptr;
    BundleSet *set = nullptr;
    char *standalone_path = nullptr;
    ManifestEntry *owned_part = nullptr;
    uint8_t verification = uint8_t(Status::not_ready);

    ~BundleFile() { delete owned_collection; free(owned_part); }
};

static_assert(sizeof(ManifestEntry *)+receipt_count*sizeof(PartReceipt) <= sizeof(ManifestEntry));

struct BundleWorker {
    const BundleFile *file;
    BundleSlot local{}, *slot = &local;

    ~BundleWorker() { if (!file->set) free(local.own.data); }
};

struct WorkerGuard {
    explicit WorkerGuard(BundleWorker &w) noexcept : worker(w) {
        pthread_mutex_lock(&w.slot->lock);
        if (w.slot->payload != &w.slot->own) pthread_mutex_lock(&w.file->set->shared_lock);
    }
    ~WorkerGuard() {
        if (worker.slot->payload != &worker.slot->own) pthread_mutex_unlock(&worker.file->set->shared_lock);
        pthread_mutex_unlock(&worker.slot->lock);
    }
    BundleWorker &worker;
};

struct SetGuard {
    explicit SetGuard(BundleSet &set) noexcept : lock(set.lock) { pthread_mutex_lock(&lock); }
    ~SetGuard() { pthread_mutex_unlock(&lock); }
    pthread_mutex_t &lock;
};

void charge(BundleSet &set) noexcept {
    __atomic_store_n(&set.charged, set.metadata+set.payload_bytes, __ATOMIC_RELAXED);
}

void close_file(void *p) noexcept {
    auto *file = static_cast<BundleFile *>(p);
    if (file->set) {
        SetGuard guard(*file->set);
        file->set->metadata -= sizeof(BundleFile);
        charge(*file->set);
    }
    delete file;
}

void close_worker(void *p) noexcept {
    auto *worker = static_cast<BundleWorker *>(p);
    if (worker->file->set) {
        auto &set = *worker->file->set;
        SetGuard guard(set);
        set.metadata -= sizeof(BundleWorker);
        charge(set);
    }
    delete worker;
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
    if (!file.collection) {
        __builtin_memcpy(path, file.standalone_path, __builtin_strlen(file.standalone_path)+1);
        return;
    }
    const auto prefix = file.collection->directory_bytes;
    __builtin_memcpy(path, file.collection->manifest, prefix);
    __builtin_memcpy(path+prefix, entry.path, __builtin_strlen(entry.path)+1);
}

uint64_t time_ns() noexcept {
    struct timespec stamp{};
    if (clock_gettime(CLOCK_MONOTONIC, &stamp)) return 0;
    return uint64_t(stamp.tv_sec)*1000000000+uint64_t(stamp.tv_nsec);
}

PartReceipt &part_receipt(const BundleWorker &worker, const ManifestEntry &entry) noexcept {
    auto &slot = *static_cast<BundleReplaySlot *>(worker.slot);
    return slot.receipts[(&entry-slot.selection)%receipt_count];
}

Status load(const BundleWorker &worker, const ManifestEntry &entry, BundlePayload &payload) noexcept {
    if (payload.loaded == &entry) return Status::ok;
    const auto &file = *worker.file;
    char path[4096+native::manifest_path_capacity];
    part_path(file, entry, path);
    payload.loaded = nullptr;
    native::detail::Verification *verification = nullptr;
    if (file.set) {
        auto &receipt = part_receipt(worker, entry);
        if (receipt.entry != &entry) receipt = {&entry,{}};
        verification = &receipt.verification;
    }
    const auto status = native::detail::read_part(path, entry.part, payload.data, payload.capacity,
        verification, verification ? time_ns() : 0);
    if (status != Status::ok) return status;
    payload.loaded = &entry;
    return Status::ok;
}

Status disk_requirements(const BundleWorker &worker, const ManifestEntry &entry, Range rows,
                         ReadPlan *plan) noexcept {
    const auto &file = *worker.file;
    char path[4096+native::manifest_path_capacity];
    part_path(file, entry, path);
    if (file.set) {
        const auto &receipt = part_receipt(worker, entry);
        if (receipt.entry == &entry && receipt.verification.expires_ns)
            return native::detail::read_rows_requirements(path, entry.part, rows, plan,
                receipt.verification, time_ns());
    }
    return native::read_rows_requirements(path, entry.part, rows, plan);
}

Status subranges(BundleWorker &worker, Range range, Buffers *buffers, uint64_t cap,
                 uint64_t *entries, Validation *validation, uint64_t *lengths = nullptr) noexcept {
    WorkerGuard guard(worker);
    auto &payload = *worker.slot->payload;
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

        const bool memory = buffers || lengths || payload.loaded == &entry;
        if (memory) {
            const auto status = load(worker, entry, payload);
            if (status != Status::ok) return status;
        }
        const auto plan_rows = [&](Range rows, ReadPlan *plan) noexcept {
            if (!memory) return disk_requirements(worker, entry, rows, plan);
            if (file.set) return native::detail::read_verified_rows_requirements(part, payload.data, part.bytes, rows, plan);
            return native::read_rows_requirements(part, payload.data, part.bytes, rows, plan);
        };
        uint64_t sub_entries;
        if (buffers) {
            // The caller's checked plan bounds all writes. Let the part
            // reader size and gather the rows together.
            if (n > cap) return Status::stale;
            const size_t width = scalar_bytes(file.info.value);
            auto *offsets = static_cast<uint64_t *>(buffers->offsets)+written;
            MatrixView view;
            const auto prior = offsets[0];
            Buffers out{
                buffers->values ? static_cast<unsigned char *>(buffers->values)+n*width : nullptr,
                buffers->indices ? static_cast<uint32_t *>(buffers->indices)+n : nullptr,
                offsets, (cap-n)*width, (cap-n)*sizeof(uint32_t), (sub.count+1)*sizeof(*offsets)};
            const auto status = file.set
                ? native::detail::read_verified_rows(part, payload.data, part.bytes, sub, out, &view)
                : native::read_rows(part, payload.data, part.bytes, sub, out, &view);
            offsets[0] = prior;
            if (status != Status::ok) return status == Status::capacity ? Status::stale : status;
            for (uint64_t j = 1; j <= sub.count; ++j) offsets[j] += n;
            sub_entries = view.entries;
        } else {
            ReadPlan plan;
            const auto status = plan_rows(sub, &plan);
            if (status != Status::ok) return status;
            sub_entries = plan.entries;
        }
        if (lengths) {
            for (uint64_t j = 0; j < sub.count; ++j) {
                ReadPlan one;
                const auto status = plan_rows({row+j, 1}, &one);
                if (status != Status::ok) return status;
                lengths[written+j] = one.entries;
            }
        }
        if (part.validation == Validation::slice_verified) *validation = part.validation;
        if (__builtin_add_overflow(n, sub_entries, &n)) return Status::capacity;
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
    const auto &collection = *file.collection;
    if (part.source >= collection.catalog.source_count()) return Status::unsupported;
    const auto generation = collection.catalog.source_generation(part.source, role, collection.revision);
    if (!generation) return Status::unsupported;
    if (generation != part.source_generation) return Status::stale;
    return collection.catalog.requirements(part.source, role, axis_range(file, axis, range), out,
                                           collection.revision);
}

Status read_axis(void *context, Axis axis, Range range, AxisBuffers buffers,
                 AxisRequirements *out, ReadCounters *counters) noexcept {
    AxisRequirements required;
    const auto status = axis_requirements(context, axis, range, &required, counters);
    if (status != Status::ok) return status;
    const auto &file = *static_cast<BundleWorker *>(context)->file;
    return file.collection->catalog.read_axis(file.parts[0].part.source, axis_role(axis),
        axis_range(file, axis, range), buffers, out, file.collection->revision);
}

Status annotation_schema(void *context, Axis axis, AxisBuffers buffers,
                         AxisRequirements *out) noexcept {
    const auto &file = *static_cast<BundleWorker *>(context)->file;
    if (axis_role(axis) == AxisRole::unspecified || !out) return Status::invalid_argument;
    const auto &part = file.parts[0].part;
    char path[4096];
    if (!autoload::annotation_store_path(path, sizeof(path), file.collection->manifest, part.source, axis))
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
    if (!autoload::annotation_store_path(path, sizeof(path), file.collection->manifest, part.source, axis))
        return Status::capacity;
    return autoload::stored_annotation(path, part.source_generation, name, axis_range(file, axis, range),
        buffers, out);
}

// Dedicated slices preserve independent workers whenever their total fits.
// The fallback uses one payload workspace without discarding disk receipts.
void share_payload(BundleSet &set) noexcept {
    for (auto *slot = set.slots; slot; slot = slot->next) pthread_mutex_lock(&slot->lock);
    set.shared = {set.workspace, set.largest_payload, nullptr};
    for (auto *slot = set.slots; slot; slot = slot->next) slot->payload = &set.shared;
    const long page = sysconf(_SC_PAGESIZE);
    if (page > 0) {
        const size_t tail = set.largest_payload/page*page + (set.largest_payload%page ? size_t(page) : 0);
        if (tail < set.payload_bytes) (void)madvise(set.workspace+tail, set.payload_bytes-tail, MADV_DONTNEED);
    }
    set.payload_bytes = set.largest_payload;
    for (auto *slot = set.slots; slot; slot = slot->next) pthread_mutex_unlock(&slot->lock);
    charge(set);
}

Status provision_payload(BundleSet &set, BundleWorker &worker) noexcept {
    SetGuard guard(set);
    auto *slot = set.slots;
    while (slot && slot->selection != worker.file->parts) slot = slot->next;
    const size_t required = worker.file->maximum_bytes;
    const size_t metadata = sizeof(BundleWorker)+(slot ? 0 : sizeof(BundleReplaySlot));
    if (metadata > set.bytes-set.metadata) return Status::capacity;
    const size_t budget = set.bytes-set.metadata-metadata;
    const size_t largest = required > set.largest_payload ? required : set.largest_payload;
    if (largest > budget) return Status::capacity;
    if (slot) {
        if (!set.shared.data && set.payload_bytes > budget) share_payload(set);
        worker.slot = slot;
        set.metadata += metadata;
        charge(set);
        return Status::ok;
    }
    if (!set.workspace) {
        void *mapping = mmap(nullptr, set.bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mapping == MAP_FAILED) return Status::capacity;
        set.workspace = static_cast<unsigned char *>(mapping);
    }
    try { slot = new BundleReplaySlot; } catch (...) { return Status::capacity; }
    slot->selection = worker.file->parts;
    const size_t align = native::part_alignment;
    const auto offset = (set.payload_bytes+align-1)&~(align-1);
    if (!set.shared.data && (offset > budget || required > budget-offset)) share_payload(set);
    if (set.shared.data) {
        pthread_mutex_lock(&set.shared_lock);
        set.shared.capacity = largest;
        slot->payload = &set.shared;
        pthread_mutex_unlock(&set.shared_lock);
        set.payload_bytes = largest;
    } else {
        slot->own = {set.workspace+offset, required, nullptr};
        set.payload_bytes = offset+required;
    }
    set.largest_payload = largest;
    slot->next = set.slots;
    set.slots = slot;
    worker.slot = slot;
    set.metadata += metadata;
    charge(set);
    return Status::ok;
}

Status open_worker(void *state, WorkerOptions options, void **context, Source *out) noexcept {
    if (!context || !out) return Status::invalid_argument;
    const auto *file = static_cast<BundleFile *>(state);
    if (!file->set && file->maximum_bytes > options.scratch_bytes) return Status::capacity;
    BundleWorker *worker = nullptr;
    try { worker = new BundleWorker{file}; } catch (...) { return Status::capacity; }
    const auto status = file->set ? provision_payload(*file->set, *worker) :
        ::posix_memalign(&worker->local.own.data, native::part_alignment, file->maximum_bytes) ? Status::capacity : Status::ok;
    if (status != Status::ok) { delete worker; return status; }
    if (!file->set) worker->local.own.capacity = file->maximum_bytes;
    *context = worker;
    const bool have_catalog = file->collection && file->collection->catalog.source_count() != 0;
    *out = {worker, file->info, {true, 0, file->maximum_bytes}, prepare, read, nullptr, lengths,
        have_catalog ? axis_requirements : nullptr, have_catalog ? read_axis : nullptr,
        file->collection ? annotation_schema : nullptr, file->collection ? annotation : nullptr};
    if (have_catalog) {
        const auto &part = file->parts[0].part;
        const auto &collection = *file->collection;
        if (collection.catalog.source_generation(part.source, AxisRole::cells, collection.revision) ==
            part.source_generation) out->capture_id = collection.catalog.capture_id(part.source, collection.revision);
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
            part.columns != first.columns || part.value != first.value ||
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
        Layout::csr, first.value, ScalarType::u32, ScalarType::u64, records, complete};
    *out = {file, &provider, file->info};
    return Status::ok;
}

Status load_catalog(BundleCollection &collection, size_t budget) noexcept {
    char sidecar[4096+sizeof("catalog.ceio")];
    __builtin_memcpy(sidecar, collection.manifest, collection.directory_bytes);
    __builtin_memcpy(sidecar+collection.directory_bytes, "catalog.ceio", sizeof("catalog.ceio"));
    struct stat stats{};
    if (::stat(sidecar, &stats)) return errno == ENOENT ? Status::ok : Status::io_error;
    if (!S_ISREG(stats.st_mode)) return Status::invalid_data;
    return collection.catalog.load(sidecar, budget);
}

Status load_collection(BundleCollection &collection, const char *path, uint64_t required_revision,
                        size_t budget, size_t catalog_limit) noexcept {
    const size_t path_bytes = __builtin_strlen(path);
    if (path_bytes >= sizeof(collection.manifest)) return Status::capacity;
    __builtin_memcpy(collection.manifest, path, path_bytes+1);
    for (size_t i = 0; i < path_bytes; ++i) if (path[i] == '/') collection.directory_bytes = i+1;

    native::CollectionRequirements meta{};
    auto status = native::collection_requirements(path, &meta);
    if (status != Status::ok) return status;
    if (required_revision && meta.revision != required_revision) return Status::stale;
    if (!meta.parts) return Status::not_ready;
    size_t part_bytes, source_bytes, bytes;
    if (__builtin_mul_overflow(meta.parts, sizeof(ManifestEntry), &part_bytes) ||
        __builtin_mul_overflow(meta.source_capacity, sizeof(native::CollectionSource), &source_bytes) ||
        __builtin_add_overflow(part_bytes, source_bytes, &bytes) ||
        __builtin_add_overflow(bytes, sizeof(BundleCollection), &bytes) || bytes > budget)
        return Status::capacity;
    collection.parts = static_cast<ManifestEntry *>(malloc(part_bytes));
    collection.sources = static_cast<native::CollectionSource *>(malloc(source_bytes));
    if (!collection.parts || !collection.sources) return Status::capacity;
    status = native::read_collection(path, meta, collection.parts, meta.parts,
                                     collection.sources, meta.source_capacity, &collection.source_count);
    if (status != Status::ok) return status;
    collection.revision = meta.revision;
    collection.part_count = meta.parts;
    collection.has_source_table = meta.has_source_table;
    const size_t remaining = budget-bytes;
    status = load_catalog(collection, remaining < catalog_limit ? remaining : catalog_limit);
    if (status == Status::ok) collection.bytes = bytes+collection.catalog.bytes();
    return status;
}

size_t part_bound(const BundleCollection &collection, uint64_t selection, bool upper) noexcept {
    size_t first = 0, end = collection.part_count;
    while (first < end) {
        const size_t middle = first+(end-first)/2;
        const auto source = collection.parts[middle].part.source;
        if (source < selection || (upper && source == selection)) first = middle+1;
        else end = middle;
    }
    return first;
}

Status attach_selection(BundleFile *file, bool selected, uint64_t selection, OpenOptions options,
                        uint64_t generation, File *out) noexcept {
    const auto &collection = *file->collection;
    uint64_t canonical;
    if (!selected) {
        canonical = collection.parts[0].part.source;
        if (canonical != collection.parts[collection.part_count-1].part.source) return Status::invalid_argument;
    } else {
        size_t first = 0, end = collection.source_count;
        while (first < end) {
            const size_t middle = first+(end-first)/2;
            if (collection.sources[middle].selection < selection) first = middle+1;
            else end = middle;
        }
        if (first == collection.source_count || collection.sources[first].selection != selection)
            return collection.has_source_table ? Status::invalid_argument : Status::not_ready;
        canonical = collection.sources[first].canonical;
    }
    const size_t first = part_bound(collection, canonical, false);
    file->count = part_bound(collection, canonical, true)-first;
    if (!file->count) return Status::not_ready;
    file->parts = collection.parts+first;
    file->row_base = file->parts[0].part.rows.first;
    return attach(file, options, generation, out);
}

} // namespace

Status open_part(const char *path, OpenOptions options, uint64_t generation, File *out) noexcept {
    if (!path || !out || !generation || options.index_path || options.array ||
        options.grouped_axis != Axis::unspecified)
        return Status::invalid_argument;
    BundleFile *file = nullptr;
    try { file = new BundleFile{}; } catch (...) { return Status::capacity; }
    const size_t path_bytes = __builtin_strlen(path)+1;
    if (path_bytes > 4096) { delete file; return Status::capacity; }
    file->owned_part = static_cast<ManifestEntry *>(malloc(sizeof(ManifestEntry)+path_bytes));
    if (!file->owned_part) { delete file; return Status::capacity; }
    file->standalone_path = reinterpret_cast<char *>(file->owned_part+1);
    __builtin_memcpy(file->standalone_path, path, path_bytes);
    auto status = native::read_part_info(path, &file->owned_part->part);
    if (status != Status::ok) { delete file; return status; }
    file->parts = file->owned_part;
    file->count = 1;
    file->row_base = file->parts[0].part.rows.first;
    status = attach(file, options, generation, out);
    if (status != Status::ok) delete file;
    return status;
}

BundleSet::~BundleSet() {
    while (slots) {
        auto *next = slots->next;
        delete slots;
        slots = next;
    }
    while (collections) {
        auto *next = collections->next;
        delete collections;
        collections = next;
    }
    if (workspace) (void)munmap(workspace, bytes);
    pthread_mutex_destroy(&shared_lock);
    pthread_mutex_destroy(&lock);
}

Status open_bundle_set(BundleSet **out, size_t max_inputs, size_t bytes) noexcept {
    if (!out || !max_inputs) return Status::invalid_argument;
    if (bytes < sizeof(BundleSet) || bytes > PTRDIFF_MAX) return Status::capacity;
    BundleSet *set;
    try { set = new BundleSet; } catch (...) { return Status::capacity; }
    set->bytes = bytes;
    set->max_inputs = max_inputs;
    *out = set;
    return Status::ok;
}

void close_bundle_set(BundleSet *set) noexcept { delete set; }

size_t bundle_set_bytes(const BundleSet *set) noexcept {
    return set ? __atomic_load_n(&set->charged, __ATOMIC_RELAXED) : 0;
}

namespace {

Status find_collection(BundleSet &set, const char *path, uint64_t required_revision,
                       const BundleCollection **out) noexcept {
    size_t free_bytes = set.bytes-set.metadata-set.payload_bytes;
    if (sizeof(BundleFile) > free_bytes && !set.shared.data && set.largest_payload < set.payload_bytes) {
        share_payload(set);
        free_bytes = set.bytes-set.metadata-set.payload_bytes;
    }
    if (sizeof(BundleFile) > free_bytes) return Status::capacity;
    free_bytes -= sizeof(BundleFile);
    for (auto *c = set.collections; c; c = c->next) {
        if ((!required_revision || c->revision == required_revision) && !__builtin_strcmp(c->manifest, path)) {
            *out = c;
            return Status::ok;
        }
    }
    if (set.groups == set.max_inputs) return Status::capacity;

    BundleCollection *collection;
    try { collection = new BundleCollection; } catch (...) { return Status::capacity; }
    auto status = load_collection(*collection, path, required_revision, free_bytes, SIZE_MAX);
    if (status == Status::capacity && !set.shared.data && set.largest_payload < set.payload_bytes) {
        delete collection;
        share_payload(set);
        free_bytes = set.bytes-set.metadata-set.payload_bytes-sizeof(BundleFile);
        try { collection = new BundleCollection; } catch (...) { return Status::capacity; }
        status = load_collection(*collection, path, required_revision, free_bytes, SIZE_MAX);
    }
    if (status != Status::ok) { delete collection; return status; }
    collection->next = set.collections;
    set.collections = collection;
    ++set.groups;
    set.metadata += collection->bytes;
    charge(set);
    *out = collection;
    return Status::ok;
}

} // namespace

Status open_bundle_selection(BundleSet *set, const char *path, OpenOptions options,
                             uint64_t generation, File *out) noexcept {
    if (!path || !out || !generation || options.index_path ||
        options.grouped_axis != Axis::unspecified) return Status::invalid_argument;
    uint64_t selection = 0, required_revision = 0;
    if (options.array && !selector(options.array, &selection, &required_revision)) return Status::invalid_argument;
    BundleFile *file = nullptr;
    try { file = new BundleFile{}; } catch (...) { return Status::capacity; }
    Status status;
    if (set) {
        SetGuard guard(*set);
        status = find_collection(*set, path, required_revision, &file->collection);
        if (status == Status::ok) {
            status = attach_selection(file, options.array, selection, options, generation, out);
            if (status == Status::ok) {
                set->metadata += sizeof(BundleFile);
                file->set = set;
                charge(*set);
            }
        }
    } else {
        try { file->owned_collection = new BundleCollection; }
        catch (...) { delete file; return Status::capacity; }
        file->collection = file->owned_collection;
        status = load_collection(*file->owned_collection, path, required_revision, SIZE_MAX, 128u*1024u*1024u);
        if (status == Status::ok) status = attach_selection(file, options.array, selection, options, generation, out);
    }
    if (status != Status::ok) delete file;
    return status;
}

Status open_manifest(const char *path, OpenOptions options, uint64_t generation, File *out) noexcept {
    return open_bundle_selection(nullptr, path, options, generation, out);
}

const autoload::AxisTable *bundle_axis(void *state, Axis axis) noexcept {
    if (!state || axis == Axis::unspecified) return nullptr;
    const auto &file = *static_cast<const BundleFile *>(state);
    if (!file.set || (axis == Axis::row && file.row_base)) return nullptr;
    const auto &collection = *file.collection;
    const auto &part = file.parts[0].part;
    const auto role = axis_role(axis);
    if (collection.catalog.source_generation(part.source, role, collection.revision) != part.source_generation)
        return nullptr;
    const auto *table = collection.catalog.axis_table(part.source, role, collection.revision);
    return table && table->rows() == (axis == Axis::row ? file.info.rows : file.info.columns) ? table : nullptr;
}

Status verify_bundle(void *state, void *context, const bool *stopping) noexcept {
    auto &file = *static_cast<BundleFile *>(state);
    auto &worker = *static_cast<BundleWorker *>(context);
    Status status = Status::ok;
    for (size_t i = 0; i < file.count; ++i) {
        if (stopping && __atomic_load_n(stopping, __ATOMIC_ACQUIRE)) return Status::end;
        WorkerGuard guard(worker);
        const auto loaded = load(worker, file.parts[i], *worker.slot->payload);
        if (loaded != Status::ok) { status = loaded; break; }
        if (file.parts[i].part.validation != Validation::source_verified) status = Status::end;
    }
    __atomic_store_n(&file.verification, uint8_t(status), __ATOMIC_RELEASE);
    return status;
}

} // namespace cellerator::io::detail

#include <Cellerator/io/autoload.hh>
#include <Cellerator/io/autoload_annotation_store.hh>
#include <Cellerator/io/autoload_catalog.hh>
#include <Cellerator/io/autoload_providers.hh>
#include <Cellerator/io/autoload_tuning.hh>
#include <Cellerator/io/buffers.hh>
#include <Cellerator/common/real/fp16.hh>
#include "cache_stamp.hh"
#include "cell_sparse.hh"
#include "providers.hh"
#include "runtime_schedule.hh"

#include <errno.h>
#include <dirent.h>
#include <fcntl.h>
#include <linux/fs.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#if CELLERATOR_AUTOLOAD_NATIVE
#include <Cellerator/io/native.hh>
#include "../native/parts.hh"
#include "bundle_repack.hh"
#include "delivery_trial.hh"
#include "native_provider.hh"
#include "repack.hh"
#endif

namespace cellerator::io::autoload {
namespace {

constexpr size_t mib = size_t(1) << 20;
constexpr size_t path_capacity = sizeof(Part::path);
constexpr unsigned max_workers = 32;

#if CELLERATOR_AUTOLOAD_NATIVE
constexpr uint64_t cached_read_gap_ns = 20000000;

struct Assembly {
    size_t *order = nullptr;
    size_t original = 0, cursor = 0, pending = 0, failed_source = SIZE_MAX;
    unsigned failures = 0;
    bool busy = false, ordered = false;
};

struct VerifiedPart {
    size_t sequence = 0;
    native::detail::Verification receipt{};
};
#endif

struct OpenSource {
    char *path = nullptr, *array = nullptr, *index = nullptr, *capture = nullptr;
    const Provider *directory_provider = nullptr;
    Provider ops{};
    OpenOptions options{};
    void *owner = nullptr;
    Source source{};
    SourceInfo info{};
    char resolved[path_capacity]{};
    uint64_t generation = 0, storage_generation = 0, zarr_root = 0, directory_stamp = 0;
    uint64_t opened_revision = 0, metadata_revision = 0, next_row = 0;
    uint64_t completion_ns = 0, completion_cells = 0, completion_entries = 0, completion_revision = 0;
    uint64_t packing_error_revision = 0, damaged_row = UINT64_MAX;
    size_t alias = SIZE_MAX;
    unsigned demand = 0;
    Status cell_axis_status = Status::ok;
    bool reading = false, advancing = false, advanced = false, verified = false, catalogued = false;
    bool blocked_spool = false;
    unsigned seed_sort_window = 0;
    double spool_write_ns_per_byte = 0.;
    Tuner tuner{};
};

struct CacheActivation {
    detail::TreeStamp *tree = nullptr;
    uint64_t *generations = nullptr, *trees = nullptr;
    size_t probes = 0, source = 0;
    dev_t stage_device = 0;
    ino_t stage_inode = 0;
    bool pending = false, busy = false, walking = false, catalog_dirty = false;
    mutable bool exposed = false;
    char parent[path_capacity]{}, temporary[path_capacity]{};
};

struct State {
    pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t catalog_writer = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
    Options options{};
    Provider *providers = nullptr;
    OpenSource *sources = nullptr;
    unsigned char *manual_storage = nullptr;
    size_t count = 0, cursor = 0, finished = 0, active = 0, loops = 0;
    unsigned background = 0;
    pthread_t threads[max_workers]{};
    unsigned threads_count = 0;
    size_t read_scratch = 0, batch_budget = 0, base_bytes = 0, peak = 0, working = 0;
    uint64_t generation = 0, revision = 1, bytes = 0;
    uint64_t part_budget = 0, catalog_pending = 0;
    uint64_t trials = 0, promotions = 0, rejected = 0;
    size_t part_count = 0, part_capacity = 0, restored_parts = 0;
    Catalog catalog{};
    uint64_t identity_revision = 0;
    Status identity_status = Status::not_ready;
    bool identity_preparing = false;
    detail::RuntimeSchedule runtime{};
#if CELLERATOR_AUTOLOAD_NATIVE
    pthread_mutex_t manifest_writer = PTHREAD_MUTEX_INITIALIZER;
    NativeSession *native_session = nullptr;
    size_t native_reserved = 0;
    native::ManifestEntry *entries = nullptr, *directory = nullptr;
    uint64_t *commits = nullptr, *invalidated = nullptr;
    size_t invalidated_count = 0;
    VerifiedPart *verifications = nullptr;
    size_t verification_capacity = 0;
    uint64_t cache_resume_ns = 0, cache_reads = 0;
    size_t cached_readers = 0;
    Assembly assembly{};

    // Part sequence numbers are append-only for the lifetime of the handle.
    // Readers copy a receipt while holding the session lock.
    VerifiedPart &verification(size_t sequence) noexcept {
        return verifications[(sequence-1)%verification_capacity];
    }
#endif
    bool stopped = false, published = false, assembly_complete = false, materializing = false;
    bool fixed_aliases = false;
    bool repair_read_only = false;
    int cache_lock = -1;
    char path[path_capacity]{}, manifest[path_capacity]{}, metadata[path_capacity]{};
    CacheActivation cache_activation{};
};

size_t managed_bytes(const State &s) noexcept {
    size_t bytes = s.base_bytes+s.working+s.catalog.bytes();
#if CELLERATOR_AUTOLOAD_NATIVE
    if (s.native_session) bytes = bytes-s.native_reserved+native_session_bytes(s.native_session);
#endif
    return bytes;
}

struct Lock {
    pthread_mutex_t &mutex;
    explicit Lock(pthread_mutex_t &m) noexcept : mutex(m) { pthread_mutex_lock(&mutex); }
    ~Lock() { pthread_mutex_unlock(&mutex); }
};

uint64_t time_ns() noexcept {
    timespec stamp{};
    clock_gettime(CLOCK_MONOTONIC, &stamp);
    return uint64_t(stamp.tv_sec)*1000000000 + uint64_t(stamp.tv_nsec);
}

uint64_t next_session() noexcept {
    static uint64_t sequence = 0;
    const uint64_t stamp = time_ns();
    const uint64_t serial = __atomic_add_fetch(&sequence, 1, __ATOMIC_RELAXED);
    const uint64_t id = (stamp ^ (uint64_t(getpid()) << 32)) + serial;
    return id ? id : serial;
}

struct Wait {
    timespec until{};
    uint64_t ms;
    explicit Wait(uint64_t ms) noexcept : ms(ms) {
        if (!ms || ms == UINT64_MAX) return;
        clock_gettime(CLOCK_REALTIME, &until);
        const uint64_t seconds = ms/1000;
        const uint64_t limit = uint64_t(INT64_MAX)-uint64_t(until.tv_sec)-1;
        until.tv_sec += seconds > limit ? time_t(limit) : time_t(seconds);
        until.tv_nsec += long(ms%1000)*1000000;
        if (until.tv_nsec >= 1000000000) { ++until.tv_sec; until.tv_nsec -= 1000000000; }
    }
    bool once(State &s) const noexcept {
        if (!ms) return false;
        return ms == UINT64_MAX ? pthread_cond_wait(&s.changed, &s.lock) == 0
            : pthread_cond_timedwait(&s.changed, &s.lock, &until) == 0;
    }
    bool tick(State &s) const noexcept {
        if (!ms) return false;
        timespec now{};
        clock_gettime(CLOCK_REALTIME,&now);
        const auto before = [](timespec a, timespec b) noexcept {
            return a.tv_sec < b.tv_sec || (a.tv_sec == b.tv_sec && a.tv_nsec < b.tv_nsec);
        };
        if (ms != UINT64_MAX && !before(now,until)) return false;
        auto next = now;
        next.tv_nsec += 10000000;
        if (next.tv_nsec >= 1000000000) { ++next.tv_sec; next.tv_nsec -= 1000000000; }
        if (ms != UINT64_MAX && before(until,next)) next = until;
        const int error = pthread_cond_timedwait(&s.changed,&s.lock,&next);
        return error == 0 || (error == ETIMEDOUT && (ms == UINT64_MAX || before(next,until)));
    }
};

bool format_path(char *out, const char *directory, const char *name) noexcept {
    const int n = snprintf(out, path_capacity, "%s/%s", directory, name);
    return n >= 0 && size_t(n) < path_capacity;
}

bool tuning_record_path(const State &s, uint64_t generation, char *out) noexcept {
    char name[64];
    const auto n = snprintf(name,sizeof(name),"tuning.%016llx.bin",
        static_cast<unsigned long long>(generation));
    return s.cache_lock >= 0 && n > 0 && size_t(n) < sizeof(name) && format_path(out,s.path,name);
}

bool runtime_record_path(const State &s, char *out) noexcept {
    return s.cache_lock >= 0 && format_path(out,s.path,"schedule.bin");
}

uint64_t file_bytes(const char *path, uint64_t fallback = 0) noexcept {
    struct stat value{};
    return stat(path,&value) == 0 && value.st_size >= 0 ? uint64_t(value.st_size) : fallback;
}

bool cache_room(const State &s, uint64_t bytes) noexcept {
    return s.bytes <= s.part_budget && bytes <= s.part_budget-s.bytes;
}

#if CELLERATOR_AUTOLOAD_NATIVE
// Called with the session lock held. Catalog replacement may temporarily
// need two files. A part that could fit after the write waits for its outcome.
Status part_room(State &s, uint64_t bytes) noexcept {
    while (!s.stopped && !cache_room(s,bytes) && s.catalog_pending) {
        const uint64_t retained = s.bytes-s.catalog_pending;
        if (retained > s.part_budget || bytes > s.part_budget-retained) break;
        (void)pthread_cond_wait(&s.changed,&s.lock);
    }
    return s.stopped ? Status::end : cache_room(s,bytes) ? Status::ok : Status::capacity;
}
#endif

void account_file_change(State &s, uint64_t previous, uint64_t current) noexcept {
    if (current >= previous) s.bytes += current-previous;
    else s.bytes -= previous-current;
}

const char *cache_parent() noexcept {
    const char *path = getenv("TMPDIR");
    return path && path[0] == '/' ? path : "/tmp";
}

using detail::fingerprint;

uint64_t cache_source_generation(const OpenSource &source) noexcept {
    const auto stored = __atomic_load_n(&source.storage_generation,__ATOMIC_ACQUIRE);
    return stored ? stored : source.generation;
}

uint64_t catalog_storage_generation(const void *state, size_t source) noexcept {
    return cache_source_generation(static_cast<const State *>(state)->sources[source]);
}

const Provider *select_provider(const State &s, const OpenSource &source) noexcept {
    for (size_t i = 0; i < s.options.provider_count; ++i)
        if (s.providers[i].matches(source.path,source.options)) return &s.providers[i];
    return nullptr;
}

bool stamp_file(const char *path, uint64_t *hash) noexcept {
    struct stat value{};
    if (stat(path,&value) != 0 || !S_ISREG(value.st_mode)) return false;
    *hash = detail::stamp_identity(*hash,value);
    return true;
}

bool stamp_mex(const char *directory, uint64_t *hash, bool *refresh = nullptr) noexcept {
    const char *members[]{"matrix.mtx","matrix.mtx.gz","features.tsv","features.tsv.gz",
        "genes.tsv","genes.tsv.gz","barcodes.tsv","barcodes.tsv.gz"};
    bool matrix = false, features = false, cells = false;
    for (size_t j = 0; j < sizeof(members)/sizeof(members[0]); ++j) {
        char member[path_capacity];
        if (!format_path(member,directory,members[j])) return false;
        struct stat value{};
        if (stat(member,&value)) {
            if (refresh && errno != ENOENT) *refresh = true;
            continue;
        }
        if (!S_ISREG(value.st_mode)) {
            if (refresh) *refresh = true;
            continue;
        }
        *hash = fingerprint(detail::stamp_identity(*hash,value),members[j],__builtin_strlen(members[j])+1);
        if (j < 2) matrix = true;
        else if (j < 6) features = true;
        else cells = true;
    }
    return matrix && features && cells;
}

uint64_t source_stamp_prefix(const OpenSource &s, const char *absolute) noexcept {
    uint64_t current = detail::stamp_seed;
    const char *names[]{s.path,s.index,s.array,s.capture};
    for (const char *name : names) {
        const char separator = 0;
        if (name) current = fingerprint(current,name,__builtin_strlen(name));
        current = fingerprint(current,&separator,1);
    }
    return fingerprint(current,absolute,__builtin_strlen(absolute)+1);
}

bool finish_source_stamp(const OpenSource &s, uint64_t current, uint64_t *generation) noexcept {
    if (s.index && !stamp_file(s.index,&current)) return false;
    const uint64_t selection[]{uint64_t(s.options.format),uint64_t(s.options.grouped_axis),
        s.options.row_axis.id,s.options.column_axis.id,uint64_t(s.options.row_axis.role),
        uint64_t(s.options.column_axis.role)};
    current = fingerprint(current,selection,sizeof(selection));
    *generation = current ? current : detail::stamp_seed;
    return true;
}

bool stamp_resolved_source(const OpenSource &s, char *absolute, const struct stat &identity,
                           uint64_t *generation, bool *refresh = nullptr) noexcept {
    uint64_t current = source_stamp_prefix(s,absolute);
    if (S_ISREG(identity.st_mode)) {
        current = detail::stamp_identity(current,identity);
        char *base = absolute;
        for (char *p = absolute; *p; ++p) if (*p == '/') base = p+1;
        const char *names[]{"matrix.mtx","matrix.mtx.gz","features.tsv","features.tsv.gz",
            "genes.tsv","genes.tsv.gz","barcodes.tsv","barcodes.tsv.gz"};
        for (const char *name : names) {
            if (__builtin_strcmp(name,base)) continue;
            if (base > absolute+1) {
                base[-1] = 0;
                uint64_t companions = current;
                if (stamp_mex(absolute,&companions)) current = companions;
            }
            break;
        }
    } else {
        if (!S_ISDIR(identity.st_mode) || !s.directory_provider ||
            s.directory_provider->format != Format::matrix_market || !stamp_mex(absolute,&current,refresh)) return false;
        if (refresh && s.directory_stamp && s.directory_stamp != detail::stamp_identity(detail::stamp_seed,identity))
            *refresh = true;
    }
    return finish_source_stamp(s,current,generation);
}

bool stamp_source(const OpenSource &s, uint64_t *generation, bool *refresh = nullptr) noexcept {
    char absolute[path_capacity];
    struct stat identity{};
    return realpath(s.path,absolute) && !stat(absolute,&identity) &&
        stamp_resolved_source(s,absolute,identity,generation,refresh);
}

[[maybe_unused]] bool same_cache_source(const OpenSource &s, uint64_t generation, bool *refresh = nullptr) noexcept {
    if (s.zarr_root)
        return generation == cache_source_generation(s) && detail::directory_identity(s.path) == s.zarr_root;
    uint64_t current = 0;
    return stamp_source(s,&current,refresh) && current == generation;
}

uint64_t cache_key(const State &s, const uint64_t *storage_generations = nullptr) noexcept {
    // Keep the existing key for regular files and MEX. Zarr sources include
    // their versioned tree fingerprint in their storage generation.
    const uint64_t policy[]{(s.options.compact_columns ? 3u : 2u)
            | (s.options.compact_row_maps ? 4u : 0u) | (s.options.compact_row_offsets ? 8u : 0u),
        uint64_t(s.options.packing),s.options.allow_fp16_conversion,s.options.tune,
        s.options.slice_rows,s.options.sort_window,s.options.cache_bytes,s.options.adaptive_seed,2};
    uint64_t key = fingerprint(detail::stamp_seed,policy,sizeof(policy));
    if (s.fixed_aliases) {
        // Keep old retained packs readable at their handed-out paths. Their
        // physical source ordinals came from the order probes happened to run.
        const char domain[] = "ordered-source-aliases-1";
        key = fingerprint(key,domain,sizeof(domain));
    }
    for (size_t i = 0; i < s.count; ++i) {
        const uint64_t selection[]{storage_generations ? storage_generations[i] : cache_source_generation(s.sources[i]),
            s.sources[i].options.index_budget_bytes};
        key = fingerprint(key,selection,sizeof(selection));
    }
    return key;
}

Status open_cache_directory(const char *parent, uint64_t key, char *path, char *manifest,
                            char *metadata, int *lock) noexcept {
    char name[64], lock_path[path_capacity];
    snprintf(name,sizeof(name),"autoload.%016llx",static_cast<unsigned long long>(key));
    if (!format_path(path,parent,name) || !format_path(lock_path,path,".writer") ||
        !format_path(manifest,path,"collection.csbundle") || !format_path(metadata,path,"catalog.ceio"))
        return Status::capacity;
    if (mkdir(path,0700) && errno != EEXIST) return Status::io_error;
    const int fd = open(lock_path,O_RDWR|O_CREAT|O_CLOEXEC|O_NOFOLLOW,0600);
    if (fd < 0) return Status::io_error;
    if (flock(fd,LOCK_EX|LOCK_NB)) { close(fd); return Status::not_ready; }
    *lock = fd;
    return Status::ok;
}

[[maybe_unused]] bool within_directory(const char *directory, const char *path) noexcept {
    const size_t n = __builtin_strlen(directory);
    return !__builtin_strncmp(directory,path,n) && (directory[n-1] == '/' || !path[n] || path[n] == '/');
}

Status bind_input_aliases(State &, bool canonical) noexcept;

Status make_directory(State &s) noexcept {
    const char *parent = s.options.cache_directory;
#if CELLERATOR_AUTOLOAD_NATIVE
    if (!parent && !s.options.cache_bytes) {
        // The built-in native reader opens the existing parts in place.
        size_t i = 0;
        for (; i < s.count; ++i) {
            const auto &source = s.sources[i];
            if (source.options.format != Format::native) break;
            const auto *provider = select_provider(s,source);
            if (!provider || provider->open != native_provider().open) break;
        }
        if (i == s.count) return Status::ok;
    }
#endif
    char absolute[path_capacity];
    if (parent) {
        if (mkdir(parent, 0700) && errno != EEXIST) return Status::io_error;
        if (!realpath(parent, absolute)) return Status::io_error;
        parent = absolute;
        bool reusable = true, deferred = false;
        for (size_t i = 0; reusable && i < s.count; ++i) {
            auto &source = s.sources[i];
            char canonical[path_capacity];
            struct stat identity{};
            if (!realpath(source.path,canonical) || stat(canonical,&identity)) { reusable = false; break; }
            if (S_ISDIR(identity.st_mode)) source.directory_provider = select_provider(s,source);
            if (source.directory_provider && source.directory_provider->cached_stamp_covers_refresh)
                source.directory_stamp = detail::stamp_identity(detail::stamp_seed,identity);
#if CELLERATOR_AUTOLOAD_NATIVE
            if (source.directory_provider && source.directory_provider->format == Format::anndata) {
                if (within_directory(canonical,absolute)) {
                    parent = cache_parent();
                    reusable = false;
                    break;
                }
                reusable = s.options.cache_bytes >= 4096 && !source.directory_provider->resolve &&
                    zarr_directory(canonical);
                if (!reusable) break;
                source.zarr_root = detail::stamp_identity(detail::stamp_seed,identity);
                if (!source.zarr_root) source.zarr_root = detail::stamp_seed;
                __builtin_memcpy(source.resolved,canonical,__builtin_strlen(canonical)+1);
                deferred = true;
                continue;
            }
#endif
            reusable = stamp_resolved_source(source,canonical,identity,&source.generation);
        }
        if (reusable && deferred) {
            const auto status = bind_input_aliases(s,true);
            if (status != Status::ok) return status;
        }
        if (reusable && !deferred) {
            const auto status = open_cache_directory(absolute,cache_key(s),s.path,s.manifest,s.metadata,&s.cache_lock);
            if (status != Status::not_ready) return status;
        }
        if (reusable && deferred) {
            auto &cache = s.cache_activation;
            size_t bytes;
            const size_t remaining = s.options.workspace_bytes-s.base_bytes;
            if (remaining >= mib && !__builtin_mul_overflow(s.count,2*sizeof(uint64_t),&bytes) &&
                !__builtin_add_overflow(bytes,sizeof(detail::TreeStamp),&bytes) && bytes <= remaining-mib) {
                try {
                    cache.tree = new detail::TreeStamp;
                    cache.generations = new uint64_t[2*s.count]{};
                } catch (...) { delete cache.tree; cache.tree = nullptr; }
                if (cache.generations) {
                    cache.trees = cache.generations+s.count;
                    __builtin_memcpy(cache.parent,absolute,__builtin_strlen(absolute)+1);
                    s.base_bytes += bytes;
                    cache.pending = true;
                    cache.probes = s.finished;
                }
            }
        }
    }
    if (!format_path(s.path,parent ? parent : cache_parent(),"cellerator-autoload.XXXXXX"))
        return Status::capacity;
    if (!mkdtemp(s.path)) return Status::io_error;
    auto &cache = s.cache_activation;
    __builtin_memcpy(cache.temporary,s.path,__builtin_strlen(s.path)+1);
    struct stat created{};
    if (lstat(s.path,&created) || !S_ISDIR(created.st_mode)) return Status::io_error;
    cache.stage_device = created.st_dev;
    cache.stage_inode = created.st_ino;
    return format_path(s.manifest, s.path, "collection.csbundle") && format_path(s.metadata, s.path, "catalog.ceio")
        ? Status::ok : Status::capacity;
}

[[maybe_unused]] void expose_cache_path(const State &s) noexcept {
    if (s.cache_lock < 0 && s.cache_activation.temporary[0]) s.cache_activation.exposed = true;
}

size_t string_bytes(const char *text) noexcept { return text ? __builtin_strlen(text)+1 : 0; }

bool equal(const char *a, const char *b) noexcept {
    return a == b || (a && b && __builtin_strcmp(a,b) == 0);
}

bool same_options(const OpenSource &a, const OpenSource &b) noexcept {
    return equal(a.capture,b.capture) && equal(a.array,b.array) && equal(a.index,b.index) &&
        a.options.format == b.options.format && a.options.grouped_axis == b.options.grouped_axis &&
        a.options.allow_provisional == b.options.allow_provisional &&
        a.options.index_budget_bytes == b.options.index_budget_bytes &&
        a.options.row_axis.id == b.options.row_axis.id && a.options.column_axis.id == b.options.column_axis.id &&
        a.options.row_axis.role == b.options.row_axis.role && a.options.column_axis.role == b.options.column_axis.role;
}

uint64_t input_alias_hash(const OpenSource &source, const char *path) noexcept {
    uint64_t hash = detail::stamp_seed;
    const char *fields[]{path,source.array,source.capture,source.index};
    for (const char *field : fields)
        hash = field ? fingerprint(hash,field,string_bytes(field)) : fingerprint(hash,"",1);
    const auto &o = source.options;
    const uint64_t selection[]{uint64_t(o.format),uint64_t(o.grouped_axis),o.allow_provisional,
        o.index_budget_bytes,o.row_axis.id,o.column_axis.id,uint64_t(o.row_axis.role),uint64_t(o.column_axis.role)};
    return fingerprint(hash,selection,sizeof(selection));
}

Status bind_input_aliases(State &s, bool canonical) noexcept {
    // Reserve only transient startup bookkeeping. The first occurrence owns
    // its provider and physical pack ordinals before any demand can arrive.
    size_t count = s.count;
    if (canonical) {
        count = 0;
        for (size_t i = 0; i < s.count; ++i)
            count += s.sources[i].zarr_root && s.sources[i].resolved[0] && s.sources[i].alias == SIZE_MAX;
    }
    if (count < 2) return Status::ok;
    if (count > SIZE_MAX/4) return Status::capacity;
    size_t slots = 1;
    while (slots < 2*count) slots *= 2;
    size_t local[64]{};
    if (slots > sizeof(local)/sizeof(*local) && slots > (s.options.workspace_bytes-s.base_bytes)/sizeof(size_t))
        return Status::capacity;
    auto *table = slots <= sizeof(local)/sizeof(*local) ? local : static_cast<size_t *>(calloc(slots,sizeof(size_t)));
    if (!table) return Status::capacity;
    for (size_t i = 0; i < s.count; ++i) {
        auto &source = s.sources[i];
        if (source.alias != SIZE_MAX || (canonical && (!source.zarr_root || !source.resolved[0]))) continue;
        const char *path = canonical ? source.resolved : source.path;
        size_t slot = size_t(input_alias_hash(source,path))&(slots-1);
        while (table[slot]) {
            const size_t owner = table[slot]-1;
            const auto &first = s.sources[owner];
            if (equal(path,canonical ? first.resolved : first.path) && same_options(source,first) &&
                (!canonical || source.directory_provider == first.directory_provider)) {
                source.alias = owner;
                source.info.stage = Stage::complete;
                source.opened_revision = s.revision;
                s.fixed_aliases = true;
                ++s.finished;
                break;
            }
            slot = (slot+1)&(slots-1);
        }
        if (!table[slot]) table[slot] = i+1;
    }
    if (table != local) free(table);
    if (canonical) {
        for (size_t i = 0; i < s.count; ++i) {
            auto &alias = s.sources[i].alias;
            if (alias != SIZE_MAX && s.sources[alias].alias != SIZE_MAX) alias = s.sources[alias].alias;
        }
    }
    return Status::ok;
}

bool native_input(const OpenSource &s) noexcept {
    if (s.options.format == Format::native) return true;
    const size_t n = __builtin_strlen(s.resolved);
    if (n < 5) return false;
    const char *suffix = s.resolved+n-5;
    return suffix[0] == '.' && (suffix[1] == 'c' || suffix[1] == 'C') &&
        (suffix[2] == 's' || suffix[2] == 'S') && (suffix[3] == 'h' || suffix[3] == 'H') &&
        suffix[4] == '5';
}

bool same_selection(const OpenSource &a, const OpenSource &b) noexcept {
    return a.ops.open == b.ops.open && equal(a.resolved,b.resolved) && same_options(a,b);
}

uint64_t extent(MatrixInfo info, Axis axis) noexcept { return axis == Axis::row ? info.rows : info.columns; }
AxisRole role(MatrixInfo info, Axis axis) noexcept { return axis == Axis::row ? info.row_axis.role : info.column_axis.role; }
Axis cell_axis(MatrixInfo info) noexcept { return info.column_axis.role == AxisRole::cells ? Axis::column : Axis::row; }
uint64_t cells(MatrixInfo info) noexcept { return extent(info, cell_axis(info)); }
ScalarType cache_value(const State &s, const OpenSource &item, ScalarType value) noexcept {
    const bool convert = s.options.allow_fp16_conversion && item.ops.format != Format::native;
    return convert && (value == ScalarType::f32 || value == ScalarType::f64) ? ScalarType::f16 : value;
}
[[maybe_unused]] uint64_t features(MatrixInfo info) noexcept { return cell_axis(info) == Axis::row ? info.columns : info.rows; }

bool live(const State &s, Snapshot pin) noexcept {
    return !pin.generation || (pin.generation == s.generation && pin.revision && pin.revision <= s.revision);
}

size_t leader(const State &s, size_t i) noexcept {
    return s.sources[i].alias == SIZE_MAX ? i : s.sources[i].alias;
}

Status usable(const OpenSource &item, Snapshot pin, bool verified) noexcept {
    if (item.info.stage == Stage::failed) return item.info.error;
    if (verified && item.info.stage == Stage::complete && item.info.validation != Validation::source_verified)
        return Status::unsupported;
    if (!item.opened_revision || (pin.revision && item.opened_revision > pin.revision) ||
        (verified && item.info.validation != Validation::source_verified)) return Status::not_ready;
    return Status::ok;
}

void changed(State &s) noexcept { pthread_cond_broadcast(&s.changed); }

void finish(State &s, OpenSource &item, Status status) noexcept {
    if (item.info.stage == Stage::failed || (item.info.stage == Stage::complete && status == Status::ok)) return;
    if (item.info.stage != Stage::complete) ++s.finished;
    item.info.stage = status == Status::ok ? Stage::complete : Stage::failed;
    item.info.error = status;
    if (status != Status::ok) s.identity_status = status;
    ++s.revision;
    changed(s);
}

void refresh(State &s, OpenSource &item) noexcept {
    if (item.reading || !item.owner || item.info.stage == Stage::failed) return;
    Source source = item.source;
    if (item.ops.refresh) {
        const auto status = item.ops.refresh(item.owner, &source);
        if (status == Status::not_ready) return;
        if (status != Status::ok) { finish(s, item, status); return; }
    }
    if (!source.info.generation) return;
    if (!source.prepare && !source.read_next_into && !item.advanced) return;
    if (item.opened_revision && source.info.generation != item.source.info.generation) {
        finish(s, item, Status::stale);
        return;
    }
    item.source = source;
    item.info.matrix = source.info;
    if (!item.opened_revision) {
        item.opened_revision = ++s.revision;
        item.info.stage = Stage::ready;
        item.info.validation = item.verified ? Validation::source_verified : Validation::slice_verified;
        changed(s);
    }
    if (item.verified) item.info.validation = Validation::source_verified;
}

bool sum_bytes(size_t a, size_t b, size_t *out) noexcept { return !__builtin_add_overflow(a,b,out); }

struct Storage {
    unsigned char *base = nullptr;
    size_t extent = 0;
    ~Storage() { free(base); }
    bool provision(size_t n) noexcept {
        if (!n) return true;
        void *out = nullptr;
        if (posix_memalign(&out, 32, n) != 0) return false;
        base = static_cast<unsigned char *>(out);
        extent = n;
        return true;
    }
};

struct Arena {
    unsigned char *base;
    size_t size, cursor = 0;
    bool fit = true;
    void *take(size_t bytes, size_t alignment = alignof(uint64_t)) noexcept {
        if (!bytes) return nullptr;
        const size_t gap = (alignment-cursor%alignment)%alignment;
        if (!fit || cursor > size || gap > size-cursor || bytes > size-cursor-gap) {
            fit = false;
            return nullptr;
        }
        cursor += gap+bytes;
        return base ? base+cursor-bytes : nullptr;
    }
    Buffers buffers(const ReadPlan &p) noexcept {
        return {take(p.value_bytes),take(p.index_bytes),take(p.offset_bytes),
            p.value_bytes,p.index_bytes,p.offset_bytes};
    }
};

Block source_block(MatrixInfo info, Range rows) noexcept {
    return cell_axis(info) == Axis::row ? Block{rows,{0,info.columns}} : Block{{0,info.rows},rows};
}

Status direct_prepare(Source source, Range rows, ReadPlan *plan) noexcept {
    if (!source.prepare) return source.read_next_into ? Status::not_ready : Status::unsupported;
    return source.prepare(source.context, source_block(source.info, rows), plan, nullptr);
}

Status direct_read(Source source, const ReadPlan &plan, Destination dst, MatrixView *view,
                   ReadCounters *counts = nullptr) noexcept {
    if (!source.read_into) return Status::not_ready;
    return source.read_into(source.context, plan, dst, view, counts);
}

enum class Job : uint8_t { none, probe, advance, catalog, identity, bundle, assemble, replay, activate_cache };
struct Work {
    Job job = Job::none;
    size_t index = 0;
    unsigned lane = 0, first = 0, count = 0;
};

#if CELLERATOR_AUTOLOAD_NATIVE
bool needs_assembly(const State &s) noexcept {
    return s.options.tune && !s.invalidated_count && !s.repair_read_only &&
        s.part_count > s.restored_parts && !s.assembly_complete;
}
#endif

bool complete(const State &s) noexcept {
    if (!s.identity_revision || s.runtime.scheduled || s.cache_activation.pending) return false;
#if CELLERATOR_AUTOLOAD_NATIVE
    return s.finished == s.count && !s.assembly.busy && !needs_assembly(s);
#else
    return s.finished == s.count;
#endif
}

#if CELLERATOR_AUTOLOAD_NATIVE
bool cache_foreground(const State &s) noexcept {
    return s.cached_readers || (s.cache_resume_ns && time_ns() < s.cache_resume_ns);
}
#endif

bool foreground_waiting(const State &s) noexcept {
#if CELLERATOR_AUTOLOAD_NATIVE
    if (cache_foreground(s)) return true;
#endif
    for (size_t i = 0; i < s.count; ++i)
        if (s.sources[i].demand) return true;
    return false;
}

#if CELLERATOR_AUTOLOAD_NATIVE
bool assembly_foreground(const State &s) noexcept {
    if (cache_foreground(s)) return true;
    for (size_t i = 0; i < s.count; ++i)
        if (s.sources[i].demand || s.sources[i].reading) return true;
    return false;
}
#endif

bool select_runtime_lanes(State &s) noexcept {
    auto &r = s.runtime;
    r.count = 0;
    bool unfinished = false;
    for (size_t j = 0; j < s.count; ++j) {
        const size_t i = (r.next_source+j)%s.count;
        const auto &item = s.sources[i];
        if (item.alias != SIZE_MAX || item.info.stage == Stage::failed) continue;
        if (!item.opened_revision || (!item.next_row && !item.blocked_spool && cells(item.info.matrix))) return false;
        if (!item.source.prepare || !item.source.read_into) continue;
        const auto rows = cells(item.info.matrix);
        unfinished |= !item.blocked_spool && item.next_row < rows;
        const uint64_t minimum = 3*detail::runtime_window_rows;
        if (rows < minimum) continue;
        if (!item.blocked_spool && item.next_row < minimum) return false;
        if (item.verified && item.next_row >= minimum && r.count < detail::runtime_lanes)
            r.lanes[r.count++].source = i;
    }
    return unfinished && r.count;
}

void consider_runtime_trial(State &s) noexcept {
    auto &r = s.runtime;
    if (r.scheduled || !s.options.tune || !s.options.workers || s.finished == s.count ||
        s.part_count < r.next_part || foreground_waiting(s) || !select_runtime_lanes(s)) return;
    const unsigned knobs = tune_lookahead | (r.count >= 2 ? tune_workers : 0u);
    do {
        if (!r.tuner.next(&r.candidate,nullptr,0,knobs)) return;
        if (r.candidate.knob != tune_workers || r.tuner.schedule().workers < r.count ||
            r.candidate.schedule.workers < r.count) break;
        r.tuner.discard(r.candidate);
    } while (true);
    r.next_source = (r.lanes[r.count-1].source+1)%s.count;
    r.scheduled = true;
    r.started = 0;
    r.wave = 0;
    ++r.trials;
}

Work assign_runtime(State &s, bool foreground) noexcept {
    auto &r = s.runtime;
    if (foreground || r.interrupted || (r.started && r.failed)) return {};
    if (!r.started) {
        if (s.background) return {};
        r.start_wave(time_ns());
        r.window[r.arm] = {uint64_t(r.tuner.pairs())+1,0,0,0,0,0,0,0,TuningCache::cached_source};
    }
    const auto schedule = r.schedule();
    if (s.background >= schedule.workers) return {};
    for (unsigned j = 0; j < r.count; ++j) {
        const unsigned lane = (r.cursor+j)%r.count;
        auto &range = r.lanes[lane];
        auto &item = s.sources[range.source];
        if (range.busy || item.reading || range.next == detail::runtime_chunks) continue;
        const unsigned remaining = detail::runtime_chunks-range.next;
        const unsigned count = remaining < schedule.lookahead ? remaining : schedule.lookahead;
        const Work work{Job::replay,range.source,lane,range.next,count};
        item.reading = range.busy = true;
        range.next += count;
        r.cursor = (lane+1)%r.count;
        ++r.running;
        return work;
    }
    return {};
}

Status bind_identity_axes(State &s) noexcept {
    if (s.identity_status != Status::not_ready) return s.identity_status;
    for (size_t i = 0; i < s.count; ++i) {
        const auto &item = s.sources[leader(s,i)];
        if (item.info.stage == Stage::failed) return item.info.error;
        if (item.cell_axis_status != Status::ok) return item.cell_axis_status;
        if (!item.opened_revision || !item.advanced || !item.catalogued || !s.sources[i].opened_revision)
            return Status::not_ready;
    }
    for (size_t i = 0; i < s.count; ++i) {
        const size_t j = leader(s,i);
        const auto status = s.catalog.bind_cell_source(i,j,cells(s.sources[j].info.matrix));
        if (status != Status::ok) return status;
    }
    return Status::ok;
}

void publish_identity(State &s, Status status) noexcept {
    if (s.identity_status == Status::not_ready) s.identity_status = status;
    s.identity_revision = ++s.revision;
    changed(s);
}

Work assign(State &s) noexcept {
    if (s.stopped) return {};
    consider_runtime_trial(s);
    const bool foreground = foreground_waiting(s);
    if (s.runtime.scheduled) {
        auto work = assign_runtime(s,foreground);
        if (work.job != Job::none || !foreground) return work;
    }
    if (s.background >= s.runtime.schedule().workers) return {};
#if CELLERATOR_AUTOLOAD_NATIVE
    const bool cached = cache_foreground(s);
#endif
    // Prioritize discovery, giving a requested source the next available worker.
    for (unsigned pass = 0; pass < 2; ++pass) {
        for (size_t j = 0; j < s.count; ++j) {
            const size_t i = (s.cursor+j)%s.count;
            auto &item = s.sources[i];
            if (item.info.stage == Stage::pending && (!pass ? item.demand != 0 : true)) {
                item.info.stage = Stage::opening; s.cursor = (i+1)%s.count;
                return {Job::probe,i};
            }
        }
    }
    if (!s.identity_revision && !s.identity_preparing) {
        const auto status = bind_identity_axes(s);
        if (status == Status::ok) {
            s.identity_preparing = true;
            return {Job::identity,0};
        }
        if (status != Status::not_ready) publish_identity(s,status);
    }
    for (size_t j = 0; j < s.count; ++j) {
        const size_t i = (s.cursor+j)%s.count;
        auto &item = s.sources[i];
        if (item.info.stage == Stage::failed || item.info.stage == Stage::complete || !item.owner) continue;
        if (!item.advanced && !item.advancing && item.ops.advance) {
            item.advancing = true; s.cursor = (i+1)%s.count;
            return {Job::advance,i};
        }
#if CELLERATOR_AUTOLOAD_NATIVE
        if (!cached || !item.opened_revision) refresh(s,item);
        if (cached) continue;
#else
        refresh(s,item);
#endif
        if (s.runtime.scheduled && foreground) continue;
        if (item.info.stage == Stage::failed || !item.opened_revision || item.reading || item.demand) continue;
        if (item.alias != SIZE_MAX) { finish(s,item,Status::ok); continue; }
        if (item.advanced && (item.blocked_spool || item.next_row == cells(item.info.matrix)) && item.catalogued) {
            finish(s,item,Status::ok); continue;
        }
        if (item.advanced && !item.blocked_spool && !s.cache_activation.pending &&
            item.next_row < cells(item.info.matrix) && item.source.prepare &&
            (item.next_row == 0 || item.catalogued)) {
            item.reading = true; s.cursor = (i+1)%s.count;
            return {Job::bundle,i,0,0,s.runtime.tuner.schedule().lookahead};
        }
        if (!item.catalogued && item.advanced) {
            item.reading = true; s.cursor = (i+1)%s.count;
            return {Job::catalog,i};
        }
    }
#if CELLERATOR_AUTOLOAD_NATIVE
    auto &cache = s.cache_activation;
    if (cache.pending && !cache.busy && !foreground && cache.probes == s.count) {
        cache.busy = true;
        return {Job::activate_cache,0};
    }
    if (s.finished == s.count && needs_assembly(s) &&
        !s.assembly.busy && !s.runtime.scheduled && !assembly_foreground(s)) {
        s.assembly.busy = true;
        return {Job::assemble,0};
    }
#endif
    return {};
}

void probe(State &s, size_t i) noexcept {
    struct ProbeComplete {
        State &state;
        ~ProbeComplete() noexcept {
            if (!state.cache_activation.generations) return;
            Lock guard(state.lock);
            ++state.cache_activation.probes;
            changed(state);
        }
    } complete{s};
    auto &item = s.sources[i];
    const Provider *provider = item.directory_provider ? item.directory_provider : select_provider(s,item);
    Status result = provider ? Status::ok : Status::unsupported;
    char resolved[path_capacity]{};
    if (provider) {
        if (provider->resolve) result = provider->resolve(item.path,resolved,sizeof(resolved));
        else if (!realpath(item.path,resolved)) {
            const auto bytes = string_bytes(item.path);
            if (bytes > sizeof(resolved)) result = Status::capacity;
            else __builtin_memcpy(resolved,item.path,bytes);
        }
    }
    void *owner = nullptr;
    Source source{};
    if (result == Status::ok) {
        // Finish matching before opening a second copy of the same assembly.
        Lock guard(s.lock);
        item.ops = *provider;
        item.info.format = provider->format;
        __builtin_memcpy(item.resolved,resolved,sizeof(resolved));
        for (size_t p = 0; p < s.count; ++p) {
            if (p == i || !s.sources[p].resolved[0] || s.sources[p].alias != SIZE_MAX) continue;
            if (same_selection(item,s.sources[p])) {
                for (size_t j = 0; j < s.count; ++j)
                    if (s.sources[j].alias == i) s.sources[j].alias = p;
                item.alias = p;
                item.info = s.sources[p].info;
                item.info.stage = Stage::ready;
                item.opened_revision = ++s.revision;
                finish(s,item,Status::ok);
                return;
            }
        }
    }
    if (result == Status::ok) {
        const bool zarr = item.ops.format == Format::anndata && detail::directory_identity(item.resolved);
        const size_t scratch = native_input(item) || zarr || s.read_scratch <= 8*mib ? s.read_scratch : 8*mib;
        const char *path = s.cache_activation.generations ? s.cache_activation.temporary : s.path;
#if CELLERATOR_AUTOLOAD_NATIVE
        if (s.native_session && item.ops.open == native_provider().open &&
            native_manifest_path(item.resolved))
            result = native_session_open(s.native_session,item.resolved,item.options,scratch,item.generation,&owner,&source);
        else
#endif
            result = item.ops.open(item.resolved,item.options,path,scratch,item.generation,&owner,&source);
        if (result == Status::ok && !owner) result = Status::io_error;
        if (result == Status::ok && s.cache_lock >= 0 && !same_cache_source(item,cache_source_generation(item)))
            result = Status::stale;
    }
    Lock guard(s.lock);
    if (s.stopped || result != Status::ok) {
        if (owner) item.ops.close(owner);
        if (!s.stopped) finish(s,item,result);
        return;
    }
    item.owner = owner; item.source = source; item.advanced = !item.ops.advance;
    item.verified = item.advanced;
    item.blocked_spool = !s.part_capacity;
#if CELLERATOR_AUTOLOAD_NATIVE
    item.blocked_spool |= s.repair_read_only;
#endif
    const bool sell = cache_value(s,item,source.info.value) == ScalarType::f16;
    const bool force_sell = sell && s.options.packing == Packing::sliced_ell;
    const auto schedule = TuningSchedule{mib,4*mib,1,1,256,
        force_sell ? TuningLayout::sliced_ell : TuningLayout::csr,
        sell ? s.options.slice_rows : 16u,sell ? s.options.sort_window : 0u};
    (void)item.tuner.start({item.generation,1,tuning_hardware_id(),s.batch_budget,size_t(s.options.cache_bytes),
        s.options.workers ? s.options.workers : 1,2},
        {s.options.tune,!force_sell,0.05,0.10,
         tune_batch | tune_bundle | tune_coalesce |
         (sell && s.options.packing == Packing::automatic ? tune_layout : 0u)},schedule);
    if (s.options.tune) {
        char path[path_capacity];
        TuningRecord record;
        if (tuning_record_path(s,item.generation,path) && load_tuning_record(path,&record) == Status::ok &&
            (sell || record.schedule.layout == TuningLayout::csr))
            (void)item.tuner.restore(record);
    }
    refresh(s,item);
    changed(s);
}

void advance(State &s, OpenSource &item) noexcept {
    const auto status = item.ops.advance(item.owner);
    Lock guard(s.lock);
    item.advancing = false;
    item.advanced = status == Status::ok || status == Status::end;
    item.verified = status == Status::ok;
    if (status == Status::end) item.blocked_spool = true;
    if (!item.advanced && !s.stopped) finish(s,item,status);
    refresh(s,item);
    changed(s);
}

// Only catalog publishers are serialized across this write. Queries can read
// the installed tables, and data-part publishers share the reserved quota.
void persist_catalog(State &s) noexcept {
    {
        Lock guard(s.lock);
        if (s.cache_activation.pending) { s.cache_activation.catalog_dirty = true; return; }
    }
    const uint64_t reservation = s.catalog.serialized_bytes();
    const uint64_t previous = file_bytes(s.metadata);
    {
        Lock guard(s.lock);
        if (s.stopped || !cache_room(s,reservation)) return;
        s.catalog_pending = reservation;
        s.bytes += reservation;
    }
    (void)s.catalog.save(s.metadata,0,reservation,catalog_storage_generation,&s);
    const uint64_t current = file_bytes(s.metadata);
    Lock guard(s.lock);
    s.bytes -= reservation;
    account_file_change(s,previous,current);
    s.catalog_pending = 0;
    changed(s);
}

void inspect_metadata(State &s, size_t index) noexcept {
    auto &item = s.sources[index];
    AxisTable rows, columns;
    const AxisRole row = role(item.source.info,Axis::row), column = role(item.source.info,Axis::column);
    bool row_cached, column_cached;
    {
        Lock guard(s.lock);
        row_cached = s.catalog.source_generation(index,row) == item.generation;
        column_cached = s.catalog.source_generation(index,column) == item.generation;
    }
    const AxisTable *borrowed_rows = nullptr, *borrowed_columns = nullptr;
#if CELLERATOR_AUTOLOAD_NATIVE
    if (s.native_session && item.ops.open == native_provider().open) {
        if (!row_cached) borrowed_rows = native_session_axis(item.owner,Axis::row);
        if (!column_cached) borrowed_columns = native_session_axis(item.owner,Axis::column);
    }
#endif
    const auto left = row_cached || borrowed_rows ? Status::ok :
        rows.load(item.source,Axis::row,item.generation,s.batch_budget/4);
    const auto right = column_cached || borrowed_columns ? Status::ok :
        columns.load(item.source,Axis::column,item.generation,s.batch_budget/4);
    Lock writer(s.catalog_writer);
    bool dirty = false;
    {
        Lock guard(s.lock);
        if (!s.stopped) {
            const uint64_t revision = ++s.revision;
            auto row_status = left, col_status = right;
            const char *capture = item.capture ? item.capture : item.source.capture_id;
            if (!row_cached && left == Status::ok && row != AxisRole::unspecified) {
                row_status = borrowed_rows
                    ? s.catalog.borrow_axis(index,row,capture,*borrowed_rows,item.generation,revision)
                    : s.catalog.publish(index,row,capture,&rows,revision);
                dirty |= row_status == Status::ok;
            }
            if (!column_cached && right == Status::ok && column != AxisRole::unspecified) {
                col_status = borrowed_columns
                    ? s.catalog.borrow_axis(index,column,capture,*borrowed_columns,item.generation,revision)
                    : s.catalog.publish(index,column,capture,&columns,revision);
                dirty |= col_status == Status::ok;
            }
            item.info.catalog_complete = row_status == Status::ok && col_status == Status::ok;
            const auto observed = cell_axis(item.source.info) == Axis::row ? row_status : col_status;
            // Providers can omit labels. Other failures cannot establish the
            // cross-source identity of this axis.
            item.cell_axis_status = observed == Status::unsupported ? Status::ok :
                observed == Status::not_ready ? Status::invalid_data : observed;
            item.metadata_revision = revision;
            changed(s);
        }
    }
    if (dirty && s.part_capacity) persist_catalog(s);
    Lock guard(s.lock);
    item.catalogued = true;
    item.reading = false;
    changed(s);
}

#if CELLERATOR_AUTOLOAD_NATIVE
struct RestoredParts {
    size_t count = 0;
    uint64_t revision = 0, bytes = 0;
    bool published = false, read_only = false;
};

uint64_t part_file_revision(const char *name) noexcept {
    uint64_t revision = 0;
    for (unsigned j = 0; j < 16; ++j) {
        const char ch = name[j];
        const unsigned digit = '0' <= ch && ch <= '9' ? unsigned(ch-'0')
            : 'a' <= ch && ch <= 'f' ? unsigned(ch-'a'+10) : 16;
        if (digit > 15) return 0;
        revision = (revision<<4)+digit;
    }
    return revision;
}

bool repair_path(char *path, const char *directory, uint64_t revision) noexcept {
    char name[32];
    snprintf(name,sizeof(name),"repair.%016llx",static_cast<unsigned long long>(revision));
    return format_path(path,directory,name);
}

// The caller owns the cache writer lock. Until installation, neither these
// descriptors nor their coverage are available to foreground readers.
Status stage_restore_parts(State &s, const char *directory, const char *manifest,
                           const uint64_t *generations, uint64_t minimum_revision,
                           RestoredParts *out) noexcept {
    *out = {.revision=minimum_revision};
    if (!s.part_capacity) return Status::ok;
    size_t count = 0;
    uint64_t revision = minimum_revision;
    const bool present = access(manifest,F_OK) == 0;
    if (present) {
        const auto status = native::read_manifest(manifest,&revision,s.entries,s.part_capacity,&count);
        if (status != Status::ok) return status;
        if (revision < minimum_revision) revision = minimum_revision;
    }
    bool repair = false;
    uint64_t total = 0;
    for (size_t j = 0; j < count; ++j) {
        const auto &entry = s.entries[j];
        const auto &part = entry.part;
        if (part.source >= s.count || part.validation != Validation::source_verified) return Status::stale;
        const uint64_t generation = generations ? generations[part.source] : cache_source_generation(s.sources[part.source]);
        if (part.source_generation != generation) return Status::stale;
        char path[path_capacity];
        if (!format_path(path,directory,entry.path)) return Status::capacity;
        bool bad;
        const auto status = native::detail::check_part_file(path,part,&bad);
        if (!bad && status != Status::ok) return status;
        s.invalidated[j] = bad;
        repair |= bad;
        if (part.revision > revision) revision = part.revision;
    }
    // Superseded parts still belong to previous readers. Charge those bytes
    // and reserve their revisions as well as the current manifest entries.
    DIR *dir = opendir(directory);
    if (!dir) return Status::io_error;
    Status capacity = Status::ok;
    while (const auto *entry = readdir(dir)) {
        const char *name = entry->d_name;
        const bool part = !__builtin_strncmp(name,"part.",5);
        const bool marker = !__builtin_strncmp(name,"repair.",7);
        if (!part && !marker && __builtin_strncmp(name,"catalog.ceio",12) &&
            __builtin_strncmp(name,"collection.csbundle",19) && __builtin_strncmp(name,"tuning.",7)) continue;
        const uint64_t part_revision = part ? part_file_revision(name+5) :
            marker && __builtin_strlen(name) == 23 ? part_file_revision(name+7) : 0;
        struct stat info{};
        if (fstatat(dirfd(dir),name,&info,AT_SYMLINK_NOFOLLOW) != 0 ||
            !S_ISREG(info.st_mode) || info.st_size < 0 || uint64_t(info.st_size) > s.part_budget-total) {
            capacity = Status::capacity;
            break;
        }
        total += uint64_t(info.st_size);
        if (part_revision > revision) revision = part_revision;
        if (marker && part_revision && !info.st_size) {
            for (size_t j = 0; j < count; ++j) {
                if (s.entries[j].part.revision != part_revision) continue;
                s.invalidated[j] = 1;
                repair = true;
                break;
            }
        }
    }
    closedir(dir);
    if (capacity != Status::ok) return capacity;
    size_t active = count;
    const native::ManifestEntry *entries = s.entries;
    if (repair) {
        active = 0;
        for (size_t j = 0; j < count; ++j) {
            const auto &entry = s.entries[j];
            bool keep = true;
            for (size_t k = 0; k < count; ++k)
                if (s.invalidated[k] && s.entries[k].part.source == entry.part.source &&
                    s.entries[k].part.rows.first <= entry.part.rows.first) { keep = false; break; }
            if (keep) s.directory[active++] = entry;
        }
        entries = s.directory;
    }
    // The manifest ensures disjoint ranges. Sum and endpoint agreement proves
    // coverage of the available prefix regardless of the physical order.
    for (size_t i = 0; i < s.count; ++i) {
        uint64_t extent = 0, rows = 0;
        for (size_t j = 0; j < active; ++j) {
            const auto &part = entries[j].part;
            if (part.source != i) continue;
            if (__builtin_add_overflow(rows,part.rows.count,&rows)) return Status::capacity;
            const uint64_t end = part.rows.first+part.rows.count;
            if (end > extent) extent = end;
        }
        if (rows != extent) return Status::invalid_data;
    }
    if (repair) {
        const uint64_t required = native::manifest_file_budget(active);
        bool committed = false;
        if (required && required <= s.part_budget-total && revision < UINT64_MAX) {
            const auto previous = file_bytes(manifest);
            (void)native::write_manifest(manifest,revision+1,entries,active,&committed);
            if (committed) {
                ++revision;
                total = total-previous+file_bytes(manifest,required);
                for (size_t j = 0; j < count; ++j) {
                    if (!s.invalidated[j]) continue;
                    char path[path_capacity];
                    if (repair_path(path,directory,s.entries[j].part.revision)) (void)unlink(path);
                }
            }
        }
        __builtin_memcpy(s.entries,entries,active*sizeof(*entries));
        __builtin_memset(s.invalidated,0,count*sizeof(*s.invalidated));
        *out = {active,revision,total,committed,!committed};
    } else *out = {count,revision,total,present,false};
    return Status::ok;
}

void install_restored_parts(State &s, const RestoredParts &parts, uint64_t visible_revision) noexcept {
    for (size_t j = 0; j < parts.count; ++j) {
        const auto &part = s.entries[j].part;
        auto &source = s.sources[part.source];
        source.next_row += part.rows.count;
        source.info.published_rows = source.next_row;
        s.commits[j] = visible_revision;
    }
    s.part_count = s.restored_parts = parts.count;
    s.revision = visible_revision; s.bytes = parts.bytes; s.published = parts.published;
    s.repair_read_only = parts.read_only;
    if (parts.read_only)
        for (size_t i = 0; i < s.count; ++i) s.sources[i].blocked_spool = true;
}

Status restore_parts(State &s) noexcept {
    if (s.cache_lock < 0 || !s.part_capacity) return Status::ok;
    RestoredParts parts;
    const auto status = stage_restore_parts(s,s.path,s.manifest,nullptr,s.revision,&parts);
    if (status == Status::ok) install_restored_parts(s,parts,parts.revision);
    return status;
}

Status stage_tree_generations(State &s) noexcept {
    auto &cache = s.cache_activation;
    // At most one tree batch per job. Another lane can keep serving labels
    // and source ranges, and a single-worker session can yield between jobs.
    for (unsigned processed = 0; cache.source < s.count && processed < 16; ++processed) {
        const auto i = cache.source;
        const auto &source = s.sources[i];
        if (!source.zarr_root) {
            if (!stamp_source(source,cache.generations+i) || cache.generations[i] != source.generation)
                return Status::stale;
            ++cache.source;
            continue;
        }
        if (!source.resolved[0] || detail::directory_identity(source.path) != source.zarr_root) return Status::stale;
        auto &stamp = cache.trees[i];
        if (!cache.walking) {
            for (size_t j = 0; !stamp && j < i; ++j)
                if (cache.trees[j] && s.sources[j].zarr_root == source.zarr_root &&
                    equal(s.sources[j].resolved,source.resolved)) stamp = cache.trees[j];
            if (!stamp) {
                const auto status = cache.tree->open(source.resolved);
                if (status != Status::ok) return status;
                cache.walking = true;
            }
        }
        if (cache.walking) {
            const auto status = cache.tree->step(&stamp);
            if (status != Status::ok) return status;
            cache.walking = false;
            if (detail::directory_identity(source.path) != source.zarr_root) return Status::stale;
        }
        const char domain[] = "cellerator-local-zarr-tree-1";
        const auto prefix = fingerprint(source_stamp_prefix(source,source.resolved),domain,sizeof(domain));
        if (!finish_source_stamp(source,fingerprint(prefix,&stamp,sizeof(stamp)),cache.generations+i))
            return Status::stale;
        ++cache.source;
        return cache.source == s.count ? Status::ok : Status::not_ready;
    }
    return cache.source == s.count ? Status::ok : Status::not_ready;
}

void restore_tuner(Tuner &tuner, uint64_t generation, TuningRecord record) noexcept {
    auto initial = tuner.record();
    if (!initial.revision) return;
    initial.context.source = generation;
    const TuningOptions options{true,initial.allow_csr,initial.minimum_gain,initial.maximum_latency_growth,initial.knobs};
    if (tuner.start(initial.context,options,initial.schedule) && record.revision)
        (void)tuner.restore(record);
}

void restore_activated_tuners(State &s, const char *path) noexcept {
    if (!s.options.tune) return;
    const auto *generations = s.cache_activation.generations;
    uint64_t key = detail::stamp_seed;
    for (size_t i = 0; i < s.count; ++i) {
        key = fingerprint(key,generations+i,sizeof(*generations));
        if (s.sources[i].alias != SIZE_MAX) continue;
        char name[64], record_path[path_capacity];
        snprintf(name,sizeof(name),"tuning.%016llx.bin",static_cast<unsigned long long>(generations[i]));
        TuningRecord record{};
        if (format_path(record_path,path,name) && load_tuning_record(record_path,&record) != Status::ok) record = {};
        Lock guard(s.lock);
        restore_tuner(s.sources[i].tuner,generations[i],record);
    }
    char record_path[path_capacity];
    TuningRecord record{};
    if (format_path(record_path,path,"schedule.bin") && load_tuning_record(record_path,&record) != Status::ok)
        record = {};
    Lock guard(s.lock);
    restore_tuner(s.runtime.tuner,key ? key : s.generation,record);
}

void activate_cache(State &s) noexcept {
    auto &cache = s.cache_activation;
    auto status = stage_tree_generations(s);
    if (status == Status::not_ready) {
        Lock guard(s.lock);
        cache.busy = false;
        changed(s);
        return;
    }
    char path[path_capacity], manifest[path_capacity], metadata[path_capacity];
    int fd = -1;
    if (status == Status::ok)
        status = open_cache_directory(cache.parent,cache_key(s,cache.generations),path,manifest,metadata,&fd);
    RestoredParts parts;
    bool tried_restore = false;
    if (status == Status::ok) {
        uint64_t revision;
        {
            Lock guard(s.lock);
            revision = s.revision;
            if (s.stopped) status = Status::end;
        }
        if (status == Status::ok) {
            tried_restore = true;
            status = stage_restore_parts(s,path,manifest,cache.generations,revision,&parts);
        }
        if (status == Status::ok && parts.revision < UINT64_MAX) restore_activated_tuners(s,path);
    }
    cache.tree->reset();
    Lock writer(s.catalog_writer);
    bool save_catalog = false;
    {
        Lock guard(s.lock);
        const uint64_t revision = parts.revision > s.revision ? parts.revision : s.revision;
        if (status == Status::ok && !s.stopped && revision < UINT64_MAX) {
            __builtin_memcpy(s.path,path,__builtin_strlen(path)+1);
            __builtin_memcpy(s.manifest,manifest,__builtin_strlen(manifest)+1);
            __builtin_memcpy(s.metadata,metadata,__builtin_strlen(metadata)+1);
            for (size_t i = 0; i < s.count; ++i)
                __atomic_store_n(&s.sources[i].storage_generation,cache.generations[i],__ATOMIC_RELEASE);
            s.cache_lock = fd;
            fd = -1;
            install_restored_parts(s,parts,revision+1);
        } else if (tried_restore && s.part_capacity) {
            // Staging received no published parts while identity was pending.
            // Clear attempted restoration markers before it starts building.
            __builtin_memset(s.invalidated,0,s.part_capacity*sizeof(*s.invalidated));
        }
        cache.pending = cache.busy = false;
        save_catalog = cache.catalog_dirty && s.part_capacity && !s.stopped;
        cache.catalog_dirty = false;
        changed(s);
    }
    if (fd >= 0) close(fd);
    if (save_catalog) persist_catalog(s);
}

native::IndexPacking index_packing(const State &s) noexcept {
    return s.options.compact_columns ? native::IndexPacking::automatic : native::IndexPacking::u32;
}

native::RowPacking row_packing(const State &s) noexcept {
    return {s.options.compact_row_maps,s.options.compact_row_offsets};
}

native::PartLayout native_layout(TuningSchedule schedule) noexcept {
    return schedule.layout == TuningLayout::csr ? native::PartLayout::csr : native::PartLayout::sliced_ell;
}

Status build_payload(const State &s, MatrixView view, native::PartInfo &part, TuningSchedule schedule,
                     Arena arena, void **payload, size_t *used) noexcept {
    part.layout = native_layout(schedule);
    const bool convert = cache_value(s,s.sources[part.source],view.value) != view.value;
    const layout::SlicedEllPackOptions options{schedule.slice_rows,schedule.sort_window,schedule.sort_window != 0,convert};
    native::PackRequirements required;
    auto status = native::pack_requirements(view,part.layout,options,&required,index_packing(s),row_packing(s));
    if (status != Status::ok) return status;
    auto *workspace = arena.take(required.workspace_bytes,32);
    auto *output = arena.take(required.payload_bytes,32);
    if (!arena.fit) return Status::capacity;
    status = native::pack(view,&part,options,workspace,required.workspace_bytes,output,required.payload_bytes,
                          index_packing(s),row_packing(s));
    if (status == Status::ok) { *payload = output; *used = arena.cursor; }
    return status;
}

Status publish(State &s, size_t index, native::PartInfo info, void *payload, size_t memory) noexcept {
    native::ManifestEntry entry{};
    const size_t reservation = native::part_file_budget(info.bytes);
    if (!reservation || memory > s.batch_budget || info.bytes > s.batch_budget-memory ||
        s.batch_budget-memory-info.bytes < 4096)
        return Status::capacity;
    char path[path_capacity];
    uint64_t part_revision;
    {
        Lock guard(s.lock);
        const auto room = part_room(s,reservation);
        if (room != Status::ok) return room;
        if (s.part_count == s.part_capacity || s.revision > UINT64_MAX-3) return Status::capacity;
        part_revision = ++s.revision;
        s.bytes += reservation;
    }
    const int n = snprintf(entry.path,sizeof(entry.path),"part.%016llx.cspack",
                           static_cast<unsigned long long>(part_revision));
    auto status = n > 0 && size_t(n) < sizeof(entry.path) && format_path(path,s.path,entry.path)
        ? native::seal_part(&info,payload,info.bytes,part_revision) : Status::capacity;
    native::detail::Verification verified{};
    const uint64_t write_start = time_ns();
    if (status == Status::ok)
        status = native::detail::write_part(path,info,payload,info.bytes,
            s.verification_capacity ? &verified : nullptr,write_start);
    const uint64_t write_elapsed = time_ns()-write_start;
    if (status != Status::ok) {
        Lock guard(s.lock);
        s.bytes -= reservation;
        return Status::capacity;
    }

    // Only writers wait for the manifest commit. Previously published entries
    // and their files remain readable while an append is being made durable.
    Lock writer(s.manifest_writer);
    const auto actual = file_bytes(path,reservation);
    const auto before = file_bytes(s.manifest);
    uint64_t growth = 0, revision = 0;
    size_t count = 0;
    {
        Lock guard(s.lock);
        s.bytes -= reservation;
        s.bytes += actual;
        count = s.part_count;
        const auto after = uint64_t(native::manifest_file_budget(count+1));
        if (after > before) growth = after-before;
        status = part_room(s,growth);
        if (status == Status::ok) {
            if (count == s.part_capacity || s.revision > UINT64_MAX-2) status = Status::capacity;
            else { s.bytes += growth; revision = ++s.revision; }
        }
    }
    entry.part = info;
    bool visible = false;
    if (revision) (void)native::append_manifest(s.manifest,revision,entry,count,&visible);
    const auto after = file_bytes(s.manifest);
    const bool removed = !visible && unlink(path) == 0;
    Lock guard(s.lock);
    if (revision) {
        s.bytes -= growth;
        account_file_change(s,before,after);
    }
    if (!visible) {
        if (removed) s.bytes -= actual;
        return status == Status::ok ? Status::capacity : status;
    }
    s.entries[count] = entry;
    s.commits[count] = ++s.revision;
    if (s.verification_capacity) s.verification(count+1) = {count+1,verified};
    s.published = true;
    ++s.part_count;
    auto &source = s.sources[index];
    if (write_elapsed && info.bytes) {
        const double rate = double(write_elapsed)/double(info.bytes);
        source.spool_write_ns_per_byte = source.spool_write_ns_per_byte
            ? 0.75*source.spool_write_ns_per_byte+0.25*rate : rate;
    }
    source.next_row += info.rows.count;
    if (source.damaged_row == UINT64_MAX) source.info.published_rows = source.next_row;
    changed(s);
    return Status::ok;
}

size_t layout_sizes(const State &s, MatrixView view, native::PartInfo part, Arena sample, size_t byte_limit,
                    LayoutEstimate (&estimate)[maximum_layout_estimates]) noexcept {
    if (!view.offsets || part.rows.count > UINT32_MAX || part.columns > UINT32_MAX) return 0;
    const size_t rows = size_t(part.rows.count);
    auto *lengths = static_cast<unsigned *>(sample.take(rows*sizeof(unsigned)));
    auto *order = static_cast<unsigned *>(sample.take(rows*sizeof(unsigned)));
    const size_t slice_capacity = (rows+7)/8;
    auto *slices = static_cast<layout::SlicedEllSlice *>(sample.take(slice_capacity*sizeof(layout::SlicedEllSlice)));
    const size_t bytes = scalar_bytes(view.offset);
    if (!sample.fit || !bytes || bytes > sizeof(uint64_t)) return 0;
    const auto *offsets = static_cast<const unsigned char *>(view.offsets);
    uint64_t before = 0;
    for (size_t r = 0; r < rows; ++r) {
        uint64_t end = 0;
        if constexpr (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
            __builtin_memcpy(&end, offsets+(r+1)*bytes, bytes);
        else for (size_t j = 0; j < bytes; ++j) end = end*256+offsets[(r+1)*bytes+j];
        if (end < before || end-before > UINT32_MAX) return 0;
        lengths[r] = unsigned(end-before); before = end;
    }
    uint32_t base = 0, span = part.columns ? uint32_t(part.columns-1) : 0;
    if (s.options.compact_columns && span >= UINT16_MAX &&
        native::measure_columns(view,&base,&span) != Status::ok) return 0;
    return estimate_layouts(lengths,rows,size_t(part.columns),byte_limit,order,rows,slices,slice_capacity,
        estimate,maximum_layout_estimates,s.options.compact_columns && span <= UINT16_MAX,
        s.options.compact_columns && span < UINT16_MAX,s.options.compact_row_maps,s.options.compact_row_offsets);
}

void persist_tuning(State &s, const OpenSource &item, TuningRecord record) noexcept {
    char path[path_capacity];
    if (!record.revision || !tuning_record_path(s,cache_source_generation(item),path)) return;
    uint64_t previous;
    {
        Lock guard(s.lock);
        if (s.stopped || foreground_waiting(s) || !cache_room(s,tuning_record_size)) return;
        previous = file_bytes(path);
        s.bytes += tuning_record_size;
    }
    (void)save_tuning_record(path,record);
    Lock guard(s.lock);
    s.bytes -= tuning_record_size;
    account_file_change(s,previous,file_bytes(path));
}

void measure_bundle_trials(State &s, OpenSource &item, MatrixView view, native::PartInfo part, Arena arena,
                           TuningSchedule schedule) noexcept {
    if (!s.options.tune || part.rows.count < 2) return;
    {
        Lock guard(s.lock);
        if (s.stopped || foreground_waiting(s)) return;
    }
    TuningCandidate candidate{};
    LayoutEstimate estimate[maximum_layout_estimates]{};
    const bool sell = part.value == ScalarType::f16;
    const size_t count = sell ? layout_sizes(s,view,part,arena,arena.size-arena.cursor,estimate) : 0;
    uint64_t cache_reads;
    {
        Lock guard(s.lock);
        if (s.stopped || foreground_waiting(s)) return;
        cache_reads = s.cache_reads;
        constexpr unsigned delivery = tune_batch | tune_bundle | tune_coalesce;
        const unsigned knobs = !sell ? delivery : part.rows.first < 1024 ? tune_layout : tune_layout | delivery;
        if (!item.tuner.next(&candidate,estimate,count,knobs)) return;
        ++s.trials;
    }

    // Delivery controls need enough rows for multiple physical batch cuts.
    // Layout candidates compare the just-published range that screened them.
    if (candidate.knob != tune_layout) {
        const uint64_t end = part.rows.first+part.rows.count;
        const uint64_t length = end < 1024 ? end : 1024;
        part.rows = {end-length,length};
    }
    const bool swapped = (candidate.revision+item.tuner.pairs())%2 != 0;
    const bool convert = cache_value(s,item,view.value) != view.value;
    TuningWindow base, trial;
    auto replay = [&](TuningSchedule selected, TuningWindow *window) noexcept {
        return detail::replay_delivery_window(item.source,part,selected,convert,
            arena.base,arena.size,window,index_packing(s),row_packing(s));
    };
    auto status = swapped ? replay(candidate.schedule,&trial) : replay(schedule,&base);
    if (status == Status::ok) {
        {
            Lock guard(s.lock);
            if (s.stopped || s.cache_reads != cache_reads || foreground_waiting(s)) return;
        }
        status = swapped ? replay(schedule,&base) : replay(candidate.schedule,&trial);
    }

    TuningRecord record{};
    {
        Lock guard(s.lock);
        if (s.stopped || s.cache_reads != cache_reads) return;
        if (status != Status::ok) {
            item.tuner.discard(candidate); ++s.rejected; return;
        }
        const auto spool_cost = [&](size_t bytes) noexcept {
            const double cost = item.spool_write_ns_per_byte*double(bytes);
            return cost >= double(UINT64_MAX) ? UINT64_MAX : uint64_t(cost);
        };
        base.estimated_spool_ns = spool_cost(base.spool_bytes);
        trial.estimated_spool_ns = spool_cost(trial.spool_bytes);
        const auto decision = item.tuner.observe(candidate,base,trial);
        if (decision == TuningDecision::promoted) {
            ++s.promotions;
            record = item.tuner.record();
        } else if (decision != TuningDecision::unchanged && decision != TuningDecision::trial) ++s.rejected;
    }
    persist_tuning(s,item,record);
}

Status build_bundle(State &s, size_t index, Storage &storage) noexcept {
    auto &item = s.sources[index];
    if (!storage.base && !storage.provision(s.batch_budget)) return Status::capacity;
    const auto info = item.source.info;
    TuningSchedule schedule;
    {
        Lock guard(s.lock);
        schedule = item.tuner.schedule();
    }
    const uint64_t target = schedule.coalesce_rows ? schedule.coalesce_rows : 256;
    Range rows{item.next_row,cells(info)-item.next_row};
    if (rows.count > target) rows.count = target;
    for (; rows.count; rows.count = rows.count > 1 ? rows.count/2 : 0) {
        CellSparsePlan plan;
        auto status = prepare_cell_sparse(item.source,rows,&plan);
        if (status != Status::ok) return status;
        Arena arena{storage.base,storage.extent};
        const Buffers input = arena.buffers(plan.input);
        const Buffers output = plan.copy ? arena.buffers(plan.output) : input;
        if (!arena.fit || arena.cursor > arena.size/2 || (rows.count > 1 && arena.cursor > schedule.batch_bytes))
            continue;
        MatrixView view{};
        status = read_cell_sparse(item.source,plan,{input},output,&view);
        if (status != Status::ok) return status;
        if (view.validation != Validation::source_verified) return Status::not_ready;
        native::PartInfo part{index,cache_source_generation(item),0,rows,features(info),
            cell_axis(info) == Axis::row ? info.row_axis.id : info.column_axis.id,
            cell_axis(info) == Axis::row ? info.column_axis.id : info.row_axis.id,
            view.entries,view.validation};
        void *payload = nullptr;
        size_t used = 0;
        auto selected = schedule;
        if (schedule.layout == TuningLayout::sliced_ell && !rows.first && rows.count <= 256 &&
            s.options.tune && s.options.adaptive_seed &&
            s.options.packing == Packing::automatic && s.options.slice_rows == 16 &&
            !s.options.sort_window && !schedule.sort_window) {
            LayoutEstimate estimates[maximum_layout_estimates]{};
            const auto count = layout_sizes(s,view,part,arena,SIZE_MAX,estimates);
            selected.sort_window = compact_sell_seed(schedule,estimates,count);
        }
        status = build_payload(s,view,part,selected,arena,&payload,&used);
        if (status == Status::capacity && selected.layout == TuningLayout::sliced_ell &&
            s.options.packing == Packing::automatic) {
            auto fallback = schedule;
            fallback.layout = TuningLayout::csr;
            status = build_payload(s,view,part,fallback,arena,&payload,&used);
        }
        if (status == Status::value_out_of_range && rows.count > 1) continue;
        if (status == Status::capacity || (status == Status::ok && rows.count > 1 && part.bytes > schedule.bundle_bytes))
            continue;
        if (status != Status::ok) return status;
        status = publish(s,index,part,payload,used);
        if (status == Status::ok && part.layout == native_layout(selected)) {
            if (selected.sort_window != schedule.sort_window) {
                TuningRecord record{};
                {
                    Lock guard(s.lock);
                    if (item.tuner.seed_sorted(selected.sort_window)) {
                        item.seed_sort_window = selected.sort_window;
                        record = item.tuner.record();
                    }
                }
                persist_tuning(s,item,record);
            }
            measure_bundle_trials(s,item,view,part,arena,selected);
        }
        return status;
    }
    return Status::capacity;
}

struct AssemblyTrial {
    native::ManifestEntry original[2]{}, replacement{};
    native::detail::Verification verified{};
    char path[path_capacity]{};
    uint64_t reserved = 0;
    bool interrupted = false;
};

uint64_t time_bundle_read(const char *path, const native::PartInfo &expected, Arena arena) noexcept {
    const uint64_t start = time_ns();
    auto *bytes = arena.take(expected.bytes,native::part_alignment);
    native::PartInfo info;
    if (!arena.fit || native::read_part(path,&info,bytes,expected.bytes) != Status::ok ||
        !native::detail::same_part(info,expected)) return 0;
    ReadPlan plan;
    const MatrixInfo matrix{info.rows.count,info.columns,info.source_generation,{}, {},Layout::csr,
        info.value,ScalarType::u32,ScalarType::u64,info.entries,true};
    if (io::plan_block(matrix,{{0,info.rows.count},{0,info.columns}},info.entries,&plan) != Status::ok)
        return 0;
    const auto output = arena.buffers(plan);
    MatrixView view;
    if (!arena.fit || native::read_rows(info,bytes,info.bytes,info.rows,output,&view) != Status::ok) return 0;
    const uint64_t elapsed = time_ns()-start;
    return elapsed ? elapsed : 1;
}

bool trial_assembly(State &s, Arena arena, const detail::BundleRepackPlan &plan,
                    AssemblyTrial &trial) noexcept {
    uint64_t expected_reuses = 3, cache_reads;
    {
        Lock guard(s.lock);
        if (s.stopped) return false;
        if (assembly_foreground(s)) { trial.interrupted = true; return false; }
        cache_reads = s.cache_reads;
        if (s.sources[plan.part.source].completion_cells >= plan.part.rows.count) expected_reuses = 8;
    }
    const uint64_t build_start = time_ns();
    MatrixView view;
    if (detail::read_bundle_repack(s.path,trial.original,2,plan,arena.base,arena.size,&view) != Status::ok)
        return false;
    arena.cursor = plan.staging_offset;
    auto packing = s.sources[plan.part.source].tuner.schedule();
    packing.layout = TuningLayout::sliced_ell;
    if (!packing.slice_rows) packing.slice_rows = s.options.slice_rows;
    const auto combined_window = (plan.part.rows.count+packing.slice_rows-1)/packing.slice_rows*packing.slice_rows;
    if (combined_window > UINT32_MAX) return false;
    if (packing.sort_window < combined_window) packing.sort_window = unsigned(combined_window);
    auto part = plan.part;
    size_t used = 0;
    void *payload = nullptr;
    if (build_payload(s,view,part,packing,arena,&payload,&used) != Status::ok ||
        part.bytes >= plan.input_payload_bytes || used > arena.size || part.bytes > arena.size-used ||
        arena.size-used-part.bytes < 4096) return false;
    const size_t reservation = native::part_file_budget(part.bytes);
    uint64_t revision;
    {
        Lock guard(s.lock);
        trial.interrupted = s.cache_reads != cache_reads || assembly_foreground(s);
        const auto manifest_bytes = native::manifest_file_budget(s.assembly.original);
        size_t required;
        if (s.stopped || trial.interrupted || s.part_count+s.assembly.pending == s.part_capacity ||
            s.revision > UINT64_MAX-2 || !reservation || !sum_bytes(reservation,manifest_bytes,&required) ||
            !cache_room(s,required)) return false;
        revision = ++s.revision;
        const int n = snprintf(trial.replacement.path,sizeof(trial.replacement.path),"part.%016llx.cspack",
                               static_cast<unsigned long long>(revision));
        if (n <= 0 || size_t(n) >= sizeof(trial.replacement.path) ||
            !format_path(trial.path,s.path,trial.replacement.path)) return false;
        s.bytes += reservation;
        trial.reserved = reservation;
    }
    auto status = native::seal_part(&part,payload,part.bytes,revision);
    if (status == Status::ok)
        status = native::detail::write_part(trial.path,part,payload,part.bytes,
            s.verification_capacity ? &trial.verified : nullptr,time_ns());
    const uint64_t build_ns = time_ns()-build_start;
    if (status == Status::ok) {
        arena.cursor = 0;
        uint64_t old_ns[3]{}, new_ns[3]{};
        bool guarded = true;
        unsigned wins = 0, samples = 0;
        for (unsigned i = 0; i < 3; ++i) {
            {
                Lock guard(s.lock);
                trial.interrupted = s.cache_reads != cache_reads || assembly_foreground(s);
                if (s.stopped || trial.interrupted) break;
            }
            auto old = [&]() noexcept {
                const auto started = time_ns();
                return detail::read_bundle_repack(s.path,trial.original,2,plan,arena.base,arena.size,&view)
                    == Status::ok ? time_ns()-started : uint64_t(0);
            };
            const uint64_t a = i%2 ? old() : time_bundle_read(trial.path,part,arena);
            const uint64_t b = i%2 ? time_bundle_read(trial.path,part,arena) : old();
            const uint64_t base = i%2 ? a : b, candidate = i%2 ? b : a;
            if (!base || !candidate) break;
            old_ns[samples] = base; new_ns[samples++] = candidate;
            wins += double(candidate) <= 0.95*double(base);
            guarded = guarded && double(candidate) <= 1.10*double(base);
        }
        const auto middle = [](const uint64_t (&v)[3]) noexcept {
            const auto lo = v[0] < v[1] ? v[0] : v[1];
            const auto hi = v[0] < v[1] ? v[1] : v[0];
            return v[2] < lo ? lo : v[2] > hi ? hi : v[2];
        };
        {
            Lock guard(s.lock);
            trial.interrupted |= s.cache_reads != cache_reads || assembly_foreground(s);
        }
        if (!trial.interrupted && samples == 3 && wins >= 2 && guarded &&
            worth_repacking(build_ns,middle(old_ns),middle(new_ns),expected_reuses)) {
            trial.replacement.part = part;
            return true;
        }
    }
    native::PartInfo visible;
    const bool created = status == Status::ok || (status == Status::io_error &&
        native::read_part_info(trial.path,&visible) == Status::ok && native::detail::same_part(part,visible));
    const auto retained = created && unlink(trial.path) != 0 ? file_bytes(trial.path) : 0;
    Lock guard(s.lock);
    s.bytes -= trial.reserved;
    s.bytes += retained;
    return false;
}

void discard_assembly(State &s) noexcept {
    auto &a = s.assembly;
    for (size_t j = 0; j < a.pending; ++j) {
        char path[path_capacity];
        if (!format_path(path,s.path,s.entries[s.part_count+j].path)) continue;
        const auto bytes = file_bytes(path);
        if (unlink(path) == 0) s.bytes -= bytes;
    }
    a.pending = 0;
}

Status publish_assembly(State &s, Arena arena) noexcept {
    auto &a = s.assembly;
    if (!a.pending && a.ordered) return Status::ok;
    auto *order = static_cast<size_t *>(arena.take(a.original*sizeof(size_t)));
    if (!arena.fit) return Status::capacity;
    size_t count = 0;
    for (size_t j = 0; j < a.original; ++j)
        if (a.order[j] != SIZE_MAX) order[count++] = a.order[j];
    detail::sort_manifest_indices(s.entries,order,count,false);
    bool changed_order = a.pending != 0;
    for (size_t j = 0; j < count; ++j) {
        s.directory[j] = s.entries[order[j]];
        changed_order |= order[j] != j;
    }
    if (!changed_order) { a.ordered = true; return Status::ok; }
    const uint64_t previous = file_bytes(s.manifest);
    uint64_t revision;
    {
        Lock guard(s.lock);
        if (s.stopped) return Status::end;
        if (assembly_foreground(s)) return Status::not_ready;
        if (s.revision > UINT64_MAX-2 || !cache_room(s,native::manifest_file_budget(count))) return Status::capacity;
        revision = ++s.revision;
    }
    bool published = false;
    (void)native::write_manifest(s.manifest,revision,s.directory,count,&published);
    Lock guard(s.lock);
    account_file_change(s,previous,file_bytes(s.manifest));
    if (!published) return Status::io_error;
    const uint64_t commit = s.revision < UINT64_MAX ? ++s.revision : s.revision;
    s.promotions += a.pending;
    for (size_t j = 0; j < a.pending; ++j) s.commits[s.part_count++] = commit;
    a.pending = 0;
    a.ordered = true;
    return Status::ok;
}
#endif

void assemble(State &s, Storage &storage) noexcept {
#if CELLERATOR_AUTOLOAD_NATIVE
    auto &a = s.assembly;
    if (!a.original) {
        a.original = s.part_count;
        for (size_t j = 0; j < a.original; ++j) a.order[j] = j;
        detail::sort_manifest_indices(s.entries,a.order,a.original,true);
    }
    const bool ready = storage.base || storage.provision(s.batch_budget);
    Arena arena{storage.base,storage.extent};
    AssemblyTrial trial;
    detail::BundleRepackPlan plan;
    const size_t batch = (a.original+15)/16;
    bool room;
    {
        Lock guard(s.lock);
        room = !s.stopped && ready && s.part_count+a.pending < s.part_capacity &&
            cache_room(s,native::manifest_file_budget(a.original)+4096);
    }
    size_t selected = SIZE_MAX;
    while (room && a.pending < batch && a.cursor+1 < a.original) {
        const size_t j = a.cursor++;
        const auto &first = s.entries[a.order[j]], &second = s.entries[a.order[j+1]];
        const size_t source = size_t(first.part.source);
        if (first.part.layout != native::PartLayout::sliced_ell ||
            second.part.layout != native::PartLayout::sliced_ell || source >= s.count ||
            (a.failed_source == source && a.failures >= 3)) continue;
        trial.original[0] = first; trial.original[1] = second;
        if (detail::plan_bundle_repack(trial.original,2,UINT64_MAX,&plan) == Status::ok &&
            plan.part.validation == Validation::source_verified && plan.workspace_bytes <= arena.size) {
            selected = j;
            ++a.cursor;
            break;
        }
    }
    if (selected != SIZE_MAX) {
        const bool replace = trial_assembly(s,arena,plan,trial);
        Lock guard(s.lock);
        s.trials += !trial.interrupted;
        if (trial.interrupted) a.cursor = selected;
        else if (replace) {
            s.bytes -= trial.reserved;
            s.bytes += file_bytes(trial.path,trial.reserved);
            const size_t at = s.part_count+a.pending++;
            s.entries[at] = trial.replacement;
            if (s.verification_capacity) s.verification(at+1) = {at+1,trial.verified};
            a.order[selected] = at;
            a.order[selected+1] = SIZE_MAX;
            a.failures = 0;
        } else {
            ++s.rejected;
            if (!assembly_foreground(s)) {
                if (a.failed_source != plan.part.source) a.failures = 0;
                a.failed_source = plan.part.source;
                ++a.failures;
            }
        }
    }
    // Rewrite the directory in batches. Each trial owns one disjoint pair
    // and old part events stay visible through their snapshot revisions.
    const bool done = !room || a.cursor+1 >= a.original;
    const auto status = !ready ? Status::capacity :
        done || a.pending >= batch ? publish_assembly(s,arena) : Status::ok;
    const bool failed = status != Status::ok && status != Status::not_ready;
    Lock guard(s.lock);
    if (failed && !s.stopped) s.rejected += a.pending;
    if (failed || s.stopped) discard_assembly(s);
    a.busy = false;
    s.assembly_complete = (done && status != Status::not_ready) || failed || s.stopped;
#else
    (void)storage;
    Lock guard(s.lock);
    s.assembly_complete = true;
#endif
    changed(s);
}

void run_replay(State &s, Work work, Storage &storage) noexcept {
    auto &r = s.runtime;
    auto &item = s.sources[work.index];
    Status status = storage.base || storage.provision(s.batch_budget) ? Status::ok : Status::capacity;
    uint64_t availability[detail::runtime_chunks]{}, entries = 0;
    unsigned delivered = 0;
    const uint64_t first = r.tuner.pairs()*detail::runtime_window_rows;
    for (unsigned j = 0; status == Status::ok && j < work.count; ++j) {
        {
            Lock guard(s.lock);
            if (s.stopped) { status = Status::end; break; }
            if (r.interrupted || foreground_waiting(s)) break;
        }
        const Range rows{first+(work.first+j)*detail::runtime_chunk_rows,detail::runtime_chunk_rows};
        CellSparsePlan plan;
        status = prepare_cell_sparse(item.source,rows,&plan);
        if (status != Status::ok) break;
        Arena arena{storage.base,storage.extent};
        const auto input = arena.buffers(plan.input);
        const auto output = plan.copy ? arena.buffers(plan.output) : input;
        if (!arena.fit) { status = Status::capacity; break; }
        MatrixView view;
        status = read_cell_sparse(item.source,plan,{input},output,&view);
        if (status != Status::ok) break;
        entries += view.entries;
        availability[delivered++] = time_ns()-r.started;
    }

    TuningRecord record{};
    {
        Lock guard(s.lock);
        item.reading = r.lanes[work.lane].busy = false;
        --r.running;
        if (r.interrupted) {
            if (!r.running) { r.started = 0; r.interrupted = false; }
            changed(s);
            return;
        }
        if (status == Status::ok) r.lanes[work.lane].next -= work.count-delivered;
        r.failed |= status != Status::ok;
        auto &window = r.window[r.arm];
        for (unsigned j = 0; j < delivered; ++j) r.availability[r.delivered++] = availability[j];
        window.entries += entries;
        window.cells += delivered*detail::runtime_chunk_rows;
        const size_t managed = managed_bytes(s);
        if (window.host_bytes < managed) window.host_bytes = managed;
        const bool finished = !r.running && (r.failed || r.delivered == r.count*detail::runtime_chunks);
        if (finished) {
            window.elapsed_ns = time_ns()-r.started;
            window.foreground_p95_ns = r.delivered ? r.availability_p95() : 0;
            r.started = 0;
            if (r.failed || r.wave++ == 1) {
                if (!r.failed) ++r.pairs;
                auto result = TuningDecision::incomparable;
                if (!r.failed && r.foreground_growth <= 1.10)
                    result = r.tuner.observe(r.candidate,r.window[0],r.window[1]);
                if (result != TuningDecision::trial) {
                    if (result == TuningDecision::promoted) {
                        ++r.promotions;
                        record = r.tuner.record();
                    } else {
                        r.tuner.discard(r.candidate);
                        ++r.rejected;
                    }
                    r.scheduled = false;
                    r.next_part = s.part_count+4;
                }
                r.wave = 0;
            }
        }
        changed(s);
    }
    char path[path_capacity];
    if (record.revision && runtime_record_path(s,path)) (void)save_tuning_record(path,record);
}

void execute(State &s, Work work, Storage &storage) noexcept {
    switch (work.job) {
    case Job::probe: probe(s,work.index); break;
    case Job::advance: advance(s,s.sources[work.index]); break;
    case Job::catalog: inspect_metadata(s,work.index); break;
    case Job::identity: {
        const auto status = s.catalog.prepare_cell_ids();
        Lock guard(s.lock);
        publish_identity(s,status);
        break;
    }
    case Job::bundle: {
#if CELLERATOR_AUTOLOAD_NATIVE
        Status status = Status::ok;
        const auto &bundled = s.sources[work.index];
        for (unsigned j = 0; j < work.count; ++j) {
            {
                Lock guard(s.lock);
                if (s.stopped || bundled.demand || cache_foreground(s)) break;
            }
            status = build_bundle(s,work.index,storage);
            if (status != Status::ok || j+1 == work.count) break;
            Lock guard(s.lock);
            if (s.stopped || bundled.next_row == cells(bundled.info.matrix) || !bundled.catalogued ||
                foreground_waiting(s)) break;
        }
#else
        (void)storage;
        const auto status = Status::unsupported;
#endif
        Lock guard(s.lock);
        auto &item = s.sources[work.index];
        item.reading = false;
        if (status == Status::value_out_of_range) {
            item.info.packing_error = status;
            item.packing_error_revision = ++s.revision;
        }
        if (status == Status::stale || status == Status::io_error || status == Status::invalid_data)
            finish(s,item,status);
        if (status != Status::ok) item.blocked_spool = true;
        changed(s);
        break;
    }
    case Job::assemble: assemble(s,storage); break;
    case Job::replay: run_replay(s,work,storage); break;
    case Job::activate_cache:
#if CELLERATOR_AUTOLOAD_NATIVE
        activate_cache(s);
#endif
        break;
    case Job::none: break;
    }
}

bool run_one(State &s, Storage &storage, bool wait) noexcept {
    Work work;
    {
        Lock guard(s.lock);
        for (;;) {
            work = assign(s);
            if (work.job != Job::none) break;
            if (!wait || s.stopped || complete(s)) return false;
#if CELLERATOR_AUTOLOAD_NATIVE
            if (!s.cached_readers && s.cache_resume_ns) {
                const uint64_t now = time_ns();
                if (now < s.cache_resume_ns) {
                    const Wait gap((s.cache_resume_ns-now+999999)/1000000);
                    (void)gap.once(s);
                } else s.cache_resume_ns = 0;
                continue;
            }
#endif
            (void)pthread_cond_wait(&s.changed,&s.lock);
        }
        ++s.active;
        ++s.background;
        s.working += s.batch_budget;
        const size_t managed = managed_bytes(s);
        if (managed > s.peak) s.peak = managed;
    }
    execute(s,work,storage);
    {
        Lock guard(s.lock);
        const size_t managed = managed_bytes(s);
        if (managed > s.peak) s.peak = managed;
        --s.active;
        --s.background;
        s.working -= s.batch_budget;
        changed(s);
    }
    return true;
}

void run_worker(void *arg) noexcept {
    auto &s = *static_cast<State *>(arg);
    {
        Storage storage;
        while (run_one(s,storage,true)) {}
    }
    Lock guard(s.lock);
    --s.loops;
    changed(s);
}

void *pthread_worker(void *arg) noexcept { run_worker(arg); return nullptr; }

void remove_staging(const CacheActivation &cache) noexcept {
    if (cache.exposed || !cache.temporary[0]) return;
    const int fd = open(cache.temporary,O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);
    if (fd < 0) return;
    struct stat current{};
    if (fstat(fd,&current) || current.st_dev != cache.stage_device || current.st_ino != cache.stage_inode) {
        close(fd);
        return;
    }
    DIR *dir = fdopendir(fd);
    if (!dir) { close(fd); return; }
    while (const auto *entry = readdir(dir)) {
        const char *name = entry->d_name;
        if (name[0] == '.' && (!name[1] || (name[1] == '.' && !name[2]))) continue;
        // Providers create flat cache artifacts. Never traverse a symlink or
        // an unexpected subdirectory during private staging cleanup.
        (void)unlinkat(fd,name,0);
    }
    closedir(dir);
    if (!lstat(cache.temporary,&current) && current.st_dev == cache.stage_device && current.st_ino == cache.stage_inode)
        (void)rmdir(cache.temporary);
}

void release(State *s) noexcept {
    if (!s) return;
    for (size_t i = 0; i < s->count; ++i) {
        auto &source = s->sources[i];
        if (source.owner) source.ops.close(source.owner);
        free(source.path);
    }
#if CELLERATOR_AUTOLOAD_NATIVE
    discard_assembly(*s);
    close_native_session(s->native_session);
    delete[] s->assembly.order;
    free(s->entries);
    delete[] s->commits;
    delete[] s->invalidated;
    delete[] s->verifications;
    pthread_mutex_destroy(&s->manifest_writer);
#endif
    delete[] s->sources;
    delete[] s->providers;
    free(s->manual_storage);
    if (s->cache_lock >= 0) close(s->cache_lock);
    delete s->cache_activation.tree;
    delete[] s->cache_activation.generations;
    remove_staging(s->cache_activation);
    pthread_cond_destroy(&s->changed);
    pthread_mutex_destroy(&s->catalog_writer);
    pthread_mutex_destroy(&s->lock);
    delete s;
}

} // namespace

Dataset::~Dataset() noexcept { close(); }

Status Dataset::open(const Input *inputs, size_t count, Options options) noexcept {
    if (state_ || !inputs || !count || !options.providers || !options.provider_count ||
        options.workers > max_workers || !options.workspace_bytes || (options.submit && !options.workers) ||
        !options.slice_rows || (options.sort_window && options.sort_window < options.slice_rows))
        return Status::invalid_argument;
    if (count > options.workspace_bytes/sizeof(OpenSource) ||
        options.provider_count > options.workspace_bytes/sizeof(Provider)) return Status::capacity;
    for (size_t i = 0; i < options.provider_count; ++i) {
        const auto &p = options.providers[i];
        if (!p.matches || !p.open || !p.close) return Status::invalid_argument;
    }
    // Resolve the working directory once, before any native work is queued.
    // A caller can change it while a provider is still waiting to open.
    char cwd[path_capacity]{}, cache_path[path_capacity];
    const auto anchor = [&cwd](const char *&path, char *absolute) noexcept {
        if (!path || !*path || *path == '/') return Status::ok;
        if (!cwd[0] && !getcwd(cwd,sizeof(cwd))) return Status::io_error;
        if (!format_path(absolute,cwd,path)) return Status::capacity;
        path = absolute;
        return Status::ok;
    };
    auto status = anchor(options.cache_directory,cache_path);
    if (status != Status::ok) return status;
    State *s = nullptr;
    try {
        s = new State;
        s->providers = new Provider[options.provider_count]{};
        s->sources = new OpenSource[count]{};
    } catch (...) { release(s); return Status::capacity; }
    s->options = options;
    const uint64_t index_budget = options.cache_bytes/4;
    s->part_budget = options.cache_bytes-index_budget;
    s->generation = next_session();
    s->count = count;
    s->base_bytes = sizeof(State)+count*sizeof(OpenSource)+options.provider_count*sizeof(Provider);
    if (s->base_bytes > options.workspace_bytes) { release(s); return Status::capacity; }
    __builtin_memcpy(s->providers,options.providers,options.provider_count*sizeof(Provider));
    s->options.providers = s->providers;
    for (size_t i = 0; i < count; ++i) {
        const auto &input = inputs[i];
        auto &source = s->sources[i];
        if (!input.path || !*input.path) { release(s); return Status::invalid_argument; }
        const char *names[]{input.path,input.options.array,input.options.index_path,input.capture};
        char path[path_capacity], index[path_capacity];
        status = anchor(names[0],path);
        if (status == Status::ok) status = anchor(names[2],index);
        if (status != Status::ok) { release(s); return status; }
        char **owned[]{&source.path,&source.array,&source.index,&source.capture};
        size_t used = 0;
        for (const char *name : names) {
            if (!sum_bytes(used,string_bytes(name),&used)) { release(s); return Status::capacity; }
        }
        if (used > options.workspace_bytes-s->base_bytes) { release(s); return Status::capacity; }
        auto *memory = static_cast<char *>(malloc(used));
        if (!memory) { release(s); return Status::capacity; }
        s->base_bytes += used;
        for (unsigned j = 0; j < 4; ++j) {
            const size_t bytes = string_bytes(names[j]);
            if (!bytes) continue;
            *owned[j] = memory;
            __builtin_memcpy(memory,names[j],bytes);
            memory += bytes;
        }
        source.options = input.options;
        const uint64_t per_source = index_budget/count;
        if (source.options.index_budget_bytes > per_source) source.options.index_budget_bytes = per_source;
        source.options.array = source.array; source.options.index_path = source.index;
        source.generation = s->generation+i+1;
    }
    if (options.workspace_bytes-s->base_bytes < mib) { release(s); return Status::capacity; }
    if ((status = bind_input_aliases(*s,false)) != Status::ok) { release(s); return status; }
    if ((status = make_directory(*s)) != Status::ok) { release(s); return status; }
    const size_t budget = options.workspace_bytes-s->base_bytes;
    if (budget < mib) { release(s); return Status::capacity; }
    const unsigned parallel = options.workers ? options.workers : 1;
    s->read_scratch = budget/(4*count);
    s->base_bytes += s->read_scratch*count;
    s->batch_budget = budget/(2*parallel);
#if CELLERATOR_AUTOLOAD_NATIVE
    for (size_t j = 0; j < options.provider_count; ++j) {
        const auto &native = options.providers[j];
        if (native.open != native_provider().open) continue;
        size_t manifests = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto &source = s->sources[i];
            // The collection API already resolved a native selection. Packs
            // and standalone archives have no array selector.
            if (source.options.format == Format::native && source.options.array) {
                ++manifests;
                continue;
            }
            if (!native.matches(source.path,source.options)) continue;
            char resolved[path_capacity];
            if (native.resolve(source.path,resolved,sizeof(resolved)) == Status::ok &&
                native_manifest_path(resolved)) ++manifests;
        }
        if (manifests) {
            s->native_reserved = s->read_scratch*manifests;
            status = open_native_session(&s->native_session,manifests,s->native_reserved);
            if (status != Status::ok) { release(s); return status; }
        }
        break;
    }
    const size_t directory_cost = 2*sizeof(native::ManifestEntry)+2*sizeof(uint64_t)+
        (options.tune ? sizeof(size_t) : 0);
    size_t capacity = budget/(8*directory_cost);
    if (capacity > options.cache_bytes/4096) capacity = size_t(options.cache_bytes/4096);
    if (capacity > 65536) capacity = 65536;
    if (capacity) {
        // Use the rest of the directory budget without shrinking the number
        // of entries that can be restored or the workers' scratch allocations.
        const size_t spare = budget/8-capacity*directory_cost;
        const size_t available = spare/sizeof(VerifiedPart);
        const size_t stamps = available < capacity ? available : capacity;
        // Entries and the rewrite directory are filled before their counts
        // become visible. Reserving them does not touch unused capacity.
        static_assert(__is_trivially_copyable(native::ManifestEntry));
        s->entries = static_cast<native::ManifestEntry *>(malloc(2*capacity*sizeof(*s->entries)));
        if (!s->entries) { release(s); return Status::capacity; }
        s->directory = s->entries+capacity;
        try {
            s->commits = new uint64_t[capacity]{};
            s->invalidated = new uint64_t[capacity]{};
            if (stamps) s->verifications = new VerifiedPart[stamps]{};
            if (options.tune) s->assembly.order = new size_t[capacity];
        } catch (...) { release(s); return Status::capacity; }
        s->part_capacity = capacity;
        s->verification_capacity = stamps;
        s->base_bytes += capacity*directory_cost+stamps*sizeof(VerifiedPart);
    }
#endif
    s->peak = managed_bytes(*s);
#if CELLERATOR_AUTOLOAD_NATIVE
    if (!s->part_capacity) s->cache_activation.pending = false;
    if ((status = restore_parts(*s)) != Status::ok) {
        // A corrupt or over-budget old cache is left recoverable. This session
        // owns a fresh build directory and starts with direct source reads.
        ::close(s->cache_lock); s->cache_lock = -1;
        s->options.cache_directory = nullptr;
        if ((status = make_directory(*s)) != Status::ok) { release(s); return status; }
    }
#endif
    // Cache-directory setup is complete. Paths used by workers are owned.
    s->options.cache_directory = nullptr;
    TuningSchedule initial{};
    initial.workers = options.tune && parallel > 2 ? 2 : parallel;
    uint64_t source_key = 14695981039346656037ull;
    for (size_t i = 0; i < count; ++i)
        source_key = fingerprint(source_key,&s->sources[i].generation,sizeof(uint64_t));
    if (!source_key) source_key = s->generation;
    const TuningOptions tuning{options.tune,true,0.05,0.10,tune_workers | tune_lookahead};
    (void)s->runtime.tuner.start({source_key,1,tuning_hardware_id(),options.workspace_bytes,
        size_t(options.cache_bytes),parallel,4},tuning,initial);
    if (options.tune) {
        char path[path_capacity];
        TuningRecord record;
        if (runtime_record_path(*s,path) && load_tuning_record(path,&record) == Status::ok)
            (void)s->runtime.tuner.restore(record);
    }
    if (s->cache_lock >= 0 && access(s->metadata,F_OK) == 0) {
        Storage identity;
        if (identity.provision(count*sizeof(uint64_t))) {
            auto *generations = reinterpret_cast<uint64_t *>(identity.base);
            for (size_t i = 0; i < count; ++i) generations[i] = s->sources[i].generation;
            if (s->catalog.load(s->metadata,budget/8,generations,count) == Status::ok) {
                const auto revision = s->catalog.latest_revision();
                if (revision > s->revision) s->revision = revision;
                for (size_t i = 0; i < count; ++i) {
                    if (s->catalog.source_generation(i,AxisRole::cells) != generations[i] ||
                        s->catalog.source_generation(i,AxisRole::features) != generations[i]) continue;
                    auto &source = s->sources[i];
                    source.catalogued = source.info.catalog_complete = true;
                    source.metadata_revision = revision;
                }
            }
        }
    }
    status = s->catalog.source_count() ? Status::ok : s->catalog.reserve(count,budget/8);
    if (status != Status::ok) { release(s); return status; }
    state_ = s;
    for (unsigned i = 0; i < options.workers; ++i) {
        Lock guard(s->lock);
        ++s->loops;
        if (options.submit) {
            if (options.submit(options.executor,run_worker,s)) continue;
        } else if (pthread_create(s->threads+s->threads_count,nullptr,pthread_worker,s) == 0) {
            ++s->threads_count;
            continue;
        }
        --s->loops;
        status = Status::capacity;
        break;
    }
    if (status != Status::ok) close();
    return status;
}

Status Dataset::step() noexcept {
    auto *s = static_cast<State *>(state_);
    if (!s || s->options.workers) return Status::invalid_argument;
    Storage storage{s->manual_storage,s->manual_storage ? s->batch_budget : 0};
    const bool worked = run_one(*s,storage,false);
    s->manual_storage = storage.base;
    storage.base = nullptr;
    if (worked) return Status::ok;
    Lock guard(s->lock);
    return s->stopped || complete(*s) ? Status::end : Status::not_ready;
}

void Dataset::cancel() noexcept {
    auto *s = static_cast<State *>(state_);
    if (!s) return;
    Lock guard(s->lock);
    s->stopped = true;
    for (size_t i = 0; i < s->count; ++i) {
        auto &item = s->sources[i];
        if (item.owner && item.ops.stop) item.ops.stop(item.owner);
    }
    changed(*s);
}

void Dataset::close() noexcept {
    auto *s = static_cast<State *>(state_);
    if (!s) return;
    cancel();
    for (unsigned i = 0; i < s->threads_count; ++i) (void)pthread_join(s->threads[i],nullptr);
    {
        Lock guard(s->lock);
        while (s->loops || s->active) (void)pthread_cond_wait(&s->changed,&s->lock);
    }
    state_ = nullptr;
    release(s);
}

Status Dataset::source_info(size_t index, SourceInfo *out, Snapshot pin) const noexcept {
    auto *s = static_cast<State *>(state_);
    if (!s || !out || index >= s->count) return Status::invalid_argument;
    Lock guard(s->lock);
    if (!live(*s,pin)) return Status::stale;
    auto &source = s->sources[leader(*s,index)];
    refresh(*s,source);
    if (pin.generation && (!source.opened_revision || source.opened_revision > pin.revision)) return Status::not_ready;
    *out = source.info;
    if (!pin.generation)
        out->optimization = {source.tuner.schedule(), source.tuner.decision(), source.tuner.revision(),
                             source.tuner.trial_knob(), source.tuner.pairs(), s->options.tune,
                             source.seed_sort_window,source.spool_write_ns_per_byte};
    if (pin.generation && source.metadata_revision > pin.revision) out->catalog_complete = false;
    if (pin.generation && source.packing_error_revision > pin.revision) out->packing_error = Status::ok;
#if CELLERATOR_AUTOLOAD_NATIVE
    if (pin.generation) {
        out->published_rows = 0;
        uint64_t damaged = UINT64_MAX;
        const auto source_index = leader(*s,index);
        for (size_t i = 0; i < s->part_count && s->commits[i] <= pin.revision; ++i) {
            const auto &part = s->entries[i].part;
            if (part.source != source_index) continue;
            if (s->invalidated[i] && s->invalidated[i] <= pin.revision && part.rows.first < damaged)
                damaged = part.rows.first;
            const uint64_t end = part.rows.first+part.rows.count;
            if (end > out->published_rows) out->published_rows = end;
        }
        if (damaged < out->published_rows) out->published_rows = damaged;
    }
#endif
    return Status::ok;
}

Progress Dataset::status() const noexcept {
    auto *s = static_cast<const State *>(state_);
    if (!s) return {};
    Lock guard(const_cast<State *>(s)->lock);
    const size_t parts = s->part_count
#if CELLERATOR_AUTOLOAD_NATIVE
        -s->invalidated_count
#endif
        ;
    Progress out{s->generation,s->revision,parts,s->bytes,s->trials,s->promotions,s->rejected,
        s->count,0,s->finished,managed_bytes(*s),s->peak,s->background,
        s->options.workers,complete(*s),s->stopped};
    const auto &runtime = s->runtime;
    const auto stable = runtime.tuner.schedule();
    out.runtime_workers = s->options.workers ? stable.workers : 0;
    out.runtime_lookahead = stable.lookahead;
    if (runtime.scheduled) {
        out.trial_workers = runtime.candidate.schedule.workers;
        out.trial_lookahead = runtime.candidate.schedule.lookahead;
    }
    out.runtime_trials = runtime.trials;
    out.runtime_pairs = runtime.pairs;
    out.runtime_promotions = runtime.promotions;
    out.runtime_rejected = runtime.rejected;
    out.matched_completion_pairs = runtime.completion_pairs;
    out.cell_ids_status = s->stopped ? Status::end : s->identity_status;
    for (size_t i = 0; i < s->count; ++i) {
        const auto &source = s->sources[leader(*s,i)];
        if (source.opened_revision && source.info.stage != Stage::failed) ++out.ready_sources;
    }
    if (s->published) {
        __builtin_memcpy(out.manifest_path,s->manifest,sizeof(s->manifest));
        expose_cache_path(*s);
    }
    return out;
}

Snapshot Dataset::snapshot() const noexcept {
    auto *s = static_cast<State *>(state_);
    if (!s) return {};
    Lock guard(s->lock);
    return {s->generation,s->revision,s->part_count,s->count,complete(*s)};
}

namespace {

struct Reader {
    State *state;
    size_t index;
    OpenSource *item = nullptr;
    Reader(State *state, size_t index) noexcept : state(state), index(index) {}
    ~Reader() { drop(); }
    void drop() noexcept {
        if (!item) return;
        Lock guard(state->lock);
        item->reading = false;
        --state->active;
        item = nullptr;
        changed(*state);
    }
    Status acquire(Snapshot pin, bool verified, const Wait &wait) noexcept {
        auto &s = *state;
        Lock guard(s.lock);
        if (!live(s,pin)) return Status::stale;
        auto *source = &s.sources[leader(s,index)];
        ++source->demand;
        changed(s);
        auto result = Status::not_ready;
        do {
            auto *next = &s.sources[leader(s,index)];
            if (source != next) { --source->demand; source = next; ++source->demand; }
            if (s.stopped) { result = Status::end; break; }
            refresh(s,*source);
            result = usable(*source,pin,verified);
            if (result != Status::ok && result != Status::not_ready) break;
            if (result == Status::ok && !source->reading) {
                source->reading = true;
                item = source;
                index = size_t(source-s.sources);
                ++s.active;
                break;
            }
            result = Status::not_ready;
            if (!s.options.workers || (pin.generation && (!source->opened_revision ||
                source->opened_revision > pin.revision))) break;
        } while (wait.tick(s));
        --source->demand;
        if (!item) changed(s);
        return result;
    }
};

MatrixInfo cell_csr_info(MatrixInfo source, ScalarType value) noexcept {
    if (cell_axis(source) == Axis::column) {
        const auto axis = source.row_axis; source.row_axis = source.column_axis; source.column_axis = axis;
        const auto n = source.rows; source.rows = source.columns; source.columns = n;
    }
    source.layout = Layout::csr;
    source.value = value; source.index = ScalarType::u32; source.offset = ScalarType::u64;
    return source;
}

bool same_cell_storage(const MatrixInfo &a, const MatrixInfo &b) noexcept {
    return a.value == b.value && a.index == b.index && a.offset == b.offset;
}

Status copy_cell_csr(MatrixView view, const PreparedRead &expected, Destination dst, MatrixView *out) noexcept {
    using enum ScalarType;
    auto *indices = static_cast<uint32_t *>(dst.buffers.indices);
    auto *offsets = static_cast<uint64_t *>(dst.buffers.offsets);
    auto integer = [](const void *array, ScalarType type, uint64_t i) noexcept -> uint64_t {
        switch (type) {
        case i8: return uint64_t(static_cast<const int8_t *>(array)[i]);
        case u8: case boolean: return static_cast<const uint8_t *>(array)[i];
        case i16: return uint64_t(static_cast<const int16_t *>(array)[i]);
        case u16: return static_cast<const uint16_t *>(array)[i];
        case i32: return uint64_t(static_cast<const int32_t *>(array)[i]);
        case u32: return static_cast<const uint32_t *>(array)[i];
        case i64: return uint64_t(static_cast<const int64_t *>(array)[i]);
        case u64: return static_cast<const uint64_t *>(array)[i];
        default: return UINT64_MAX;
        }
    };
    if (view.entries != expected.plan.entries) return Status::stale;
    for (uint64_t i = 0; i < view.entries; ++i) {
        const auto feature = integer(view.indices,view.index,i);
        if (feature >= expected.info.columns || feature > UINT32_MAX) return Status::invalid_data;
        indices[i] = uint32_t(feature);
    }
    if (view.value == expected.info.value) {
        if (expected.plan.value_bytes) __builtin_memcpy(dst.buffers.values,view.values,expected.plan.value_bytes);
    } else {
        if (expected.info.value != f16 || (view.value != f32 && view.value != f64)) return Status::unsupported;
        auto *values = static_cast<uint16_t *>(dst.buffers.values);
        for (uint64_t i = 0; i < view.entries; ++i) {
            const double value = view.value == f32 ? double(static_cast<const float *>(view.values)[i])
                                                   : static_cast<const double *>(view.values)[i];
            const auto bits = real::round_f16(value);
            if ((bits&0x7fffu) == 0x7c00u && __builtin_isfinite(value)) return Status::value_out_of_range;
            values[i] = bits;
        }
    }
    for (uint64_t i = 0; i <= expected.cells.count; ++i) {
        const auto off = integer(view.offsets,view.offset,i);
        if (off > view.entries || (!i && off) || (i && off < offsets[i-1])) return Status::invalid_data;
        offsets[i] = off;
    }
    if (offsets[expected.cells.count] != view.entries) return Status::invalid_data;
    *out = make_view(expected.info,expected.plan,dst,view.validation);
    return Status::ok;
}

} // namespace

namespace {

#if CELLERATOR_AUTOLOAD_NATIVE
struct CachedReader {
    State &state;
    OpenSource *pending = nullptr;
    bool held = false;

    // Called with the session lock held. Cached transfers do not borrow the
    // provider's mutable reader or its scratch.
    void hold() noexcept {
        ++state.cached_readers;
        ++state.active;
        ++state.cache_reads;
        auto &runtime = state.runtime;
        if (runtime.started) {
            if (runtime.running) runtime.interrupted = true;
            else runtime.started = 0;
        }
        held = true;
        changed(state);
    }

    void clear_demand() noexcept {
        if (!pending) return;
        --pending->demand;
        pending = nullptr;
    }

    void demand(OpenSource &source) noexcept {
        if (pending == &source) return;
        clear_demand();
        pending = &source;
        ++pending->demand;
        changed(state);
    }

    ~CachedReader() {
        if (!held) return;
        Lock guard(state.lock);
        clear_demand();
        --state.active;
        // Keep a stream of short reads foreground across caller buffer
        // provisioning and submission of the next range.
        if (!--state.cached_readers && state.options.workers)
            state.cache_resume_ns = time_ns()+cached_read_gap_ns;
        changed(state);
    }
};

struct CachedRange {
    native::ManifestEntry entry{};
    native::detail::Verification verified{};
    Range rows{};
    uint64_t sequence = 0;
    bool damaged = false;
};

CachedRange cached_range(State &s, uint64_t source_generation, const PreparedRead &p, Range range) noexcept {
    Lock guard(s.lock);
    for (size_t j = s.part_count; j; --j) {
        const auto &entry = s.entries[j-1];
        const auto &part = entry.part;
        if (s.commits[j-1] > p.revision || part.source != p.source || part.source_generation != source_generation ||
            part.value != p.info.value || (p.require_source_verified && part.validation != Validation::source_verified) ||
            range.first < part.rows.first) continue;
        const auto cursor = range.first-part.rows.first;
        if (cursor >= part.rows.count) continue;
        const auto available = part.rows.count-cursor;
        CachedRange result{entry,{}, {range.first,range.count < available ? range.count : available},j};
        const uint64_t bad = s.invalidated[j-1];
        if (bad) {
            if (p.revision >= bad) return {};
            result.damaged = true;
            return result;
        }
        if (s.verification_capacity) {
            const auto &slot = s.verification(j);
            if (slot.sequence == j) result.verified = slot.receipt;
        }
        return result;
    }
    return {};
}

Status invalidate_cached(State &s, size_t sequence, const native::ManifestEntry &entry) noexcept {
    bool persist = false;
    {
        Lock guard(s.lock);
        const size_t j = sequence-1;
        if (j >= s.part_count || s.entries[j].part.revision != entry.part.revision)
            return Status::stale;
        if (!s.invalidated[j]) {
            s.invalidated[j] = s.revision < UINT64_MAX ? ++s.revision : s.revision;
            ++s.invalidated_count;
            auto &item = s.sources[entry.part.source];
            const uint64_t row = entry.part.rows.first;
            if (row < item.damaged_row) item.damaged_row = row;
            if (row < item.info.published_rows) item.info.published_rows = row;
            persist = s.cache_lock >= 0;
            changed(s);
        }
    }
    // Part revisions are unique within a cache directory, including old files.
    // A zero-byte marker keeps the bad file and its path available to old pins.
    if (persist) {
        char path[path_capacity];
        if (repair_path(path,s.path,entry.part.revision)) {
            const int fd = open(path,O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600);
            if (fd >= 0) { (void)close(fd); (void)native::detail::sync_parent(path); }
        }
    }
    return Status::cache_invalidated;
}

bool cached_copy_indices(const MatrixInfo &info) noexcept {
    const uint64_t columns = features(info);
    return scalar_bytes(info.index) != sizeof(uint32_t) ||
        (columns && columns-1 > io::detail::index_limit(info.index));
}

template<class D, class S>
bool copy_ordinals(void *into, const S *from, uint64_t count, uint64_t base, uint64_t limit) noexcept {
    auto *out = static_cast<D *>(into);
    if (base > limit) return false;
    limit -= base;
    for (uint64_t i = 0; i < count; ++i) {
        if (from[i] > limit) return false;
        out[i] = D(base+from[i]);
    }
    return true;
}

template<class S>
bool copy_ordinals(void *into, ScalarType type, const S *from, uint64_t count, uint64_t base) noexcept {
    const auto limit = io::detail::index_limit(type);
    switch (scalar_bytes(type)) {
    case 1: return copy_ordinals<uint8_t>(into,from,count,base,limit);
    case 2: return copy_ordinals<uint16_t>(into,from,count,base,limit);
    case 4: return copy_ordinals<uint32_t>(into,from,count,base,limit);
    case 8: return copy_ordinals<uint64_t>(into,from,count,base,limit);
    default: return false;
    }
}

Status prepare_cached(State &s, uint64_t source_generation, PreparedRead *p) noexcept {
    uint64_t entries = 0, sequence = 0;
    size_t scratch = 0;
    const bool copy_indices = cached_copy_indices(p->info);
    const bool copy_offsets = scalar_bytes(p->info.offset) != sizeof(uint64_t);
    const bool selective = p->cells.count <= native::detail::csr_selection_rows;
    Range remaining = p->cells;
    while (remaining.count) {
        const auto piece = cached_range(s,source_generation,*p,remaining);
        if (!piece.sequence) return Status::unsupported;
        if (piece.damaged) return Status::cache_invalidated;
        if (!sequence) sequence = piece.sequence;
        const auto &info = piece.entry.part;
        const bool whole_part = piece.rows.count == info.rows.count;
        ReadPlan stored{};
        if (whole_part) {
            // The committed descriptor sizes a whole part. The read still
            // authenticates the file before returning any view.
            stored.entries = info.entries;
            if (__builtin_mul_overflow(stored.entries,sizeof(uint32_t),&stored.index_bytes) ||
                __builtin_mul_overflow(piece.rows.count+1,sizeof(uint64_t),&stored.offset_bytes))
                return Status::capacity;
        } else {
            char path[path_capacity];
            if (!format_path(path,s.path,piece.entry.path)) return Status::capacity;
            bool bad = false;
            const auto status = native::detail::read_rows_requirements(path,info,piece.rows,&stored,
                piece.verified,piece.verified.expires_ns ? time_ns() : 0,&bad);
            if (bad) return invalidate_cached(s,piece.sequence,piece.entry);
            if (status != Status::ok) return status;
        }
        if (__builtin_add_overflow(entries,stored.entries,&entries)) return Status::capacity;
        const size_t short_bytes = selective || whole_part
            ? native::detail::csr_row_read_scratch(info,piece.rows,stored.entries,whole_part) : 0;
        Arena required{nullptr,PTRDIFF_MAX,short_bytes ? short_bytes : info.bytes};
        if (copy_indices) (void)required.take(stored.index_bytes);
        if (copy_offsets) (void)required.take(stored.offset_bytes);
        if (!required.fit) return Status::capacity;
        if (required.cursor > scratch) scratch = required.cursor;
        remaining.first += piece.rows.count;
        remaining.count -= piece.rows.count;
    }
    if (!sequence) return Status::unsupported;
    const auto status = plan_block(p->info,source_block(p->info,p->cells),entries,&p->plan);
    if (status == Status::ok) { p->part = sequence; p->scratch_bytes = scratch; }
    return status;
}

Status read_cached(State &s, uint64_t source_generation, const PreparedRead &p, Destination destination,
                   void *scratch, size_t capacity, MatrixView *out, ReadCounters *counts) noexcept {
    uint64_t entries = 0;
    ReadCounters total{.valid=backend_reads_valid|backend_bytes_valid};
    const size_t width = scalar_bytes(p.info.value);
    const size_t index_width = scalar_bytes(p.info.index), offset_width = scalar_bytes(p.info.offset);
    const bool copy_indices = cached_copy_indices(p.info);
    const bool copy_offsets = offset_width != sizeof(uint64_t);
    const bool selective = p.cells.count <= native::detail::csr_selection_rows;
    Range remaining = p.cells;
    Validation validation = Validation::source_verified;
    while (remaining.count) {
        auto piece = cached_range(s,source_generation,p,remaining);
        if (!piece.sequence || (remaining.first == p.cells.first && p.part != piece.sequence)) return Status::stale;
        if (piece.damaged) return Status::cache_invalidated;
        char path[path_capacity];
        if (!format_path(path,s.path,piece.entry.path)) return Status::capacity;
        const auto &info = piece.entry.part;
        const auto expires = piece.verified.expires_ns;
        auto *receipt = s.verification_capacity ? &piece.verified : nullptr;
        const uint64_t now = time_ns();
        const bool single_part = piece.rows.count == p.cells.count;
        const bool whole_part = piece.rows.count == info.rows.count;
        size_t short_bytes = 0;
        bool bad = false;
        Status status = Status::ok;
        ReadPlan exact{};
        if (single_part || whole_part) {
            exact.entries = single_part ? p.plan.entries : info.entries;
            if (__builtin_mul_overflow(exact.entries,width,&exact.value_bytes) ||
                __builtin_mul_overflow(exact.entries,sizeof(uint32_t),&exact.index_bytes) ||
                __builtin_mul_overflow(piece.rows.count+1,sizeof(uint64_t),&exact.offset_bytes))
                return Status::capacity;
            if (selective || whole_part)
                short_bytes = native::detail::csr_row_read_scratch(info,piece.rows,exact.entries,whole_part);
        } else if (selective && native::detail::csr_row_read_scratch(info,piece.rows,0)) {
            status = native::detail::read_rows_requirements(path,info,piece.rows,&exact,piece.verified,now,&bad,
                counts ? &total : nullptr);
            if (bad) return invalidate_cached(s,piece.sequence,piece.entry);
            if (status != Status::ok) return status;
            short_bytes = native::detail::csr_row_read_scratch(info,piece.rows,exact.entries);
        }
        if (!short_bytes) {
            status = native::detail::read_part(path,info,scratch,capacity,receipt,now,&bad);
            if (status == Status::ok && !single_part && !whole_part) {
                status = native::read_rows_requirements(info,scratch,capacity,piece.rows,&exact);
                bad = status == Status::invalid_data;
            }
        }
        if (bad) return invalidate_cached(s,piece.sequence,piece.entry);
        if (status != Status::ok) return status;
        if (exact.entries > p.plan.entries-entries) return Status::stale;
        const uint64_t row_offset = piece.rows.first-p.cells.first;
        auto *offsets = static_cast<unsigned char *>(destination.buffers.offsets)+row_offset*offset_width;
        auto *values = static_cast<unsigned char *>(destination.buffers.values);
        auto *indices = static_cast<unsigned char *>(destination.buffers.indices);
        if (indices) indices += entries*index_width;
        Arena staging{static_cast<unsigned char *>(scratch),capacity,short_bytes ? short_bytes : info.bytes};
        void *decoded_indices = copy_indices ? staging.take(exact.index_bytes) : indices;
        void *decoded_offsets = copy_offsets ? staging.take(exact.offset_bytes) : offsets;
        if (!staging.fit) return Status::capacity;
        const Buffers next{values ? values+entries*width : nullptr,decoded_indices,decoded_offsets,
            exact.value_bytes,exact.index_bytes,exact.offset_bytes};
        MatrixView view{};
        ReadCounters sliced{};
        if (short_bytes)
            status = native::detail::read_csr_rows(path,info,piece.rows,exact.entries,next,scratch,short_bytes,
                receipt,now,&view,counts ? &sliced : nullptr,&bad);
        else if (whole_part && info.layout == native::PartLayout::csr)
            status = native::detail::read_verified_rows(info,scratch,capacity,piece.rows,next,&view);
        else status = native::read_rows(info,scratch,capacity,piece.rows,next,&view);
        if (bad || (!short_bytes && status == Status::invalid_data))
            return invalidate_cached(s,piece.sequence,piece.entry);
        if (status != Status::ok) return status;
        if (view.entries != exact.entries) return Status::stale;
        if (receipt && piece.verified.expires_ns > expires) {
            Lock guard(s.lock);
            if (s.invalidated[piece.sequence-1]) return Status::cache_invalidated;
            auto &slot = s.verification(piece.sequence);
            if (slot.sequence != piece.sequence || slot.receipt.expires_ns < piece.verified.expires_ns)
                slot = {size_t(piece.sequence),piece.verified};
        }
        if (copy_indices && !copy_ordinals(indices,p.info.index,static_cast<const uint32_t *>(decoded_indices),
            exact.entries,0)) return Status::invalid_data;
        auto *prefix = static_cast<uint64_t *>(decoded_offsets);
        if (copy_offsets) {
            if (!copy_ordinals(offsets,p.info.offset,prefix,piece.rows.count+1,entries)) return Status::invalid_data;
        } else for (uint64_t row = 0; row <= piece.rows.count; ++row) prefix[row] += entries;
        entries += exact.entries;
        if (counts) {
            total.backend_reads += short_bytes ? sliced.backend_reads : 1;
            total.backend_bytes += short_bytes ? sliced.backend_bytes : info.bytes;
        }
        if (view.validation != Validation::source_verified) validation = view.validation;
        remaining.first += piece.rows.count;
        remaining.count -= piece.rows.count;
    }
    if (!p.cells.count || entries != p.plan.entries) return Status::stale;
    *out = make_view(p.info,p.plan,destination,validation);
    if (counts) *counts = total;
    return Status::ok;
}
#endif

PreparedRead describe_read(const State &s, size_t index, Range rows, ReadOptions options) noexcept {
    PreparedRead p{};
    p.generation = s.generation; p.source = index; p.cells = rows;
    p.require_source_verified = options.require_source_verified; p.source_precision = options.source_precision;
    p.cell_csr = options.cell_csr || !options.source_precision;
    p.revision = options.snapshot.generation ? options.snapshot.revision : s.revision;
    if (s.runtime.scheduled && s.runtime.started) {
        p.schedule_epoch = s.runtime.epoch;
        p.schedule_arm = s.runtime.arm;
    }
    return p;
}

#if CELLERATOR_AUTOLOAD_NATIVE
bool cache_stamp_covers_refresh(const State &s, const OpenSource &source) noexcept {
    return s.cache_lock >= 0 && source.directory_provider && source.ops.cached_stamp_covers_refresh &&
        source.advanced && source.verified && source.info.stage == Stage::complete;
}

void refresh_for_cached_read(State &s, OpenSource &source) noexcept {
    if (source.opened_revision && !source.advancing && !cache_stamp_covers_refresh(s,source)) refresh(s,source);
}

Status cached_source_identity(State &s, size_t index, uint64_t generation, bool refresh_if_changed = false) noexcept {
    if (s.cache_lock < 0) return Status::ok;
    bool refresh_needed = false;
    const bool match = same_cache_source(s.sources[index],generation,refresh_if_changed ? &refresh_needed : nullptr);
    if (refresh_if_changed && (!match || refresh_needed)) {
        Lock guard(s.lock);
        auto &source = s.sources[index];
        if (cache_stamp_covers_refresh(s,source)) refresh(s,source);
        if (source.info.stage == Stage::failed) return source.info.error;
    }
    return match ? Status::ok : Status::stale;
}

bool cached_info(const State &s, const OpenSource &item, PreparedRead &p) noexcept {
    const auto info = item.source.info;
    const auto stored = cache_value(s,item,info.value);
    if (p.source_precision && stored != info.value) return false;
    if (p.cell_csr) p.info = cell_csr_info(info,stored);
    else {
        if (major_axis(info.layout) != cell_axis(info)) return false;
        p.info = info;
    }
    return true;
}

Status prepare_cached_foreground(State &s, size_t index, Range rows, ReadOptions options,
                                 const Wait &wait, PreparedRead *out) noexcept {
    if (!rows.count) return Status::unsupported;
    CachedReader reader{s};
    PreparedRead p{};
    uint64_t generation;
    {
        Lock guard(s.lock);
        for (;;) {
            if (s.stopped) return Status::end;
            if (!live(s,options.snapshot)) return Status::stale;
            const auto selected = leader(s,index);
            auto &item = s.sources[selected];
            if (!range_fits(rows,item.next_row)) return Status::unsupported;
            refresh_for_cached_read(s,item);
            const auto status = usable(item,options.snapshot,options.require_source_verified);
            if (status == Status::ok) {
                if (!range_fits(rows,cells(item.source.info))) return Status::invalid_argument;
                p = describe_read(s,selected,rows,options);
                if (!cached_info(s,item,p)) return Status::unsupported;
                p.schedule_epoch = 0;
                generation = cache_source_generation(item);
                if (!reader.held) reader.hold();
                reader.clear_demand();
                break;
            }
            if (status != Status::not_ready) return status;
            if (!wait.ms || !s.options.workers || (options.snapshot.generation && (!item.opened_revision ||
                item.opened_revision > options.snapshot.revision))) return Status::not_ready;
            if (!reader.held) reader.hold();
            reader.demand(item);
            if (!wait.tick(s)) return Status::not_ready;
        }
    }
    auto status = cached_source_identity(s,p.source,generation,true);
    if (status == Status::ok) status = prepare_cached(s,generation,&p);
    if (status != Status::ok)
        return status == Status::cache_invalidated && !options.snapshot.generation ? Status::unsupported : status;
    Lock guard(s.lock);
    if (s.stopped) return Status::end;
    const auto usable_now = usable(s.sources[p.source],options.snapshot,options.require_source_verified);
    if (usable_now == Status::ok) *out = p;
    return usable_now;
}

Status read_cached_foreground(State &s, const PreparedRead &p, Destination dst, void *scratch,
                              size_t capacity, MatrixView *out, ReadCounters *counts) noexcept {
    CachedReader reader{s};
    const Snapshot pin{p.generation,p.revision};
    uint64_t generation;
    {
        Lock guard(s.lock);
        if (s.stopped) return Status::end;
        if (!live(s,pin)) return Status::stale;
        auto &item = s.sources[leader(s,p.source)];
        refresh_for_cached_read(s,item);
        const auto status = usable(item,pin,p.require_source_verified);
        if (status != Status::ok) return status;
        if (item.source.info.generation != p.info.generation) return Status::stale;
        if (!range_fits(p.cells,cells(item.source.info))) return Status::invalid_argument;
        auto expected = p;
        if (!cached_info(s,item,expected) || expected.info.layout != p.info.layout ||
            !same_cell_storage(expected.info,p.info))
            return Status::invalid_argument;
        generation = cache_source_generation(item);
        reader.hold();
    }
    MatrixView view{};
    auto status = cached_source_identity(s,p.source,generation,true);
    if (status == Status::ok) status = read_cached(s,generation,p,dst,scratch,capacity,&view,counts);
    if (status != Status::ok) return status;
    Lock guard(s.lock);
    if (s.stopped) return Status::end;
    if (p.part <= s.part_count && s.invalidated[p.part-1]) return Status::cache_invalidated;
    const auto usable_now = usable(s.sources[leader(s,p.source)],pin,p.require_source_verified);
    if (usable_now == Status::ok) *out = view;
    return usable_now;
}
#endif

Status prepare_ready(State *s, Reader &reader, Range rows, ReadOptions options, PreparedRead *out) noexcept {
    auto status = Status::ok;
    const auto &item = *reader.item;
    if (!range_fits(rows,cells(item.source.info))) return Status::invalid_argument;
    PreparedRead p;
#if CELLERATOR_AUTOLOAD_NATIVE
    uint64_t generation;
    bool cached, recovery;
#endif
    {
        Lock guard(s->lock);
        p = describe_read(*s,reader.index,rows,options);
#if CELLERATOR_AUTOLOAD_NATIVE
        generation = cache_source_generation(item);
        cached = rows.count && range_fits(rows,item.next_row);
        recovery = item.damaged_row != UINT64_MAX && rows.first+rows.count > item.damaged_row;
#endif
    }
#if CELLERATOR_AUTOLOAD_NATIVE
    if (cached && cached_info(*s,item,p)) {
        status = cached_source_identity(*s,p.source,generation);
        if (status == Status::ok) status = prepare_cached(*s,generation,&p);
        if (status == Status::ok) { *out = p; return Status::ok; }
        if (status == Status::cache_invalidated && !options.snapshot.generation) recovery = true;
        else if (status != Status::unsupported) return status;
    }
    if (recovery) {
        status = cached_source_identity(*s,p.source,generation);
        if (status != Status::ok) return status;
    }
#endif
    if (!p.cell_csr) {
        p.info = item.source.info;
        status = direct_prepare(item.source,rows,&p.plan);
        if (status == Status::ok) { *out = p; return Status::ok; }
        if (status != Status::unsupported) return status;
    }
    CellSparsePlan normal;
    status = prepare_cell_sparse(item.source,rows,&normal);
    if (status != Status::ok) return status;
    const ScalarType value = options.source_precision ? normal.info.value : cache_value(*s,item,normal.info.value);
    p.info = p.cell_csr ? cell_csr_info(item.source.info,value) : normal.info;
    if (p.cell_csr && p.info.columns > UINT32_MAX) return Status::capacity;
    status = plan_block(p.info,normal.output.block,normal.output.entries,&p.plan);
    if (status != Status::ok) return status;
    const bool copy = !same_cell_storage(p.info,normal.info);
    Arena count{nullptr,SIZE_MAX};
    if (normal.copy || copy) (void)count.buffers(normal.input);
    if (normal.copy && copy) (void)count.buffers(normal.output);
    if (!count.fit) return Status::capacity;
    p.source_plan = normal.input; p.normalized_plan = normal.output;
    p.scratch_bytes = count.cursor; p.normalize = true;
    *out = p;
    return Status::ok;
}

} // namespace

Status Dataset::prepare(size_t index, Range rows, ReadOptions options, PreparedRead *out) noexcept {
    auto *s = static_cast<State *>(state_);
    if (!s || !out || index >= s->count) return Status::invalid_argument;
    Reader reader{s,index};
    const Wait wait(options.wait_ms);
    for (;;) {
#if CELLERATOR_AUTOLOAD_NATIVE
        if (s->part_capacity) {
            const auto cached = prepare_cached_foreground(*s,index,rows,options,wait,out);
            if (cached != Status::unsupported) return cached;
        }
#endif
        auto status = reader.acquire(options.snapshot,options.require_source_verified,wait);
        if (status != Status::ok) return status;
        status = prepare_ready(s,reader,rows,options,out);
        if (status != Status::not_ready || !options.wait_ms || !s->options.workers || options.snapshot.generation)
            return status;
        reader.drop();
        Lock guard(s->lock);
        if (s->stopped) return Status::end;
        if (!wait.tick(*s)) return Status::not_ready;
    }
}

Status Dataset::read(const PreparedRead &p, Destination dst, void *scratch, size_t scratch_bytes,
                     MatrixView *out, ReadCounters *counts) noexcept {
    auto *s = static_cast<State *>(state_);
    if (!s || !out || p.source >= s->count || !p.generation || !p.revision) return Status::invalid_argument;
    if (counts) *counts = {};
    if (scratch_bytes < p.scratch_bytes) return Status::capacity;
    if (p.scratch_bytes && (!scratch || reinterpret_cast<uintptr_t>(scratch)%(p.part ? 32 : alignof(uint64_t))))
        return Status::invalid_argument;
    auto status = check_destination(p.info,p.plan,dst,p.source_precision);
    if (status != Status::ok) return status;
    if (p.scratch_bytes) {
        const auto first = reinterpret_cast<uintptr_t>(scratch);
        const auto &b = dst.buffers;
        const void *addresses[]{b.values,b.indices,b.offsets};
        const size_t widths[]{p.plan.value_bytes,p.plan.index_bytes,p.plan.offset_bytes};
        for (unsigned i = 0; i < 3; ++i) {
            const auto at = reinterpret_cast<uintptr_t>(addresses[i]);
            if (widths[i] && (at >= first ? at-first < p.scratch_bytes : first-at < widths[i]))
                return Status::invalid_argument;
        }
    }
#if CELLERATOR_AUTOLOAD_NATIVE
    if (p.part) return read_cached_foreground(*s,p,dst,scratch,scratch_bytes,out,counts);
#endif
    Reader reader{s,p.source};
    const Snapshot pin{p.generation,p.revision};
    status = reader.acquire(pin,p.require_source_verified,Wait{UINT64_MAX});
    if (status != Status::ok) return status;
    const Source source = reader.item->source;
    if (source.info.generation != p.info.generation) return Status::stale;
    if (!p.normalize) status = direct_read(source,p.plan,dst,out,counts);
    else {
        CellSparsePlan plan{};
        status = prepare_cell_sparse(source,p.cells,&plan);
        if (status != Status::ok) return status;
        if (plan.output.entries != p.plan.entries || plan.input.generation != source.info.generation)
            return Status::stale;
        const bool copy = !same_cell_storage(p.info,plan.info);
        Arena arena{static_cast<unsigned char *>(scratch),p.scratch_bytes};
        const Buffers input = plan.copy || copy ? arena.buffers(plan.input) : dst.buffers;
        const Buffers normalized = !copy ? dst.buffers : plan.copy ? arena.buffers(plan.output) : input;
        if (!arena.fit) return Status::capacity;
        MatrixView original{};
        status = read_cell_sparse(source,plan,{input},normalized,&original,counts);
        if (status != Status::ok) return status;
        if (!copy) *out = original;
        else status = copy_cell_csr(original,p,dst,out);
    }
    if (status == Status::ok && p.require_source_verified && out->validation != Validation::source_verified)
        return Status::not_ready;
    return status;
}

Status Dataset::read_next(size_t index, uint64_t max_cells, Destination dst, MatrixView *out,
                          uint64_t wait_ms, ReadCounters *counters) noexcept {
    auto *s = static_cast<State *>(state_);
    if (!s || !out || index >= s->count || !max_cells) return Status::invalid_argument;
    Reader reader{s,index};
    auto status = reader.acquire({},false,Wait{wait_ms});
    if (status != Status::ok) return status;
    const Source v = reader.item->source;
    if (!v.read_next_into) return Status::unsupported;
    status = v.read_next_into(v.context,max_cells,dst,out,counters);
    if ((status == Status::ok || status == Status::end) && out->validation == Validation::source_verified) {
        Lock guard(s->lock);
        reader.item->verified = true;
        reader.item->info.validation = Validation::source_verified;
        changed(*s);
    }
    return status;
}

Status Dataset::axis_requirements(size_t index, Axis axis, Range rows, AxisRequirements *out, Snapshot pin) noexcept {
    auto *s = static_cast<State *>(state_);
    if (!s || !out || index >= s->count || axis == Axis::unspecified) return Status::invalid_argument;
    {
        Lock guard(s->lock);
        if (!live(*s,pin)) return Status::stale;
        const auto i = leader(*s,index);
        const auto &source = s->sources[i];
        const auto status = s->catalog.requirements(i,role(source.info.matrix,axis),rows,out,pin.revision);
        if (status == Status::ok || pin.generation) return status;
    }
    Reader reader{s,index};
    const auto status = reader.acquire(pin,false,Wait{0});
    if (status != Status::ok) return status;
    const Source v = reader.item->source;
    return v.axis_requirements ? v.axis_requirements(v.context,axis,rows,out,nullptr) : Status::unsupported;
}

Status Dataset::read_axis(size_t index, Axis axis, Range rows, AxisBuffers dst, AxisRequirements *out, Snapshot pin) noexcept {
    auto *s = static_cast<State *>(state_);
    if (!s || !out || index >= s->count || axis == Axis::unspecified) return Status::invalid_argument;
    {
        Lock guard(s->lock);
        if (!live(*s,pin)) return Status::stale;
        const auto i = leader(*s,index);
        const auto &source = s->sources[i];
        const auto status = s->catalog.read_axis(i,role(source.info.matrix,axis),rows,dst,out,pin.revision);
        if (status == Status::ok || status == Status::capacity || pin.generation) return status;
    }
    Reader reader{s,index};
    const auto status = reader.acquire(pin,false,Wait{0});
    if (status != Status::ok) return status;
    const Source v = reader.item->source;
    return v.read_axis_into ? v.read_axis_into(v.context,axis,rows,dst,out,nullptr) : Status::unsupported;
}

Status Dataset::alignment(size_t left, size_t right, bool corroborated, Alignment *out,
                          uint64_t *map, size_t capacity, AxisRole axis_role, Snapshot pin) noexcept {
    auto *s = static_cast<State *>(state_);
    if (!s || !out || left >= s->count || right >= s->count) return Status::invalid_argument;
    Lock guard(s->lock);
    if (!live(*s,pin)) return Status::stale;
    const auto status = s->catalog.alignment(leader(*s,left),leader(*s,right),axis_role,corroborated,
        out,map,capacity,pin.revision);
    if (status == Status::ok) out->generation = s->generation;
    return status;
}

Status Dataset::alignment_range(size_t left, size_t right, bool corroborated, Range rows, Alignment *out,
                                uint64_t *map, size_t capacity, AxisRole axis_role, Snapshot pin) noexcept {
    auto *s = static_cast<State *>(state_);
    if (!s || !out || left >= s->count || right >= s->count) return Status::invalid_argument;
    Lock guard(s->lock);
    if (!live(*s,pin)) return Status::stale;
    const auto status = s->catalog.alignment_range(leader(*s,left),leader(*s,right),axis_role,corroborated,
        rows,out,map,capacity,pin.revision);
    if (status == Status::ok) out->generation = s->generation;
    return status;
}

namespace {

Status identity_at(State &s, Snapshot pin) noexcept {
    Lock guard(s.lock);
    if (!live(s,pin)) return Status::stale;
    if (s.stopped) return Status::end;
    if (s.identity_status != Status::ok && s.identity_status != Status::not_ready) return s.identity_status;
    if (!s.identity_revision || (pin.generation && s.identity_revision > pin.revision)) return Status::not_ready;
    return s.identity_status;
}

} // namespace

Status Dataset::cell_ids(size_t source, Range rows, CellId *ids, size_t capacity, Snapshot pin) noexcept {
    auto *s = static_cast<State *>(state_);
    if (!s || source >= s->count) return Status::invalid_argument;
    const auto status = identity_at(*s,pin);
    return status == Status::ok ? s->catalog.cell_ids(source,rows,ids,capacity) : status;
}

Status Dataset::cell_sources(CellId id, CellId *rows, size_t capacity, size_t *written, Snapshot pin) noexcept {
    auto *s = static_cast<State *>(state_);
    if (!s) return Status::invalid_argument;
    const auto status = identity_at(*s,pin);
    return status == Status::ok ? s->catalog.cell_sources(id,rows,capacity,written) : status;
}

Status Dataset::annotation_schema(size_t index, Axis axis, AxisBuffers buffers,
                                  AxisRequirements *out, Snapshot pin) noexcept {
    auto *s = static_cast<State *>(state_);
    if (!s || !out || index >= s->count || axis == Axis::unspecified) return Status::invalid_argument;
    Reader reader{s,index};
    const auto status = reader.acquire(pin,false,Wait{30000});
    if (status != Status::ok) return status;
    const Source v = reader.item->source;
    return v.annotation_schema ? v.annotation_schema(v.context,axis,buffers,out) : Status::unsupported;
}

Status Dataset::annotation(size_t index, Axis axis, const char *name, Range rows,
                            AnnotationBuffers buffers, AnnotationRequirements *out, Snapshot pin) noexcept {
    auto *s = static_cast<State *>(state_);
    if (!s || !out || !name || !*name || index >= s->count || axis == Axis::unspecified)
        return Status::invalid_argument;
    Reader reader{s,index};
    const auto status = reader.acquire(pin,false,Wait{30000});
    if (status != Status::ok) return status;
    const Source v = reader.item->source;
    return v.annotation ? v.annotation(v.context,axis,name,rows,buffers,out) : Status::unsupported;
}

Status Dataset::next_part(uint64_t after, uint64_t wait_ms, Part *out) noexcept {
    auto *s = static_cast<State *>(state_);
    if (!s || !out) return Status::invalid_argument;
#if CELLERATOR_AUTOLOAD_NATIVE
    const Wait wait(wait_ms);
    Lock guard(s->lock);
    for (;;) {
        while (after < s->part_count && s->invalidated[after]) ++after;
        if (after < s->part_count) break;
        if (s->stopped || complete(*s)) return Status::end;
        if (!s->options.workers || !wait.once(*s)) return Status::not_ready;
    }
    const size_t cursor = size_t(after);
    const auto &entry = s->entries[cursor];
    const auto &info = entry.part;
    Part value{after+1,s->commits[cursor],info.source_generation,size_t(info.source),info.rows,
        info.entries,info.bytes,info.layout == native::PartLayout::csr ? Packing::csr : Packing::sliced_ell,
        info.validation};
    if (!format_path(value.path,s->path,entry.path)) return Status::capacity;
    value.column_base = info.column_base;
    value.column_bits = info.compact_columns ? 16u : 32u;
    value.row_map_window = info.row_window;
    value.row_map_bits = info.layout == native::PartLayout::csr ? 0u : !info.compact_row_maps ? 32u
        : !info.row_window ? 0u : info.row_window <= 256 ? 8u : 16u;
    value.row_offset_bits = info.compact_row_offsets ? 16u : 64u;
    value.value = info.value;
    expose_cache_path(*s);
    *out = value;
    return Status::ok;
#else
    (void)after; (void)wait_ms;
    return Status::unsupported;
#endif
}

Status Dataset::observe(Completion event) noexcept {
    auto *s = static_cast<State *>(state_);
    if (!s || !event.elapsed_ns || !event.cells || event.source >= s->count) return Status::invalid_argument;
    Lock guard(s->lock);
    if (event.generation != s->generation || !event.revision || event.revision > s->revision) return Status::stale;
    const size_t index = leader(*s,event.source);
    auto &source = s->sources[index];
    if (!range_fits({event.first_cell,event.cells},cells(source.source.info))) return Status::invalid_argument;
    source.completion_ns = event.elapsed_ns;
    source.completion_cells = event.cells;
    source.completion_entries = event.entries;
    source.completion_revision = event.revision;
    auto &runtime = s->runtime;
    if (runtime.scheduled && runtime.started && event.schedule_epoch && event.schedule_epoch == runtime.epoch &&
        event.schedule_arm == runtime.arm)
        runtime.observe({index,event.first_cell,event.cells,event.entries,event.elapsed_ns,event.schedule_arm,
            event.source_precision,event.part,event.validation});
    return Status::ok;
}

} // namespace cellerator::io::autoload

namespace cellerator::io::autoload {

namespace {
#if CELLERATOR_AUTOLOAD_NATIVE
struct Materialization {
    State &state;
    char temporary[path_capacity]{};
    bool busy = false, staged = false;

    ~Materialization() {
        if (staged) {
            const int fd = open(temporary,O_RDONLY|O_DIRECTORY|O_CLOEXEC);
            if (fd >= 0) {
                DIR *dir = fdopendir(fd);
                if (!dir) close(fd);
                else {
                    while (const auto *entry = readdir(dir)) {
                        if (!__builtin_strcmp(entry->d_name,".") || !__builtin_strcmp(entry->d_name,"..")) continue;
                        (void)unlinkat(fd,entry->d_name,0);
                    }
                    closedir(dir);
                }
            }
            (void)rmdir(temporary);
        }
        if (busy) {
            Lock guard(state.lock);
            state.materializing = false;
            --state.active;
            changed(state);
        }
    }

    Status open_at(const char *destination) noexcept {
        {
            Lock guard(state.lock);
            while (!state.stopped && (!complete(state) || state.materializing))
                (void)pthread_cond_wait(&state.changed,&state.lock);
            if (state.stopped) return Status::end;
            for (size_t j = 0; j < state.count; ++j) {
                const auto &info = state.sources[j].info;
                if (info.stage == Stage::failed) return info.error;
                if (info.packing_error != Status::ok) return info.packing_error;
            }
            state.materializing = busy = true;
            ++state.active;
        }
        struct stat info{};
        if (lstat(destination,&info) == 0) return Status::invalid_argument;
        if (errno != ENOENT) return Status::io_error;
        const int n = snprintf(temporary,sizeof(temporary),"%s.tmp.XXXXXX",destination);
        if (n <= 0 || size_t(n) >= sizeof(temporary)) return Status::capacity;
        staged = mkdtemp(temporary) != nullptr;
        return staged ? Status::ok : Status::io_error;
    }

    Status publish(const char *destination) noexcept {
        if (syscall(SYS_renameat2,AT_FDCWD,temporary,AT_FDCWD,destination,RENAME_NOREPLACE))
            return errno == EEXIST ? Status::invalid_argument : Status::io_error;
        staged = false;
        return Status::ok;
    }
};
#endif
} // namespace

Status Dataset::materialize(const char *destination) noexcept {
    auto *s = static_cast<State *>(state_);
    if (!s || !destination || !*destination) return Status::invalid_argument;
#if CELLERATOR_AUTOLOAD_NATIVE
    if (!s->options.workers) {
        Status next;
        do { next = step(); } while (next == Status::ok);
        if (next != Status::end) return next;
    }
    Materialization out{*s};
    auto status = out.open_at(destination);
    if (status != Status::ok) return status;
    const char *target = out.temporary;
    char manifest[path_capacity], catalog[path_capacity];
    if (!format_path(manifest,target,"collection.csbundle") || !format_path(catalog,target,"catalog.ceio"))
        return Status::capacity;
    Storage storage;
    if (!storage.provision(s->batch_budget)) return Status::capacity;
    const size_t capacity = s->part_capacity ? s->part_capacity : s->batch_budget/sizeof(native::ManifestEntry);
    if (!capacity) return Status::capacity;
    const auto pin = snapshot();
    size_t count = 0;
    auto *entries = s->directory;
    Storage descriptions;
    if (!entries) {
        if (!descriptions.provision(capacity*sizeof(native::ManifestEntry))) return Status::capacity;
        entries = reinterpret_cast<native::ManifestEntry *>(descriptions.base);
    }
    for (size_t i = 0; i < s->count; ++i) {
        auto &source = s->sources[i];
        if (source.alias != SIZE_MAX) continue;
        Reader reader{s,i};
        status = reader.acquire(pin,true,Wait{UINT64_MAX});
        if (status != Status::ok) return status;
        const auto info = source.source.info;
        const uint64_t generation = cache_source_generation(source);
        const uint64_t all = cells(info);
        const Axis axes[] = {Axis::row, Axis::column};
        const Axis observations = cell_axis(info);
        for (const Axis axis : axes) {
            char annotations[path_capacity];
            const Axis bundle_axis = axis == observations ? Axis::row : Axis::column;
            if (!annotation_store_path(annotations,sizeof(annotations),manifest,i,bundle_axis))
                return Status::capacity;
            status = save_annotations(annotations,source.source,axis,generation,storage.base,storage.extent);
            if (status != Status::ok && status != Status::unsupported) return status;
        }
        const auto schedule = source.tuner.schedule();
        bool empty = !all;
        for (uint64_t row = 0; row < all || empty;) {
            if (count == capacity) return Status::capacity;
            size_t ready = s->part_count;
            bool recovery;
            {
                Lock guard(s->lock);
                recovery = source.damaged_row != UINT64_MAX;
                for (size_t j = 0; j < s->part_count; ++j) {
                    const auto &entry = s->entries[j];
                    if (!s->invalidated[j] && entry.part.source == i && entry.part.rows.first == row) ready = j;
                }
            }
            char path[path_capacity];
            if (ready < s->part_count) {
                const auto &entry = s->entries[ready];
                char from[path_capacity];
                if (!format_path(path,target,entry.path) || !format_path(from,s->path,entry.path))
                    return Status::capacity;
                bool bad;
                status = native::detail::copy_part(from,path,entry.part,&bad);
                if (status == Status::ok) {
                    entries[count++] = entry;
                    row += entry.part.rows.count;
                    continue;
                }
                if (!bad) return status;
                status = invalidate_cached(*s,ready+1,entry);
                if (status != Status::cache_invalidated) return status;
                recovery = true;
            }
            if (recovery) {
                status = cached_source_identity(*s,i,generation);
                if (status != Status::ok) return status;
            }
            native::ManifestEntry result{};
            auto &part = result.part;
            part.source = i; part.source_generation = generation;
            part.columns = features(info); part.rows.first = row;
            part.row_axis = cell_axis(info) == Axis::row ? info.row_axis.id : info.column_axis.id;
            part.column_axis = cell_axis(info) == Axis::row ? info.column_axis.id : info.row_axis.id;
            part.rows.count = all-row < 256 ? all-row : 256;
            void *payload = nullptr;
            size_t used = 0;
            bool built = false;
            if (empty) {
                uint64_t offset = 0;
                MatrixView view{};
                view.block = {{0,0},{0,part.columns}};
                view.layout = Layout::csr;
                view.value = info.value;
                view.index = ScalarType::u32;
                view.offset = ScalarType::u64;
                view.validation = Validation::source_verified;
                view.offsets = &offset;
                status = build_payload(*s,view,part,schedule,{storage.base,storage.extent},&payload,&used);
                if (status != Status::ok) return status;
                built = true;
                empty = false;
            }
            for (; part.rows.count; part.rows.count /= 2) {
                CellSparsePlan plan{};
                status = prepare_cell_sparse(source.source,part.rows,&plan);
                if (status != Status::ok) return status;
                Arena arena{storage.base,storage.extent};
                const auto input = arena.buffers(plan.input);
                const auto normalized = plan.copy ? arena.buffers(plan.output) : input;
                if (!arena.fit) continue;
                MatrixView view{};
                status = read_cell_sparse(source.source,plan,{input},normalized,&view);
                if (status != Status::ok) return status;
                if (view.validation != Validation::source_verified) return Status::not_ready;
                part.entries = view.entries; part.validation = view.validation;
                status = build_payload(*s,view,part,schedule,arena,&payload,&used);
                if (status == Status::capacity) continue;
                if (status != Status::ok) return status;
                if (used > storage.extent || part.bytes > storage.extent-used || storage.extent-used-part.bytes < 4096) continue;
                built = true;
                break;
            }
            if (!built) return Status::capacity;
            const uint64_t revision = pin.revision+count+1;
            status = native::seal_part(&part,payload,part.bytes,revision);
            if (status != Status::ok) return status;
            const int n = snprintf(result.path,sizeof(result.path),"export.%016llx.cspack",
                                   static_cast<unsigned long long>(revision));
            if (n <= 0 || size_t(n) >= sizeof(result.path) || !format_path(path,target,result.path))
                return Status::capacity;
            status = native::write_part(path,part,payload,part.bytes);
            if (status != Status::ok) return status;
            entries[count++] = result;
            row += part.rows.count;
        }
    }
    status = s->catalog.save(catalog,pin.revision,UINT64_MAX,catalog_storage_generation,s);
    if (status != Status::ok) return status;
    Arena available{storage.base,storage.extent};
    auto *aliases = static_cast<size_t *>(available.take(s->count*sizeof(size_t)));
    if (!available.fit) return Status::capacity;
    for (size_t i = 0; i < s->count; ++i) aliases[i] = leader(*s,i);
    const uint64_t revision = pin.revision+count+1;
    status = native::write_collection_sources(manifest,revision,aliases,s->count);
    if (status != Status::ok) return status;
    status = native::write_manifest(manifest,revision,entries,count);
    return status == Status::ok ? out.publish(destination) : status;
#else
    return Status::unsupported;
#endif
}

} // namespace cellerator::io::autoload

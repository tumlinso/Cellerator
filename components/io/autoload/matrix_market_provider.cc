#include <Cellerator/io/autoload_providers.hh>
#include <Cellerator/io/buffers.hh>
#include "../matrix_market/mex.hh"
#include "../provider.hh"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cellerator::io::autoload {
namespace {

bool suffix(const char *path, const char *ending) noexcept {
    const size_t n = __builtin_strlen(path), m = __builtin_strlen(ending);
    if (n < m) return false;
    for (size_t j = 0; j < m; ++j) {
        const char c = path[n-m+j];
        if ((c >= 'A' && c <= 'Z' ? char(c+('a'-'A')) : c) != ending[j]) return false;
    }
    return true;
}

bool matrix_name(const char *path) noexcept {
    return suffix(path, ".mtx") || suffix(path, ".mtx.gz");
}

bool component_name(const char *name) noexcept {
    return !__builtin_strcmp(name, "matrix.mtx") || !__builtin_strcmp(name, "matrix.mtx.gz") ||
           !__builtin_strcmp(name, "features.tsv") || !__builtin_strcmp(name, "features.tsv.gz") ||
           !__builtin_strcmp(name, "genes.tsv") || !__builtin_strcmp(name, "genes.tsv.gz") ||
           !__builtin_strcmp(name, "barcodes.tsv") || !__builtin_strcmp(name, "barcodes.tsv.gz");
}

bool join(const char *base, const char *name, char (&path)[PATH_MAX]) noexcept {
    const int n = snprintf(path, sizeof(path), "%s/%s", base, name);
    return n >= 0 && size_t(n) < sizeof(path);
}

bool has_member(const char *dir, const char *plain, const char *gzip) noexcept {
    char path[PATH_MAX];
    struct stat s{};
    return (join(dir, plain, path) && !stat(path, &s) && S_ISREG(s.st_mode)) ||
           (join(dir, gzip, path) && !stat(path, &s) && S_ISREG(s.st_mode));
}

bool has_mex_axes(const char *dir) noexcept {
    return has_member(dir, "barcodes.tsv", "barcodes.tsv.gz") &&
           (has_member(dir, "features.tsv", "features.tsv.gz") ||
            has_member(dir, "genes.tsv", "genes.tsv.gz"));
}

bool has_mex_matrix(const char *dir) noexcept {
    return has_member(dir, "matrix.mtx", "matrix.mtx.gz");
}

void parent_path(const char *path, char (&directory)[PATH_MAX]) noexcept {
    const char *slash = __builtin_strrchr(path, '/');
    const size_t n = slash ? size_t(slash-path) : 0;
    if (!slash) { directory[0] = '.'; directory[1] = 0; return; }
    __builtin_memcpy(directory, path, n ? n : 1);
    directory[n ? n : 1] = 0;
}

bool matches(const char *path, OpenOptions options) noexcept {
    if (!path || !*path) return false;
    if (options.format != Format::automatic) return options.format == Format::matrix_market;
    if (matrix_name(path)) return true;
    struct stat s{};
    if (stat(path, &s)) return false;
    if (S_ISDIR(s.st_mode)) return has_mex_matrix(path);
    const char *slash = __builtin_strrchr(path, '/');
    if (!component_name(slash ? slash+1 : path) || __builtin_strlen(path) >= PATH_MAX) return false;
    char dir[PATH_MAX];
    parent_path(path, dir);
    return has_mex_matrix(dir) && has_mex_axes(dir);
}

Status resolve(const char *path, char *out, size_t capacity) noexcept {
    if (!path || !*path || !out) return Status::invalid_argument;
    if (__builtin_strlen(path) >= PATH_MAX) return Status::capacity;
    char dir[PATH_MAX], resolved[PATH_MAX];
    const char *slash = __builtin_strrchr(path, '/');
    if (component_name(slash ? slash+1 : path)) {
        parent_path(path, dir);
        if (has_mex_matrix(dir) && has_mex_axes(dir)) path = dir;
    }
    if (!realpath(path, resolved)) return Status::io_error;
    const size_t n = __builtin_strlen(resolved)+1;
    if (n > capacity) return Status::capacity;
    __builtin_memcpy(out, resolved, n);
    return Status::ok;
}

bool same_file(const struct stat &a, const struct stat &b) noexcept {
    return a.st_dev == b.st_dev && a.st_ino == b.st_ino && a.st_size == b.st_size &&
           a.st_mtim.tv_sec == b.st_mtim.tv_sec && a.st_mtim.tv_nsec == b.st_mtim.tv_nsec &&
           a.st_ctim.tv_sec == b.st_ctim.tv_sec && a.st_ctim.tv_nsec == b.st_ctim.tv_nsec;
}

uint64_t stamp_key(const struct stat &s, Axis axis) noexcept {
    const uint64_t fields[] = {uint64_t(s.st_dev), uint64_t(s.st_ino), uint64_t(s.st_size),
        uint64_t(s.st_mtim.tv_sec), uint64_t(s.st_mtim.tv_nsec), uint64_t(s.st_ctim.tv_sec),
        uint64_t(s.st_ctim.tv_nsec), uint64_t(axis)};
    uint64_t hash = 14695981039346656037ull;
    for (const auto value : fields) {
        for (unsigned shift = 0; shift < 64; shift += 8)
            hash = (hash ^ ((value >> shift) & 255u))*1099511628211ull;
    }
    return hash;
}

struct Reader {
    detail::File file{};
    void *worker = nullptr;
    Source source{};
    ~Reader() noexcept { close(); }
    void close() noexcept {
        if (worker) file.ops->close_worker(worker);
        if (file.ops) file.ops->close_file(file.state);
        file = {}; worker = nullptr; source = {};
    }
};

struct Selection {
    Reader reader;
    char path[PATH_MAX], matrix[PATH_MAX], index[PATH_MAX]{};
    struct stat stamps[3]{};
    OpenOptions options{};
    size_t scratch = 0;
    uint64_t generation = 0;
    bool mex = false, indexed = false;
    bool stopped = false;
    uint8_t scan = uint8_t(Status::not_ready);
    unsigned char *stage = nullptr;
    size_t stage_bytes = 0;
    uint64_t cursor = 0, delivered = 0;
    MatrixView staged{};
    ~Selection() noexcept { free(stage); }
};

constexpr uint64_t forward_plan = 0x454947415453584dull;

Range major(Block block, Layout layout) noexcept { return layout == Layout::csr ? block.rows : block.columns; }

Block block_for(MatrixInfo info, Range groups) noexcept {
    return info.layout == Layout::csr ? Block{groups, {0,info.columns}} : Block{{0,info.rows}, groups};
}

bool failed(Status status) noexcept {
    return status != Status::ok && status != Status::not_ready && status != Status::end;
}

Status stage_status(const Selection &s) noexcept {
    return Status(__atomic_load_n(&s.scan, __ATOMIC_ACQUIRE));
}

bool should_stop(void *owner) noexcept {
    return __atomic_load_n(&static_cast<Selection*>(owner)->stopped,__ATOMIC_ACQUIRE);
}

uint64_t offset_at(const MatrixView &view, uint64_t i) noexcept {
    return view.offset == ScalarType::i32 ? uint64_t(static_cast<const int32_t*>(view.offsets)[i])
                                         : uint64_t(static_cast<const int64_t*>(view.offsets)[i]);
}

bool covers(Range available, Range request) noexcept {
    return request.first >= available.first && range_fits({request.first-available.first,request.count}, available.count);
}

Status staged_plan(const Selection &selection, Range want, ReadPlan *plan) noexcept {
    const auto &s = selection.reader.source;
    const auto &data = selection.staged;
    const auto held = major(data.block, s.info.layout);
    if (!data.offsets || !covers(held, want)) return Status::not_ready;
    const uint64_t first = want.first-held.first;
    const auto status = plan_block(s.info, block_for(s.info,want), offset_at(data,first+want.count)-offset_at(data,first), plan);
    if (status == Status::ok) plan->provider[3] = forward_plan;
    return status;
}

Status stage_range(Selection &selection, Range want, ReadCounters *counts) noexcept {
    const auto &s = selection.reader.source;
    const auto &i = s.info;
    if (!want.count || want.first != selection.cursor || selection.delivered != selection.cursor || !selection.stage)
        return Status::not_ready;
    ReadPlan zero{};
    auto st = plan_block(i, block_for(i,want), 0, &zero);
    if (st != Status::ok) return st;
    const size_t vw = scalar_bytes(i.value), iw = scalar_bytes(i.index);
    const size_t start = (zero.offset_bytes+7u)&~size_t(7);
    if (start < zero.offset_bytes || start > selection.stage_bytes) return Status::capacity;
    const size_t entries = (selection.stage_bytes-start)/(vw+iw);
    const size_t value_bytes = entries*vw;
    const size_t index_bytes = entries*iw;
    // Both scalar arrays need their own alignment. Reserve one entry's worth
    // when the value array would leave the indices on an unaligned address.
    const size_t index_start = start+value_bytes;
    const size_t gap = (iw-index_start%iw)%iw;
    const size_t usable_indices = index_bytes >= gap ? index_bytes-gap : 0;
    Destination buffers{{selection.stage+start, selection.stage+index_start+gap, selection.stage,
        value_bytes, usable_indices, zero.offset_bytes}};
    MatrixView data{};
    selection.staged = {};
    st = s.read_next_into(s.context, want.count, buffers, &data, counts);
    if (st != Status::ok) return st;
    selection.staged = data;
    const auto actual = major(data.block,i.layout);
    selection.cursor = actual.first+actual.count;
    return actual.count == want.count ? Status::ok : Status::capacity;
}

Status prepare(void *owner, Block block, ReadPlan *plan, ReadCounters *counts) noexcept {
    auto &selection = *static_cast<Selection*>(owner);
    const auto &s = selection.reader.source;
    if (s.prepare) return s.prepare(s.context, block, plan, counts);
    const auto scan = stage_status(selection);
    if (failed(scan)) return scan;
    if (counts) *counts = {};
    ReadPlan empty{};
    const auto bounds = plan_block(s.info, block, 0, &empty);
    if (bounds != Status::ok || !plan) return bounds != Status::ok ? bounds : Status::invalid_argument;
    const auto want = major(block,s.info.layout);
    if (!want.count) { empty.provider[3] = forward_plan; *plan = empty; return Status::ok; }
    auto status = staged_plan(selection,want,plan);
    if (status != Status::not_ready) return status;
    status = stage_range(selection,want,counts);
    return status == Status::ok ? staged_plan(selection,want,plan) : status;
}

Status read_staged(Selection &selection, const ReadPlan &plan, Destination dst, MatrixView *view) noexcept {
    const auto &info = selection.reader.source.info;
    const auto status = check_destination(info,plan,dst);
    if (status != Status::ok) return status;
    const auto want = major(plan.block,info.layout);
    if (!want.count) {
        __builtin_memset(dst.buffers.offsets,0,plan.offset_bytes);
        *view = make_view(info,plan,dst,Validation::slice_verified);
        return Status::ok;
    }
    ReadPlan exact{};
    const auto st = staged_plan(selection,want,&exact);
    if (st != Status::ok || exact.entries != plan.entries) return Status::stale;
    const auto &data = selection.staged;
    const uint64_t first = want.first-major(data.block,info.layout).first;
    const uint64_t start = offset_at(data,first);
    if (plan.entries) {
        __builtin_memcpy(dst.buffers.values,static_cast<const unsigned char*>(data.values)+start*scalar_bytes(info.value),
            plan.value_bytes);
        __builtin_memcpy(dst.buffers.indices,static_cast<const unsigned char*>(data.indices)+start*scalar_bytes(info.index),
            plan.index_bytes);
    }
    for (uint64_t j = 0; j <= want.count; ++j) {
        const uint64_t n = offset_at(data,first+j)-start;
        if (info.offset == ScalarType::i32) static_cast<int32_t*>(dst.buffers.offsets)[j] = int32_t(n);
        else static_cast<int64_t*>(dst.buffers.offsets)[j] = int64_t(n);
    }
    if (want.first <= selection.delivered && want.first+want.count > selection.delivered)
        selection.delivered = want.first+want.count;
    *view = make_view(info,plan,dst,data.validation);
    return Status::ok;
}

Status read(void *owner, const ReadPlan &plan, Destination dst, MatrixView *view, ReadCounters *counts) noexcept {
    auto &selection = *static_cast<Selection*>(owner);
    const auto &s = selection.reader.source;
    if (plan.provider[3] != forward_plan)
        return s.read_into ? s.read_into(s.context, plan, dst, view, counts) : Status::not_ready;
    if (!view) return Status::invalid_argument;
    const auto scan = stage_status(selection);
    if (failed(scan)) return scan;
    if (counts) *counts = {};
    if (!s.prepare) return read_staged(selection,plan,dst,view);
    const auto preflight = check_destination(s.info,plan,dst);
    if (preflight != Status::ok) return preflight;
    ReadPlan indexed{};
    const auto status = s.prepare(s.context,plan.block,&indexed,counts);
    if (status != Status::ok) return status;
    if (indexed.entries != plan.entries) return Status::stale;
    return s.read_into(s.context,indexed,dst,view,counts);
}

Status read_next(void *owner, uint64_t count, Destination dst, MatrixView *view, ReadCounters *counts) noexcept {
    auto &selection = *static_cast<Selection*>(owner);
    const auto scan = stage_status(selection);
    if (failed(scan)) return scan;
    if (!view || !count) return Status::invalid_argument;
    const auto &s = selection.reader.source;
    if (!s.read_next_into) return Status::stale;
    if (selection.delivered < selection.cursor) {
        if (counts) *counts = {};
        const uint64_t remaining = selection.cursor-selection.delivered;
        ReadPlan plan{};
        const auto st = staged_plan(selection,{selection.delivered,count < remaining ? count : remaining},&plan);
        return st == Status::ok ? read_staged(selection,plan,dst,view) : st;
    }
    const auto st = s.read_next_into(s.context,count,dst,view,counts);
    if (st == Status::ok) {
        const auto actual = major(view->block,s.info.layout);
        selection.cursor = selection.delivered = actual.first+actual.count;
        selection.staged = {};
    }
    return st;
}

Status major_lengths(void *owner, Range range, uint64_t *out, size_t capacity, ReadCounters *counts) noexcept {
    const auto &s = static_cast<Selection*>(owner)->reader.source;
    return s.major_lengths ? s.major_lengths(s.context, range, out, capacity, counts) : Status::not_ready;
}

Status axis_requirements(void *owner, Axis axis, Range range, AxisRequirements *out, ReadCounters *counts) noexcept {
    const auto &s = static_cast<Selection*>(owner)->reader.source;
    return s.axis_requirements ? s.axis_requirements(s.context, axis, range, out, counts) : Status::not_ready;
}

Status read_axis(void *owner, Axis axis, Range range, AxisBuffers dst, AxisRequirements *out,
                 ReadCounters *counts) noexcept {
    const auto &s = static_cast<Selection*>(owner)->reader.source;
    return s.read_axis_into ? s.read_axis_into(s.context, axis, range, dst, out, counts) : Status::not_ready;
}

// Old descriptors keep a stable context when a refreshed one gains seeking.
Source describe(Selection &owner) noexcept {
    const auto &s = owner.reader.source;
    auto caps = s.capabilities;
    caps.independent_workers = false;
    caps.retained_scratch_bytes += owner.stage_bytes;
    const bool seek = s.prepare || owner.stage;
    return {&owner, s.info, caps, seek ? prepare : nullptr, seek ? read : nullptr,
        s.read_next_into ? read_next : nullptr, s.major_lengths ? major_lengths : nullptr,
        s.axis_requirements ? axis_requirements : nullptr, s.read_axis_into ? read_axis : nullptr};
}

bool unchanged(const Selection &s) noexcept {
    struct stat current{};
    if (stat(s.matrix, &current) || !same_file(s.stamps[0], current)) return false;
    if (!s.mex) return true;
    matrix_market::MexMembers members;
    const bool match = matrix_market::open_mex_members(s.path, &members) == Status::ok &&
        same_file(s.stamps[0], members.matrix.stamp) && same_file(s.stamps[1], members.axes[0].stamp) &&
        same_file(s.stamps[2], members.axes[1].stamp);
    matrix_market::close_mex_members(&members);
    return match;
}

Status open_reader(const Selection &s, bool indexed, size_t scratch, Reader *out) noexcept {
    auto options = s.options;
    options.index_path = indexed ? s.index : nullptr;
    options.allow_provisional = !indexed;
    const auto st = s.mex ? detail::open_mex(s.path, options, s.generation, &out->file)
                          : detail::open_matrix_market(s.path, options, s.generation, &out->file);
    if (st != Status::ok) return st;
    const size_t groups = scratch/(4*sizeof(uint64_t));
    const auto ready = out->file.ops->open_worker(out->file.state, {scratch, groups}, &out->worker, &out->source);
    if (ready != Status::ok) out->close();
    return ready;
}

Status set_paths(Selection &s, const char *path, const char *cache) noexcept {
    auto status = resolve(path, s.path, sizeof(s.path));
    if (status != Status::ok) return status;
    struct stat file{};
    if (stat(s.path, &file)) return Status::io_error;
    s.mex = S_ISDIR(file.st_mode);
    if (s.mex) {
        matrix_market::MexMembers members;
        status = matrix_market::open_mex_members(s.path, &members);
        if (status != Status::ok) return status;
        s.stamps[0] = members.matrix.stamp;
        s.stamps[1] = members.axes[0].stamp;
        s.stamps[2] = members.axes[1].stamp;
        const bool fit = join(s.path, members.matrix.gzip ? "matrix.mtx.gz" : "matrix.mtx", s.matrix);
        matrix_market::close_mex_members(&members);
        if (!fit) return Status::capacity;
        if (s.options.grouped_axis == Axis::row || s.options.row_axis.role == AxisRole::cells ||
            s.options.column_axis.role == AxisRole::features) return Status::invalid_argument;
        s.options.grouped_axis = Axis::column;
    } else {
        if (!S_ISREG(file.st_mode)) return Status::unsupported;
        s.stamps[0] = file;
        __builtin_memcpy(s.matrix, s.path, __builtin_strlen(s.path)+1);
        auto &o = s.options;
        if (o.grouped_axis == Axis::unspecified)
            o.grouped_axis = o.row_axis.role == AxisRole::cells || o.column_axis.role == AxisRole::features
                ? Axis::row : Axis::column;
        if (o.row_axis.role == AxisRole::unspecified) {
            const bool rows_are_cells = o.column_axis.role == AxisRole::features ||
                (o.column_axis.role == AxisRole::unspecified && o.grouped_axis == Axis::row);
            o.row_axis.role = rows_are_cells ? AxisRole::cells : AxisRole::features;
        }
        if (o.column_axis.role == AxisRole::unspecified)
            o.column_axis.role = o.row_axis.role == AxisRole::cells ? AxisRole::features : AxisRole::cells;
        if (o.row_axis.role == o.column_axis.role) return Status::invalid_argument;
    }
    if (s.options.index_path) {
        const size_t n = __builtin_strlen(s.options.index_path)+1;
        if (n > sizeof(s.index)) return Status::capacity;
        __builtin_memcpy(s.index, s.options.index_path, n);
    } else if (cache && *cache) {
        const int n = snprintf(s.index, sizeof(s.index), "%s/mtx-%016llx.idx", cache,
                               static_cast<unsigned long long>(stamp_key(s.stamps[0], s.options.grouped_axis)));
        if (n < 0 || size_t(n) >= sizeof(s.index)) return Status::capacity;
    }
    s.options.index_path = nullptr;
    return Status::ok;
}

Status open(const char *path, OpenOptions options, const char *cache, size_t scratch, uint64_t generation,
            void **owner, Source *source) noexcept {
    if (!owner || !source || !scratch || !generation) return Status::invalid_argument;
    Selection *s;
    try { s = new Selection; }
    catch (...) { return Status::capacity; }
    s->options = options; s->scratch = scratch; s->generation = generation;
    auto st = set_paths(*s, path, cache);
    if (st == Status::ok) {
        struct stat existing{};
        s->indexed = *s->index && !lstat(s->index, &existing);
        st = open_reader(*s, s->indexed, s->scratch, &s->reader);
        if (s->indexed && (st == Status::stale || st == Status::invalid_data)) {
            s->index[0] = 0;
            s->indexed = false;
            st = open_reader(*s, false, s->scratch, &s->reader);
        }
        if (st == Status::ok && !unchanged(*s)) st = Status::stale;
    }
    if (st != Status::ok) { delete s; return st; }
    if (s->indexed) s->scan = uint8_t(Status::ok);
    else {
        const size_t remaining = s->scratch-s->reader.source.capabilities.retained_scratch_bytes;
        if (remaining >= 64) s->stage = static_cast<unsigned char*>(malloc(remaining));
        if (s->stage) s->stage_bytes = remaining;
        if (!*s->index || !s->options.index_budget_bytes) s->scan = uint8_t(Status::end);
    }
    *owner = s; *source = describe(*s);
    return Status::ok;
}

Status advance(void *owner) noexcept {
    auto &s = *static_cast<Selection*>(owner);
    const auto previous = Status(__atomic_load_n(&s.scan, __ATOMIC_ACQUIRE));
    if (previous != Status::not_ready) return previous;
    if (!unchanged(s)) {
        __atomic_store_n(&s.scan, uint8_t(Status::stale), __ATOMIC_RELEASE);
        return Status::stale;
    }
    IndexOptions options{s.options.grouped_axis};
    options.maximum_disk_bytes = s.options.index_budget_bytes;
    options.stop_context = owner;
    options.should_stop = should_stop;
    auto st = detail::build_matrix_market_index(s.matrix, s.index, options, nullptr);
    if (!unchanged(s)) st = Status::stale;
    else if (st == Status::capacity) st = Status::end;
    else if (st == Status::io_error) {
        struct stat competing{};
        if (!lstat(s.index, &competing)) st = Status::ok;
    }
    __atomic_store_n(&s.scan, uint8_t(st), __ATOMIC_RELEASE);
    return st;
}

Status refresh(void *owner, Source *source) noexcept {
    if (!owner || !source) return Status::invalid_argument;
    auto &s = *static_cast<Selection*>(owner);
    if (!unchanged(s)) return Status::stale;
    const auto status = stage_status(s);
    if (failed(status)) return status;
    if (status == Status::ok && !s.indexed && *s.index) {
        free(s.stage);
        s.stage = nullptr;
        s.stage_bytes = 0;
        s.staged = {};
        Reader indexed;
        auto st = open_reader(s, true, s.scratch-s.reader.source.capabilities.retained_scratch_bytes, &indexed);
        if (st == Status::capacity) {
            s.reader.close();
            st = open_reader(s, true, s.scratch, &indexed);
        }
        if (st != Status::ok) return st;
        if (!unchanged(s)) return Status::stale;
        s.reader.close();
        s.reader.file = indexed.file; indexed.file = {};
        s.reader.worker = indexed.worker; indexed.worker = nullptr;
        s.reader.source = indexed.source;
        s.indexed = true;
    }
    *source = describe(s);
    return Status::ok;
}

void close(void *owner) noexcept { delete static_cast<Selection*>(owner); }

void stop(void *owner) noexcept {
    __atomic_store_n(&static_cast<Selection*>(owner)->stopped,true,__ATOMIC_RELEASE);
}

} // namespace

const Provider &matrix_market_provider() noexcept {
    static constexpr Provider provider{.matches=matches, .open=open, .advance=advance, .refresh=refresh,
        .close=close, .resolve=resolve, .stop=stop, .format=Format::matrix_market,
        .cached_stamp_covers_refresh=true};
    return provider;
}

} // namespace cellerator::io::autoload

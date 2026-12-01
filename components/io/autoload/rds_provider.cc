#include <Cellerator/io/autoload_providers.hh>
#include <Cellerator/io/buffers.hh>

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

import cellerator.io.rds;

namespace cellerator::io::autoload {
namespace {

constexpr size_t path_capacity = 4096;
constexpr unsigned axis_chunk = 1024;
constexpr uint64_t checkpoint_spacing = uint64_t(8) << 20;
constexpr size_t indexed_scratch = size_t(2) << 20;
// A live scan additionally owns a gzip decoder, its capture window, and stack scratch.
constexpr size_t live_scratch = size_t(6) << 20;
constexpr memory::placement host{memory::domain::host};

struct RdsSource {
    rds::RdsFile indexed;
    rds::ReadContext reader;
    rds::LiveFile live;
    rds::LiveReadContext live_reader;
    MatrixInfo identity{};
    struct stat stamp{};
    size_t reservation = 0;
    uint64_t index_budget = 0;
    bool indexed_ready = false, stopping = false, explicit_index = false;
    unsigned advance_state = 0;
    Status advance_status = Status::not_ready;
    char path[path_capacity]{}, index[path_capacity]{};
    rds::AxisName names[axis_chunk];
    char text[256u << 10];
};

Status status(rds::Status value) noexcept {
    switch (value) {
    case rds::Status::ok: return Status::ok;
    case rds::Status::invalid_argument: return Status::invalid_argument;
    case rds::Status::unsupported: return Status::unsupported;
    case rds::Status::stale_index: return Status::stale;
    case rds::Status::insufficient_capacity: return Status::capacity;
    case rds::Status::not_ready: return Status::not_ready;
    case rds::Status::invalid_format:
    case rds::Status::invalid_index: return Status::invalid_data;
    default: return Status::io_error;
    }
}

bool matches(const char *path, OpenOptions options) noexcept {
    if (!path || !*path) return false;
    if (options.format != Format::automatic) return options.format == Format::rds;
    const size_t size = __builtin_strlen(path);
    if (size < 4) return false;
    const char *suffix = path + size - 4;
    return suffix[0] == '.' && (suffix[1] == 'r' || suffix[1] == 'R') &&
        (suffix[2] == 'd' || suffix[2] == 'D') && (suffix[3] == 's' || suffix[3] == 'S');
}

bool ready(const RdsSource &s) noexcept {
    return __atomic_load_n(&s.indexed_ready, __ATOMIC_ACQUIRE);
}

bool continue_scan(void *state) noexcept {
    return !__atomic_load_n(&static_cast<RdsSource *>(state)->stopping, __ATOMIC_ACQUIRE);
}

void stop(void *state) noexcept {
    if (state) __atomic_store_n(&static_cast<RdsSource *>(state)->stopping, true, __ATOMIC_RELEASE);
}

Status unchanged(const RdsSource &s) noexcept {
    struct stat now{};
    if (stat(s.path, &now)) return errno == ENOENT ? Status::stale : Status::io_error;
    const auto &old = s.stamp;
    return now.st_dev == old.st_dev && now.st_ino == old.st_ino && now.st_size == old.st_size &&
        now.st_mtim.tv_sec == old.st_mtim.tv_sec && now.st_mtim.tv_nsec == old.st_mtim.tv_nsec &&
        now.st_ctim.tv_sec == old.st_ctim.tv_sec && now.st_ctim.tv_nsec == old.st_ctim.tv_nsec
        ? Status::ok : Status::stale;
}

uint64_t stamp_key(const struct stat &s) noexcept {
    const uint64_t fields[] = {uint64_t(s.st_dev), uint64_t(s.st_ino), uint64_t(s.st_size),
        uint64_t(s.st_mtim.tv_sec), uint64_t(s.st_mtim.tv_nsec), uint64_t(s.st_ctim.tv_sec),
        uint64_t(s.st_ctim.tv_nsec)};
    uint64_t hash = 14695981039346656037ull;
    for (uint64_t field : fields) {
        for (unsigned byte = 0; byte != 8; ++byte) {
            hash = (hash ^ (field & 255)) * 1099511628211ull;
            field >>= 8;
        }
    }
    return hash;
}

Status open_index(RdsSource &s) noexcept {
    auto result = status(s.indexed.open(s.path, s.index));
    if (result == Status::ok) result = status(s.reader.prepare_transfer(s.indexed));
    if (result == Status::ok) result = unchanged(s);
    if (result == Status::ok) __atomic_store_n(&s.indexed_ready, true, __ATOMIC_RELEASE);
    return result;
}

Status inspect_index(RdsSource &s, const struct stat &entry) noexcept {
    if (!S_ISREG(entry.st_mode) || entry.st_size < 0) return Status::invalid_argument;
    if (!s.explicit_index && uint64_t(entry.st_size) > s.index_budget) return Status::capacity;
    return open_index(s);
}

Status matrix_info(const RdsSource &s, bool indexed, MatrixInfo *out) noexcept {
    const auto source_status = unchanged(s);
    if (source_status != Status::ok) return source_status;
    if (!indexed && __atomic_load_n(&s.advance_state, __ATOMIC_ACQUIRE) == 2 &&
        s.advance_status != Status::ok) return s.advance_status;
    rds::FileInfo file;
    auto validation = rds::Validation::source_verified;
    if (indexed) file = s.indexed.info();
    else {
        const auto result = status(s.live.info(file, validation));
        if (result != Status::ok) return result;
    }
    *out = s.identity;
    out->rows = file.rows;
    out->columns = file.columns;
    out->stored_entries = file.entries;
    out->stored_entries_known = validation == rds::Validation::source_verified;
    return Status::ok;
}

Status matrix_requirements(RdsSource &s, bool indexed, const rds::ColumnRange &range,
                           rds::PreparedRead &prepared, rds::ReadRequirements *required) noexcept {
    if (!indexed) {
        rds::Validation validation;
        return status(s.live.requirements(&range, 1, *required, validation));
    }
    const auto result = status(s.indexed.prepare_read(&range, 1, prepared));
    if (result == Status::ok) *required = prepared.requirements();
    return result;
}

Status prepare(void *state, Block block, ReadPlan *out, ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    if (!out) return Status::invalid_argument;
    auto &s = *static_cast<RdsSource *>(state);
    const bool indexed = ready(s);
    MatrixInfo info;
    auto result = matrix_info(s, indexed, &info);
    if (result != Status::ok) return result;
    ReadPlan empty;
    result = plan_block(info, block, 0, &empty);
    if (result != Status::ok) return result;
    const rds::ColumnRange range{uint32_t(block.columns.first), uint32_t(block.columns.count)};
    rds::ReadRequirements requirements;
    rds::PreparedRead prepared;
    result = matrix_requirements(s, indexed, range, prepared, &requirements);
    return result == Status::ok ? plan_block(info, block, requirements.entries, out) : result;
}

Status read_into(void *state, const ReadPlan &plan, Destination destination, MatrixView *out,
                 ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    if (!out) return Status::invalid_argument;
    *out = {};
    auto &s = *static_cast<RdsSource *>(state);
    const bool indexed = ready(s);
    MatrixInfo info;
    auto result = matrix_info(s, indexed, &info);
    if (result != Status::ok) return result;
    result = check_destination(info, plan, destination);
    if (result != Status::ok) return result;
    const rds::ColumnRange range{uint32_t(plan.block.columns.first), uint32_t(plan.block.columns.count)};
    rds::ReadRequirements requirements;
    rds::PreparedRead prepared;
    result = matrix_requirements(s, indexed, range, prepared, &requirements);
    if (result != Status::ok) return result;
    if (requirements.entries != plan.entries) return Status::stale;

    const auto &b = destination.buffers;
    const memory::array_view<double> values{static_cast<double *>(b.values), requirements.entries, host};
    const memory::array_view<int32_t> indices{static_cast<int32_t *>(b.indices), requirements.entries, host};
    const memory::array_view<int32_t> offsets{static_cast<int32_t *>(b.offsets), requirements.offsets, host};
    const auto before = counters ? (indexed ? s.reader.stats() : s.live_reader.stats()) : rds::IoStats{};
    auto validation = rds::Validation::source_verified;
    rds::CscView view;
    result = status(indexed ? s.reader.read_into(prepared, values, indices, offsets, view)
        : s.live_reader.read_into(&range, 1, values, indices, offsets, view, validation));
    if (counters) {
        const auto after = indexed ? s.reader.stats() : s.live_reader.stats();
        counters->encoded_bytes = after.compressed_bytes - before.compressed_bytes;
        counters->decoded_bytes = after.decoded_bytes - before.decoded_bytes;
        counters->valid = encoded_bytes_valid | decoded_bytes_valid;
    }
    if (result == Status::ok) result = unchanged(s);
    if (result == Status::ok) {
        const auto checked = validation == rds::Validation::source_verified
            ? Validation::source_verified : Validation::slice_verified;
        *out = make_view(info, plan, destination, checked);
    }
    return result;
}

Status major_lengths(void *state, Range range, uint64_t *out, size_t capacity,
                     ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    auto &s = *static_cast<RdsSource *>(state);
    MatrixInfo info;
    auto result = matrix_info(s, true, &info);
    if (result != Status::ok) return result;
    if (!range_fits(range, info.columns)) return Status::invalid_argument;
    result = status(s.indexed.cell_lengths({uint32_t(range.first), uint32_t(range.count)}, {out, capacity, host}));
    return result == Status::ok ? unchanged(s) : result;
}

// Native and byte-tagged strings have no reliable non-ASCII charset. A missing
// or unconvertible label occupies a row with no fields. Empty labels have one.
size_t name_bytes(rds::AxisName name, char *out) noexcept {
    if (!name.text) return SIZE_MAX;
    const auto *text = reinterpret_cast<const unsigned char *>(name.text);
    size_t written = 0;
    for (size_t i = 0; i < name.size;) {
        const unsigned byte = text[i++];
        if (byte < 0x80) {
            if (!byte) return SIZE_MAX;
            if (out) out[written] = char(byte);
            ++written;
        } else if (name.encoding == rds::NameEncoding::latin1) {
            if (out) { out[written] = char(0xc0 | (byte >> 6)); out[written + 1] = char(0x80 | (byte & 63)); }
            written += 2;
        } else if (name.encoding == rds::NameEncoding::utf8) {
            const unsigned count = byte >= 0xc2 && byte <= 0xdf ? 1 :
                byte >= 0xe0 && byte <= 0xef ? 2 : byte >= 0xf0 && byte <= 0xf4 ? 3 : 0;
            if (!count || count > name.size - i) return SIZE_MAX;
            const unsigned next = text[i];
            if ((byte == 0xe0 && next < 0xa0) || (byte == 0xed && next >= 0xa0) ||
                (byte == 0xf0 && next < 0x90) || (byte == 0xf4 && next > 0x8f)) return SIZE_MAX;
            for (unsigned j = 0; j < count; ++j) if ((text[i + j] & 0xc0) != 0x80) return SIZE_MAX;
            if (out) __builtin_memcpy(out + written, text + i - 1, count + 1);
            i += count;
            written += count + 1;
        } else return SIZE_MAX;
    }
    return written;
}

Status read_axis(RdsSource &s, Axis axis, Range range, const AxisBuffers *buffers,
                 AxisRequirements *out, ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    if (!out || (axis != Axis::row && axis != Axis::column)) return Status::invalid_argument;
    *out = {};
    const bool indexed = ready(s);
    MatrixInfo info;
    auto result = matrix_info(s, indexed, &info);
    if (result != Status::ok) return result;
    if (!range_fits(range, axis == Axis::row ? info.rows : info.columns)) return Status::invalid_argument;
    if (buffers) {
        result = check_axis_buffers({size_t(range.count), buffers->field_capacity ? buffers->field_capacity - 1 : 0,
                                     buffers->text_capacity}, *buffers);
        if (result != Status::ok) return result;
        buffers->row_offsets[0] = buffers->field_offsets[0] = 0;
    }

    AxisRequirements required{};
    bool capacity = false;
    const auto native_axis = axis == Axis::row ? rds::Axis::features : rds::Axis::cells;
    const auto before = counters ? (indexed ? s.reader.stats() : s.live_reader.stats()) : rds::IoStats{};
    while (required.rows < range.count) {
        const size_t left = range.count - required.rows;
        uint32_t count = left < axis_chunk ? uint32_t(left) : axis_chunk;
        rds::Status native;
        do {
            const rds::ColumnRange selected{uint32_t(range.first + required.rows), count};
            size_t needed = 0;
            native = indexed ? s.reader.read_names_into(native_axis, selected, {s.names, count, host},
                {s.text, sizeof(s.text), host}, needed) : s.live_reader.read_names_into(native_axis,
                selected, {s.names, count, host}, {s.text, sizeof(s.text), host}, needed);
            if (native != rds::Status::insufficient_capacity || count == 1) break;
            count /= 2;
        } while (true);
        if (native != rds::Status::ok) return status(native);
        for (unsigned i = 0; i < count; ++i) {
            const auto name = s.names[i];
            const size_t n = name_bytes(name, nullptr);
            if (n != SIZE_MAX) {
                size_t next;
                if (__builtin_add_overflow(required.text_bytes, n, &next)) return Status::capacity;
                ++required.fields;
                if (buffers && !capacity) {
                    capacity = next > buffers->text_capacity || required.fields >= buffers->field_capacity;
                    if (!capacity) {
                        if (n) name_bytes(name, buffers->text + required.text_bytes);
                        buffers->field_offsets[required.fields] = next;
                    }
                }
                required.text_bytes = next;
            }
            ++required.rows;
            if (buffers && !capacity) buffers->row_offsets[required.rows] = required.fields;
        }
    }
    if (counters) {
        const auto after = indexed ? s.reader.stats() : s.live_reader.stats();
        counters->encoded_bytes = after.compressed_bytes - before.compressed_bytes;
        counters->decoded_bytes = after.decoded_bytes - before.decoded_bytes;
        counters->valid = encoded_bytes_valid | decoded_bytes_valid;
    }
    result = unchanged(s);
    if (result != Status::ok) return result;
    *out = required;
    return capacity ? Status::capacity : Status::ok;
}

Status axis_requirements(void *p, Axis axis, Range range, AxisRequirements *out, ReadCounters *stats) noexcept {
    return read_axis(*static_cast<RdsSource *>(p), axis, range, nullptr, out, stats);
}

Status read_axis_into(void *p, Axis axis, Range range, AxisBuffers b, AxisRequirements *out,
                      ReadCounters *stats) noexcept {
    return read_axis(*static_cast<RdsSource *>(p), axis, range, &b, out, stats);
}

Source descriptor(RdsSource &s, MatrixInfo info, bool indexed) noexcept {
    return {&s, info, {false, 0, s.reservation}, prepare, read_into, nullptr,
        indexed ? major_lengths : nullptr, axis_requirements, read_axis_into};
}

Status refresh(void *p, Source *out) noexcept {
    if (!p || !out) return Status::invalid_argument;
    auto &s = *static_cast<RdsSource *>(p);
    MatrixInfo info;
    const bool indexed = ready(s);
    const auto result = matrix_info(s, indexed, &info);
    if (result == Status::ok) *out = descriptor(s, info, indexed);
    return result;
}

Status scan(RdsSource &s) noexcept {
    const auto source_status = unchanged(s);
    if (source_status != Status::ok) return source_status;
    int lock = -1;
    if (!s.explicit_index && *s.index && s.index_budget) {
        char path[path_capacity];
        const int length = snprintf(path, sizeof(path), "%s.lock", s.index);
        if (length < 0 || size_t(length) >= sizeof(path)) return Status::capacity;
        lock = ::open(path, O_WRONLY | O_CLOEXEC | O_NOFOLLOW | O_CREAT, 0600);
        if (lock < 0) return Status::io_error;
        while (flock(lock, LOCK_EX | LOCK_NB)) {
            if ((errno != EWOULDBLOCK && errno != EINTR) || !continue_scan(&s)) {
                close(lock);
                return Status::io_error;
            }
            constexpr timespec delay{0, 10000000};
            nanosleep(&delay, nullptr);
        }
    }
    Status result = Status::io_error;
    if (continue_scan(&s)) {
        struct stat stamp{};
        if (*s.index) {
            if (!lstat(s.index, &stamp)) {
                result = inspect_index(s, stamp);
                if (result == Status::ok || s.explicit_index) {
                    if (lock >= 0) close(lock);
                    return result;
                }
                s.index[0] = 0;
            } else if (errno != ENOENT) {
                if (lock >= 0) close(lock);
                return Status::io_error;
            }
        }
        rds::IoStats stats;
        result = status(s.live.scan(*s.index ? s.index : nullptr, checkpoint_spacing,
                                    s.index_budget, stats, continue_scan, &s));
        if (result == Status::io_error && *s.index && continue_scan(&s) && !lstat(s.index, &stamp)) {
            // An independently built explicit sidecar may have won the atomic link.
            const auto retry = inspect_index(s, stamp);
            if (retry == Status::ok) result = retry;
        }
    }
    if (lock >= 0) close(lock);
    return result == Status::ok ? unchanged(s) : result;
}

Status advance(void *p) noexcept {
    if (!p) return Status::invalid_argument;
    auto &s = *static_cast<RdsSource *>(p);
    if (ready(s)) return Status::ok;
    unsigned idle = 0;
    if (!__atomic_compare_exchange_n(&s.advance_state, &idle, 1, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
        return idle == 2 ? s.advance_status : Status::not_ready;
    s.advance_status = scan(s);
    __atomic_store_n(&s.advance_state, 2, __ATOMIC_RELEASE);
    return s.advance_status;
}

Status init(RdsSource &s, const char *path, OpenOptions options, const char *cache,
            size_t scratch, uint64_t generation, Source *out) noexcept {
    if (__builtin_strlen(path) >= sizeof(s.path) || !realpath(path, s.path) ||
        stat(s.path, &s.stamp) || !S_ISREG(s.stamp.st_mode) || s.stamp.st_size < 0) return Status::io_error;
    s.identity.generation = generation;
    s.identity.row_axis = {options.row_axis.id, AxisRole::features};
    s.identity.column_axis = {options.column_axis.id, AxisRole::cells};
    s.identity.layout = Layout::csc;
    s.identity.value = ScalarType::f64;
    s.identity.index = s.identity.offset = ScalarType::i32;
    s.index_budget = options.index_budget_bytes;

    if (options.index_path) {
        s.explicit_index = true;
        const int n = snprintf(s.index, sizeof(s.index), "%s", options.index_path);
        if (n <= 0 || size_t(n) >= sizeof(s.index)) return Status::invalid_argument;
    } else if (cache && *cache && s.index_budget) {
        const int n = snprintf(s.index, sizeof(s.index), "%s/%016llx.rdsidx", cache,
            static_cast<unsigned long long>(stamp_key(s.stamp)));
        if (n < 0 || size_t(n) + sizeof(".lock") > sizeof(s.index)) return Status::capacity;
    }

    if (*s.index) {
        struct stat stamp{};
        if (!lstat(s.index, &stamp)) {
            const auto result = inspect_index(s, stamp);
            if (result == Status::ok) {
                s.reservation = indexed_scratch;
                return refresh(&s, out);
            }
            if (s.explicit_index) return result;
            s.index[0] = 0;
        } else if (errno != ENOENT) return Status::io_error;
    }
    if (scratch < live_scratch) return Status::capacity;
    auto result = status(s.live.open(s.path));
    if (result == Status::ok) result = status(s.live_reader.prepare_transfer(s.live));
    if (result == Status::ok) result = unchanged(s);
    if (result != Status::ok) return result;
    s.reservation = live_scratch;
    *out = descriptor(s, s.identity, false);
    return Status::ok;
}

Status open(const char *path, OpenOptions options, const char *cache, size_t scratch,
            uint64_t generation, void **owner, Source *out) noexcept {
    if (!path || !*path || !generation || !owner || !out || options.array ||
        (options.grouped_axis != Axis::unspecified && options.grouped_axis != Axis::column) ||
        (options.row_axis.role != AxisRole::unspecified && options.row_axis.role != AxisRole::features) ||
        (options.column_axis.role != AxisRole::unspecified && options.column_axis.role != AxisRole::cells))
        return Status::invalid_argument;
    if (scratch < indexed_scratch) return Status::capacity;
    RdsSource *source;
    try { source = new RdsSource; }
    catch (...) { return Status::capacity; }
    const auto result = init(*source, path, options, cache, scratch, generation, out);
    if (result != Status::ok) { delete source; return result; }
    *owner = source;
    return Status::ok;
}

} // namespace

const Provider &rds_provider() noexcept {
    static constexpr Provider provider{.matches=matches, .open=open, .advance=advance, .refresh=refresh,
        .close=+[](void *p) noexcept { delete static_cast<RdsSource *>(p); }, .stop=stop, .format=Format::rds};
    return provider;
}

} // namespace cellerator::io::autoload

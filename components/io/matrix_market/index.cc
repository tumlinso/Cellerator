#include "index.hh"
#include "../provider.hh"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cellerator::io::matrix_market {
namespace {


constexpr uint64_t index_tag = 0x3158444958544D43ULL;
constexpr uint64_t index_version = 1;

// Native-endian and bound to one physical source. Checkpoints precede groups
// so the gzip scanner can append checkpoints before the group count is known.
struct IndexHeader {
    uint64_t tag, version;
    Stamp source;
    uint64_t rows, columns, entries, axis, value, gzip;
    uint64_t decoded_bytes, checkpoints, checksum;
};

static_assert(sizeof(IndexHeader) == 144 && sizeof(Group) == 16 && sizeof(GzipCheckpoint) == 32792);
static_assert(sizeof(off_t) >= sizeof(int64_t) && sizeof(z_off_t) >= sizeof(int64_t));

struct Fd {
    int fd = -1;
    ~Fd() noexcept { if (fd >= 0) close(fd); }
};

struct Temporary {
    char name[PATH_MAX];
    Fd file;
    bool linked = false;

    ~Temporary() noexcept { if (linked) unlink(name); }

    bool create(const char *path) noexcept {
        constexpr char suffix[] = ".tmp.XXXXXX";
        const size_t length = __builtin_strlen(path);
        if (length > sizeof(name)-sizeof(suffix)) return false;
        __builtin_memcpy(name, path, length);
        __builtin_memcpy(name+length, suffix, sizeof(suffix));
        file.fd = mkostemp(name, O_CLOEXEC);
        linked = file.fd >= 0;
        return linked;
    }
};

bool read_at(int fd, uint64_t at, void *out, size_t bytes) noexcept {
    auto *p = static_cast<unsigned char*>(out);
    while (bytes) {
        const ssize_t n = pread(fd, p, bytes, off_t(at));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        at += uint64_t(n); p += n; bytes -= size_t(n);
    }
    return true;
}

bool write_all(int fd, const void *data, size_t bytes) noexcept {
    auto *p = static_cast<const unsigned char*>(data);
    while (bytes) {
        const ssize_t n = write(fd, p, bytes);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n; bytes -= size_t(n);
    }
    return true;
}

bool extent(uint64_t majors, uint64_t points, uint64_t *group_at, uint64_t *bytes) noexcept {
    uint64_t groups, checkpoints, group_bytes;
    return !__builtin_add_overflow(majors, 1, &groups) &&
           !__builtin_mul_overflow(points, sizeof(GzipCheckpoint), &checkpoints) &&
           !__builtin_add_overflow(sizeof(IndexHeader), checkpoints, group_at) &&
           !__builtin_mul_overflow(groups, sizeof(Group), &group_bytes) &&
           !__builtin_add_overflow(*group_at, group_bytes, bytes) && *bytes <= PTRDIFF_MAX;
}

uLong header_crc(IndexHeader h) noexcept {
    h.checksum = 0;
    return crc32_z(0, reinterpret_cast<const Bytef*>(&h), sizeof(h));
}

template<class T>
bool read_payload(int fd, uint64_t &at, uLong &crc, T *out, size_t count) noexcept {
    const size_t n = count*sizeof(T);
    if (!read_at(fd, at, out, n)) return false;
    at += n;
    crc = crc32_z(crc, reinterpret_cast<const Bytef*>(out), n);
    return true;
}

Status validate(int fd, const Header &expected, const IndexHeader &h) noexcept {
    uint64_t at = sizeof(h);
    uLong crc = header_crc(h);
    {
        GzipCheckpoint points[4];
        uint64_t decoded = 0, compressed = 0;
        for (uint64_t i = 0; i < h.checkpoints;) {
            const size_t n = h.checkpoints-i < 4 ? size_t(h.checkpoints-i) : 4;
            if (!read_payload(fd, at, crc, points, n)) return Status::io_error;
            for (size_t j = 0; j < n; ++j, ++i) {
                const auto &p = points[j];
                if (!p.compressed || p.compressed >= h.source.bytes || p.decoded > h.decoded_bytes ||
                    p.bits > 7 || p.history_size > gzip_history_bytes || p.history_size > p.decoded ||
                    (i ? p.decoded <= decoded || p.compressed < compressed : p.decoded != 0))
                    return Status::invalid_data;
                decoded = p.decoded; compressed = p.compressed;
            }
        }
    }
    {
        Group groups[2048], previous{};
        const uint64_t count = major_count(expected)+1;
        for (uint64_t i = 0; i < count;) {
            const size_t n = count-i < 2048 ? size_t(count-i) : 2048;
            if (!read_payload(fd, at, crc, groups, n)) return Status::io_error;
            for (size_t j = 0; j < n; ++j, ++i) {
                const auto g = groups[j];
                if (g.offset > h.decoded_bytes || g.entries > h.entries ||
                    (i ? g.offset < previous.offset || g.entries < previous.entries ||
                         (g.offset == previous.offset) != (g.entries == previous.entries) : g.entries != 0))
                    return Status::invalid_data;
                previous = g;
            }
        }
        if (previous.offset != h.decoded_bytes || previous.entries != h.entries) return Status::invalid_data;
    }
    return crc == h.checksum ? Status::ok : Status::invalid_data;
}

struct Writer {
    Writer(int output, int group_file, IndexOptions options) noexcept
        : output(output), group_file(group_file), options(options) {}

    int output, group_file;
    IndexOptions options;
    uint64_t used = sizeof(IndexHeader), checkpoints = 0, groups = 0;
    uLong crc = 0;
    Status failure = Status::ok;
    Group pending[2048];
    size_t count = 0;

    bool stopped() noexcept {
        if (!options.should_stop || !options.should_stop(options.stop_context)) return false;
        failure = Status::end;
        return true;
    }

    bool write(int fd, const void *data, size_t bytes) noexcept {
        if (stopped()) return false;
        if (bytes > options.maximum_disk_bytes-used) {
            failure = Status::capacity;
            return false;
        }
        if (!write_all(fd, data, bytes)) {
            failure = errno == ENOSPC || errno == EDQUOT ? Status::capacity : Status::io_error;
            return false;
        }
        used += bytes;
        return true;
    }

    bool append(const void *data, size_t bytes) noexcept {
        if (!write(output, data, bytes)) return false;
        crc = crc32_z(crc, static_cast<const Bytef*>(data), bytes);
        return true;
    }

    bool flush() noexcept {
        if (!count) return true;
        const size_t bytes = count*sizeof(Group);
        const bool ok = group_file == output ? append(pending, bytes) : write(group_file, pending, bytes);
        count = 0;
        return ok;
    }

    bool push_through(uint64_t last, Group g) noexcept {
        while (groups <= last) {
            pending[count++] = g;
            ++groups;
            if (count == sizeof(pending)/sizeof(*pending) && !flush()) return false;
        }
        return true;
    }

    bool finish_groups() noexcept {
        if (!flush()) return false;
        if (group_file == output) return true;
        for (uint64_t at = 0, end = groups*sizeof(Group); at < end;) {
            const size_t bytes = end-at < sizeof(pending) ? size_t(end-at) : sizeof(pending);
            if (!read_at(group_file, at, pending, bytes) || !append(pending, bytes)) return false;
            at += bytes;
        }
        return true;
    }
};

bool checkpoint(void *opaque, const GzipCheckpoint &p) noexcept {
    auto &writer = *static_cast<Writer*>(opaque);
    if (!writer.append(&p, sizeof(p))) return false;
    ++writer.checkpoints;
    return true;
}

Status scan_groups(Text &text, Axis axis, Writer &writer, IndexHeader *index) noexcept {
    Header h{};
    auto st = read_header(text, axis, &h);
    if (st != Status::ok) return st;
    const uint64_t majors = major_count(h);
    uint64_t group_at, bytes;
    if (!extent(majors, writer.checkpoints, &group_at, &bytes)) return Status::capacity;
    const uint64_t groups_bytes = bytes-group_at;
    const uint64_t budget = writer.options.maximum_disk_bytes;
    if (bytes > budget || (writer.group_file != writer.output && groups_bytes > budget-bytes))
        return Status::capacity;
    NumericLocale locale;
    if (!locale.prepare(h.value)) return Status::capacity;

    uint64_t entries = 0, previous = 0;
    Entry entry{};
    while ((st = next_entry(text, h, locale.value, &entry)) == Status::ok) {
        if (!(entries & 1023u) && writer.stopped()) return Status::end;
        if (entries == h.entries) return Status::invalid_data;
        if (entries && entry.major < previous) return Status::unsupported;
        if (!writer.push_through(entry.major, {entry.offset, entries})) return Status::io_error;
        ++entries;
        previous = entry.major;
    }
    if (st != Status::end) return st;
    if (entries != h.entries) return Status::invalid_data;
    const uint64_t end = text.position();
    if (!extent(majors, writer.checkpoints, &group_at, &bytes) || end > INT64_MAX) return Status::capacity;
    if (!writer.push_through(majors, {end, entries}) || !writer.finish_groups()) return Status::io_error;

    index->rows = h.rows; index->columns = h.columns; index->entries = h.entries;
    index->axis = uint64_t(h.axis); index->value = uint64_t(h.value);
    index->decoded_bytes = end; index->checkpoints = writer.checkpoints;
    index->checksum = crc32_combine(header_crc(*index), writer.crc, z_off_t(bytes-sizeof(*index)));
    return Status::ok;
}

Status make_index(int fd, const Stamp &source, bool gzip, const char *path,
                  IndexOptions options, ReadCounters *counters) noexcept {
    if (options.maximum_disk_bytes < sizeof(IndexHeader)) return Status::capacity;
    if (options.should_stop && options.should_stop(options.stop_context)) return Status::end;
    Temporary output, spool;
    if (!output.create(path)) return errno == ENOSPC || errno == EDQUOT ? Status::capacity : Status::io_error;
    if (gzip) {
        if (!spool.create(path) || unlink(spool.name)) return Status::io_error;
        spool.linked = false;
    }
    IndexHeader header{};
    if (!write_all(output.file.fd, &header, sizeof(header))) return Status::io_error;
    header.tag = index_tag; header.version = index_version;
    header.source = source; header.gzip = gzip;
    Writer writer{output.file.fd, gzip ? spool.file.fd : output.file.fd, options};
    Text text;
    GzipScan scan;
    if (gzip) {
        if (!scan.initialize(fd, options.checkpoint_spacing_bytes, checkpoint, &writer)) return Status::io_error;
        text.gzip(scan);
    } else text.plain(fd, 0, source.bytes);

    const auto st = scan_groups(text, options.grouped_axis, writer, &header);
    if (counters) {
        if (gzip) {
            const auto stats = scan.stats();
            counters->encoded_bytes = stats.compressed_bytes;
            counters->decoded_bytes = stats.decoded_bytes;
            counters->valid = encoded_bytes_valid | decoded_bytes_valid;
        } else {
            counters->backend_reads = text.reads();
            counters->backend_bytes = text.bytes_read();
            counters->valid = backend_reads_valid | backend_bytes_valid;
        }
    }
    if (writer.failure != Status::ok) return writer.failure;
    if (st != Status::ok) return st;
    if (lseek(output.file.fd, 0, SEEK_SET) != 0 || !write_all(output.file.fd, &header, sizeof(header)) ||
        fsync(output.file.fd)) return Status::io_error;
    Stamp now{};
    if (!file_stamp(fd, &now)) return Status::io_error;
    if (!same_stamp(now, source)) return Status::stale;
    if (writer.stopped()) return Status::end;
    return link(output.name, path) ? Status::io_error : Status::ok;
}

} // namespace

Index::~Index() noexcept {
    if (mapping_bytes_) munmap(mapping_, mapping_bytes_);
}

Status Index::open(const char *path, const Header &expected, const Stamp &source, bool gzip) noexcept {
    if (!path || !*path) return Status::invalid_argument;
    Fd index{::open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
    Stamp stamp{};
    if (!file_stamp(index.fd, &stamp)) return Status::io_error;
    IndexHeader h{};
    if (stamp.bytes < sizeof(h)) return Status::invalid_data;
    if (!read_at(index.fd, 0, &h, sizeof(h))) return Status::io_error;
    if (h.tag != index_tag || h.version != index_version) return Status::invalid_data;
    if (!same_stamp(h.source, source)) return Status::stale;
    uint64_t group_at, bytes;
    if (h.rows != expected.rows || h.columns != expected.columns || h.entries != expected.entries ||
        h.axis != uint64_t(expected.axis) || h.value != uint64_t(expected.value) || h.gzip != uint64_t(gzip) ||
        bool(h.checkpoints) != gzip || h.decoded_bytes > INT64_MAX || (!gzip && h.decoded_bytes != source.bytes) ||
        !extent(major_count(expected), h.checkpoints, &group_at, &bytes) || bytes != stamp.bytes)
        return Status::invalid_data;
    const auto st = validate(index.fd, expected, h);
    if (st != Status::ok) return st;
    void *data = mmap(nullptr, size_t(bytes), PROT_READ, MAP_PRIVATE, index.fd, 0);
    if (data == MAP_FAILED) return Status::io_error;
    Stamp now{};
    if (!file_stamp(index.fd, &now) || !same_stamp(stamp, now)) {
        munmap(data, size_t(bytes));
        return Status::stale;
    }
    if (mapping_bytes_) munmap(mapping_, mapping_bytes_);
    mapping_ = data; mapping_bytes_ = size_t(bytes);
    const auto *p = static_cast<const unsigned char*>(data);
    groups = reinterpret_cast<const Group*>(p+group_at);
    points = gzip ? reinterpret_cast<const GzipCheckpoint*>(p+sizeof(h)) : nullptr;
    point_count = size_t(h.checkpoints);
    return Status::ok;
}

} // namespace cellerator::io::matrix_market

namespace cellerator::io::detail {

Status build_matrix_market_index(const char *path, const char *index_path, IndexOptions options,
                                 ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    if (!path || !*path || !index_path || !*index_path || !options.checkpoint_spacing_bytes ||
        (options.grouped_axis != Axis::row && options.grouped_axis != Axis::column)) return Status::invalid_argument;
    struct stat existing{};
    if (!lstat(index_path, &existing) || errno != ENOENT) return Status::io_error;
    const matrix_market::Fd source{::open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
    matrix_market::Stamp stamp{};
    bool gzip;
    const auto st = matrix_market::identify(source.fd, &stamp, &gzip);
    return st == Status::ok ? matrix_market::make_index(source.fd, stamp, gzip, index_path, options, counters) : st;
}

} // namespace cellerator::io::detail

#include "rds_index.hh"
#include "dgcmatrix_rds.hh"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cellerator::io::rds::detail {

struct ReplayOffsets {
    pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    GzipCursor cursor;
    unsigned char discard[gzip_io_bytes];

    ~ReplayOffsets() noexcept { pthread_mutex_destroy(&lock); }
};

struct LiveIndex {
    mutable pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    FileIdentity source{};
    LiveSnapshot progress{};
    GzipStats scan_stats{};
    IndexStatus result = IndexStatus::not_ready;
    bool started = false;
    bool capture_pending = false;
    uint64_t capture_start = 0;
    size_t capture_size = 0, captured = 0;
    // One requested decompressed span per active scan. Larger spans use the
    // checkpoints, so speculative capture never grows with the source.
    static constexpr size_t capture_capacity = 2*1024*1024;
    unsigned char* capture = nullptr;
    GzipCheckpoint initial_checkpoint{};
    ReplayOffsets *replay = nullptr;
};

namespace {

constexpr uint64_t index_tag = 0x3158444953445243ULL;
constexpr uint64_t index_version = 1;
constexpr size_t index_read_bytes = 256*1024;
static_assert(sizeof(GzipCheckpoint) == 32792);
static_assert(sizeof(IndexHeader) == 176);
static_assert(sizeof(off_t) >= sizeof(int64_t) && sizeof(z_off_t) >= sizeof(int64_t));

struct Fd {
    int fd;
    ~Fd() { if (fd >= 0) close(fd); }
    int release() noexcept { int result = fd; fd = -1; return result; }
};

struct LiveGuard {
    explicit LiveGuard(pthread_mutex_t& mutex) noexcept : lock(mutex) { pthread_mutex_lock(&lock); }
    ~LiveGuard() noexcept { pthread_mutex_unlock(&lock); }
    pthread_mutex_t& lock;
};

struct Spool {
    explicit Spool(bool enabled) noexcept : file(enabled ? tmpfile() : nullptr) {}
    FILE *file;
    ~Spool() { if (file) fclose(file); }
};

struct TemporaryIndex {
    char *path = nullptr;
    int fd = -1;
    ~TemporaryIndex() {
        if (fd >= 0) {
            close(fd);
            unlink(path);
        }
        free(path);
    }

    bool create(const char *final_path) noexcept {
        constexpr char suffix[] = ".tmp.XXXXXX";
        size_t length = __builtin_strlen(final_path);
        if (length > SIZE_MAX - sizeof(suffix)) return false;
        path = static_cast<char*>(malloc(length + sizeof(suffix)));
        if (!path) return false;
        __builtin_memcpy(path, final_path, length);
        __builtin_memcpy(path + length, suffix, sizeof(suffix));
        fd = mkstemp(path);
        return fd >= 0;
    }
};

struct Mapping {
    void *data;
    size_t bytes;
    ~Mapping() { if (data != MAP_FAILED) munmap(data, bytes); }
    void release() noexcept { data = MAP_FAILED; }
};

bool identity(int fd, FileIdentity& id) noexcept {
    struct stat info{};
    if (fstat(fd, &info) || !S_ISREG(info.st_mode) || info.st_size < 0) return false;
    id = {uint64_t(info.st_dev), uint64_t(info.st_ino), uint64_t(info.st_size),
          uint64_t(info.st_mtim.tv_sec), uint64_t(info.st_mtim.tv_nsec),
          uint64_t(info.st_ctim.tv_sec), uint64_t(info.st_ctim.tv_nsec)};
    return true;
}

bool same_file(const FileIdentity& a, const FileIdentity& b) noexcept {
    return a.device == b.device && a.inode == b.inode && a.bytes == b.bytes &&
           a.modified_sec == b.modified_sec && a.modified_nsec == b.modified_nsec &&
           a.changed_sec == b.changed_sec && a.changed_nsec == b.changed_nsec;
}

bool write_all(int fd, const void *bytes, size_t size) noexcept {
    auto *data = static_cast<const unsigned char*>(bytes);
    while (size) {
        ssize_t n = write(fd, data, size);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        data += n;
        size -= size_t(n);
    }
    return true;
}

struct IndexWriter {
    int fd;
    FILE *offsets, *names;
    LiveIndex *live;
    uint64_t budget;
    uint64_t checkpoints = 0, offset_count = 0, name_counts[2]{};
    uint64_t name_start[2]{};
    uLong crc = 0;
    bool replay = false, initial = false;
};

bool retain_index(IndexWriter &w, uint64_t checkpoints, uint64_t offsets, uint64_t names) noexcept {
    if (w.replay) return false;
    if (w.budget == UINT64_MAX) return true;
    // At finish, the offset and name spools coexist with their index copies.
    uint64_t bytes, offset_bytes, name_bytes;
    w.replay = __builtin_mul_overflow(checkpoints, sizeof(GzipCheckpoint), &bytes) ||
        __builtin_mul_overflow(offsets, 2 * sizeof(int32_t), &offset_bytes) ||
        __builtin_mul_overflow(names, 2 * sizeof(uint64_t), &name_bytes) ||
        __builtin_add_overflow(bytes, sizeof(IndexHeader) + 7, &bytes) ||
        __builtin_add_overflow(bytes, offset_bytes, &bytes) ||
        __builtin_add_overflow(bytes, name_bytes, &bytes) || bytes > w.budget;
    return !w.replay;
}

bool write_payload(IndexWriter& writer, const void *data, size_t bytes) noexcept {
    if (!write_all(writer.fd, data, bytes)) return false;
    writer.crc = crc32_z(writer.crc, static_cast<const Bytef*>(data), bytes);
    return true;
}

bool copy_spool(FILE *from, IndexWriter& writer, uint64_t bytes) noexcept {
    if (!bytes) return true;
    if (fseek(from, 0, SEEK_SET)) return false;
    unsigned char buffer[64*1024];
    while (bytes) {
        size_t count = bytes < sizeof(buffer) ? size_t(bytes) : sizeof(buffer);
        if (fread(buffer, 1, count, from) != count || !write_payload(writer, buffer, count)) return false;
        bytes -= count;
    }
    return true;
}

bool write_checkpoint(void *opaque, const GzipCheckpoint& checkpoint) noexcept {
    auto& writer = *static_cast<IndexWriter*>(opaque);
    if (writer.live && writer.live->replay && !writer.initial) {
        writer.live->initial_checkpoint = checkpoint;
        writer.initial = true;
    }
    if (!retain_index(writer, writer.checkpoints + 1, writer.offset_count,
                      writer.name_counts[0] + writer.name_counts[1])) return true;
    if (!write_payload(writer, &checkpoint, sizeof(checkpoint))) return false;
    ++writer.checkpoints;
    return true;
}

bool spool_offsets(void *opaque, const int32_t *values, size_t count) noexcept {
    auto& writer = *static_cast<IndexWriter*>(opaque);
    if (retain_index(writer, writer.checkpoints, writer.offset_count + count,
                     writer.name_counts[0] + writer.name_counts[1]) &&
        fwrite(values, sizeof(*values), count, writer.offsets) != count) return false;
    writer.offset_count += count;
    return true;
}

bool spool_name(void *opaque, unsigned axis, uint64_t offset) noexcept {
    auto& writer = *static_cast<IndexWriter*>(opaque);
    if (!writer.name_counts[axis]) writer.name_start[axis] = offset;
    if (retain_index(writer, writer.checkpoints, writer.offset_count,
                     writer.name_counts[0] + writer.name_counts[1] + 1) &&
        fwrite(&offset, sizeof(offset), 1, writer.names) != 1) return false;
    ++writer.name_counts[axis];
    return true;
}

struct ScanInput {
    GzipScan& gzip;
    IndexWriter& writer;
    LiveIndex* live;
    ScanGate gate;
    void* context;
    uint64_t consumed = 0;
    size_t since_progress = 0;
    bool cancelled = false;

    bool wants(uint64_t end) const noexcept {
        if (!__atomic_load_n(&live->capture_pending, __ATOMIC_ACQUIRE)) return false;
        LiveGuard hold(live->lock);
        const auto next = live->capture_start + live->captured;
        if (next < consumed) {
            live->capture_size = live->captured = 0;
            __atomic_store_n(&live->capture_pending, false, __ATOMIC_RELEASE);
            return false;
        }
        return next < end;
    }

    void capture(const unsigned char* bytes, size_t count) noexcept {
        LiveGuard hold(live->lock);
        const uint64_t next = live->capture_start + live->captured;
        if (next < consumed || next >= consumed + count || live->captured == live->capture_size)
            return;
        const size_t start = size_t(next - consumed);
        const size_t left = live->capture_size - live->captured;
        const size_t n = left < count - start ? left : count - start;
        __builtin_memcpy(live->capture + live->captured, bytes + start, n);
        live->captured += n;
        if (live->captured == live->capture_size)
            __atomic_store_n(&live->capture_pending, false, __ATOMIC_RELEASE);
    }

    bool publish(const DgcMatrixLayout* layout = nullptr) noexcept {
        if (!live) return true;
        if ((writer.offsets && fflush(writer.offsets)) || (writer.names && fflush(writer.names))) return false;
        {
            LiveGuard hold(live->lock);
            auto& p = live->progress;
            if (layout) p.layout = *layout;
            p.decoded = consumed;
            p.initial_checkpoint = writer.initial ? &live->initial_checkpoint : nullptr;
            p.checkpoints = writer.checkpoints ? writer.checkpoints : writer.initial;
            p.offsets = writer.offset_count;
            p.names[0] = writer.name_counts[0];
            p.names[1] = writer.name_counts[1];
            p.name_start[0] = writer.name_start[0];
            p.name_start[1] = writer.name_start[1];
            p.replay = writer.replay;
            live->scan_stats = gzip.stats();
        }
        if (gate && !gate(context)) {
            cancelled = true;
            return false;
        }
        return true;
    }

    static bool take(void* opaque, void* out, size_t bytes) noexcept {
        auto& s = *static_cast<ScanInput*>(opaque);
        size_t got;
        if (!s.live) return s.gzip.read(out, bytes, got) && got == bytes;
        auto* p = static_cast<unsigned char*>(out);
        while (bytes) {
            const size_t remaining = gzip_io_bytes - s.since_progress;
            const size_t step = bytes < remaining ? bytes : remaining;
            unsigned char captured[gzip_io_bytes];
            const bool capture = s.wants(s.consumed + step);
            auto* target = p || !capture ? p : captured;
            if (!s.gzip.read(target, step, got) || got != step) return false;
            if (capture) s.capture(target, step);
            s.consumed += step;
            s.since_progress += step;
            if (p) p += step;
            bytes -= step;
            if (s.since_progress == gzip_io_bytes) {
                s.since_progress = 0;
                if (!s.publish()) return false;
            }
        }
        return true;
    }

    static bool offsets(void* opaque, const int32_t* values, size_t count) noexcept {
        return spool_offsets(&static_cast<ScanInput*>(opaque)->writer, values, count);
    }

    static bool name(void* opaque, unsigned axis, uint64_t offset) noexcept {
        return spool_name(&static_cast<ScanInput*>(opaque)->writer, axis, offset);
    }

    static bool layout(void* opaque, const DgcMatrixLayout& layout) noexcept {
        return static_cast<ScanInput*>(opaque)->publish(&layout);
    }
};

IndexStatus scan_status(XdrStatus status) noexcept {
    if (status == XdrStatus::unsupported) return IndexStatus::unsupported;
    if (status == XdrStatus::io_error) return IndexStatus::io_error;
    return IndexStatus::invalid_format;
}

uint64_t aligned_names(uint64_t offsets_at, uint64_t offset_count) noexcept {
    return (offsets_at + offset_count*sizeof(int32_t) + 7) & ~uint64_t(7);
}

uLong header_checksum(const IndexHeader& h) noexcept {
    return crc32_z(0, reinterpret_cast<const Bytef*>(&h), offsetof(IndexHeader, checksum));
}

bool read_at(int fd, uint64_t at, void *out, size_t bytes) noexcept {
    auto *data = static_cast<unsigned char*>(out);
    while (bytes) {
        ssize_t n = pread(fd, data, bytes, off_t(at));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        at += uint64_t(n);
        data += n;
        bytes -= size_t(n);
    }
    return true;
}

bool read_payload(int fd, uint64_t& at, uLong& crc, void *out, size_t bytes) noexcept {
    if (!read_at(fd, at, out, bytes)) return false;
    crc = crc32_z(crc, static_cast<Bytef*>(out), bytes);
    at += bytes;
    return true;
}

bool valid_layout(const IndexHeader& h, uint64_t bytes) noexcept {
    if (h.tag != index_tag || h.version != index_version || h.index_bytes != bytes ||
        !h.checkpoint_count || h.checkpoint_count > (bytes - sizeof(h))/sizeof(GzipCheckpoint) ||
        h.rows > INT32_MAX || h.columns > INT32_MAX || h.entries > INT32_MAX) return false;
    if (h.offsets_at != sizeof(h) + h.checkpoint_count*sizeof(GzipCheckpoint)) return false;
    const uint64_t offsets_size = (h.columns + 1)*sizeof(int32_t);
    if (offsets_size > bytes - h.offsets_at ||
        h.names_at != aligned_names(h.offsets_at, h.columns + 1) || h.names_at > bytes)
        return false;

    const uint64_t extents[] = {h.rows, h.columns};
    for (unsigned axis = 0; axis < 2; ++axis) {
        uint64_t maximum = (extents[axis] + name_checkpoint_stride - 1)/name_checkpoint_stride;
        if (h.name_count[axis] && h.name_count[axis] != maximum) return false;
    }
    if (bytes - h.names_at != (h.name_count[0] + h.name_count[1])*sizeof(uint64_t) ||
        h.row_indices > h.decoded || h.values > h.decoded ||
        h.entries*sizeof(int32_t) > h.decoded - h.row_indices ||
        h.entries*sizeof(double) > h.decoded - h.values) return false;

    return true;
}

IndexStatus validate_payload(int fd, const IndexHeader& h) noexcept {
    uint64_t at = sizeof(h);
    uLong crc = header_checksum(h);
    {
        GzipCheckpoint points[index_read_bytes/sizeof(GzipCheckpoint)];
        constexpr size_t capacity = sizeof(points)/sizeof(*points);
        uint64_t decoded = 0, compressed = 0;
        for (uint64_t i = 0; i < h.checkpoint_count;) {
            uint64_t left = h.checkpoint_count - i;
            size_t n = left < capacity ? size_t(left) : capacity;
            if (!read_payload(fd, at, crc, points, n*sizeof(*points))) return IndexStatus::io_error;
            for (size_t j = 0; j < n; ++j, ++i) {
                const auto& point = points[j];
                if (point.decoded > h.decoded || point.compressed >= h.source.bytes ||
                    point.bits > 7 || (point.bits && !point.compressed) ||
                    point.history_size > gzip_history_bytes || point.history_size > point.decoded ||
                    (i ? point.decoded <= decoded || point.compressed < compressed : point.decoded != 0))
                    return IndexStatus::invalid_index;
                decoded = point.decoded;
                compressed = point.compressed;
            }
        }
    }
    {
        int32_t offsets[index_read_bytes/sizeof(int32_t)];
        constexpr size_t capacity = sizeof(offsets)/sizeof(*offsets);
        int32_t previous = 0;
        const uint64_t count = h.columns + 1;
        for (uint64_t i = 0; i < count;) {
            uint64_t left = count - i;
            size_t n = left < capacity ? size_t(left) : capacity;
            if (!read_payload(fd, at, crc, offsets, n*sizeof(*offsets))) return IndexStatus::io_error;
            if (!i && offsets[0] != 0) return IndexStatus::invalid_index;
            bool ordered = offsets[0] >= previous;
            for (size_t j = 1; j < n; ++j) ordered &= offsets[j] >= offsets[j-1];
            if (!ordered) return IndexStatus::invalid_index;
            previous = offsets[n-1];
            i += n;
        }
        if (previous != int32_t(h.entries)) return IndexStatus::invalid_index;
        int32_t padding;
        if (at != h.names_at && !read_payload(fd, at, crc, &padding, sizeof(padding)))
            return IndexStatus::io_error;
    }
    {
        uint64_t names[index_read_bytes/sizeof(uint64_t)];
        constexpr size_t capacity = sizeof(names)/sizeof(*names);
        for (unsigned axis = 0; axis < 2; ++axis) {
            uint64_t previous = 0;
            for (uint64_t i = 0; i < h.name_count[axis];) {
                uint64_t left = h.name_count[axis] - i;
                size_t n = left < capacity ? size_t(left) : capacity;
                if (!read_payload(fd, at, crc, names, n*sizeof(*names))) return IndexStatus::io_error;
                for (size_t j = 0; j < n; ++j, ++i) {
                    if (names[j] >= h.decoded || (i && names[j] <= previous)) return IndexStatus::invalid_index;
                    previous = names[j];
                }
            }
        }
    }
    return crc == h.checksum ? IndexStatus::ok : IndexStatus::invalid_index;
}

IndexStatus scan_index(int input, const FileIdentity& source, const char* path, uint64_t spacing,
                       uint64_t budget, GzipStats& stats, LiveIndex* live, ScanGate gate,
                       void* context) noexcept {
    stats = {};
    IndexHeader header{};
    header.source = source;
    if (header.source.bytes < 2) return IndexStatus::invalid_format;
    unsigned char magic[2];
    if (!read_at(input, 0, magic, sizeof(magic))) return IndexStatus::io_error;
    if (magic[0] != 0x1f || magic[1] != 0x8b) return IndexStatus::unsupported;

    const bool retain = path && budget >= sizeof(IndexHeader) + sizeof(GzipCheckpoint) + 7;
    TemporaryIndex output;
    if (retain && (!output.create(path) || !write_all(output.fd, &header, sizeof(header))))
        return IndexStatus::io_error;
    Spool offsets(retain), names(retain);
    if (retain && (!offsets.file || !names.file)) return IndexStatus::io_error;
    IndexWriter writer{output.fd, offsets.file, names.file, live, budget};
    writer.replay = !retain;
    if (live && retain) {
        LiveGuard hold(live->lock);
        auto& p = live->progress;
        p.checkpoint_fd = fcntl(output.fd, F_DUPFD_CLOEXEC, 0);
        p.offsets_fd = fcntl(fileno(offsets.file), F_DUPFD_CLOEXEC, 0);
        p.names_fd = fcntl(fileno(names.file), F_DUPFD_CLOEXEC, 0);
        if (p.checkpoint_fd < 0 || p.offsets_fd < 0 || p.names_fd < 0) return IndexStatus::io_error;
    }

    GzipScan gzip;
    if (!gzip.initialize(input, spacing, write_checkpoint, &writer))
        return IndexStatus::io_error;
    ScanInput scan{gzip, writer, live, gate, context};
    if (!scan.publish()) return scan.cancelled ? IndexStatus::cancelled : IndexStatus::io_error;
    XdrInput xdr{&scan, ScanInput::take, 0};
    DgcMatrixLayout layout{};
    auto status = scan_dgcmatrix(xdr, {&scan, ScanInput::offsets, ScanInput::name,
                                      live ? ScanInput::layout : nullptr}, layout);
    if (status != XdrStatus::ok) {
        stats = gzip.stats();
        if (scan.cancelled) return IndexStatus::cancelled;
        return scan_status(status);
    }
    bool complete = gzip.finish();
    stats = gzip.stats();
    if (!complete || (!writer.checkpoints && !writer.initial) || writer.offset_count != uint64_t(layout.columns) + 1)
        return IndexStatus::invalid_format;

    FileIdentity current{};
    if (!identity(input, current)) return IndexStatus::io_error;
    if (!same_file(header.source, current)) return IndexStatus::stale_index;
    if (writer.replay) return scan.publish(&layout) ? IndexStatus::ok :
        scan.cancelled ? IndexStatus::cancelled : IndexStatus::io_error;
    header.tag = index_tag;
    header.version = index_version;
    header.decoded = xdr.position;
    header.checkpoint_count = writer.checkpoints;
    header.offsets_at = sizeof(header) + writer.checkpoints*sizeof(GzipCheckpoint);
    header.names_at = aligned_names(header.offsets_at, writer.offset_count);
    header.row_indices = layout.row_index_offset;
    header.values = layout.value_offset;
    header.rows = layout.rows;
    header.columns = layout.columns;
    header.entries = layout.entries;
    header.name_count[0] = writer.name_counts[0];
    header.name_count[1] = writer.name_counts[1];
    uint64_t offsets_bytes = writer.offset_count*sizeof(int32_t);
    uint64_t names_bytes = (writer.name_counts[0] + writer.name_counts[1])*sizeof(uint64_t);
    header.index_bytes = header.names_at + names_bytes;
    const uint64_t padding = 0;
    if (header.index_bytes > SIZE_MAX || header.index_bytes > INT64_MAX ||
        !copy_spool(offsets.file, writer, offsets_bytes) ||
        !write_payload(writer, &padding, size_t(header.names_at - header.offsets_at - offsets_bytes)) ||
        !copy_spool(names.file, writer, names_bytes))
        return IndexStatus::io_error;

    header.checksum = crc32_combine(header_checksum(header), writer.crc, z_off_t(header.index_bytes - sizeof(header)));
    if (lseek(output.fd, 0, SEEK_SET) != 0 || !write_all(output.fd, &header, sizeof(header)) ||
        fsync(output.fd) || link(output.path, path)) return IndexStatus::io_error;
    if (live) {
        LiveGuard hold(live->lock);
        live->progress.layout = layout;
        live->progress.decoded = header.decoded;
        live->progress.index_bytes = header.index_bytes;
    }
    return IndexStatus::ok;
}

} // namespace

IndexStatus create_index(const char* source, const char* path, uint64_t spacing, GzipStats& stats) noexcept {
    stats = {};
    if (!source || !*source || !path || !*path || !spacing) return IndexStatus::invalid_argument;
    Fd fd{open(source, O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
    FileIdentity stamp{};
    if (fd.fd < 0 || !identity(fd.fd, stamp)) return IndexStatus::io_error;
    return scan_index(fd.fd, stamp, path, spacing, UINT64_MAX, stats, nullptr, nullptr, nullptr);
}

IndexStatus open_live_index(const char* source, LiveIndex*& index) noexcept {
    if (!source || !*source) return IndexStatus::invalid_argument;
    Fd input{open(source, O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
    FileIdentity stamp{};
    if (input.fd < 0 || !identity(input.fd, stamp)) return IndexStatus::io_error;
    LiveIndex* live = nullptr;
    try { live = new LiveIndex; }
    catch (...) { return IndexStatus::io_error; }
    live->source = stamp;
    live->progress.source_bytes = stamp.bytes;
    live->progress.source_fd = input.release();
    index = live;
    return IndexStatus::ok;
}

void close_live_index(LiveIndex* live) noexcept {
    if (!live) return;
    auto& p = live->progress;
    if (p.source_fd >= 0) close(p.source_fd);
    if (p.checkpoint_fd >= 0) close(p.checkpoint_fd);
    if (p.offsets_fd >= 0) close(p.offsets_fd);
    if (p.names_fd >= 0) close(p.names_fd);
    free(live->capture);
    pthread_mutex_destroy(&live->lock);
    delete live->replay;
    delete live;
}

IndexStatus scan_live_index(LiveIndex& live, const char* path, uint64_t spacing, uint64_t budget,
                           GzipStats& stats, ScanGate gate, void* context) noexcept {
    stats = {};
    if ((path && !*path) || !spacing) return IndexStatus::invalid_argument;
    {
        LiveGuard hold(live.lock);
        if (live.started) return IndexStatus::invalid_argument;
        live.started = true;
        live.capture = static_cast<unsigned char*>(malloc(LiveIndex::capture_capacity));
    }
    auto status = IndexStatus::io_error;
    if (!path || budget != UINT64_MAX) {
        try { live.replay = new ReplayOffsets; }
        catch (...) { live.replay = nullptr; }
    }
    if ((path && budget == UINT64_MAX) || (live.replay &&
        live.replay->cursor.initialize(live.progress.source_fd, live.replay->discard)))
        status = scan_index(live.progress.source_fd, live.source, path, spacing, budget, stats, &live, gate, context);
    LiveGuard hold(live.lock);
    live.progress.complete = status == IndexStatus::ok;
    live.result = status;
    live.scan_stats = stats;
    return status;
}

GzipStats live_scan_stats(const LiveIndex& live) noexcept {
    LiveGuard hold(live.lock);
    return live.scan_stats;
}

IndexStatus live_snapshot(const LiveIndex& live, LiveSnapshot& out) noexcept {
    FileIdentity stamp{};
    if (!identity(live.progress.source_fd, stamp)) return IndexStatus::io_error;
    if (!same_file(live.source, stamp)) return IndexStatus::stale_index;
    LiveGuard hold(live.lock);
    if (live.result != IndexStatus::ok && live.result != IndexStatus::not_ready) return live.result;
    out = live.progress;
    return IndexStatus::ok;
}

bool read_live_offsets(LiveIndex& live, const LiveSnapshot& p, uint32_t first, int32_t* out,
                       size_t count) noexcept {
    if (first > p.offsets || count > p.offsets - first) return false;
    const uint64_t offset = uint64_t(first) * sizeof(*out);
    size_t bytes;
    if (__builtin_mul_overflow(count, sizeof(*out), &bytes)) return false;
    if (!p.replay) return read_at(p.offsets_fd, offset, out, bytes);
    const uint64_t at = p.layout.column_offset + offset;
    GzipCheckpoint checkpoint;
    if (!read_live_checkpoint(p, at, checkpoint)) return false;
    if (!live.replay) return false;
    LiveGuard hold(live.replay->lock);
    if (!live.replay->cursor.read_at(checkpoint, at, out, bytes)) return false;
    if constexpr (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        for (size_t i = 0; i < count; ++i) out[i] = __builtin_bit_cast(int32_t, __builtin_bswap32(uint32_t(out[i])));
    return true;
}

bool read_live_name_start(const LiveSnapshot& p, unsigned axis, uint32_t ordinal, uint64_t& at,
                          uint32_t& first) noexcept {
    const uint64_t i = ordinal/name_checkpoint_stride;
    if (p.replay) {
        first = 0;
        at = p.name_start[axis];
        return p.names[axis] && at <= p.decoded;
    }
    first = uint32_t(i) * name_checkpoint_stride;
    return i < p.names[axis] &&
           read_at(p.names_fd, (i + (axis ? p.names[0] : 0))*sizeof(at), &at, sizeof(at)) &&
           at <= p.decoded;
}

bool read_live_checkpoint(const LiveSnapshot& p, uint64_t at, GzipCheckpoint& point) noexcept {
    if (!p.checkpoints || at > p.decoded) return false;
    uint64_t first = 0, end = p.checkpoints;
    while (end - first > 1) {
        const uint64_t middle = first + (end - first)/2;
        uint64_t decoded;
        if (!read_at(p.checkpoint_fd, sizeof(IndexHeader) + middle*sizeof(point), &decoded, sizeof(decoded)))
            return false;
        if (decoded <= at) first = middle;
        else end = middle;
    }
    if (!first && p.initial_checkpoint) {
        point = *p.initial_checkpoint;
        return point.decoded <= at;
    }
    return read_at(p.checkpoint_fd, sizeof(IndexHeader) + first*sizeof(point), &point, sizeof(point)) &&
           point.decoded <= at;
}

void request_live_capture(LiveIndex& live, uint64_t at, size_t count) noexcept {
    if (!count || count > LiveIndex::capture_capacity || count > UINT64_MAX - at) return;
    LiveGuard hold(live.lock);
    if (!live.capture || live.result != IndexStatus::not_ready || at < live.progress.decoded ||
        __atomic_load_n(&live.capture_pending, __ATOMIC_RELAXED))
        return;
    live.capture_start = at;
    live.capture_size = count;
    live.captured = 0;
    __atomic_store_n(&live.capture_pending, true, __ATOMIC_RELEASE);
}

bool read_live_capture(const LiveIndex& live, uint64_t at, void* out, size_t count) noexcept {
    if (!count || !out) return false;
    LiveGuard hold(live.lock);
    if (at < live.capture_start) return false;
    const uint64_t start = at - live.capture_start;
    if (start > live.captured || count > live.captured - start) return false;
    __builtin_memcpy(out, live.capture + start, count);
    return true;
}

IndexStatus open_index(const char *source, const char *path, IndexedFile *& result) noexcept {
    if (!source || !*source || !path || !*path) return IndexStatus::invalid_argument;
    Fd input{open(source, O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
    Fd index{open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
    FileIdentity source_id{}, index_id{};
    if (input.fd < 0 || index.fd < 0 || !identity(input.fd, source_id) ||
        !identity(index.fd, index_id)) return IndexStatus::io_error;
    if (index_id.bytes < sizeof(IndexHeader) || index_id.bytes > SIZE_MAX)
        return IndexStatus::invalid_index;

    IndexHeader checked;
    if (!read_at(index.fd, 0, &checked, sizeof(checked))) return IndexStatus::io_error;
    if (!valid_layout(checked, index_id.bytes)) return IndexStatus::invalid_index;
    if (!same_file(checked.source, source_id)) return IndexStatus::stale_index;
    auto status = validate_payload(index.fd, checked);
    if (status != IndexStatus::ok) return status;
    FileIdentity current{};
    if (!identity(index.fd, current)) return IndexStatus::io_error;
    if (!same_file(index_id, current)) return IndexStatus::invalid_index;

    const size_t size = size_t(index_id.bytes);
    Mapping mapping{mmap(nullptr, size, PROT_READ, MAP_PRIVATE, index.fd, 0), size};
    if (mapping.data == MAP_FAILED) return IndexStatus::io_error;
    const auto *header = static_cast<const IndexHeader*>(mapping.data);
    const auto *bytes = static_cast<const unsigned char*>(mapping.data);
    const auto *checkpoints = reinterpret_cast<const GzipCheckpoint*>(bytes + sizeof(*header));
    const auto *offsets = reinterpret_cast<const int32_t*>(bytes + checked.offsets_at);
    const auto *names = reinterpret_cast<const uint64_t*>(bytes + checked.names_at);

    auto *file = static_cast<IndexedFile*>(malloc(sizeof(IndexedFile)));
    if (!file) return IndexStatus::io_error;
    *file = {input.release(), header, checkpoints, offsets, {names, names + checked.name_count[0]}};
    mapping.release();
    result = file;
    return IndexStatus::ok;
}

void close_index(IndexedFile *file) noexcept {
    if (!file) return;
    munmap(const_cast<IndexHeader*>(file->header), size_t(file->header->index_bytes));
    close(file->fd);
    free(file);
}

const GzipCheckpoint& checkpoint_at(const IndexedFile& file, uint64_t decoded) noexcept {
    uint64_t first = 0, end = file.header->checkpoint_count;
    while (end - first > 1) {
        uint64_t middle = first + (end - first)/2;
        if (file.checkpoints[middle].decoded <= decoded) first = middle;
        else end = middle;
    }
    return file.checkpoints[first];
}

} // namespace cellerator::io::rds::detail

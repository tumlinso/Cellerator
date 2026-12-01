#include "parts.hh"
#include "collection.hh"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cellerator::io::native {
namespace {

constexpr uint64_t magic = 0x3230444e424c4543ull; // CELBND02
constexpr off_t commit_stride = 4096;
constexpr off_t first_entry = 2*commit_stride;
constexpr size_t entry_bytes = detail::header_bytes+manifest_path_capacity;

struct Header {
    uint64_t magic = 0, revision = 0, count = 0, entries_hash = 0, checksum = 0;
};
static_assert(sizeof(Header) == 40);

struct File {
    int fd = -1;
    char temporary[4096]{};
    ~File() {
        if (fd >= 0) ::close(fd);
        if (temporary[0]) ::unlink(temporary);
    }
};

bool valid_count(uint64_t count) noexcept {
    return count <= (INT64_MAX-first_entry)/entry_bytes && count <= SIZE_MAX;
}

off_t entry_offset(uint64_t count) noexcept {
    return first_entry+off_t(count*entry_bytes);
}

bool encode_entry(const ManifestEntry &entry, uint64_t revision, unsigned char *record) noexcept {
    if (!entry.part.revision || entry.part.revision > revision ||
        !detail::valid_name(entry.path) || !detail::encode_header(entry.part, record))
        return false;
    auto *path = record+detail::header_bytes;
    __builtin_memset(path, 0, manifest_path_capacity);
    __builtin_memcpy(path, entry.path, __builtin_strlen(entry.path));
    return true;
}

bool write_at(int fd, const void *data, size_t bytes, off_t at) noexcept {
    const auto *p = static_cast<const unsigned char *>(data);
    while (bytes) {
        const auto n = ::pwrite(fd, p, bytes, at);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n; bytes -= size_t(n); at += n;
    }
    return true;
}

Status current_commit(int fd, Header *out, unsigned *slot) noexcept {
    struct stat stats{};
    if (::fstat(fd, &stats) || !S_ISREG(stats.st_mode) || stats.st_size < first_entry)
        return Status::invalid_data;

    Header records[2]{};
    bool valid[2]{};
    for (unsigned i = 0; i < 2; ++i) {
        auto &r = records[i];
        if (!detail::read_exact(fd, &r, sizeof(r), i*commit_stride)) return Status::io_error;
        valid[i] = r.magic == magic && r.revision && valid_count(r.count) &&
            entry_offset(r.count) <= stats.st_size &&
            detail::checksum(&r, sizeof(r)-8) == r.checksum;
    }
    if (!valid[0] && !valid[1])
        return (records[0].magic == magic || records[1].magic == magic) ?
            Status::invalid_data : Status::unsupported;
    const unsigned i = !valid[1] || (valid[0] && records[0].revision > records[1].revision) ? 0u : 1u;
    *out = records[i];
    *slot = i;
    return Status::ok;
}

bool write_commit(int fd, unsigned slot, Header header) noexcept {
    header.checksum = detail::checksum(&header, sizeof(header)-8);
    return write_at(fd, &header, sizeof(header), slot*commit_stride);
}

} // namespace

size_t manifest_file_budget(size_t count) noexcept {
    size_t records, bytes;
    return !__builtin_mul_overflow(count, entry_bytes, &records) &&
        !__builtin_add_overflow(records, size_t(first_entry), &bytes) ? bytes : SIZE_MAX;
}

Status write_manifest(const char *path, uint64_t revision, const ManifestEntry *entries,
                      size_t count, bool *published) noexcept {
    if (published) *published = false;
    if (!path || !*path || !revision || (count && !entries) || !valid_count(count))
        return Status::invalid_argument;
    File file;
    int n = snprintf(file.temporary, sizeof(file.temporary), "%s.manifest-XXXXXX", path);
    if (n <= 0 || size_t(n) >= sizeof(file.temporary)) {
        file.temporary[0] = 0;
        return Status::capacity;
    }
    file.fd = ::mkstemp(file.temporary);
    if (file.fd < 0) { file.temporary[0] = 0; return Status::io_error; }
    if (::ftruncate(file.fd, first_entry)) return Status::io_error;

    unsigned char record[entry_bytes];
    uint64_t hash = detail::checksum(nullptr, 0);
    for (size_t i = 0; i < count; ++i) {
        if (!encode_entry(entries[i], revision, record)) return Status::invalid_argument;
        if (!write_at(file.fd, record, sizeof(record), entry_offset(i))) return Status::io_error;
        hash = detail::checksum(record, sizeof(record), hash);
    }
    if (!write_commit(file.fd, 0, {magic, revision, count, hash}) || ::fsync(file.fd) ||
        ::rename(file.temporary, path))
        return Status::io_error;
    file.temporary[0] = 0;
    if (published) *published = true;
    return detail::sync_parent(path) ? Status::ok : Status::io_error;
}

Status append_manifest(const char *path, uint64_t revision, const ManifestEntry &entry,
                       size_t expected_count, bool *published) noexcept {
    if (published) *published = false;
    if (!path || !*path || !revision || expected_count == SIZE_MAX || !valid_count(expected_count+1))
        return Status::invalid_argument;
    unsigned char record[entry_bytes];
    if (!encode_entry(entry, revision, record)) return Status::invalid_argument;
    File file;
    file.fd = ::open(path, O_RDWR | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW);
    if (file.fd < 0) return errno == ENOENT && !expected_count ?
        write_manifest(path, revision, &entry, 1, published)
        : Status::io_error;
    Header previous;
    unsigned slot;
    const auto status = current_commit(file.fd, &previous, &slot);
    if (status != Status::ok) return status;
    if (revision <= previous.revision || previous.count != expected_count) return Status::stale;
    const auto hash = detail::checksum(record, sizeof(record), previous.entries_hash);
    if (!write_at(file.fd, record, sizeof(record), entry_offset(previous.count)) || ::fdatasync(file.fd))
        return Status::io_error;
    if (!write_commit(file.fd, 1-slot, {magic, revision, previous.count+1, hash}))
        return Status::io_error;
    if (published) *published = true;
    return ::fsync(file.fd) == 0 ? Status::ok : Status::io_error;
}

bool detail::has_manifest_magic(int fd) noexcept {
    uint64_t word = 0;
    return (read_exact(fd, &word, sizeof(word), 0) && word == magic) ||
        (read_exact(fd, &word, sizeof(word), commit_stride) && word == magic);
}

Status read_manifest(const char *path, uint64_t *revision, ManifestEntry *entries, size_t capacity,
                     size_t *count) noexcept {
    if (!path || !revision || !count || (capacity && !entries)) return Status::invalid_argument;
    File file;
    file.fd = ::open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (file.fd < 0) return Status::io_error;
    Header header;
    unsigned slot;
    const auto status = current_commit(file.fd, &header, &slot);
    if (status != Status::ok) return status;
    *count = size_t(header.count);
    *revision = header.revision;
    if (!entries) return Status::ok;
    if (*count > capacity) return Status::capacity;
    uint64_t hash = detail::checksum(nullptr, 0);
    unsigned char record[entry_bytes];
    for (size_t i = 0; i < *count; ++i) {
        if (!detail::read_exact(file.fd, record, sizeof(record), entry_offset(i))) return Status::io_error;
        hash = detail::checksum(record, sizeof(record), hash);
        if (!detail::decode_header(record, &entries[i].part) || !entries[i].part.revision ||
            entries[i].part.revision > *revision) return Status::invalid_data;
        __builtin_memcpy(entries[i].path, record+detail::header_bytes, manifest_path_capacity);
        if (!detail::valid_name(entries[i].path)) return Status::invalid_data;
    }
    return hash == header.entries_hash ? Status::ok : Status::invalid_data;
}

} // namespace cellerator::io::native

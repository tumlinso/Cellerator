#include "collection.hh"
#include "parts.hh"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cellerator::io::native {
namespace {

constexpr uint64_t magic = 0x3130435253534543ull; // CESSRC01
constexpr size_t path_capacity = 4096;

struct AliasHeader {
    uint64_t magic, revision, count, checksum;
};

struct File {
    int fd = -1;
    ~File() { if (fd >= 0) ::close(fd); }
};

bool source_table_path(const char *manifest, char *out, size_t capacity) noexcept {
    const int n = snprintf(out, capacity, "%s.sources", manifest);
    return n > 0 && size_t(n) < capacity;
}

Status manifest_path(const char *path, char *out) noexcept {
    if (!path || !*path) return Status::invalid_argument;
    struct stat stats{};
    if (stat(path, &stats)) return Status::io_error;
    if (!S_ISREG(stats.st_mode) && !S_ISDIR(stats.st_mode)) return Status::unsupported;
    const int n = snprintf(out, path_capacity, "%s%s", path,
                           S_ISDIR(stats.st_mode) ? "/collection.csbundle" : "");
    return n > 0 && size_t(n) < path_capacity ? Status::ok : Status::capacity;
}

Status open_aliases(const char *manifest, uint64_t revision, File &file, AliasHeader *header) noexcept {
    char path[path_capacity];
    if (!source_table_path(manifest, path, sizeof(path))) return Status::capacity;
    file.fd = ::open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (file.fd < 0) return errno == ENOENT ? Status::end : Status::io_error;
    struct stat stats{};
    if (::fstat(file.fd, &stats)) return Status::io_error;
    if (!S_ISREG(stats.st_mode) || !detail::read_exact(file.fd, header, sizeof(*header), 0) ||
        header->magic != magic || !header->count || header->count > SIZE_MAX ||
        header->count > (INT64_MAX - sizeof(*header))/sizeof(uint64_t) ||
        uint64_t(stats.st_size) != sizeof(*header) + header->count*sizeof(uint64_t))
        return Status::invalid_data;
    return revision == header->revision ? Status::ok : Status::stale;
}

template<class Accept>
Status read_aliases(const File &file, AliasHeader header, Accept accept) noexcept {
    uint64_t aliases[128];
    uint64_t hash = detail::checksum(&header, sizeof(header) - sizeof(header.checksum));
    for (uint64_t i = 0; i < header.count;) {
        const uint64_t left = header.count - i;
        const size_t count = left < 128 ? size_t(left) : 128;
        const size_t bytes = count*sizeof(*aliases);
        const off_t off = off_t(sizeof(header) + i*sizeof(*aliases));
        if (!detail::read_exact(file.fd, aliases, bytes, off)) return Status::io_error;
        hash = detail::checksum(aliases, bytes, hash);
        for (size_t j = 0; j < count; ++j) {
            if (aliases[j] >= header.count) return Status::invalid_data;
            accept(size_t(i+j), aliases[j]);
        }
        i += count;
    }
    return hash == header.checksum ? Status::ok : Status::invalid_data;
}

bool before(const PartInfo &a, const PartInfo &b) noexcept {
    return a.source < b.source || (a.source == b.source && a.rows.first < b.rows.first);
}

void sort_parts(ManifestEntry *entries, size_t count) noexcept {
    const auto sift = [entries](size_t root, size_t n) noexcept {
        const auto value = entries[root].part;
        while (root < n/2) {
            size_t child = 2*root+1;
            if (child+1 < n && before(entries[child].part, entries[child+1].part)) ++child;
            if (!before(value, entries[child].part)) break;
            entries[root].part = entries[child].part;
            root = child;
        }
        entries[root].part = value;
    };
    for (size_t i = count/2; i; --i) sift(i-1, count);
    for (size_t i = count; i > 1;) {
        const auto last = entries[--i].part;
        entries[i].part = entries[0].part;
        entries[0].part = last;
        sift(0, i);
    }
}

} // namespace

Status write_collection_sources(const char *manifest, uint64_t revision, const size_t *canonical,
                                size_t count) noexcept {
    if (!manifest || !*manifest || !revision || !count || !canonical ||
        count > (INT64_MAX - sizeof(AliasHeader))/sizeof(uint64_t))
        return Status::invalid_argument;
    char path[path_capacity], temporary[path_capacity];
    if (!source_table_path(manifest, path, sizeof(path))) return Status::capacity;
    const int n = snprintf(temporary, sizeof(temporary), "%s.XXXXXX", path);
    if (n <= 0 || size_t(n) >= sizeof(temporary)) return Status::capacity;
    AliasHeader header{magic, revision, count, 0};
    header.checksum = detail::checksum(&header, sizeof(header) - sizeof(header.checksum));
    for (size_t i = 0; i < count; ++i) {
        if (canonical[i] >= count || canonical[canonical[i]] != canonical[i]) return Status::invalid_argument;
        const uint64_t id = canonical[i];
        header.checksum = detail::checksum(&id, sizeof(id), header.checksum);
    }
    File file;
    file.fd = ::mkstemp(temporary);
    if (file.fd < 0) return Status::io_error;
    bool ok = detail::write_exact(file.fd, &header, sizeof(header));
    uint64_t aliases[128];
    for (size_t i = 0; i < count && ok;) {
        const size_t batch = count-i < 128 ? count-i : 128;
        for (size_t j = 0; j < batch; ++j) aliases[j] = canonical[i+j];
        ok = detail::write_exact(file.fd, aliases, batch*sizeof(*aliases));
        i += batch;
    }
    if (ok) ok = !::fsync(file.fd) && !::link(temporary, path);
    (void)::unlink(temporary);
    return ok && detail::sync_parent(path) ? Status::ok : Status::io_error;
}

namespace detail {

Status collection_source(const char *manifest, uint64_t revision, uint64_t selection,
                         uint64_t *canonical) noexcept {
    File aliases;
    AliasHeader header{};
    auto status = open_aliases(manifest, revision, aliases, &header);
    if (status == Status::end) { *canonical = selection; return Status::ok; }
    if (status != Status::ok) return status;
    if (selection >= header.count) return Status::invalid_argument;
    uint64_t mapped = 0;
    status = read_aliases(aliases, header, [&](size_t i, uint64_t id) noexcept {
        if (i == selection) mapped = id;
    });
    if (status != Status::ok) return status;
    uint64_t leader = 0;
    const auto at = off_t(sizeof(header) + mapped*sizeof(leader));
    if (!read_exact(aliases.fd, &leader, sizeof(leader), at)) return Status::io_error;
    if (leader != mapped) return Status::invalid_data;
    *canonical = mapped;
    return Status::ok;
}

} // namespace detail

Status collection_requirements(const char *path, CollectionRequirements *out) noexcept {
    if (!out) return Status::invalid_argument;
    char manifest[path_capacity];
    auto status = manifest_path(path, manifest);
    if (status != Status::ok) return status;
    CollectionRequirements shape{};
    status = read_manifest(manifest, &shape.revision, nullptr, 0, &shape.parts);
    if (status != Status::ok) return status;
    File aliases;
    AliasHeader header{};
    status = open_aliases(manifest, shape.revision, aliases, &header);
    if (status != Status::ok && status != Status::end) return status;
    shape.has_source_table = status == Status::ok;
    shape.source_capacity = shape.has_source_table ? size_t(header.count) : shape.parts;
    *out = shape;
    return Status::ok;
}

Status read_collection(const char *path, CollectionRequirements shape,
                       ManifestEntry *workspace, size_t workspace_parts, CollectionSource *sources,
                       size_t source_capacity, size_t *out_count) noexcept {
    if (!out_count || (shape.parts && !workspace) || (shape.source_capacity && !sources) || !shape.revision)
        return Status::invalid_argument;
    if (workspace_parts < shape.parts || source_capacity < shape.source_capacity) return Status::capacity;
    if (shape.source_capacity > SIZE_MAX/sizeof(*sources)) return Status::capacity;
    char manifest[path_capacity];
    auto status = manifest_path(path, manifest);
    if (status != Status::ok) return status;
    uint64_t revision = 0;
    size_t count = 0;
    status = read_manifest(manifest, &revision, workspace, shape.parts, &count);
    if ((status == Status::ok || status == Status::capacity) &&
        (revision != shape.revision || count != shape.parts)) return Status::stale;
    if (status != Status::ok) return status;
    File aliases;
    AliasHeader header{};
    status = open_aliases(manifest, revision, aliases, &header);
    if (status != Status::ok && status != Status::end) return status;
    if ((status == Status::ok) != shape.has_source_table ||
        (shape.has_source_table ? header.count != shape.source_capacity : shape.source_capacity != count))
        return Status::stale;
    if (shape.has_source_table) {
        for (size_t i = 0; i < shape.source_capacity; ++i) sources[i] = {};
        status = read_aliases(aliases, header, [&](size_t i, uint64_t id) noexcept {
            sources[i].selection = i;
            sources[i].canonical = id;
        });
        if (status != Status::ok) return status;
    }
    sort_parts(workspace, count);
    size_t written = 0;
    for (size_t i = 0; i < count;) {
        const auto &first = workspace[i].part;
        CollectionSource item{first.source, first.source, first.source_generation, 0, first.columns,
                              first.row_axis, first.column_axis, 0, 0, true, true};
        do {
            const auto &part = workspace[i++].part;
            if (part.rows.first < item.rows || part.source_generation != item.source_generation ||
                part.columns != item.columns || part.row_axis != item.row_axis || part.column_axis != item.column_axis ||
                __builtin_add_overflow(item.entries, part.entries, &item.entries)) return Status::invalid_data;
            item.contiguous &= part.rows.first == item.rows;
            item.source_verified &= part.validation == Validation::source_verified;
            item.rows = part.rows.first + part.rows.count;
            if (item.maximum_payload_bytes < part.bytes) item.maximum_payload_bytes = part.bytes;
        } while (i < count && workspace[i].part.source == first.source);
        if (!shape.has_source_table) {
            sources[written++] = item;
        } else {
            if (item.selection >= shape.source_capacity || sources[item.selection].canonical != item.selection)
                return Status::invalid_data;
            sources[item.selection] = item;
        }
    }
    if (shape.has_source_table) {
        for (size_t i = 0; i < shape.source_capacity; ++i) {
            const uint64_t id = sources[i].canonical;
            const auto &leader = sources[id];
            if (leader.canonical != id || !leader.source_generation) return Status::invalid_data;
            if (i != id) {
                sources[i] = leader;
                sources[i].selection = i;
            }
        }
        written = shape.source_capacity;
    }
    *out_count = written;
    return Status::ok;
}

} // namespace cellerator::io::native

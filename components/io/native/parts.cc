#include "parts.hh"

#include <Cellerator/io/buffers.hh>
#include <CellShard/io/pack/image_envelope.hh>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cellerator::io::native {
namespace {

using CellStatus = cellshard::status_code;
constexpr uint64_t part_magic = 0x32305452504c4543ull; // CELPRT02
constexpr uint64_t producer = 0x31304f494c4543ull; // CELIO01
constexpr size_t envelope_overhead = 4096;

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);

uint64_t id(uint64_t value) noexcept { return value ? value : 1; }

Status translate(CellStatus status) noexcept {
    switch (status) {
    case CellStatus::success: return Status::ok;
    case CellStatus::invalid_input: return Status::invalid_argument;
    case CellStatus::corruption: return Status::invalid_data;
    case CellStatus::allocation_failure: return Status::capacity;
    case CellStatus::incompatible_image:
    case CellStatus::unsupported_capability: return Status::unsupported;
    default: return Status::io_error;
    }
}

cellshard::content_digest digest(uint64_t hash) noexcept {
    cellshard::content_digest result{};
    result.algorithm = cellshard::digest_algorithm::legacy_fnv1a64;
    result.used_bytes = 8;
    for (unsigned i = 0; i < 8; ++i) result.bytes[i] = std::byte(hash>>(8*i));
    return result;
}

struct Input {
    int fd;
    ~Input() { if (fd >= 0) ::close(fd); }
};

struct Temporary {
    char path[4096]{};
    int fd = -1;
    ~Temporary() {
        if (fd >= 0) ::close(fd);
        if (path[0]) ::unlink(path);
    }

    bool open(const char *destination) noexcept {
        if (!destination || !*destination) return false;
        int n = snprintf(path, sizeof(path), "%s.part-XXXXXX", destination);
        if (n <= 0 || size_t(n) >= sizeof(path)) { path[0] = 0; return false; }
        fd = ::mkstemp(path);
        if (fd < 0) path[0] = 0;
        return fd >= 0;
    }

    Status commit(const char *destination) noexcept {
        if (::link(path, destination)) return errno == EEXIST ? Status::stale : Status::io_error;
        if (detail::sync_parent(destination)) return Status::ok;
        ::unlink(destination);
        return Status::io_error;
    }
};

struct Inspection {
    PartInfo info{};
    off_t payload_offset = 0;
    uint64_t hash = 0;
    off_t file_bytes = 0;
};

Status inspect(int fd, Inspection *out) noexcept {
    // Limit foreign inspector work to this producer's one-entry envelope.
    uint64_t table[4];
    struct stat stats{};
    if (::fstat(fd, &stats) || !S_ISREG(stats.st_mode) || stats.st_size < off_t(sizeof(table)) ||
        !detail::read_exact(fd, table, sizeof(table), 0)) return Status::io_error;
    if (table[0] != 0x31304b4341505343ull || table[1] != producer) return Status::unsupported;
    if (table[2] != 1 || table[3] < sizeof(table) || table[3] > envelope_overhead ||
        stats.st_size < off_t(table[3]+40)) return Status::invalid_data;
    uint64_t prefix;
    if (!detail::read_exact(fd, &prefix, 8, off_t(table[3]+32)) ||
        prefix < cellshard::image_envelope_fixed_header_bytes || prefix > envelope_overhead)
        return Status::invalid_data;
    char fd_path[32];
    int n = snprintf(fd_path, sizeof(fd_path), "/proc/self/fd/%d", fd);
    if (n < 0 || size_t(n) >= sizeof(fd_path)) return Status::io_error;
    try {
        cellshard::image_cspack_inspection envelope;
        const auto status = cellshard::inspect_image_cspack_partition(
            fd_path, producer, 0, cellshard::storage_object_id{1}, cellshard::extent_id{1}, &envelope);
        if (!cellshard::status_ok(status)) return translate(status);
        const auto &extent = envelope.payload_extent;
        const auto &stored = extent.payload_digest;
        if (envelope.descriptor.projection.producer != cellshard::producer_abi_id{producer} ||
            stored.algorithm != cellshard::digest_algorithm::legacy_fnv1a64 || stored.used_bytes != 8 ||
            extent.object_offset > uint64_t(stats.st_size) ||
            extent.byte_count != uint64_t(stats.st_size)-extent.object_offset ||
            extent.byte_count < detail::header_bytes) return Status::invalid_data;

        uint64_t hash = 0;
        for (unsigned i = 0; i < 8; ++i) hash |= uint64_t(std::to_integer<uint8_t>(stored.bytes[i]))<<(8*i);
        alignas(part_alignment) unsigned char metadata[detail::header_bytes];
        PartInfo info;
        if (!detail::read_exact(fd, metadata, sizeof(metadata), off_t(extent.object_offset)) ||
            !detail::decode_header(metadata, &info) || !info.revision || extent.byte_count != info.bytes)
            return Status::invalid_data;
        *out = {info, off_t(extent.object_offset), hash, stats.st_size};
        return Status::ok;
    } catch (...) {
        return Status::io_error;
    }
}

} // namespace

uint64_t detail::checksum(const void *data, size_t bytes, uint64_t initial) noexcept {
    const auto *p = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < bytes; ++i) {
        initial ^= p[i];
        initial *= 1099511628211ull;
    }
    return initial;
}

bool detail::same_part(const PartInfo &a, const PartInfo &b) noexcept {
    return a.source == b.source && a.source_generation == b.source_generation && a.revision == b.revision &&
        a.rows.first == b.rows.first && a.rows.count == b.rows.count && a.columns == b.columns &&
        a.row_axis == b.row_axis && a.column_axis == b.column_axis && a.entries == b.entries &&
        a.validation == b.validation && a.layout == b.layout && a.slice_rows == b.slice_rows &&
        a.slice_count == b.slice_count && a.slots == b.slots && a.bytes == b.bytes;
}

bool detail::encode_header(const PartInfo &info, void *out) noexcept {
    if (!info.source_generation || info.rows.count > UINT64_MAX-info.rows.first ||
        info.bytes < header_bytes || info.rows.count > UINT32_MAX || info.columns > UINT32_MAX ||
        ((!info.rows.count || !info.columns) && info.entries) ||
        (info.layout != PartLayout::csr && info.layout != PartLayout::sliced_ell) ||
        (info.validation != Validation::slice_verified && info.validation != Validation::source_verified))
        return false;
    const uint64_t fields[15]{part_magic, info.source, info.source_generation, info.revision,
        info.rows.first, info.rows.count, info.columns, info.row_axis, info.column_axis,
        info.entries, uint64_t(info.validation) | (uint64_t(info.layout)<<8),
        info.slice_rows, info.slice_count, info.slots, info.bytes};
    static_assert(sizeof(fields)+sizeof(uint64_t) == detail::header_bytes);
    const auto hash = checksum(fields, sizeof(fields));
    __builtin_memcpy(out, fields, sizeof(fields));
    __builtin_memcpy(static_cast<unsigned char *>(out)+sizeof(fields), &hash, sizeof(hash));
    return true;
}

bool detail::decode_header(const void *data, PartInfo *out) noexcept {
    uint64_t fields[16];
    __builtin_memcpy(fields, data, sizeof(fields));
    if (fields[0] != part_magic || fields[10] > 0x101 || fields[11] > UINT32_MAX ||
        fields[12] > UINT32_MAX || fields[13] > SIZE_MAX || fields[14] > SIZE_MAX ||
        fields[15] != checksum(fields, sizeof(fields)-8)) return false;
    const PartInfo info{fields[1], fields[2], fields[3], {fields[4], fields[5]},
        fields[6], fields[7], fields[8], fields[9], Validation(fields[10]&255),
        PartLayout(fields[10]>>8), unsigned(fields[11]), unsigned(fields[12]),
        size_t(fields[13]), size_t(fields[14])};
    unsigned char encoded[header_bytes];
    if (!encode_header(info, encoded)) return false;
    *out = info;
    return true;
}

bool detail::read_exact(int fd, void *data, size_t bytes, off_t at) noexcept {
    auto *p = static_cast<unsigned char *>(data);
    while (bytes) {
        constexpr size_t limit = 1u<<30;
        const ssize_t n = ::pread(fd, p, bytes < limit ? bytes : limit, at);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n; bytes -= size_t(n); at += n;
    }
    return true;
}

bool detail::write_exact(int fd, const void *data, size_t bytes) noexcept {
    auto *p = static_cast<const unsigned char *>(data);
    while (bytes) {
        constexpr size_t limit = 1u<<30;
        const ssize_t n = ::write(fd, p, bytes < limit ? bytes : limit);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n; bytes -= size_t(n);
    }
    return true;
}

bool detail::sync_parent(const char *path) noexcept {
    size_t slash = 0;
    for (size_t i = 0; path[i]; ++i) if (path[i] == '/') slash = i+1;
    char dir[4096];
    if (slash >= sizeof(dir)) return false;
    if (slash) { __builtin_memcpy(dir, path, slash); dir[slash] = 0; }
    else { dir[0] = '.'; dir[1] = 0; }
    const Input parent{::open(dir, O_RDONLY | O_CLOEXEC | O_DIRECTORY)};
    return parent.fd >= 0 && ::fsync(parent.fd) == 0;
}

bool detail::valid_name(const char *name) noexcept {
    if (!name || !*name || *name == '.') return false;
    for (size_t i = 0; i < manifest_path_capacity; ++i) {
        if (!name[i]) return true;
        if (name[i] == '/' || name[i] == '\\') return false;
    }
    return false;
}

size_t part_file_budget(size_t payload_bytes) noexcept {
    return payload_bytes > SIZE_MAX-envelope_overhead ? SIZE_MAX : payload_bytes+envelope_overhead;
}

Status seal_part(PartInfo *out, void *data, size_t capacity, uint64_t revision) noexcept {
    if (!out || !data || !revision || capacity < out->bytes || capacity < detail::header_bytes)
        return Status::invalid_argument;
    PartInfo current;
    if (!detail::decode_header(data, &current) || !detail::same_part(*out, current))
        return Status::stale;
    current.revision = revision;
    if (!detail::encode_header(current, data)) return Status::invalid_data;
    *out = current;
    return Status::ok;
}

Status write_part(const char *path, const PartInfo &info, const void *payload, size_t bytes) noexcept {
    if (!path || !info.revision || !detail::payload_valid(info, payload, bytes)) return Status::invalid_argument;
    const auto hash = id(detail::checksum(payload, info.bytes));
    try {
        using namespace cellshard;
        const domain_binding domain{domain_binding_role::primary, domain_id{id(info.row_axis)},
            partition_map_id{info.source_generation}, partition_id{hash}, order_id{info.revision}};
        const image_descriptor_view image{
            image_id{hash}, {producer_abi_id{producer}, structure_id{info.source_generation},
                geometry_id{hash}, operator_class_id{1}, scalar_encoding_id{1},
                {execution_backend::cpu, 0, 0, 0}},
            info.bytes, info.bytes, part_alignment, image_reuse_class::durable_reuse,
            digest(hash), {&domain, 1}, {}, {}};
        const image_cspack_entry_source entry{extent_id{hash}, image,
            {static_cast<const std::byte *>(payload), info.bytes}};
        Temporary temporary;
        if (!temporary.open(path)) return Status::io_error;
        published_image_cspack result;
        const auto status = store_image_cspack(temporary.path, producer, storage_object_id{hash},
            &entry, 1, &result);
        if (!status_ok(status)) return translate(status);
        if (result.object.byte_count > part_file_budget(info.bytes)) return Status::capacity;
        return temporary.commit(path);
    } catch (...) {
        return Status::io_error;
    }
}

Status read_part_info(const char *path, PartInfo *out) noexcept {
    if (!path || !out) return Status::invalid_argument;
    const Input input{::open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC)};
    if (input.fd < 0) return Status::io_error;
    Inspection result;
    const auto status = inspect(input.fd, &result);
    if (status == Status::ok) *out = result.info;
    return status;
}

Status read_part(const char *path, PartInfo *out, void *payload, size_t capacity) noexcept {
    if (!path || !out || !payload || uintptr_t(payload)%part_alignment) return Status::invalid_argument;
    const Input input{::open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC)};
    if (input.fd < 0) return Status::io_error;
    Inspection result;
    const auto status = inspect(input.fd, &result);
    if (status != Status::ok) return status;
    if (capacity < result.info.bytes) return Status::capacity;
    if (!detail::read_exact(input.fd, payload, result.info.bytes, result.payload_offset))
        return Status::io_error;
    if (id(detail::checksum(payload, result.info.bytes)) != result.hash ||
        !detail::payload_valid(result.info, payload, capacity)) return Status::invalid_data;
    *out = result.info;
    return Status::ok;
}

Status read_rows_requirements(const char *path, const PartInfo &expected, Range range,
                             ReadPlan *out) noexcept {
    if (!path || !out || range.first < expected.rows.first) return Status::invalid_argument;
    const auto first = range.first-expected.rows.first;
    if (!range_fits({first, range.count}, expected.rows.count)) return Status::invalid_argument;
    const Input input{::open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC)};
    if (input.fd < 0) return Status::io_error;
    Inspection result;
    const auto status = inspect(input.fd, &result);
    if (status != Status::ok) return status;
    if (!detail::same_part(expected, result.info)) return Status::stale;
    size_t offset;
    if (!detail::prefix_offset(expected, &offset)) return Status::invalid_data;
    const off_t table = result.payload_offset+off_t(offset);
    uint64_t begin, end;
    if (!detail::read_exact(input.fd, &begin, 8, table+off_t(first*8)) ||
        !detail::read_exact(input.fd, &end, 8, table+off_t((first+range.count)*8)))
        return Status::io_error;
    if (end < begin || end > expected.entries || (!first && begin) ||
        (first+range.count == expected.rows.count && end != expected.entries))
        return Status::invalid_data;
    const MatrixInfo info{expected.rows.count, expected.columns, expected.source_generation,
        {expected.row_axis, AxisRole::cells}, {expected.column_axis, AxisRole::features},
        Layout::csr, ScalarType::f16, ScalarType::u32, ScalarType::u64};
    const auto result_status = plan_block(info, {{first, range.count}, {0, expected.columns}}, end-begin, out);
    if (result_status == Status::ok) out->block.rows = range;
    return result_status;
}

Status copy_part(const char *source, const char *destination) noexcept {
    if (!source || !destination) return Status::invalid_argument;
    const Input input{::open(source, O_RDONLY | O_NONBLOCK | O_CLOEXEC)};
    if (input.fd < 0) return Status::io_error;
    Inspection result;
    const auto status = inspect(input.fd, &result);
    if (status != Status::ok) return status;
    Temporary temporary;
    if (!temporary.open(destination)) return Status::io_error;
    unsigned char buffer[65536];
    uint64_t hash = 1469598103934665603ull;
    for (off_t pos = 0; pos < result.file_bytes;) {
        const auto left = result.file_bytes-pos;
        const size_t n = left < off_t(sizeof(buffer)) ? size_t(left) : sizeof(buffer);
        if (!detail::read_exact(input.fd, buffer, n, pos) || !detail::write_exact(temporary.fd, buffer, n))
            return Status::io_error;
        if (pos+off_t(n) > result.payload_offset) {
            const size_t skip = pos < result.payload_offset ? size_t(result.payload_offset-pos) : 0;
            hash = detail::checksum(buffer+skip, n-skip, hash);
        }
        pos += off_t(n);
    }
    if (id(hash) != result.hash) return Status::invalid_data;
    if (::fsync(temporary.fd)) return Status::io_error;
    return temporary.commit(destination);
}

} // namespace cellerator::io::native

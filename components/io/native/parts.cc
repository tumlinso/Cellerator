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
constexpr uint64_t compact_part_magic = 0x33305452504c4543ull; // CELPRT03
constexpr uint64_t row_part_magic = 0x34305452504c4543ull; // CELPRT04
constexpr uint64_t typed_part_magic = 0x35305452504c4543ull; // CELPRT05
constexpr uint64_t producer = 0x31304f494c4543ull; // CELIO01
constexpr size_t envelope_overhead = 4096;

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);

uint64_t id(uint64_t value) noexcept { return value ? value : 1; }

// CELPRT05 assigns these codes to stored values. Earlier schemas imply FP16.
constexpr ScalarType value_codes[]{ScalarType::invalid, ScalarType::boolean, ScalarType::i8,
    ScalarType::u8, ScalarType::i16, ScalarType::u16, ScalarType::i32, ScalarType::u32,
    ScalarType::i64, ScalarType::u64, ScalarType::f16, ScalarType::f32, ScalarType::f64};

uint64_t value_code(ScalarType value) noexcept {
    for (size_t i = 1; i < sizeof(value_codes)/sizeof(*value_codes); ++i)
        if (value_codes[i] == value) return i;
    return 0;
}

cellshard::scalar_encoding_id scalar_encoding(ScalarType value) noexcept {
    return cellshard::scalar_encoding_id{value == ScalarType::f16 ? 1 : 0x100+value_code(value)};
}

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
        if (::unlink(path) == 0) path[0] = 0;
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

bool identify(const struct stat &s, detail::FileIdentity *out) noexcept {
    if (!S_ISREG(s.st_mode)) return false;
    *out = {uint64_t(s.st_dev), uint64_t(s.st_ino), s.st_size, s.st_mtim.tv_sec, s.st_ctim.tv_sec,
        uint32_t(s.st_mtim.tv_nsec), uint32_t(s.st_ctim.tv_nsec)};
    return true;
}

bool identify(int fd, detail::FileIdentity *out) noexcept {
    struct stat s{};
    return ::fstat(fd, &s) == 0 && identify(s, out);
}

bool same_file(const detail::FileIdentity &a, const detail::FileIdentity &b) noexcept {
    return a.device == b.device && a.inode == b.inode && a.bytes == b.bytes &&
        a.modified_sec == b.modified_sec && a.modified_nsec == b.modified_nsec;
}

bool same_identity(const detail::FileIdentity &a, const detail::FileIdentity &b) noexcept {
    return same_file(a, b) && a.changed_sec == b.changed_sec && a.changed_nsec == b.changed_nsec;
}

uint64_t descriptor_hash(const PartInfo &info) noexcept {
    uint64_t fields[detail::header_bytes/8];
    return detail::encode_header(info, fields) ? fields[detail::header_bytes/8-1] : 0;
}

bool reuse(const detail::Verification &v, const detail::FileIdentity &file, uint64_t descriptor,
           uint64_t now) noexcept {
    return now && now < v.expires_ns && descriptor == v.descriptor_hash && same_identity(v.file, file);
}

uint64_t expiry(uint64_t now) noexcept {
    return !now ? 0 : now > UINT64_MAX-detail::verification_lifetime_ns ? UINT64_MAX
        : now+detail::verification_lifetime_ns;
}

Status inspect(int fd, off_t file_bytes, Inspection *out) noexcept {
    // Limit foreign inspector work to this producer's one-entry envelope.
    uint64_t table[4];
    if (file_bytes < off_t(sizeof(table)) ||
        !detail::read_exact(fd, table, sizeof(table), 0)) return Status::io_error;
    if (table[0] != 0x31304b4341505343ull || table[1] != producer) return Status::unsupported;
    if (table[2] != 1 || table[3] < sizeof(table) || table[3] > envelope_overhead ||
        file_bytes < off_t(table[3]+40)) return Status::invalid_data;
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
            extent.object_offset > uint64_t(file_bytes) ||
            extent.byte_count != uint64_t(file_bytes)-extent.object_offset ||
            extent.byte_count < detail::header_bytes) return Status::invalid_data;

        uint64_t hash = 0;
        for (unsigned i = 0; i < 8; ++i) hash |= uint64_t(std::to_integer<uint8_t>(stored.bytes[i]))<<(8*i);
        alignas(part_alignment) unsigned char metadata[detail::header_bytes];
        PartInfo info;
        if (!detail::read_exact(fd, metadata, sizeof(metadata), off_t(extent.object_offset)) ||
            !detail::decode_header(metadata, &info) || !info.revision || extent.byte_count != info.bytes ||
            envelope.descriptor.projection.encoding != scalar_encoding(info.value))
            return Status::invalid_data;
        *out = {info, off_t(extent.object_offset), hash, file_bytes};
        return Status::ok;
    } catch (...) {
        return Status::io_error;
    }
}

Status inspect(int fd, Inspection *out) noexcept {
    detail::FileIdentity file;
    return identify(fd, &file) ? inspect(fd, file.bytes, out) : Status::io_error;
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
        a.slice_count == b.slice_count && a.slots == b.slots && a.bytes == b.bytes &&
        a.column_base == b.column_base && a.compact_columns == b.compact_columns &&
        a.row_window == b.row_window && a.compact_row_maps == b.compact_row_maps &&
        a.compact_row_offsets == b.compact_row_offsets && a.value == b.value;
}

bool detail::encode_header(const PartInfo &info, void *out) noexcept {
    const bool typed = info.value != ScalarType::f16;
    const uint64_t code = typed ? value_code(info.value) : 0;
    if (!info.source_generation || info.rows.count > UINT64_MAX-info.rows.first ||
        info.bytes < header_bytes || info.rows.count > UINT32_MAX || info.columns > UINT32_MAX ||
        (typed && (!code || info.layout != PartLayout::csr)) ||
        ((!info.rows.count || !info.columns) && info.entries) ||
        (info.column_base && (!info.compact_columns || !info.entries || info.column_base >= info.columns)) ||
        (info.compact_row_maps && info.layout != PartLayout::sliced_ell) ||
        (info.row_window && (!info.compact_row_maps || info.row_window < 2 ||
            info.row_window > 65536 || info.row_window > info.rows.count)) ||
        (info.layout != PartLayout::csr && info.layout != PartLayout::sliced_ell) ||
        (info.validation != Validation::slice_verified && info.validation != Validation::source_verified))
        return false;
    const bool rows = info.compact_row_maps || info.compact_row_offsets;
    const uint64_t flags = rows || typed ? uint64_t(info.compact_columns) |
        (uint64_t(info.compact_row_maps)<<1) | (uint64_t(info.compact_row_offsets)<<2) |
        ((typed ? code : 0)<<3) : 0;
    const uint64_t fields[15]{typed ? typed_part_magic : rows ? row_part_magic :
        info.compact_columns ? compact_part_magic : part_magic,
        info.source, info.source_generation, info.revision,
        info.rows.first, info.rows.count, info.columns, info.row_axis, info.column_axis,
        info.entries, uint64_t(info.validation) | (uint64_t(info.layout)<<8) |
            (uint64_t(info.column_base)<<16) | (flags<<48),
        uint64_t(info.slice_rows) | (uint64_t(info.row_window)<<32), info.slice_count, info.slots, info.bytes};
    static_assert(sizeof(fields)+sizeof(uint64_t) == detail::header_bytes);
    const auto hash = checksum(fields, sizeof(fields));
    __builtin_memcpy(out, fields, sizeof(fields));
    __builtin_memcpy(static_cast<unsigned char *>(out)+sizeof(fields), &hash, sizeof(hash));
    return true;
}

bool detail::decode_header(const void *data, PartInfo *out) noexcept {
    uint64_t fields[16];
    __builtin_memcpy(fields, data, sizeof(fields));
    const bool rows = fields[0] == row_part_magic;
    const bool typed = fields[0] == typed_part_magic;
    const uint64_t flags = fields[10]>>48;
    const bool compact = rows || typed ? (flags&1) != 0 : fields[0] == compact_part_magic;
    const uint64_t code = flags>>3;
    const auto kind = fields[10]&0xffffu;
    if ((!typed && !rows && !compact && fields[0] != part_magic) || kind > 0x101 ||
        (typed ? !code || code >= sizeof(value_codes)/sizeof(*value_codes) :
         rows ? flags < 2 || flags > 7 : flags || fields[11] > UINT32_MAX) ||
        fields[12] > UINT32_MAX || fields[13] > SIZE_MAX || fields[14] > SIZE_MAX ||
        fields[15] != checksum(fields, sizeof(fields)-8)) return false;
    const PartInfo info{fields[1], fields[2], fields[3], {fields[4], fields[5]},
        fields[6], fields[7], fields[8], fields[9], Validation(fields[10]&255),
        PartLayout(kind>>8), unsigned(fields[11]), unsigned(fields[12]),
        size_t(fields[13]), size_t(fields[14]), uint32_t(fields[10]>>16), compact,
        uint32_t(fields[11]>>32), (flags&2) != 0, (flags&4) != 0,
        typed ? value_codes[code] : ScalarType::f16};
    unsigned char encoded[header_bytes];
    if (!encode_header(info, encoded) || (typed && __builtin_memcmp(data, encoded, sizeof(encoded)))) return false;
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

Status detail::write_part(const char *path, const PartInfo &info, const void *payload, size_t bytes,
                          Verification *verification, uint64_t now) noexcept {
    if (!path || !info.revision || !detail::payload_valid(info, payload, bytes)) return Status::invalid_argument;
    const auto hash = id(detail::checksum(payload, info.bytes));
    try {
        using namespace cellshard;
        const domain_binding domain{domain_binding_role::primary, domain_id{id(info.row_axis)},
            partition_map_id{info.source_generation}, partition_id{hash}, order_id{info.revision}};
        const image_descriptor_view image{
            image_id{hash}, {producer_abi_id{producer}, structure_id{info.source_generation},
                geometry_id{hash}, operator_class_id{1}, scalar_encoding(info.value),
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
        // CellShard replaces the placeholder with the completed image. Hold
        // that inode across publication and capture ctime after both links
        // have been updated.
        const Input completed{verification && now
            ? ::open(temporary.path, O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW) : -1};
        FileIdentity before{}, after{};
        Inspection image_info{};
        const bool seed = completed.fd >= 0 && identify(completed.fd, &before) &&
            inspect(completed.fd, before.bytes, &image_info) == Status::ok &&
            same_part(info, image_info.info) && image_info.hash == hash;
        const auto commit = temporary.commit(path);
        if (verification && commit == Status::ok) {
            *verification = {};
            struct stat published{};
            if (seed && !temporary.path[0] && ::lstat(path, &published) == 0 &&
                identify(published, &after) && same_file(before, after))
                *verification = {after, image_info.payload_offset, descriptor_hash(info), hash, expiry(now)};
        }
        return commit;
    } catch (...) {
        return Status::io_error;
    }
}

Status write_part(const char *path, const PartInfo &info, const void *payload, size_t bytes) noexcept {
    return detail::write_part(path, info, payload, bytes, nullptr, 0);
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

namespace {

Status locate(int fd, const detail::FileIdentity &file, const PartInfo *expected,
              const detail::Verification *verification, uint64_t descriptor, uint64_t now,
              Inspection *result, bool *reused, bool *invalidated) noexcept {
    *reused = verification && reuse(*verification, file, descriptor, now);
    if (*reused) {
        *result = {*expected, verification->payload_offset, verification->payload_hash, file.bytes};
        return Status::ok;
    }
    auto status = inspect(fd, file.bytes, result);
    if (status == Status::ok && ((expected && !detail::same_part(*expected, result->info)) ||
        (verification && verification->expires_ns && verification->descriptor_hash == descriptor &&
         verification->payload_hash != result->hash))) status = Status::stale;
    if (invalidated && (status == Status::invalid_data || status == Status::unsupported ||
        status == Status::stale || file.bytes < 32)) {
        detail::FileIdentity after;
        if (identify(fd,&after) && same_identity(file,after)) *invalidated = true;
    }
    return status;
}

Status failed_open(bool *invalidated) noexcept {
    if (invalidated && (errno == ENOENT || errno == ENOTDIR)) *invalidated = true;
    return Status::io_error;
}

bool identify_part(int fd, detail::FileIdentity *out, bool *invalidated) noexcept {
    struct stat s{};
    if (::fstat(fd,&s) != 0) return false;
    if (identify(s,out)) return true;
    if (invalidated) *invalidated = true;
    return false;
}

bool still_same(int fd, const detail::FileIdentity &file) noexcept {
    detail::FileIdentity after;
    return identify(fd,&after) && same_identity(file,after);
}

Status load_part(const char *path, PartInfo *out, const PartInfo *expected, void *payload, size_t capacity,
                 detail::Verification *verification, uint64_t now, bool *invalidated) noexcept {
    if (invalidated) *invalidated = false;
    if (!path || !payload || uintptr_t(payload)%part_alignment) return Status::invalid_argument;
    const Input input{::open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC)};
    if (input.fd < 0) return failed_open(invalidated);
    detail::FileIdentity file;
    if (!identify_part(input.fd,&file,invalidated)) return Status::io_error;
    Inspection result;
    const uint64_t descriptor = expected ? descriptor_hash(*expected) : 0;
    bool reused;
    const auto status = locate(input.fd, file, expected, verification, descriptor, now, &result, &reused,invalidated);
    if (status != Status::ok) return status;
    if (capacity < result.info.bytes) return Status::capacity;
    if (!detail::read_exact(input.fd, payload, result.info.bytes, result.payload_offset))
        return Status::io_error;
    if (verification && !still_same(input.fd,file)) return Status::stale;
    // Publication and a cold read both check the checksum and structure.
    // A live receipt covers those checks while the file identity matches.
    if (!reused && (id(detail::checksum(payload, result.info.bytes)) != result.hash ||
        !detail::payload_valid(result.info, payload, capacity))) {
        if (invalidated && still_same(input.fd,file)) *invalidated = true;
        return Status::invalid_data;
    }
    if (verification && !reused) *verification = {file, result.payload_offset, descriptor, result.hash, expiry(now)};
    if (out) *out = result.info;
    return Status::ok;
}

} // namespace

Status read_part(const char *path, PartInfo *out, void *payload, size_t capacity) noexcept {
    if (!out) return Status::invalid_argument;
    return load_part(path, out, nullptr, payload, capacity, nullptr, 0,nullptr);
}

Status detail::read_part(const char *path, const PartInfo &expected, void *payload, size_t capacity,
                         Verification *verification, uint64_t now, bool *invalidated) noexcept {
    return load_part(path, nullptr, &expected, payload, capacity, verification, now,invalidated);
}

Status detail::check_part_file(const char *path, const PartInfo &expected, bool *invalidated) noexcept {
    if (invalidated) *invalidated = false;
    if (!path) return Status::invalid_argument;
    const Input input{::open(path,O_RDONLY | O_NONBLOCK | O_CLOEXEC)};
    if (input.fd < 0) return failed_open(invalidated);
    FileIdentity file;
    if (!identify_part(input.fd,&file,invalidated)) return Status::io_error;
    Inspection result;
    bool reused;
    return locate(input.fd,file,&expected,nullptr,0,0,&result,&reused,invalidated);
}

namespace {

// Count reads from the payload itself. The envelope inspector handles its own metadata I/O.
struct PayloadFile {
    int fd;
    ReadCounters *counts;

    bool read(void *data, size_t bytes, off_t at) const noexcept {
        if (!counts) return detail::read_exact(fd,data,bytes,at);
        auto *p = static_cast<unsigned char *>(data);
        while (bytes) {
            constexpr size_t limit = 1u<<30;
            const ssize_t n = ::pread(fd,p,bytes < limit ? bytes : limit,at);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            ++counts->backend_reads;
            counts->backend_bytes += size_t(n);
            p += n; bytes -= size_t(n); at += n;
        }
        return true;
    }
};

bool read_prefix(const PayloadFile &file, off_t table, const PartInfo &info, uint64_t row, uint64_t *value) noexcept {
    if (!info.compact_row_offsets) return file.read(value,8,table+off_t(row*8));
    *value = row == info.rows.count ? info.entries : 0;
    if (!row || row == info.rows.count) return true;
    const uint64_t g = row/detail::row_offset_group_size;
    const size_t i = size_t(row%detail::row_offset_group_size);
    if (!g) {
        uint16_t delta;
        if (!file.read(&delta,sizeof(delta),table+off_t((i-1)*2))) return false;
        *value = delta;
        return true;
    }
    const size_t width = detail::anchor_width(info.entries);
    unsigned char group[detail::max_prefix_group_bytes];
    if (!file.read(group,width+i*2,table+off_t(detail::prefix_group(g,width)))) return false;
    *value = detail::compact_prefix(group,width,i);
    return true;
}

Status file_row_requirements(const char *path, const PartInfo &expected, Range range,
                             ReadPlan *out, const detail::Verification *verification, uint64_t now,
                             bool *invalidated, ReadCounters *payload_reads) noexcept {
    if (invalidated) *invalidated = false;
    if (!path || !out || range.first < expected.rows.first) return Status::invalid_argument;
    const auto first = range.first-expected.rows.first;
    if (!range_fits({first, range.count}, expected.rows.count)) return Status::invalid_argument;
    const Input input{::open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC)};
    if (input.fd < 0) return failed_open(invalidated);
    detail::FileIdentity file;
    if (!identify_part(input.fd,&file,invalidated)) return Status::io_error;
    Inspection result;
    bool reused;
    const uint64_t descriptor = verification ? descriptor_hash(expected) : 0;
    const auto status = locate(input.fd, file, &expected, verification, descriptor, now, &result, &reused,invalidated);
    if (status != Status::ok) return status;
    uint64_t entries = expected.entries;
    if (!reused || first || range.count != expected.rows.count) {
        size_t offset;
        if (!detail::prefix_offset(expected, &offset)) {
            if (invalidated && still_same(input.fd,file)) *invalidated = true;
            return Status::invalid_data;
        }
        const off_t table = result.payload_offset+off_t(offset);
        const uint64_t last = first+range.count;
        uint64_t begin = 0, end = expected.entries;
        const PayloadFile payload{input.fd,payload_reads};
        if (((first || !reused) && !read_prefix(payload,table,expected,first,&begin)) ||
            ((last != expected.rows.count || !reused) && !read_prefix(payload,table,expected,last,&end)))
            return Status::io_error;
        if (verification && !still_same(input.fd,file)) return Status::stale;
        if (end < begin || end > expected.entries || (!first && begin) ||
            (last == expected.rows.count && end != expected.entries)) {
            if (invalidated && (verification || still_same(input.fd,file))) *invalidated = true;
            return Status::invalid_data;
        }
        entries = end-begin;
    }
    const MatrixInfo info{expected.rows.count, expected.columns, expected.source_generation,
        {expected.row_axis, AxisRole::cells}, {expected.column_axis, AxisRole::features},
        Layout::csr, expected.value, ScalarType::u32, ScalarType::u64};
    const auto result_status = plan_block(info, {{first, range.count}, {0, expected.columns}}, entries, out);
    if (result_status == Status::ok) out->block.rows = range;
    return result_status;
}

} // namespace

Status read_rows_requirements(const char *path, const PartInfo &expected, Range range,
                             ReadPlan *out) noexcept {
    return file_row_requirements(path,expected,range,out,nullptr,0,nullptr,nullptr);
}

Status detail::read_rows_requirements(const char *path, const PartInfo &expected, Range range,
                                     ReadPlan *out, const Verification &verification, uint64_t now,
                                     bool *invalidated, ReadCounters *payload_reads) noexcept {
    return file_row_requirements(path,expected,range,out,
        verification.expires_ns ? &verification : nullptr,now,invalidated,payload_reads);
}

namespace {

constexpr size_t csr_scan_bytes = 256u<<10;
// Below this point a few short preads cost more than one whole-part transfer
// on warm local files. Keep those small parts on the existing path.
constexpr size_t csr_section_minimum_bytes = 16u<<10;
// Bound the selected I/O even when a part contains very long rows.
constexpr size_t csr_selection_bytes = 512u<<10;

struct PrefixSpan {
    size_t offset, bytes;
};

PrefixSpan prefix_span(const PartInfo &part, uint64_t first, uint64_t last) noexcept {
    if (!part.compact_row_offsets) return {size_t(first)*8,size_t(last-first+1)*8};
    const uint64_t g = first/detail::row_offset_group_size;
    const uint64_t stored_last = last == part.rows.count ? last-1 : last;
    const uint64_t end = stored_last/detail::row_offset_group_size;
    const size_t width = detail::anchor_width(part.entries);
    const size_t begin = detail::prefix_group(g,width);
    return {begin,detail::prefix_group(end,width)+(end ? width : 0)+
        2*size_t(stored_last%detail::row_offset_group_size)-begin};
}

// Buffered sequential reads may span section boundaries. New bytes enter the
// digest once, even when a compact offset group straddles two input blocks.
struct PayloadStream {
    const PayloadFile &file;
    off_t base;
    size_t bytes;
    unsigned char *buffer;
    size_t capacity;
    uint64_t *hash = nullptr;
    size_t fetched = 0, used = 0, present = 0;

    bool ensure(size_t need) noexcept {
        const size_t pending = present-used;
        if (need <= pending) return true;
        if (need > capacity || need-pending > bytes-fetched) return false;
        if (pending) __builtin_memmove(buffer,buffer+used,pending);
        const size_t room = capacity-pending, left = bytes-fetched;
        const size_t n = room < left ? room : left;
        if (!file.read(buffer+pending,n,base+off_t(fetched))) return false;
        if (hash) *hash = detail::checksum(buffer+pending,n,*hash);
        fetched += n; present = pending+n; used = 0;
        return true;
    }

    const unsigned char *take(size_t n) noexcept {
        if (!ensure(n)) return nullptr;
        const auto *p = buffer+used;
        used += n;
        return p;
    }

    const unsigned char *take_block(uint64_t left, size_t width, size_t *n) noexcept {
        if (!ensure(width)) return nullptr;
        const size_t ready = (present-used)/width;
        *n = ready < left ? ready : size_t(left);
        return take(*n*width);
    }
};

struct SelectedPrefix {
    uint64_t first, last, entries, *offsets;
    uint64_t begin = 0, previous = 0;

    bool accept(uint64_t row, uint64_t at) noexcept {
        if (at < previous || at > entries || (!row && at)) return false;
        previous = at;
        if (first <= row && row <= last) {
            if (row == first) begin = at;
            offsets[row-first] = at-begin;
        }
        return true;
    }
};

Status read_prefixes(PayloadStream &stream, const PartInfo &part, uint64_t first, uint64_t last,
                     SelectedPrefix *prefix) noexcept {
    if (!part.compact_row_offsets) {
        for (uint64_t row = first; row <= last; ++row) {
            const auto *p = stream.take(8);
            if (!p) return Status::io_error;
            if (!prefix->accept(row,detail::packed_value<uint64_t>(p))) return Status::invalid_data;
        }
        return last == part.rows.count && prefix->previous != part.entries ? Status::invalid_data : Status::ok;
    }
    const size_t width = detail::anchor_width(part.entries);
    const uint64_t stored_end = last < part.rows.count ? last+1 : part.rows.count;
    for (uint64_t row = first-first%detail::row_offset_group_size; row < stored_end;) {
        const uint64_t g = row/detail::row_offset_group_size;
        const size_t n = detail::compact_prefix_group_rows(stored_end,g);
        const size_t anchor = g ? width : 0;
        const auto *p = stream.take(anchor+2*(n-1));
        if (!p) return Status::io_error;
        for (size_t i = 0; i < n; ++i)
            if (!prefix->accept(row+i,detail::compact_prefix(p,anchor,i)))
                return Status::invalid_data;
        row += n;
    }
    if (last == part.rows.count && !prefix->accept(last,part.entries)) return Status::invalid_data;
    return Status::ok;
}

template<class Column>
Status read_columns(PayloadStream &stream, const PartInfo &part, uint64_t first, uint64_t count,
                    uint64_t begin, uint64_t end, uint32_t *output) noexcept {
    const uint32_t limit = part.columns ? uint32_t(part.columns-1-part.column_base) : 0;
    for (uint64_t at = first, last = first+count; at < last;) {
        size_t n;
        const auto *p = stream.take_block(last-at,sizeof(Column),&n);
        if (!p) return Status::io_error;
        bool bad = false;
        for (size_t j = 0; j < n; ++j) bad |= detail::packed_value<Column>(p+j*sizeof(Column)) > limit;
        if (bad) return Status::invalid_data;
        const uint64_t lo = at < begin ? begin : at, hi = at+n < end ? at+n : end;
        if (lo < hi) {
            p += (lo-at)*sizeof(Column);
            auto *dst = output+(lo-begin);
            if constexpr (sizeof(Column) == sizeof(*dst)) {
                __builtin_memcpy(dst,p,size_t(hi-lo)*sizeof(Column));
            } else {
                for (uint64_t j = 0; j < hi-lo; ++j)
                    dst[j] = part.column_base+detail::packed_value<Column>(p+j*sizeof(Column));
            }
        }
        at += n;
    }
    return Status::ok;
}

Status read_columns(PayloadStream &stream, const PartInfo &part, uint64_t first, uint64_t count,
                    uint64_t begin, uint64_t end, Buffers output) noexcept {
    auto *dst = static_cast<uint32_t *>(output.indices);
    return part.compact_columns ? read_columns<uint16_t>(stream,part,first,count,begin,end,dst)
                                : read_columns<uint32_t>(stream,part,first,count,begin,end,dst);
}

Status read_selected_columns(const PayloadFile &file, const PartInfo &part, off_t at, size_t count,
                             unsigned char *scratch, size_t capacity, uint32_t *out) noexcept {
    if (!count) return Status::ok;
    const uint32_t limit = uint32_t(part.columns-1-part.column_base);
    bool invalid = false;
    if (!part.compact_columns) {
        if (!file.read(out,count*sizeof(*out),at)) return Status::io_error;
        for (size_t j = 0; j < count; ++j) invalid |= out[j] > limit;
    } else {
        const auto *indices = reinterpret_cast<const uint16_t *>(scratch);
        const size_t room = capacity/sizeof(*indices);
        for (size_t first = 0; first < count;) {
            const size_t n = count-first < room ? count-first : room;
            const size_t bytes = n*sizeof(*indices);
            if (!file.read(scratch,bytes,at)) return Status::io_error;
            for (size_t j = 0; j < n; ++j) {
                const uint32_t column = indices[j];
                invalid |= column > limit;
                out[first+j] = part.column_base+column;
            }
            first += n;
            at += off_t(bytes);
        }
    }
    return invalid ? Status::invalid_data : Status::ok;
}

Status read_csr_payload(const PayloadFile &file, const Inspection &part, detail::CsrSections sections,
                      uint64_t first, uint64_t last, uint64_t entries, Buffers output,
                      unsigned char *scratch, size_t capacity, bool reused) noexcept {
    const auto &info = part.info;
    SelectedPrefix prefix{first,last,info.entries,static_cast<uint64_t *>(output.offsets)};
    const size_t iw = detail::column_width(info.compact_columns), vw = scalar_bytes(info.value);
    if (reused) {
        const auto span = prefix_span(info,first,last);
        const off_t data = part.payload_offset+off_t(detail::header_bytes);
        PayloadStream offsets{file,data+off_t(span.offset),span.bytes,scratch,capacity};
        auto status = read_prefixes(offsets,info,first,last,&prefix);
        if (status != Status::ok) return status;
        if (prefix.previous-prefix.begin != entries) return Status::stale;
        status = read_selected_columns(file,info,data+off_t(sections.columns+prefix.begin*iw),size_t(entries),
            scratch,capacity,static_cast<uint32_t *>(output.indices));
        if (status != Status::ok) return status;
        return file.read(output.values,size_t(entries)*vw,
                         data+off_t(sections.values+prefix.begin*vw)) ? Status::ok : Status::io_error;
    }

    uint64_t hash = 1469598103934665603ull;
    PayloadStream stream{file,part.payload_offset,info.bytes,scratch,capacity,&hash};
    const auto *header = stream.take(detail::header_bytes);
    if (!header) return Status::io_error;
    PartInfo on_disk;
    if (!detail::decode_header(header,&on_disk) || !detail::same_part(info,on_disk)) return Status::invalid_data;
    auto status = read_prefixes(stream,info,0,info.rows.count,&prefix);
    if (status != Status::ok) return status;
    if (!stream.take(sections.columns-sections.prefix_bytes)) return Status::io_error;
    const uint64_t count = prefix.offsets[last-first];
    const bool match = count == entries;
    const uint64_t begin = match ? prefix.begin : 0, end = match ? prefix.begin+count : 0;
    status = read_columns(stream,info,0,info.entries,begin,end,output);
    if (status != Status::ok) return status;
    auto *dst = static_cast<unsigned char *>(output.values);
    const size_t from = size_t(begin)*vw, to = size_t(end)*vw;
    for (size_t at = 0, total = sections.end-sections.values; at < total;) {
        size_t n;
        const auto *p = stream.take_block(total-at,1,&n);
        if (!p) return Status::io_error;
        const size_t lo = at < from ? from : at, hi = at+n < to ? at+n : to;
        if (lo < hi) __builtin_memcpy(dst+(lo-from),p+(lo-at),hi-lo);
        at += n;
    }
    if (id(hash) != part.hash) return Status::invalid_data;
    return match ? Status::ok : Status::stale;
}

} // namespace

size_t detail::csr_row_read_scratch(const PartInfo &part, Range range, uint64_t entries,
                                   bool allow_whole_part) noexcept {
    if (part.layout != PartLayout::csr || part.bytes < csr_section_minimum_bytes ||
        !range.count || range.first < part.rows.first || entries > part.entries)
        return 0;
    const uint64_t first = range.first-part.rows.first;
    if (!range_fits({first,range.count},part.rows.count) || part.rows.count > UINT32_MAX) return 0;
    const size_t width = scalar_bytes(part.value);
    if (!width) return 0;
    const size_t scratch = part.bytes < csr_scan_bytes ? part.bytes : csr_scan_bytes;
    if (range.count == part.rows.count)
        return allow_whole_part && part.bytes >= csr_direct_part_minimum_bytes && entries == part.entries ? scratch : 0;
    if (range.count > csr_selection_rows) return 0;
    const size_t prefix = prefix_span(part,first,first+range.count).bytes;
    const size_t budget = part.bytes/2 < csr_selection_bytes ? part.bytes/2 : csr_selection_bytes;
    if (prefix > budget || entries > (budget-prefix)/(column_width(part.compact_columns)+width)) return 0;
    return scratch;
}

Status detail::read_csr_rows(const char *path, const PartInfo &expected, Range range, uint64_t entries,
                             Buffers buffers, void *scratch, size_t capacity, Verification *verification,
                             uint64_t now, MatrixView *out, ReadCounters *counts, bool *invalidated) noexcept {
    if (invalidated) *invalidated = false;
    if (counts) *counts = {0,0,0,0,0,0,backend_reads_valid|backend_bytes_valid};
    if (!path || !out) return Status::invalid_argument;
    const size_t needed = csr_row_read_scratch(expected,range,entries,true);
    if (!needed) return Status::unsupported;
    if (capacity < needed) return Status::capacity;
    const auto first = range.first-expected.rows.first;
    const MatrixInfo info{expected.rows.count,expected.columns,expected.source_generation,
        {expected.row_axis,AxisRole::cells},{expected.column_axis,AxisRole::features},
        Layout::csr,expected.value,ScalarType::u32,ScalarType::u64};
    ReadPlan plan;
    auto status = plan_block(info,{{first,range.count},{0,expected.columns}},entries,&plan);
    if (status == Status::ok) status = check_destination(info,plan,{buffers});
    if (status != Status::ok) return status;
    io::detail::Span work, values, columns, offsets;
    if (!io::detail::span(scratch,needed,part_alignment,&work) ||
        !io::detail::span(buffers.values,plan.value_bytes,scalar_bytes(info.value),&values) ||
        !io::detail::span(buffers.indices,plan.index_bytes,4,&columns) ||
        !io::detail::span(buffers.offsets,plan.offset_bytes,8,&offsets) ||
        io::detail::overlap(work,values) || io::detail::overlap(work,columns) ||
        io::detail::overlap(work,offsets)) return Status::invalid_argument;

    const Input input{::open(path,O_RDONLY | O_NONBLOCK | O_CLOEXEC)};
    if (input.fd < 0) return failed_open(invalidated);
    FileIdentity file;
    if (!identify_part(input.fd,&file,invalidated)) return Status::io_error;
    const auto descriptor = descriptor_hash(expected);
    Inspection part;
    bool reused;
    status = locate(input.fd,file,&expected,verification,descriptor,now,&part,&reused,invalidated);
    if (status != Status::ok) return status;
    CsrSections sections;
    if (!csr_sections(expected,&sections)) {
        if (invalidated && still_same(input.fd,file)) *invalidated = true;
        return Status::invalid_data;
    }
    status = read_csr_payload({input.fd,counts},part,sections,first,first+range.count,entries,
        buffers,static_cast<unsigned char *>(scratch),needed,reused);
    if (!still_same(input.fd,file)) return Status::stale;
    if (status != Status::ok) {
        if (invalidated && status == Status::invalid_data) *invalidated = true;
        return status;
    }
    if (verification && !reused) *verification = {file,part.payload_offset,descriptor,part.hash,expiry(now)};
    plan.block.rows = range;
    *out = make_view(info,plan,{buffers},expected.validation);
    return Status::ok;
}

namespace {

Status copy_part_file(const char *source, const char *destination, const PartInfo *expected,
                      bool *invalidated) noexcept {
    if (invalidated) *invalidated = false;
    if (!source || !destination) return Status::invalid_argument;
    const Input input{::open(source, O_RDONLY | O_NONBLOCK | O_CLOEXEC)};
    if (input.fd < 0) return failed_open(invalidated);
    detail::FileIdentity file;
    if (!identify_part(input.fd,&file,invalidated)) return Status::io_error;
    Inspection result;
    bool reused;
    const auto status = locate(input.fd,file,expected,nullptr,0,0,&result,&reused,invalidated);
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
    if (expected && !still_same(input.fd,file)) return Status::stale;
    if (id(hash) != result.hash) {
        if (invalidated) *invalidated = true;
        return Status::invalid_data;
    }
    if (::fsync(temporary.fd)) return Status::io_error;
    return temporary.commit(destination);
}

} // namespace

Status copy_part(const char *source, const char *destination) noexcept {
    return copy_part_file(source,destination,nullptr,nullptr);
}

Status detail::copy_part(const char *source, const char *destination, const PartInfo &expected,
                         bool *invalidated) noexcept {
    return copy_part_file(source,destination,&expected,invalidated);
}

} // namespace cellerator::io::native

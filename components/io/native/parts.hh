#pragma once

#include <Cellerator/io/native.hh>
#include <sys/types.h>

namespace cellerator::io::native::detail {

inline constexpr size_t header_bytes = 128;
inline constexpr size_t row_offset_group_size = 32;
inline constexpr uint64_t verification_lifetime_ns = 60000000000ull;

struct FileIdentity {
    uint64_t device = 0, inode = 0;
    off_t bytes = 0;
    int64_t modified_sec = 0, changed_sec = 0;
    uint32_t modified_nsec = 0, changed_nsec = 0;
};

struct Verification {
    FileIdentity file{};
    off_t payload_offset = 0;
    uint64_t descriptor_hash = 0, payload_hash = 0, expires_ns = 0;
};

// Each slot belongs to one immutable manifest entry. Supply monotonic
// nanoseconds. The receipt is refreshed only by a published or fully checked
// payload and never by a reuse hit.
Status write_part(const char *, const PartInfo &, const void *, size_t, Verification *, uint64_t) noexcept;
Status read_part(const char *, const PartInfo &, void *, size_t, Verification *, uint64_t) noexcept;
Status read_rows_requirements(const char *, const PartInfo &, Range, ReadPlan *,
                              const Verification &, uint64_t) noexcept;

inline size_t row_map_width(bool compact, uint32_t window) noexcept {
    return !compact ? 4 : !window ? 0 : window <= 256 ? 1 : 2;
}

inline size_t anchor_width(uint64_t entries) noexcept { return entries <= UINT32_MAX ? 4 : 8; }

inline bool prefix_bytes(uint64_t rows, uint64_t entries, bool compact, size_t *out) noexcept {
    if (rows > UINT32_MAX) return false;
    if (!compact) return !__builtin_mul_overflow(rows+1, 8, out);
    if (!rows) { *out = 0; return true; }
    const uint64_t groups = (rows-1)/row_offset_group_size+1;
    size_t deltas, anchors;
    return !__builtin_mul_overflow(rows-groups, 2, &deltas) &&
        !__builtin_mul_overflow(groups-1, anchor_width(entries), &anchors) &&
        !__builtin_add_overflow(deltas, anchors, out);
}

// Each group stores its base followed by its interior deltas. Group zero
// omits its known zero base. A caller looking up an interior row can fetch
// that group's base and delta with one short read.
inline size_t prefix_group(uint64_t group, size_t anchor) noexcept {
    constexpr size_t deltas = 2*(row_offset_group_size-1);
    return group ? deltas+(size_t(group)-1)*(anchor+deltas) : 0;
}

uint64_t checksum(const void *, size_t, uint64_t initial = 1469598103934665603ull) noexcept;
bool same_part(const PartInfo &, const PartInfo &) noexcept;
bool encode_header(const PartInfo &, void *) noexcept;
bool decode_header(const void *, PartInfo *) noexcept;
bool payload_valid(const PartInfo &, const void *, size_t) noexcept;
bool prefix_offset(const PartInfo &, size_t *) noexcept;
bool read_exact(int, void *, size_t, off_t) noexcept;
bool write_exact(int, const void *, size_t) noexcept;
bool sync_parent(const char *) noexcept;
bool valid_name(const char *) noexcept;

} // namespace cellerator::io::native::detail

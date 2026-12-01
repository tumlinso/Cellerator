#pragma once

#include <Cellerator/io/native.hh>
#include <sys/types.h>

namespace cellerator::io::native::detail {

inline constexpr size_t header_bytes = 128;
inline constexpr size_t row_offset_group_size = 32;
inline constexpr uint64_t verification_lifetime_ns = 60000000000ull;
inline constexpr uint64_t csr_selection_rows = 32;
inline constexpr size_t csr_direct_part_minimum_bytes = 512u<<10;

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
// invalidated identifies a missing file or confirmed damage to this entry.
// Caller errors and a file changing during inspection leave it false.
Status read_part(const char *, const PartInfo &, void *, size_t, Verification *, uint64_t,
                 bool *invalidated = nullptr) noexcept;
Status check_part_file(const char *, const PartInfo &, bool *invalidated) noexcept;
Status copy_part(const char *, const char *, const PartInfo &, bool *invalidated) noexcept;
Status read_rows_requirements(const char *, const PartInfo &, Range, ReadPlan *,
                              const Verification &, uint64_t, bool *invalidated = nullptr,
                              ReadCounters *payload_reads = nullptr) noexcept;
// These borrow an aligned, immutable payload already authenticated against
// this descriptor by read_part. The caller retains its payload lock.
Status read_verified_rows_requirements(const PartInfo &, const void *, size_t, Range, ReadPlan *) noexcept;
Status read_verified_rows(const PartInfo &, const void *, size_t, Range, Buffers, MatrixView *) noexcept;

// A zero requirement selects the ordinary part reader. The CSR section
// reader provisions enough scratch to check an expired receipt with a bounded scan.
// The output uses U32 columns and U64 offsets. Counters track payload reads.
size_t csr_row_read_scratch(const PartInfo &, Range, uint64_t entries, bool allow_whole_part = false) noexcept;
Status read_csr_rows(const char *, const PartInfo &, Range, uint64_t expected_entries,
                     Buffers, void *, size_t, Verification *, uint64_t, MatrixView *,
                     ReadCounters * = nullptr, bool *invalidated = nullptr) noexcept;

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

inline constexpr size_t max_prefix_group_bytes = 8+2*(row_offset_group_size-1);

template<class T>
T packed_value(const unsigned char *p) noexcept {
    T x;
    __builtin_memcpy(&x,p,sizeof(T));
    return x;
}

inline size_t compact_prefix_group_rows(uint64_t rows, uint64_t group) noexcept {
    const uint64_t left = rows-group*row_offset_group_size;
    return left < row_offset_group_size ? size_t(left) : row_offset_group_size;
}

inline uint64_t compact_prefix(const unsigned char *group, size_t anchor, size_t row) noexcept {
    const uint64_t base = !anchor ? 0 : anchor == 4 ? packed_value<uint32_t>(group)
                                                   : packed_value<uint64_t>(group);
    if (!row) return base;
    const uint64_t delta = packed_value<uint16_t>(group+anchor+(row-1)*2);
    return base <= UINT64_MAX-delta ? base+delta : UINT64_MAX;
}

inline uint64_t row_prefix(const PartInfo &info, const unsigned char *p, uint64_t row) noexcept {
    if (!info.compact_row_offsets) return packed_value<uint64_t>(p+row*8);
    if (row == info.rows.count) return info.entries;
    if (!row) return 0;
    const uint64_t g = row/row_offset_group_size;
    const size_t width = anchor_width(info.entries);
    return compact_prefix(p+prefix_group(g,width),g ? width : 0,size_t(row%row_offset_group_size));
}

// Offsets are relative to the beginning of the CSR row-prefix section.
struct CsrSections {
    size_t prefix_bytes = 0, columns = 0, values = 0, end = 0;
};

inline size_t column_width(bool compact) noexcept { return compact ? 2 : 4; }

inline bool csr_sections(uint64_t rows, uint64_t entries, size_t value_width, bool compact_columns,
                         bool compact_offsets, CsrSections *out) noexcept {
    size_t prefix, indices, values;
    const size_t width = column_width(compact_columns);
    if (!prefix_bytes(rows,entries,compact_offsets,&prefix) || prefix > SIZE_MAX-(width-1) ||
        __builtin_mul_overflow(entries,width,&indices) ||
        __builtin_mul_overflow(entries,value_width,&values)) return false;
    CsrSections s{prefix,(prefix+width-1)&~(width-1)};
    if (__builtin_add_overflow(s.columns,indices,&s.values) ||
        __builtin_add_overflow(s.values,values,&s.end)) return false;
    *out = s;
    return true;
}

inline bool csr_sections(const PartInfo &part, CsrSections *out) noexcept {
    const size_t width = scalar_bytes(part.value);
    return part.layout == PartLayout::csr && width && !part.slice_rows && !part.slice_count &&
        !part.slots && part.bytes >= header_bytes && csr_sections(part.rows.count,part.entries,width,
        part.compact_columns,part.compact_row_offsets,out) && out->end == part.bytes-header_bytes;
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

#include <Cellerator/layout/sliced_ell_partition.hh>

namespace cellerator::layout {
namespace {

using memory::status;
using tensor::base::device::SlicedEllComputeView;
using tensor::base::device::SlicedEllLayout;
using tensor::base::device::SlicedEllShape;

size_t slot_at(const SlicedEllComputeView &source, unsigned slice) noexcept {
    return slice < source.shape.slice_count ? source.slice_slot_offsets[slice] : source.shape.slots;
}

template<class Value>
status prepare_layout(SlicedEllShape shape, unsigned column_bytes, SlicedEllLayout *out) noexcept {
    return column_bytes == sizeof(uint16_t) ? SlicedEllLayout::prepare_typed<uint16_t, Value>(shape, out)
                                            : SlicedEllLayout::prepare_typed<uint32_t, Value>(shape, out);
}

status prepare_layout(SlicedEllShape shape, const SlicedEllComputeView &source, SlicedEllLayout *out) noexcept {
    return source.value_bytes == sizeof(real::f16_t) ? prepare_layout<real::f16_t>(shape, source.column_bytes, out)
                                                    : prepare_layout<float>(shape, source.column_bytes, out);
}

template<class Column>
size_t count_entries(const void *columns, size_t count) noexcept {
    const auto *c = static_cast<const Column *>(columns);
    constexpr Column padding = Column(~Column(0));
    size_t entries = 0;
    for (size_t i = 0; i < count; ++i) entries += c[i] != padding;
    return entries;
}

} // namespace

status prepare_sliced_ell_partition(SlicedEllComputeView source, uint8_t *boundaries, size_t capacity,
                                   SlicedEllPartition *out) noexcept {
    const auto s = source.shape;
    if (!boundaries || !out || !source.slice_row_offsets ||
        (s.slice_count && (!source.slice_slot_offsets || !source.slice_widths)) ||
        (s.slots && (!source.col_idx || !source.val)) || bool(s.rows) != bool(s.slice_count) ||
        s.nnz > s.slots || (s.nnz && !s.cols) ||
        (source.column_bytes != sizeof(uint16_t) && source.column_bytes != sizeof(uint32_t)) ||
        (source.value_bytes != sizeof(real::f16_t) && source.value_bytes != sizeof(float)) ||
        (source.column_base && source.column_bytes != sizeof(uint16_t))) return status::invalid_argument;
    if (capacity <= s.slice_count) return status::capacity_exceeded;
    if (source.slice_row_offsets[0] || source.slice_row_offsets[s.slice_count] != s.rows ||
        slot_at(source, 0)) return status::invalid_argument;

    // For a permutation, k distinct entries in [0,k) give the entire
    // logical prefix. A running maximum checks all boundaries in one pass.
    unsigned largest = 0;
    boundaries[0] = 1;
    for (unsigned i = 0; i < s.slice_count; ++i) {
        const unsigned r0 = source.slice_row_offsets[i], r1 = source.slice_row_offsets[i+1];
        const size_t j0 = slot_at(source, i), j1 = slot_at(source, i+1);
        size_t width_slots;
        if (r1 <= r0 || r1 > s.rows || j1 < j0 || j1 > s.slots ||
            (s.slice_rows && (r1-r0 > s.slice_rows || (r1 < s.rows && r1-r0 != s.slice_rows))) ||
            __builtin_mul_overflow(size_t(r1-r0), size_t(source.slice_widths[i]), &width_slots) ||
            width_slots != j1-j0) return status::invalid_argument;
        if (source.physical_to_logical) {
            for (unsigned r = r0; r < r1; ++r) {
                const unsigned logical = source.physical_to_logical[r];
                if (logical >= s.rows) return status::invalid_argument;
                largest = logical > largest ? logical : largest;
            }
        }
        boundaries[i+1] = largest < r1;
    }
    *out = {source, boundaries};
    return status::success;
}

status size_sliced_ell_shard(const SlicedEllPartition &partition, unsigned first_slice, unsigned end_slice,
                             SlicedEllShard *out) noexcept {
    const auto &source = partition.source;
    if (!out || !partition.boundaries || first_slice >= end_slice || end_slice > source.shape.slice_count ||
        !partition.boundaries[first_slice] || !partition.boundaries[end_slice]) return status::invalid_argument;
    SlicedEllShard shard{};
    shard.first_slice = first_slice; shard.end_slice = end_slice;
    shard.first_row = source.slice_row_offsets[first_slice];
    shard.rows = source.slice_row_offsets[end_slice] - shard.first_row;
    shard.slots = slot_at(source, end_slice) - slot_at(source, first_slice);
    shard.column_base = source.column_base;
    shard.row_map = source.physical_to_logical != nullptr;
    const SlicedEllShape shape{shard.rows, source.shape.cols, 0, end_slice-first_slice,
                               source.shape.slice_rows, shard.slots};
    auto result = prepare_layout(shape, source, &shard.layout);
    if (result != status::success) return result;
    result = shard.layout.packet_bytes(shard.row_map, &shard.bytes);
    if (result == status::success) *out = shard;
    return result;
}

status bind_sliced_ell_shard(const SlicedEllShard &shard, const void *packet, size_t capacity,
                             SlicedEllComputeView *out) noexcept {
    if (!out || !packet) return status::invalid_argument;
    if (!shard.packed) return status::invalid_state;
    size_t bytes;
    auto result = shard.layout.packet_bytes(shard.row_map, &bytes);
    if (result != status::success || bytes != shard.bytes) return status::invalid_state;
    if (capacity < bytes) return status::capacity_exceeded;
    result = shard.layout.bind_compute(packet, capacity, out);
    if (result != status::success) return result;
    out->column_base = shard.column_base;
    if (shard.row_map)
        out->physical_to_logical = reinterpret_cast<const uint32_t *>(
            static_cast<const unsigned char *>(packet) + shard.layout.bytes());
    return status::success;
}

status pack_sliced_ell_shard(const SlicedEllPartition &partition, SlicedEllShard &shard,
                             void *destination, size_t capacity, SlicedEllComputeView *out) noexcept {
    if (!out || !destination) return status::invalid_argument;
    if (reinterpret_cast<uintptr_t>(destination) % SlicedEllLayout::alignment) return status::invalid_alignment;
    SlicedEllShard packed;
    auto result = size_sliced_ell_shard(partition, shard.first_slice, shard.end_slice, &packed);
    if (result != status::success) return result;
    if (capacity < packed.bytes) return status::capacity_exceeded;
    const auto &source = partition.source;
    const size_t first_slot = slot_at(source, packed.first_slice);
    const auto *columns = static_cast<const unsigned char *>(source.col_idx);
    const auto *values = static_cast<const unsigned char *>(source.val);
    auto shape = packed.layout.shape();
    if (packed.slots) {
        columns += first_slot * source.column_bytes;
        values += first_slot * source.value_bytes;
        const size_t nnz = source.column_bytes == sizeof(uint16_t) ? count_entries<uint16_t>(columns, packed.slots)
                                                                  : count_entries<uint32_t>(columns, packed.slots);
        if (nnz > source.shape.nnz) return status::invalid_argument;
        shape.nnz = unsigned(nnz);
        result = prepare_layout(shape, source, &packed.layout);
        if (result != status::success) return result;
    }
    packed.packed = true;
    result = bind_sliced_ell_shard(packed, destination, capacity, out);
    if (result != status::success) return result;

    auto *rows = const_cast<unsigned *>(out->slice_row_offsets);
    auto *widths = const_cast<unsigned *>(out->slice_widths);
    auto *slots = const_cast<unsigned *>(out->slice_slot_offsets);
    for (unsigned i = 0; i < shape.slice_count; ++i) {
        const unsigned s = packed.first_slice+i;
        rows[i] = source.slice_row_offsets[s]-packed.first_row;
        widths[i] = source.slice_widths[s];
        slots[i] = unsigned(slot_at(source, s)-first_slot);
    }
    rows[shape.slice_count] = packed.rows;
    // Initialize alignment gaps without touching valid slots twice.
    const auto zero_gap = [](unsigned char *begin, unsigned char *end) noexcept {
        if (begin < end) __builtin_memset(begin, 0, size_t(end-begin));
    };
    auto *end = reinterpret_cast<unsigned char *>(slots + shape.slice_count);
    auto *base = static_cast<unsigned char *>(destination);
    if (packed.slots) {
        auto *c = static_cast<unsigned char *>(const_cast<void *>(out->col_idx));
        auto *v = static_cast<unsigned char *>(const_cast<void *>(out->val));
        const size_t column_bytes = packed.slots * source.column_bytes, value_bytes = packed.slots * source.value_bytes;
        zero_gap(end, c);
        __builtin_memcpy(c, columns, column_bytes);
        zero_gap(c + column_bytes, v);
        __builtin_memcpy(v, values, value_bytes);
        end = v + value_bytes;
    }
    if (auto *map = const_cast<uint32_t *>(out->physical_to_logical)) {
        zero_gap(end, base + packed.layout.bytes());
        for (unsigned r = 0; r < packed.rows; ++r)
            map[r] = source.physical_to_logical[packed.first_row+r]-packed.first_row;
        end = reinterpret_cast<unsigned char *>(map + packed.rows);
    }
    zero_gap(end, base + packed.bytes);
    shard = packed;
    return status::success;
}

} // namespace cellerator::layout

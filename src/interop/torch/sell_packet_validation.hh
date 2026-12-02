#pragma once

#include <Cellerator/common/compiler_annotations.hh>
#include <Cellerator/tensor/base/sliced_ell_binding.cuh>

#include <cuda_runtime_api.h>

namespace cellerator::tensor::detail {

using base::device::SlicedEllComputeView;

enum class SellIndexType { i16, u16, i32, u32, i64 };

struct SellIndexArray {
    const void *data;
    size_t stride;
    SellIndexType type;
};

struct SellPacketComponents {
    SellIndexArray row_offsets, widths, slot_offsets, columns, row_map;
    const void *values;
    size_t value_stride;
};

enum SellPacketIssue : unsigned {
    sell_bad_index = 1u << 0,
    sell_bad_coverage = 1u << 1,
    sell_bad_offsets = 1u << 2,
    sell_bad_slice_rows = 1u << 3,
    sell_bad_slot_extent = 1u << 4,
    sell_bad_column = 1u << 5,
    sell_bad_permutation = 1u << 6,
    sell_irregular_slices = 1u << 7,
};

struct SellPacketValidation {
    unsigned long long entries = 0;
    unsigned issues = 0;
    unsigned slice_rows = 0;
};

CELLERATOR_HOST_DEVICE inline int64_t sell_index(SellIndexArray array, size_t i) noexcept {
    i *= array.stride;
    switch (array.type) {
    case SellIndexType::i16: return static_cast<const int16_t *>(array.data)[i];
    case SellIndexType::u16: return static_cast<const uint16_t *>(array.data)[i];
    case SellIndexType::i32: return static_cast<const int32_t *>(array.data)[i];
    case SellIndexType::u32: return static_cast<const uint32_t *>(array.data)[i];
    case SellIndexType::i64: return static_cast<const int64_t *>(array.data)[i];
    }
    return -2;
}

template<class Index>
CELLERATOR_HOST_DEVICE inline unsigned pack_sell_index(SellIndexArray from, const void *to,
                                                       size_t i, bool column) noexcept {
    const auto value = sell_index(from, i);
    if ((value < 0 || uint64_t(value) > Index(-1)) && !(column && value == -1))
        return sell_bad_index;
    static_cast<Index *>(const_cast<void *>(to))[i] = Index(value);
    return 0;
}

CELLERATOR_HOST_DEVICE inline unsigned sell_slice_rows(const SlicedEllComputeView &a) noexcept {
    return a.shape.slice_count ? a.slice_row_offsets[1] : 0;
}

CELLERATOR_HOST_DEVICE inline unsigned sell_check_coverage(const SlicedEllComputeView &a) noexcept {
    return a.slice_row_offsets[0] == 0 &&
           a.slice_row_offsets[a.shape.slice_count] == a.shape.rows &&
           bool(a.shape.slice_count) == bool(a.shape.rows) ? 0u : sell_bad_coverage;
}

CELLERATOR_HOST_DEVICE inline bool sell_uniform_slice(unsigned i, unsigned height, unsigned rows,
                                                       unsigned begin, unsigned end) noexcept {
    const uint64_t next = uint64_t(i + 1u)*height;
    return uint64_t(i)*height == begin && end == (next < rows ? next : rows);
}

CELLERATOR_HOST_DEVICE inline unsigned sell_check_slice(const SlicedEllComputeView &a, unsigned i,
                                                       unsigned candidate) noexcept {
    const unsigned begin = a.slice_row_offsets[i], end = a.slice_row_offsets[i + 1];
    const size_t first = a.slice_slot_offsets[i];
    if (begin >= end || end > a.shape.rows || (!i && first != 0)) return sell_bad_offsets;
    const uint64_t span = uint64_t(end - begin)*a.slice_widths[i];
    const size_t last = i + 1u < a.shape.slice_count ? a.slice_slot_offsets[i + 1] : a.shape.slots;
    if (first > a.shape.slots || last < first || last > a.shape.slots || span != last - first)
        return sell_bad_slot_extent;
    if (a.shape.slice_rows && !sell_uniform_slice(i, a.shape.slice_rows, a.shape.rows, begin, end))
        return sell_bad_slice_rows;
    return sell_uniform_slice(i, candidate, a.shape.rows, begin, end) ? 0u : sell_irregular_slices;
}

CELLERATOR_HOST_DEVICE inline unsigned sell_check_column(const SlicedEllComputeView &a, size_t i,
                                                        unsigned long long &entries) noexcept {
    const bool narrow = a.column_bytes == sizeof(uint16_t);
    const uint32_t column = narrow ? static_cast<const uint16_t *>(a.col_idx)[i]
                                  : static_cast<const uint32_t *>(a.col_idx)[i];
    if (column == (narrow ? UINT16_MAX : UINT32_MAX)) return 0;
    ++entries;
    return uint64_t(column) + a.column_base < a.shape.cols ? 0u : sell_bad_column;
}

// Workspace consists of one result followed by rows uint32 flags if a row map
// is present. The host result becomes valid when the caller's stream finishes.
cudaError_t validate_sell_cuda(SlicedEllComputeView packet, const SellPacketComponents *components,
                              SellPacketValidation *workspace, SellPacketValidation *host,
                              cudaStream_t stream) noexcept;

} // namespace cellerator::tensor::detail

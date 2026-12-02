#pragma once

#include <Cellerator/tensor/base/device_views.cuh>

namespace cellerator::ops::matrix::sparse::detail {

struct sliced_ell_row {
    unsigned long slot_offset;
    unsigned int width;
};

__host__ __device__ __forceinline__ sliced_ell_row locate_sliced_ell_row(
    unsigned slice_count, unsigned slice_rows, const unsigned *row_offsets,
    const unsigned *widths, const unsigned *slot_offsets, unsigned row) noexcept {
    unsigned slice = slice_rows ? row / slice_rows : 0u;
    while (slice + 1u < slice_count && row >= row_offsets[slice + 1u]) {
        ++slice;
    }
    if (slice >= slice_count) return {0u, 0u};

    const unsigned width = widths[slice];
    const unsigned long offset = static_cast<unsigned long>(slot_offsets[slice])
        + static_cast<unsigned long>(row - row_offsets[slice]) * width;
    return {offset, width};
}

// An empty slice lookup yields zero slots. A nonzero slice_rows supplies the
// starting slice for uniform batches.
__device__ __forceinline__ sliced_ell_row locate_sliced_ell_row(
    const tensor::base::device::SlicedEllView &matrix, unsigned row) noexcept {
    return locate_sliced_ell_row(matrix.slice_count, matrix.slice_rows,
        matrix.slice_row_offsets, matrix.slice_widths, matrix.slice_slot_offsets, row);
}

} // namespace cellerator::ops::matrix::sparse::detail

#pragma once

#include <Cellerator/memory/view.hh>
#include <Cellerator/tensor/base/sliced_ell_binding.cuh>

#include <cuda_runtime_api.h>

namespace cellerator::ops::matrix::sparse {

using tensor::base::device::SlicedEllComputeView;

enum class SlicedEllScalar { f16, f32 };

// Supply valid prepared SELL, with sorted slice-row offsets covering the
// physical rows and per-slice widths and slot offsets covering only existing
// slots. A nonzero slice_rows denotes uniform slices (except the final one).
// The optional physical_to_logical map is a permutation of zero-based rows.
// All pointers must remain device-accessible through stream completion. Dense
// input strides count elements and may be zero. Output elements must have
// distinct addresses. Input, output and work buffers must not overlap.
//
// The dense scalar kind applies to both dense matrices. SELL has its own
// storage type. Products and accumulation use FP32.
cudaError_t sliced_ell_mm(SlicedEllComputeView matrix,
                          memory::const_matrix_view<void> rhs,
                          memory::matrix_view<void> output,
                          SlicedEllScalar dense_type, cudaStream_t stream) noexcept;

// Transpose multiply overwrites output. FP16 dense output requires disjoint
// contiguous FP32 scratch of output.rows * output.columns elements. For FP32
// the output itself is the accumulator. Cross-row atomic sums may vary in order.
cudaError_t sliced_ell_mm_transpose(SlicedEllComputeView matrix,
                                    memory::const_matrix_view<void> rhs,
                                    memory::matrix_view<void> output,
                                    SlicedEllScalar dense_type, float *scratch,
                                    size_t scratch_elements, cudaStream_t stream) noexcept;

// Materialize in logical row order with FP32 sums. Duplicate sums may vary in order.
cudaError_t sliced_ell_to_dense(SlicedEllComputeView matrix,
                                memory::matrix_view<void> output,
                                SlicedEllScalar dense_type, cudaStream_t stream) noexcept;

// Existing FP16 SELL descriptors presuppose valid slot extents. These two
// overloads use FP32 dense storage and identity row order.
cudaError_t sliced_ell_mm(const tensor::base::device::SlicedEllView &matrix,
                          memory::const_matrix_view<void> rhs,
                          memory::matrix_view<void> output, cudaStream_t stream) noexcept;

// Preserve the model kernels' omission of explicitly stored zeros in their
// weight gradient, including in the presence of nonfinite upstream values.
cudaError_t sliced_ell_mm_transpose(const tensor::base::device::SlicedEllView &matrix,
                                    memory::const_matrix_view<void> rhs,
                                    memory::matrix_view<void> output, cudaStream_t stream) noexcept;

} // namespace cellerator::ops::matrix::sparse

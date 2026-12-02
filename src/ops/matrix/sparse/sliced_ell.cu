#include <Cellerator/ops/matrix/sparse/sliced_ell.cuh>

#include "sliced_ell_row.cuh"

namespace cellerator::ops::matrix::sparse {
namespace {

constexpr unsigned threads = 256;
constexpr unsigned max_blocks = 65535;

unsigned blocks(size_t n) noexcept {
    const size_t count = (n-1)/threads + 1;
    return unsigned(count < max_blocks ? count : max_blocks);
}

bool valid(const SlicedEllComputeView &a) noexcept {
    return (a.column_bytes == sizeof(uint16_t) || a.column_bytes == sizeof(uint32_t))
        && (a.value_bytes == sizeof(real::f16_t) || a.value_bytes == sizeof(float))
        && a.shape.nnz <= a.shape.slots
        && (!a.shape.slice_count || (a.slice_row_offsets && a.slice_widths && a.slice_slot_offsets))
        && (!a.shape.slots || (a.shape.slice_count && a.col_idx && a.val));
}

template<class View>
bool addressable(const View &view, size_t item_size) noexcept {
    if (!view.rows || !view.columns) return true;
    size_t i, j;
    return view.data && reinterpret_cast<uintptr_t>(view.data)%item_size == 0
        && !__builtin_mul_overflow(view.rows-1, view.row_stride, &i)
        && !__builtin_mul_overflow(view.columns-1, view.column_stride, &j)
        && !__builtin_add_overflow(i, j, &i)
        && i < size_t(PTRDIFF_MAX)/item_size;
}

size_t scalar_bytes(SlicedEllScalar type) noexcept {
    return type == SlicedEllScalar::f16 ? sizeof(real::f16_t)
         : type == SlicedEllScalar::f32 ? sizeof(float) : 0;
}

template<class T>
__device__ __forceinline__ float load(T value) noexcept {
    if constexpr (__is_same(T, real::f16_t)) return real::load_f16_storage(value);
    else return value;
}

template<class T>
__device__ __forceinline__ T store(float value) noexcept {
    if constexpr (__is_same(T, real::f16_t)) return real::store_f16_storage(value);
    else return value;
}

__device__ __forceinline__ detail::sliced_ell_row locate(SlicedEllComputeView a, unsigned row) noexcept {
    if (!a.shape.slots) return {0u, 0u};
    return detail::locate_sliced_ell_row(a.shape.slice_count, a.shape.slice_rows,
        a.slice_row_offsets, a.slice_widths, a.slice_slot_offsets, row);
}

template<class Column>
__device__ __forceinline__ unsigned column(SlicedEllComputeView a, size_t slot) noexcept {
    const Column code = static_cast<const Column *>(a.col_idx)[slot];
    const uint64_t index = uint64_t(code) + a.column_base;
    return code != Column(-1) && index < a.shape.cols ? unsigned(index) : a.shape.cols;
}

template<class Column, class Value, class Dense>
__global__ void multiply(SlicedEllComputeView a, memory::const_matrix_view<void> rhs,
                         memory::matrix_view<void> output, size_t count) {
    const auto *v = static_cast<const Value *>(a.val);
    const auto *b = static_cast<const Dense *>(rhs.data);
    auto *c = static_cast<Dense *>(output.data);
    for (size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x; i < count;
         i += size_t(gridDim.x)*blockDim.x) {
        const unsigned row = unsigned(i/output.columns);
        const size_t j = i%output.columns;
        const auto part = locate(a, row);
        const unsigned logical = a.physical_to_logical ? a.physical_to_logical[row] : row;
        float sum = 0.0f;
        for (size_t slot = part.slot_offset; slot < part.slot_offset + part.width; ++slot) {
            const unsigned k = column<Column>(a, slot);
            if (k < a.shape.cols) sum += load(v[slot])*load(b[k*rhs.row_stride + j*rhs.column_stride]);
        }
        c[logical*output.row_stride + j*output.column_stride] = store<Dense>(sum);
    }
}

__global__ void clear_matrix(memory::matrix_view<float> output, size_t count) {
    for (size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x; i < count;
         i += size_t(gridDim.x)*blockDim.x)
        output.data[i/output.columns*output.row_stride + i%output.columns*output.column_stride] = 0.0f;
}

template<bool skip_zero, class Column, class Value, class Dense>
__global__ void multiply_transpose(SlicedEllComputeView a, memory::const_matrix_view<void> rhs,
                                   memory::matrix_view<float> output, size_t count) {
    const auto *v = static_cast<const Value *>(a.val);
    const auto *g = static_cast<const Dense *>(rhs.data);
    for (size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x; i < count;
         i += size_t(gridDim.x)*blockDim.x) {
        const unsigned row = unsigned(i/rhs.columns);
        const size_t j = i%rhs.columns;
        const auto part = locate(a, row);
        if (!part.width) continue;
        const unsigned logical = a.physical_to_logical ? a.physical_to_logical[row] : row;
        const float input = load(g[logical*rhs.row_stride + j*rhs.column_stride]);
        for (size_t slot = part.slot_offset; slot < part.slot_offset + part.width; ++slot) {
            const unsigned k = column<Column>(a, slot);
            if (k >= a.shape.cols) continue;
            const float value = load(v[slot]);
            if constexpr (skip_zero) { if (value == 0.0f) continue; }
            atomicAdd(output.data + k*output.row_stride + j*output.column_stride, value*input);
        }
    }
}

__global__ void convert_to_half(const float *input, memory::matrix_view<void> output, size_t count) {
    auto *y = static_cast<real::f16_t *>(output.data);
    for (size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x; i < count;
         i += size_t(gridDim.x)*blockDim.x)
        y[i/output.columns*output.row_stride + i%output.columns*output.column_stride] = store<real::f16_t>(input[i]);
}

constexpr unsigned materialize_columns = 4*threads;

template<class Column, class Value, class Dense>
__global__ void materialize(SlicedEllComputeView a, memory::matrix_view<void> output,
                            size_t tiles_per_row, size_t tile_count) {
    __shared__ float sum[materialize_columns];
    const auto *v = static_cast<const Value *>(a.val);
    auto *y = static_cast<Dense *>(output.data);
    for (size_t tile = blockIdx.x; tile < tile_count; tile += gridDim.x) {
        const unsigned row = unsigned(tile/tiles_per_row);
        const size_t first = tile%tiles_per_row*materialize_columns;
        const size_t width = output.columns - first;
        const unsigned n = unsigned(width < materialize_columns ? width : materialize_columns);
        const auto part = locate(a, row);
        for (unsigned j = threadIdx.x; j < n; j += blockDim.x) sum[j] = 0.0f;
        __syncthreads();
        for (size_t slot = part.slot_offset + threadIdx.x; slot < part.slot_offset + part.width; slot += blockDim.x) {
            const size_t j = column<Column>(a, slot);
            if (j >= first && j-first < n) atomicAdd(sum + (j-first), load(v[slot]));
        }
        __syncthreads();
        const unsigned logical = a.physical_to_logical ? a.physical_to_logical[row] : row;
        for (unsigned j = threadIdx.x; j < n; j += blockDim.x)
            y[logical*output.row_stride + (first+j)*output.column_stride] = store<Dense>(sum[j]);
        __syncthreads();
    }
}

template<class Dense, class Launch>
void use_sell_types(SlicedEllComputeView a, Launch launch) {
    if (a.value_bytes == sizeof(float)) {
        if (a.column_bytes == sizeof(uint16_t)) launch.template operator()<uint16_t, float, Dense>();
        else launch.template operator()<uint32_t, float, Dense>();
    } else {
        if (a.column_bytes == sizeof(uint16_t)) launch.template operator()<uint16_t, real::f16_t, Dense>();
        else launch.template operator()<uint32_t, real::f16_t, Dense>();
    }
}

template<class Launch>
cudaError_t launch_for_types(SlicedEllComputeView a, SlicedEllScalar type, Launch launch) {
    if (type == SlicedEllScalar::f16) use_sell_types<real::f16_t>(a, launch);
    else use_sell_types<float>(a, launch);
    return cudaGetLastError();
}

SlicedEllComputeView legacy_view(const tensor::base::device::SlicedEllView &a) noexcept {
    // The legacy descriptor has no slot count. Use nnz as the minimum valid
    // extent for launch checks. The slices describe actual slot traversal.
    return {{a.rows, a.cols, a.nnz, a.slice_count, a.slice_rows, a.nnz},
        a.slice_row_offsets, a.slice_widths, a.slice_slot_offsets, a.col_idx, a.val,
        sizeof(uint32_t), sizeof(real::f16_t)};
}

} // namespace

cudaError_t sliced_ell_mm(SlicedEllComputeView a, memory::const_matrix_view<void> rhs,
                          memory::matrix_view<void> output, SlicedEllScalar type, cudaStream_t stream) noexcept {
    size_t count;
    const size_t item = scalar_bytes(type);
    if (!valid(a) || !item || rhs.rows != a.shape.cols || output.rows != a.shape.rows
        || rhs.columns != output.columns || !addressable(rhs, item) || !addressable(output, item)
        || __builtin_mul_overflow(output.rows, output.columns, &count)
        || count > size_t(PTRDIFF_MAX)/item) return cudaErrorInvalidValue;
    if (!count) return cudaSuccess;
    return launch_for_types(a, type, [&]<class Column, class Value, class Dense> {
        multiply<Column, Value, Dense><<<blocks(count), threads, 0, stream>>>(a, rhs, output, count);
    });
}

template<bool skip_zero>
static cudaError_t transpose_mm(SlicedEllComputeView a, memory::const_matrix_view<void> rhs,
                                memory::matrix_view<void> output, SlicedEllScalar type, float *scratch,
                                size_t scratch_elements, cudaStream_t stream) noexcept {
    size_t count, work;
    const size_t item = scalar_bytes(type);
    if (!valid(a) || !item || rhs.rows != a.shape.rows || output.rows != a.shape.cols
        || rhs.columns != output.columns || !addressable(rhs, item) || !addressable(output, item)
        || __builtin_mul_overflow(output.rows, output.columns, &count)
        || __builtin_mul_overflow(rhs.rows, rhs.columns, &work)
        || count > size_t(PTRDIFF_MAX)/sizeof(float) || work > size_t(PTRDIFF_MAX)/item)
        return cudaErrorInvalidValue;
    if (!count) return cudaSuccess;
    const bool half = type == SlicedEllScalar::f16;
    if (half && (!scratch || scratch_elements < count))
        return cudaErrorInvalidValue;
    const memory::matrix_view<float> accumulation{half ? scratch : static_cast<float *>(output.data),
        output.rows, output.columns, half ? output.columns : output.row_stride,
        output.where, half ? 1 : output.column_stride};
    clear_matrix<<<blocks(count), threads, 0, stream>>>(accumulation, count);
    auto err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    if (work && a.shape.slots) {
        if constexpr (skip_zero) {
            multiply_transpose<true, uint32_t, real::f16_t, float><<<blocks(work), threads, 0, stream>>>(
                a, rhs, accumulation, work);
            err = cudaGetLastError();
        } else {
            err = launch_for_types(a, type, [&]<class Column, class Value, class Dense> {
                multiply_transpose<false, Column, Value, Dense><<<blocks(work), threads, 0, stream>>>(
                    a, rhs, accumulation, work);
            });
        }
        if (err != cudaSuccess) return err;
    }
    if (half) {
        convert_to_half<<<blocks(count), threads, 0, stream>>>(scratch, output, count);
        return cudaGetLastError();
    }
    return cudaSuccess;
}

cudaError_t sliced_ell_mm_transpose(SlicedEllComputeView a, memory::const_matrix_view<void> rhs,
                                    memory::matrix_view<void> output, SlicedEllScalar type, float *scratch,
                                    size_t scratch_elements, cudaStream_t stream) noexcept {
    return transpose_mm<false>(a, rhs, output, type, scratch, scratch_elements, stream);
}

cudaError_t sliced_ell_to_dense(SlicedEllComputeView a, memory::matrix_view<void> output,
                                SlicedEllScalar type, cudaStream_t stream) noexcept {
    const size_t item = scalar_bytes(type);
    if (!valid(a) || !item || output.rows != a.shape.rows || output.columns != a.shape.cols
        || !addressable(output, item)) return cudaErrorInvalidValue;
    if (!output.rows || !output.columns) return cudaSuccess;
    const size_t tiles = (output.columns-1)/materialize_columns + 1;
    size_t count;
    if (__builtin_mul_overflow(output.rows, tiles, &count)) return cudaErrorInvalidValue;
    const unsigned grid = unsigned(count < max_blocks ? count : max_blocks);
    return launch_for_types(a, type, [&]<class Column, class Value, class Dense> {
        materialize<Column, Value, Dense><<<grid, threads, 0, stream>>>(a, output, tiles, count);
    });
}

cudaError_t sliced_ell_mm(const tensor::base::device::SlicedEllView &a,
                          memory::const_matrix_view<void> rhs,
                          memory::matrix_view<void> output, cudaStream_t stream) noexcept {
    return sliced_ell_mm(legacy_view(a), rhs, output, SlicedEllScalar::f32, stream);
}

cudaError_t sliced_ell_mm_transpose(const tensor::base::device::SlicedEllView &a,
                                    memory::const_matrix_view<void> rhs,
                                    memory::matrix_view<void> output, cudaStream_t stream) noexcept {
    return transpose_mm<true>(legacy_view(a), rhs, output, SlicedEllScalar::f32, nullptr, 0, stream);
}

} // namespace cellerator::ops::matrix::sparse

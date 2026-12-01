module;
#include <stddef.h>
#include <stdint.h>
#include <Cellerator/ops/matrix/host_axis_transforms.hh>
export module cellerator.example.preprocessing;
export import :qc;
export import :hvg;

namespace cellerator::preprocess::detail {
using ::cellerator::tensor::detail::DType;
using ::cellerator::tensor::detail::Layout;
using ::cellerator::tensor::detail::dtype;
using ::cellerator::tensor::detail::erase;
using ::cellerator::tensor::detail::layout;
using DenseInput = ::cellerator::tensor::detail::DenseBytes<const unsigned char>;
using SparseInput = ::cellerator::tensor::detail::SparseBytes<const unsigned char>;
using DenseOutput = ::cellerator::tensor::detail::DenseBytes<unsigned char>;
using SparseOutput = ::cellerator::tensor::detail::SparseBytes<unsigned char>;
template<class I, class T, class O>
SparseInput transform_source(cellerator::tensor::base::CompressedView<I,T,O> x) {
    return erase(cellerator::tensor::base::CompressedView<I,const T,O>{x.structure,x.values});
}
}

export namespace cellerator::preprocess {

// Compose arbitrary caller state without imposing reference layouts. A zero
// block size reports invalid_argument; bindings and synchronization are caller-owned.
template<class Operation> QcStatus for_blocks(size_t total, size_t block, Operation& operation) {
    if (!block) return {QcCode::invalid_argument};
    for (size_t first = 0; first < total;) {
        size_t count = total-first < block ? total-first : block;
        operation(first,count); first += count;
    }
    return {};
}
QcStatus for_blocks(size_t total, size_t block, void (*operation)(void*, size_t, size_t), void* context);

// Callers supply borrowed host matrix views and keep the storage live.
// Sparse inputs must have canonical sorted-unique indices and valid offsets.
// Buffers must not overlap except for identical input and output storage with
// matching shape and strides.
struct NormalizationOptions {
    bool target_is_set = false;
    double target_sum = 1;
    bool exclude_highly_expressed = false;
    double max_fraction = .05;
    bool trusted = false;
};
// Required capacities are rows factors, columns included flags, rows scratch.
// Inputs and buffers are borrowed; factor and included contents are overwritten.
// trusted=true omits per-element finite/nonnegative checks. Caller guarantees
// finite nonnegative values, representable finite row sums and valid structure.
struct NormalizationBuffers {
    double* factors = nullptr; size_t factors_capacity = 0;
    uint8_t* included = nullptr; size_t included_capacity = 0;
    double* scratch = nullptr; size_t scratch_capacity = 0;
    double target_sum = 1;
};
using ScaleOptions = ::cellerator::ops::matrix::ColumnTransformOptions;

}

namespace cellerator::preprocess::detail {
QcStatus normalization_factors(const DenseInput&, DType, const NormalizationOptions&, NormalizationBuffers&);
QcStatus normalization_factors(const SparseInput&, DType, Layout, const NormalizationOptions&, NormalizationBuffers&);
QcStatus normalize_into(const DenseInput&, DType, const DenseOutput&, DType, const NormalizationOptions&, NormalizationBuffers&);
QcStatus normalize_into(const SparseInput&, DType, Layout, const DenseOutput&, DType, const NormalizationOptions&, NormalizationBuffers&);
QcStatus normalize_into(const SparseInput&, DType, Layout, const SparseOutput&, DType, Layout destination_layout, const NormalizationOptions&, NormalizationBuffers&);
QcStatus scale_into(const DenseInput&, DType, const DenseOutput&, DType, const ScaleOptions&, double* mean, double* stddev, size_t capacity, uint64_t* scratch, size_t scratch_capacity);
QcStatus scale_into(const SparseInput&, DType, Layout, const DenseOutput&, DType, const ScaleOptions&, double* mean, double* stddev, size_t capacity, uint64_t* scratch, size_t scratch_capacity);
QcStatus scale_into(const SparseInput&, DType, Layout, const SparseOutput&, DType, Layout destination_layout, const ScaleOptions&, double* mean, double* stddev, size_t capacity, uint64_t* scratch, size_t scratch_capacity);
}

export namespace cellerator::preprocess {

// Sparse output must declare the same orientation and contain exactly the input
// index/offset structure. Checked calls compare structures; trusted calls assume it.

template<class T, class S>
QcStatus normalization_factors(cellerator::memory::const_matrix_view<T,S> x, const NormalizationOptions& options, NormalizationBuffers& buffers) {
    return detail::normalization_factors(detail::erase(x),detail::dtype<T>(),options,buffers);
}
template<class I, class T, class O>
QcStatus normalization_factors(cellerator::tensor::base::CompressedView<I,T,O> x, const NormalizationOptions& options, NormalizationBuffers& buffers) {
    return detail::normalization_factors(detail::transform_source(x),detail::dtype<T>(),detail::layout(x),options,buffers);
}

template<class T, class S, class U, class R>
QcStatus normalize_into(cellerator::memory::const_matrix_view<T,S> x, cellerator::memory::matrix_view<U,R> y, const NormalizationOptions& options, NormalizationBuffers& buffers) {
    return detail::normalize_into(detail::erase(x),detail::dtype<T>(),detail::erase(y),detail::dtype<U>(),options,buffers);
}
template<class I, class T, class O, class U, class R>
QcStatus normalize_into(cellerator::tensor::base::CompressedView<I,T,O> x, cellerator::memory::matrix_view<U,R> y, const NormalizationOptions& options, NormalizationBuffers& buffers) {
    return detail::normalize_into(detail::transform_source(x),detail::dtype<T>(),detail::layout(x),detail::erase(y),detail::dtype<U>(),options,buffers);
}
template<class I, class T, class O, class J, class U, class P>
QcStatus normalize_into(cellerator::tensor::base::CompressedView<I,T,O> x, cellerator::tensor::base::CompressedView<J,U,P> y, const NormalizationOptions& options, NormalizationBuffers& buffers) {
    return detail::normalize_into(detail::transform_source(x),detail::dtype<T>(),detail::layout(x),detail::erase(y),detail::dtype<U>(),detail::layout(y),options,buffers);
}

// Apply caller-supplied per-row factors; a zero factor leaves that row unchanged.
// trusted=true skips the finite/nonnegative factor scan. Input and output contracts
// are the same as normalize_into. The factors array has at least rows elements.

template<class X, class Y>
QcStatus apply_normalization(X x, Y y, const double* factors, size_t capacity,
                             bool trusted = false) {
    return ::cellerator::ops::matrix::divide_rows_into(x,y,factors,capacity,trusted);
}

using ::cellerator::ops::matrix::log1p_into;

// Fit requires columns elements in mean/stddev and uint64 scratch. Input mask
// selects rows for both estimation and application. Sparse centered output is dense.
// trusted=true omits per-element finite/structure validation in statistics.
// Caller guarantees finite input and canonical structure, valid mask and parameters.

template<class T, class S, class U, class R>
QcStatus scale_into(cellerator::memory::const_matrix_view<T,S> x, cellerator::memory::matrix_view<U,R> y, const ScaleOptions& options, double* mean, double* stddev,
    size_t capacity, uint64_t* scratch, size_t scratch_capacity) {
    return detail::scale_into(detail::erase(x),detail::dtype<T>(),detail::erase(y),detail::dtype<U>(),options,mean,stddev,capacity,scratch,scratch_capacity);
}
template<class I, class T, class O, class U, class R>
QcStatus scale_into(cellerator::tensor::base::CompressedView<I,T,O> x, cellerator::memory::matrix_view<U,R> y, const ScaleOptions& options, double* mean, double* stddev,
    size_t capacity, uint64_t* scratch, size_t scratch_capacity) {
    return detail::scale_into(detail::transform_source(x),detail::dtype<T>(),detail::layout(x),detail::erase(y),detail::dtype<U>(),options,mean,stddev,capacity,scratch,scratch_capacity);
}
template<class I, class T, class O, class J, class U, class P>
QcStatus scale_into(cellerator::tensor::base::CompressedView<I,T,O> x, cellerator::tensor::base::CompressedView<J,U,P> y, const ScaleOptions& options, double* mean, double* stddev,
    size_t capacity, uint64_t* scratch, size_t scratch_capacity) {
    return detail::scale_into(detail::transform_source(x),detail::dtype<T>(),detail::layout(x),detail::erase(y),detail::dtype<U>(),detail::layout(y),options,mean,stddev,capacity,scratch,scratch_capacity);
}

template<class X, class Y>
QcStatus apply_scale(X x, Y y, const ScaleOptions& options, const double* mean,
                     const double* stddev, size_t capacity) {
    return ::cellerator::ops::matrix::standardize_columns_into(x,y,options,mean,stddev,capacity);
}
}

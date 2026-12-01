#pragma once

#include <Cellerator/ops/matrix/host_status.hh>
#include <Cellerator/tensor/detail/native_views.hh>

namespace cellerator::ops::matrix {

// Operations borrow host views and caller arrays for the duration of a call.
// Sparse inputs use canonical CSR or CSC with 32-bit or 64-bit indices and
// offsets. Sparse output has the identical orientation and logical support.
// Dense views support signed element strides and FP32 or FP64 output.
// Source and destination may share storage only for an exact, writable view.
// Factors, offsets, masks and output storage are disjoint. A trusted call
// assumes canonical structure, writable destinations and valid parameters.
struct ColumnTransformOptions {
    bool zero_center = true, clip = false;
    double max_value = 0;
    const uint8_t* observations = nullptr;
    bool trusted = false;
};

namespace detail {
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
HostMatrixStatus divide_rows_into(const DenseInput&, DType, const DenseOutput&, DType, const double* factors, size_t capacity, bool trusted);
HostMatrixStatus divide_rows_into(const SparseInput&, DType, Layout, const DenseOutput&, DType, const double* factors, size_t capacity, bool trusted);
HostMatrixStatus divide_rows_into(const SparseInput&, DType, Layout, const SparseOutput&, DType, Layout destination_layout, const double* factors, size_t capacity, bool trusted);
HostMatrixStatus log1p_into(const DenseInput&, DType, const DenseOutput&, DType, double base, bool trusted);
HostMatrixStatus log1p_into(const SparseInput&, DType, Layout, const DenseOutput&, DType, double base, bool trusted);
HostMatrixStatus log1p_into(const SparseInput&, DType, Layout, const SparseOutput&, DType, Layout destination_layout, double base, bool trusted);
HostMatrixStatus standardize_columns_into(const DenseInput&, DType, const DenseOutput&, DType, const ColumnTransformOptions&, const double* mean, const double* stddev, size_t capacity);
HostMatrixStatus standardize_columns_into(const SparseInput&, DType, Layout, const DenseOutput&, DType, const ColumnTransformOptions&, const double* mean, const double* stddev, size_t capacity);
HostMatrixStatus standardize_columns_into(const SparseInput&, DType, Layout, const SparseOutput&, DType, Layout destination_layout, const ColumnTransformOptions&, const double* mean, const double* stddev, size_t capacity);

} // namespace detail

// Apply caller-supplied per-row factors; a zero factor leaves that row unchanged.
// trusted=true skips the finite/nonnegative factor scan. Input and output contracts
// are stated above. The factors array has at least rows elements.

template<class T, class S, class U, class R>
HostMatrixStatus divide_rows_into(cellerator::memory::const_matrix_view<T,S> x, cellerator::memory::matrix_view<U,R> y, const double* factors, size_t capacity, bool trusted = false) {
    return detail::divide_rows_into(detail::erase(x),detail::dtype<T>(),detail::erase(y),detail::dtype<U>(),factors,capacity,trusted);
}
template<class I, class T, class O, class U, class R>
HostMatrixStatus divide_rows_into(cellerator::tensor::base::CompressedView<I,T,O> x, cellerator::memory::matrix_view<U,R> y, const double* factors, size_t capacity, bool trusted = false) {
    return detail::divide_rows_into(detail::transform_source(x),detail::dtype<T>(),detail::layout(x),detail::erase(y),detail::dtype<U>(),factors,capacity,trusted);
}
template<class I, class T, class O, class J, class U, class P>
HostMatrixStatus divide_rows_into(cellerator::tensor::base::CompressedView<I,T,O> x, cellerator::tensor::base::CompressedView<J,U,P> y, const double* factors, size_t capacity, bool trusted = false) {
    return detail::divide_rows_into(detail::transform_source(x),detail::dtype<T>(),detail::layout(x),detail::erase(y),detail::dtype<U>(),detail::layout(y),factors,capacity,trusted);
}

// A zero base selects the natural logarithm. Other bases must be finite,
// positive and different from one. The scalar log1p determines the result
// for values outside its real domain.

template<class T, class S, class U, class R>
HostMatrixStatus log1p_into(cellerator::memory::const_matrix_view<T,S> x, cellerator::memory::matrix_view<U,R> y, double base = 0, bool trusted = false) {
    return detail::log1p_into(detail::erase(x),detail::dtype<T>(),detail::erase(y),detail::dtype<U>(),base,trusted);
}
template<class I, class T, class O, class U, class R>
HostMatrixStatus log1p_into(cellerator::tensor::base::CompressedView<I,T,O> x, cellerator::memory::matrix_view<U,R> y, double base = 0, bool trusted = false) {
    return detail::log1p_into(detail::transform_source(x),detail::dtype<T>(),detail::layout(x),detail::erase(y),detail::dtype<U>(),base,trusted);
}
template<class I, class T, class O, class J, class U, class P>
HostMatrixStatus log1p_into(cellerator::tensor::base::CompressedView<I,T,O> x, cellerator::tensor::base::CompressedView<J,U,P> y, double base = 0, bool trusted = false) {
    return detail::log1p_into(detail::transform_source(x),detail::dtype<T>(),detail::layout(x),detail::erase(y),detail::dtype<U>(),detail::layout(y),base,trusted);
}

// Compute (x - mean) / stddev in FP64 for masked rows, with optional clipping.
// Unselected rows are copied. Disable centering for a sparse destination.
// Both parameter arrays have at least columns elements.
template<class T, class S, class U, class R>
HostMatrixStatus standardize_columns_into(cellerator::memory::const_matrix_view<T,S> x, cellerator::memory::matrix_view<U,R> y, const ColumnTransformOptions& options, const double* mean,
    const double* stddev, size_t capacity) {
    return detail::standardize_columns_into(detail::erase(x),detail::dtype<T>(),detail::erase(y),detail::dtype<U>(),options,mean,stddev,capacity);
}

template<class I, class T, class O, class U, class R>
HostMatrixStatus standardize_columns_into(cellerator::tensor::base::CompressedView<I,T,O> x, cellerator::memory::matrix_view<U,R> y, const ColumnTransformOptions& options, const double* mean,
    const double* stddev, size_t capacity) {
    return detail::standardize_columns_into(detail::transform_source(x),detail::dtype<T>(),detail::layout(x),detail::erase(y),detail::dtype<U>(),options,mean,stddev,capacity);
}
template<class I, class T, class O, class J, class U, class P>
HostMatrixStatus standardize_columns_into(cellerator::tensor::base::CompressedView<I,T,O> x, cellerator::tensor::base::CompressedView<J,U,P> y, const ColumnTransformOptions& options, const double* mean,
    const double* stddev, size_t capacity) {
    return detail::standardize_columns_into(detail::transform_source(x),detail::dtype<T>(),detail::layout(x),detail::erase(y),detail::dtype<U>(),detail::layout(y),options,mean,stddev,capacity);
}

} // namespace cellerator::ops::matrix

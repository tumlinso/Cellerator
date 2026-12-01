#pragma once

#include <Cellerator/ops/matrix/host_axis_transforms.hh>
#include <Cellerator/ops/reduction/count_statistics.hh>

namespace cellerator::ops::matrix::detail {

// Validate the matrix views and output overlap before updating estimation buffers.
HostMatrixStatus check_transform_output(const DenseInput&, DType, Layout, const DenseOutput&, DType, bool trusted);
HostMatrixStatus check_transform_output(const SparseInput&, DType, Layout, const DenseOutput&, DType, bool trusted);
HostMatrixStatus check_transform_output(const SparseInput&, DType, Layout, const SparseOutput&, DType, bool trusted);
// Use only after validating output and input structure. Validate the
// estimated parameters and apply them without another sparse structure scan.
HostMatrixStatus standardize_prechecked(const DenseInput& x, DType t, Layout l,
                             const DenseOutput& y, DType u, const ColumnTransformOptions& o,
                             const double* mean, const double* sd, size_t capacity);
HostMatrixStatus standardize_prechecked(const SparseInput& x, DType t, Layout l,
                             const DenseOutput& y, DType u, const ColumnTransformOptions& o,
                             const double* mean, const double* sd, size_t capacity);
HostMatrixStatus standardize_prechecked(const SparseInput& x, DType t, Layout l,
                             const SparseOutput& y, DType u, const ColumnTransformOptions& o,
                             const double* mean, const double* sd, size_t capacity);


template<class T, class Byte> T load(const Byte* p) { T x; __builtin_memcpy(&x,p,sizeof(T)); return x; }
inline size_t width(DType t) {
    using D = DType;
    switch (t) {
    case D::boolean: case D::int8: case D::uint8: return 1;
    case D::int16: case D::uint16: return 2;
    case D::int32: case D::uint32: case D::float32: return 4;
    case D::int64: case D::uint64: case D::float64: return 8;
    case D::float16: case D::invalid: break;
    }
    return 0;
}
template<class F> HostMatrixStatus dispatch(DType type, F f) {
    using D = DType;
    switch (type) {
    case D::boolean: return f.template operator()<bool>();
    case D::int8: return f.template operator()<int8_t>();
    case D::uint8: return f.template operator()<uint8_t>();
    case D::int16: return f.template operator()<int16_t>();
    case D::uint16: return f.template operator()<uint16_t>();
    case D::int32: return f.template operator()<int32_t>();
    case D::uint32: return f.template operator()<uint32_t>();
    case D::int64: return f.template operator()<int64_t>();
    case D::uint64: return f.template operator()<uint64_t>();
    case D::float32: return f.template operator()<float>();
    case D::float64: return f.template operator()<double>();
    case D::float16: case D::invalid: break;
    }
    return {HostMatrixCode::unsupported_type};
}
template<class T, class F> void entries(const DenseInput& x, F f) {
    size_t m = x.extent(0), n = x.extent(1); auto* p = x.data();
    ptrdiff_t rs = x.stride_bytes(0), cs = x.stride_bytes(1);
    for (size_t i = 0; i < m; ++i) for (size_t j = 0; j < n; ++j)
        f(i,j,double(load<T>(p+ptrdiff_t(i)*rs+ptrdiff_t(j)*cs)),i*n+j);
}
template<class T, class I, class O, class F> void sparse_entries(const SparseInput& x, Layout layout, F f) {
    auto* p = x.values(); auto* ix = x.indices(); auto* off = x.offsets();
    if (layout == Layout::csr) {
        for (size_t i = 0; i < x.rows(); ++i) {
            size_t first = size_t(load<O>(off+i*sizeof(O))), last = size_t(load<O>(off+(i+1)*sizeof(O)));
            for (size_t k = first; k < last; ++k)
                f(i,size_t(load<I>(ix+k*sizeof(I))),double(load<T>(p+k*sizeof(T))),k);
        }
    } else {
        for (size_t j = 0; j < x.columns(); ++j) {
            size_t first = size_t(load<O>(off+j*sizeof(O))), last = size_t(load<O>(off+(j+1)*sizeof(O)));
            for (size_t k = first; k < last; ++k)
                f(size_t(load<I>(ix+k*sizeof(I))),j,double(load<T>(p+k*sizeof(T))),k);
        }
    }
}
template<class T, class F> void entries(const SparseInput& x, Layout layout, F f) {
    if (x.index_size() == 4 && x.offset_size() == 4) return sparse_entries<T,uint32_t,uint32_t>(x,layout,f);
    if (x.index_size() == 4 && x.offset_size() == 8) return sparse_entries<T,uint32_t,uint64_t>(x,layout,f);
    if (x.index_size() == 8 && x.offset_size() == 4) return sparse_entries<T,uint64_t,uint32_t>(x,layout,f);
    return sparse_entries<T,uint64_t,uint64_t>(x,layout,f);
}
inline HostMatrixStatus check(const DenseInput& x, DType type) {
    if (x.rank() != 2) return {HostMatrixCode::invalid_argument};
    if (!width(type) || x.element_size() != width(type)) return {HostMatrixCode::unsupported_type};
    if (x.extent(0) && x.extent(1) && !x.data()) return {HostMatrixCode::invalid_argument};
    return {};
}
inline HostMatrixStatus check(const SparseInput& x, DType type, Layout layout) {
    if (layout != Layout::csr && layout != Layout::csc) return {HostMatrixCode::invalid_argument};
    if (!width(type) || x.value_size() != width(type)) return {HostMatrixCode::unsupported_type};
    if ((x.index_size() != 4 && x.index_size() != 8) || (x.offset_size() != 4 && x.offset_size() != 8)) return {HostMatrixCode::invalid_structure};
    if (!x.offsets() || (x.nnz() && (!x.values() || !x.indices()))) return {HostMatrixCode::invalid_argument};
    return {};
}
inline size_t rows(const DenseInput& x) { return x.extent(0); }
inline size_t columns(const DenseInput& x) { return x.extent(1); }
inline size_t rows(const SparseInput& x) { return x.rows(); }
inline size_t columns(const SparseInput& x) { return x.columns(); }
template<class F> HostMatrixStatus traverse(const DenseInput& x, DType t, Layout, F f) {
    return dispatch(t,[&]<class T>() { entries<T>(x,f); return HostMatrixStatus{}; });
}
template<class F> HostMatrixStatus traverse(const SparseInput& x, DType t, Layout l, F f) {
    return dispatch(t,[&]<class T>() { entries<T>(x,l,f); return HostMatrixStatus{}; });
}
inline HostMatrixStatus validate(const DenseInput& x, DType t, Layout, bool = false) { return check(x,t); }
inline HostMatrixStatus validate(const SparseInput& x, DType t, Layout l, bool structure = false) {
    auto s = check(x,t,l);
    return s && structure ? reduction::detail::check_sparse_structure(x,l) : s;
}

} // namespace cellerator::ops::matrix::detail

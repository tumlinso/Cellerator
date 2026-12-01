#include <Cellerator/ops/matrix/detail/host_axis_traversal.hh>

namespace cellerator::ops::matrix {
using detail::DenseInput;
using detail::DenseOutput;
using detail::SparseInput;
using detail::SparseOutput;
using detail::DType;
using detail::Layout;

namespace {
using detail::rows;
using detail::columns;
using detail::validate;
using detail::traverse;
using detail::width;

template<class T> void store(unsigned char* p, T x) { __builtin_memcpy(p,&x,sizeof(T)); }

uint64_t magnitude(ptrdiff_t v) { return v < 0 ? uint64_t(-(v+1))+1 : uint64_t(v); }
uint64_t gcd(uint64_t a, uint64_t b) { while (b) { uint64_t r = a%b; a = b; b = r; } return a; }
bool writable(const DenseOutput& y) {
    size_t rows = y.extent(0), columns = y.extent(1);
    if (!rows || !columns) return true;
    uint64_t r = magnitude(y.stride_bytes(0)), c = magnitude(y.stride_bytes(1));
    if ((rows > 1 && !r) || (columns > 1 && !c)) return false;
    uint64_t g = gcd(r,c);
    return !g || !(c/g < rows && r/g < columns);
}
struct Range { uintptr_t first, last; };
template<class V> Range dense_range(const V& v) {
    size_t rows = v.extent(0), columns = v.extent(1);
    if (!rows || !columns) return {0,0};
    ptrdiff_t r = ptrdiff_t(rows-1)*v.stride_bytes(0), c = ptrdiff_t(columns-1)*v.stride_bytes(1);
    uintptr_t p = reinterpret_cast<uintptr_t>(v.data());
    return {p+(r < 0 ? r : 0)+(c < 0 ? c : 0), p+(r > 0 ? r : 0)+(c > 0 ? c : 0)+v.element_size()};
}
bool intersects(Range a, Range b) { return a.first < b.last && b.first < a.last; }
template<class P> Range bytes_range(P* p, size_t n) {
    uintptr_t a = reinterpret_cast<uintptr_t>(p); return n ? Range{a,a+n} : Range{0,0};
}
HostMatrixStatus output(const DenseInput& x, const DenseOutput& y, DType type, bool trusted) {
    if (y.rank() != 2 || x.extent(0) != y.extent(0) || x.extent(1) != y.extent(1)) return {HostMatrixCode::invalid_argument};
    if ((type != DType::float32 && type != DType::float64) || y.element_size() != width(type)) return {HostMatrixCode::unsupported_type};
    if (y.extent(0) && y.extent(1) && !y.data()) return {HostMatrixCode::invalid_argument};
    if (!trusted) {
        if (!writable(y)) return {HostMatrixCode::invalid_argument};
        bool exact = x.data() == y.data() && x.element_size() == y.element_size() &&
                     x.stride_bytes(0) == y.stride_bytes(0) && x.stride_bytes(1) == y.stride_bytes(1);
        if (!exact && intersects(dense_range(x),dense_range(y))) return {HostMatrixCode::invalid_argument};
    }
    return {};
}
HostMatrixStatus output(const SparseInput& x, const DenseOutput& y, DType type, Layout layout, bool trusted) {
    if (y.rank() != 2 || x.rows() != y.extent(0) || x.columns() != y.extent(1)) return {HostMatrixCode::invalid_argument};
    if ((type != DType::float32 && type != DType::float64) || y.element_size() != width(type)) return {HostMatrixCode::unsupported_type};
    if (y.extent(0) && y.extent(1) && !y.data()) return {HostMatrixCode::invalid_argument};
    if (!trusted) {
        if (!writable(y)) return {HostMatrixCode::invalid_argument};
        auto d = dense_range(y);
        size_t major = layout == Layout::csr ? x.rows() : x.columns();
        if (intersects(d,bytes_range(x.values(),x.nnz()*x.value_size())) ||
            intersects(d,bytes_range(x.indices(),x.nnz()*x.index_size())) ||
            intersects(d,bytes_range(x.offsets(),(major+1)*x.offset_size()))) return {HostMatrixCode::invalid_argument};
    }
    return {};
}
HostMatrixStatus output(const SparseInput& x, const SparseOutput& y, DType type, Layout layout, bool trusted) {
    if (x.rows() != y.rows() || x.columns() != y.columns() || x.nnz() != y.nnz() || x.index_size() != y.index_size() || x.offset_size() != y.offset_size()) return {HostMatrixCode::invalid_structure};
    if ((type != DType::float32 && type != DType::float64) || y.value_size() != width(type)) return {HostMatrixCode::unsupported_type};
    if (!y.offsets() || (y.nnz() && (!y.values() || !y.indices()))) return {HostMatrixCode::invalid_argument};
    size_t major = layout == Layout::csr ? x.rows() : x.columns();
    if (!trusted) {
        if (__builtin_memcmp(x.offsets(),y.offsets(),(major+1)*x.offset_size()) || (x.nnz() && __builtin_memcmp(x.indices(),y.indices(),x.nnz()*x.index_size()))) return {HostMatrixCode::invalid_structure};
        auto d = bytes_range(y.values(),y.nnz()*y.value_size());
        bool exact = x.values() == y.values() && x.value_size() == y.value_size();
        if ((!exact && intersects(d,bytes_range(x.values(),x.nnz()*x.value_size()))) ||
            intersects(d,bytes_range(x.indices(),x.nnz()*x.index_size())) ||
            intersects(d,bytes_range(x.offsets(),(major+1)*x.offset_size())) ||
            intersects(d,bytes_range(y.indices(),y.nnz()*y.index_size())) ||
            intersects(d,bytes_range(y.offsets(),(major+1)*y.offset_size()))) return {HostMatrixCode::invalid_argument};
    }
    return {};
}
HostMatrixStatus output(const DenseInput& x, const DenseOutput& y, DType t, Layout, bool trusted) { return output(x,y,t,trusted); }

template<class T, class Op> void initialize(const DenseInput&, unsigned char*, ptrdiff_t, ptrdiff_t, Op) {}
template<class T, class Op> void initialize(const SparseInput& x, unsigned char* p, ptrdiff_t rs, ptrdiff_t cs, Op op) {
    for (size_t i = 0; i < x.rows(); ++i) for (size_t j = 0; j < x.columns(); ++j)
        store<T>(p+ptrdiff_t(i)*rs+ptrdiff_t(j)*cs,T(op(i,j,0)));
}
template<class T, class X, class Op> HostMatrixStatus write_transform(const X& x, DType t, Layout l, const DenseOutput& y, Op op) {
    auto* p = reinterpret_cast<unsigned char*>(y.data());
    ptrdiff_t rs = y.stride_bytes(0), cs = y.stride_bytes(1);
    initialize<T>(x,p,rs,cs,op);
    return traverse(x,t,l,[&](size_t i, size_t j, double v, size_t) {
        store<T>(p+ptrdiff_t(i)*rs+ptrdiff_t(j)*cs,T(op(i,j,v)));
    });
}
template<class T, class Op> HostMatrixStatus write_transform(const SparseInput& x, DType t, Layout l, const SparseOutput& y, Op op) {
    auto* p = reinterpret_cast<unsigned char*>(y.values());
    return traverse(x,t,l,[&](size_t i, size_t j, double v, size_t k) { store<T>(p+k*sizeof(T),T(op(i,j,v))); });
}
template<class X, class Y, class Op>
HostMatrixStatus write_transform(const X& x, DType t, Layout l, const Y& y, DType u, Op op) {
    return u == DType::float32 ? write_transform<float>(x,t,l,y,op) : write_transform<double>(x,t,l,y,op);
}
template<class X, class Y, class Op>
HostMatrixStatus transform(const X& x, DType t, Layout l, const Y& y, DType u, Op op, bool trusted) {
    auto s = validate(x,t,l,!trusted);
    if (!s) return s;
    s = output(x,y,u,l,trusted);
    return s ? write_transform(x,t,l,y,u,op) : s;
}
struct DivideRows {
    const double* factors;
    double operator()(size_t i, size_t, double v) const { return factors[i] > 0 ? v/factors[i] : v; }
};
struct Log1p {
    double divisor;
    double operator()(size_t, size_t, double v) const { return __builtin_log1p(v)/divisor; }
};
struct Scale {
    const ColumnTransformOptions& options; const double* mean; const double* stddev;
    double operator()(size_t i, size_t j, double v) const {
        if (options.observations && !options.observations[i]) return v;
        v = (v-(options.zero_center ? mean[j] : 0))/stddev[j];
        if (options.clip) {
            if (v > options.max_value) v = options.max_value;
            if (options.zero_center && v < -options.max_value) v = -options.max_value;
        }
        return v;
    }
};
template<class X, class Y> HostMatrixStatus apply_factors(const X& x, DType t, Layout l, const Y& y, DType u, const double* f, size_t capacity, bool trusted) {
    auto s = validate(x,t,l,!trusted); if (!s) return s;
    s = output(x,y,u,l,trusted); if (!s) return s;
    size_t m = rows(x);
    if (capacity < m) return {HostMatrixCode::insufficient_capacity,0,m};
    if (m && !f) return {HostMatrixCode::invalid_argument};
    if (!trusted) for (size_t i = 0; i < m; ++i)
        if (!__builtin_isfinite(f[i]) || f[i] < 0) return {HostMatrixCode::invalid_value,i};
    return write_transform(x,t,l,y,u,DivideRows{f});
}
template<class X, class Y> HostMatrixStatus logarithm(const X& x, DType t, Layout l, const Y& y, DType u, double base, bool trusted) {
    if (base != 0 && (!__builtin_isfinite(base) || base <= 0 || base == 1)) return {HostMatrixCode::invalid_argument};
    return transform(x,t,l,y,u,Log1p{base == 0 ? 1 : __builtin_log(base)},trusted);
}
HostMatrixStatus scale_options(const ColumnTransformOptions& o, size_t m, size_t n, const double* mean, const double* sd, size_t capacity) {
    if (capacity < n) return {HostMatrixCode::insufficient_capacity,0,n};
    if (n && (!mean || !sd)) return {HostMatrixCode::invalid_argument};
    if (o.clip && (!__builtin_isfinite(o.max_value) || o.max_value < 0)) return {HostMatrixCode::invalid_argument};
    if (o.trusted) return {};
    bool selected = !o.observations && m;
    for (size_t i = 0; o.observations && i < m; ++i) {
        if (o.observations[i] > 1) return {HostMatrixCode::invalid_value,i};
        selected |= o.observations[i] != 0;
    }
    if (selected) for (size_t j = 0; j < n; ++j)
        if (!__builtin_isfinite(mean[j]) || !__builtin_isfinite(sd[j]) || sd[j] <= 0) return {HostMatrixCode::invalid_value,j};
    return {};
}
template<class X, class Y>
HostMatrixStatus write_standardization(const X& x, DType t, Layout l, const Y& y, DType u,
                               const ColumnTransformOptions& o, const double* mean,
                               const double* sd, size_t capacity) {
    auto s = scale_options(o,rows(x),columns(x),mean,sd,capacity);
    return s ? write_transform(x,t,l,y,u,Scale{o,mean,sd}) : s;
}

template<class X, class Y>
HostMatrixStatus apply(const X& x, DType t, Layout l, const Y& y, DType u,
               const ColumnTransformOptions& o, const double* mean,
               const double* sd, size_t capacity) {
    auto s = validate(x,t,l,!o.trusted);
    if (!s) return s;
    s = output(x,y,u,l,o.trusted);
    return s ? write_standardization(x,t,l,y,u,o,mean,sd,capacity) : s;
}
template<class X, class Y>
HostMatrixStatus check_destination(const X& x, DType t, Layout l, const Y& y,
                           DType u, bool trusted) {
    auto s = validate(x,t,l);
    return s ? output(x,y,u,l,trusted) : s;
}
} // namespace

HostMatrixStatus detail::check_transform_output(const DenseInput& x, DType t, Layout l,
                                        const DenseOutput& y, DType u, bool trusted) {
    return check_destination(x,t,l,y,u,trusted);
}
HostMatrixStatus detail::check_transform_output(const SparseInput& x, DType t, Layout l,
                                        const DenseOutput& y, DType u, bool trusted) {
    return check_destination(x,t,l,y,u,trusted);
}
HostMatrixStatus detail::check_transform_output(const SparseInput& x, DType t, Layout l,
                                        const SparseOutput& y, DType u, bool trusted) {
    return check_destination(x,t,l,y,u,trusted);
}

HostMatrixStatus detail::standardize_prechecked(const DenseInput& x, DType t, Layout l,
                             const DenseOutput& y, DType u, const ColumnTransformOptions& o,
                             const double* mean, const double* sd, size_t capacity) {
    return write_standardization(x,t,l,y,u,o,mean,sd,capacity);
}
HostMatrixStatus detail::standardize_prechecked(const SparseInput& x, DType t, Layout l,
                             const DenseOutput& y, DType u, const ColumnTransformOptions& o,
                             const double* mean, const double* sd, size_t capacity) {
    return write_standardization(x,t,l,y,u,o,mean,sd,capacity);
}
HostMatrixStatus detail::standardize_prechecked(const SparseInput& x, DType t, Layout l,
                             const SparseOutput& y, DType u, const ColumnTransformOptions& o,
                             const double* mean, const double* sd, size_t capacity) {
    return write_standardization(x,t,l,y,u,o,mean,sd,capacity);
}

HostMatrixStatus detail::divide_rows_into(const DenseInput& x, DType t, const DenseOutput& y, DType u, const double* f, size_t c, bool trusted) { return apply_factors(x,t,Layout::dense,y,u,f,c,trusted); }
HostMatrixStatus detail::divide_rows_into(const SparseInput& x, DType t, Layout l, const DenseOutput& y, DType u, const double* f, size_t c, bool trusted) { return apply_factors(x,t,l,y,u,f,c,trusted); }
HostMatrixStatus detail::divide_rows_into(const SparseInput& x, DType t, Layout l, const SparseOutput& y, DType u, Layout destination, const double* f, size_t c, bool trusted) { if (l != destination) return {HostMatrixCode::invalid_argument}; return apply_factors(x,t,l,y,u,f,c,trusted); }
HostMatrixStatus detail::log1p_into(const DenseInput& x, DType t, const DenseOutput& y, DType u, double b, bool trusted) { return logarithm(x,t,Layout::dense,y,u,b,trusted); }
HostMatrixStatus detail::log1p_into(const SparseInput& x, DType t, Layout l, const DenseOutput& y, DType u, double b, bool trusted) { return logarithm(x,t,l,y,u,b,trusted); }
HostMatrixStatus detail::log1p_into(const SparseInput& x, DType t, Layout l, const SparseOutput& y, DType u, Layout destination, double b, bool trusted) { if (l != destination) return {HostMatrixCode::invalid_argument}; return logarithm(x,t,l,y,u,b,trusted); }
HostMatrixStatus detail::standardize_columns_into(const DenseInput& x, DType t, const DenseOutput& y, DType u, const ColumnTransformOptions& o, const double* m, const double* d, size_t c) { return apply(x,t,Layout::dense,y,u,o,m,d,c); }
HostMatrixStatus detail::standardize_columns_into(const SparseInput& x, DType t, Layout l, const DenseOutput& y, DType u, const ColumnTransformOptions& o, const double* m, const double* d, size_t c) { return apply(x,t,l,y,u,o,m,d,c); }
HostMatrixStatus detail::standardize_columns_into(const SparseInput& x, DType t, Layout l, const SparseOutput& y, DType u, Layout destination, const ColumnTransformOptions& o, const double* m, const double* d, size_t c) { if (l != destination || o.zero_center) return {HostMatrixCode::invalid_argument}; return apply(x,t,l,y,u,o,m,d,c); }

} // namespace cellerator::ops::matrix

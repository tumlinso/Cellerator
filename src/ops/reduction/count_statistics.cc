#include <Cellerator/ops/reduction/count_statistics.hh>

namespace cellerator::ops::reduction {
using detail::DenseInput;
using detail::SparseInput;
using detail::DType;
using detail::Layout;
namespace {
using D = DType;
using L = Layout;
template<class T> T load(const void* p) { T x; __builtin_memcpy(&x,p,sizeof(T)); return x; }
template<class F> HostMatrixStatus numeric(D d, F f) {
    switch (d) {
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
template<class T, bool Checked = true, class F>
HostMatrixStatus entries(const DenseInput& x, size_t first, size_t last, F f) {
    const auto* p = x.data();
    size_t m = x.extent(1);
    ptrdiff_t rs = x.stride_bytes(0), cs = x.stride_bytes(1);
    for (size_t i = first; i < last; ++i) for (size_t j = 0; j < m; ++j) {
        double v = double(load<T>(p+ptrdiff_t(i)*rs+ptrdiff_t(j)*cs));
        if (!f(i,j,v)) return {HostMatrixCode::invalid_value,i*m+j};
    }
    return {};
}
template<class T, class I, class O, bool Checked = true, class F>
HostMatrixStatus sparse_entries(const SparseInput& x, L layout, size_t first, size_t last, F f) {
    const auto* p = x.values();
    const auto* ix = x.indices();
    const auto* off = x.offsets();
    size_t rows = x.rows(), cols = x.columns();
    size_t major = layout == L::csr ? rows : cols, minor = layout == L::csr ? cols : rows;
    if (!off || (x.nnz() && (!p || !ix))) return {HostMatrixCode::invalid_structure};
    auto first_offset = load<O>(off);
    uint64_t index_limit = minor, offset_max = x.nnz();
    if constexpr (Checked) {
        constexpr uint64_t index_sign = uint64_t(1) << (8*sizeof(I)-1);
        constexpr uint64_t offset_sign = uint64_t(1) << (8*sizeof(O)-1);
        if (x.signed_indices && index_limit > index_sign) index_limit = index_sign;
        if (x.signed_offsets && offset_max >= offset_sign) offset_max = offset_sign-1;
        if (first_offset != 0) return {HostMatrixCode::invalid_structure};
    }
    size_t prior_end = size_t(first_offset);
    for (size_t a = 0; a < major; ++a) {
        auto next = load<O>(off+(a+1)*sizeof(O));
        if constexpr (Checked) if (next < prior_end || next > offset_max) return {HostMatrixCode::invalid_structure,a};
        size_t end = size_t(next);
        size_t prior = 0;
        for (size_t k = prior_end; k < end; ++k) {
            auto index = load<I>(ix+k*sizeof(I));
            if constexpr (Checked) if (index >= index_limit || (k != prior_end && index <= prior)) return {HostMatrixCode::invalid_structure,k};
            size_t b = size_t(index);
            prior = b; size_t i = layout == L::csr ? a : b, j = layout == L::csr ? b : a;
            if (i < first || i >= last) continue;
            double v = double(load<T>(p+k*sizeof(T)));
            if (!f(i,j,v)) return {HostMatrixCode::invalid_value,i*cols+j};
        }
        prior_end = end;
    }
    if constexpr (Checked) return prior_end == x.nnz() ? HostMatrixStatus{} : HostMatrixStatus{HostMatrixCode::invalid_structure,major};
    return {};
}
template<class T, bool Checked = true, class F> HostMatrixStatus entries(const SparseInput& x, L layout, size_t first, size_t last, F f) {
    if (layout != L::csr && layout != L::csc) return {HostMatrixCode::invalid_argument};
    if (x.index_size() == 4 && x.offset_size() == 4) return sparse_entries<T,uint32_t,uint32_t,Checked>(x,layout,first,last,f);
    if (x.index_size() == 4 && x.offset_size() == 8) return sparse_entries<T,uint32_t,uint64_t,Checked>(x,layout,first,last,f);
    if (x.index_size() == 8 && x.offset_size() == 4) return sparse_entries<T,uint64_t,uint32_t,Checked>(x,layout,first,last,f);
    if (x.index_size() == 8 && x.offset_size() == 8) return sparse_entries<T,uint64_t,uint64_t,Checked>(x,layout,first,last,f);
    return {HostMatrixCode::invalid_structure};
}
// Requires the structure validated by the first traversal, or caller trust.
// CSR touches only this row; CSC binary-searches the sorted row indices of
// each column. No per-row scan of unrelated stored entries occurs.
template<class T> void dense_row(const DenseInput& x, size_t row, double* out) {
    const auto* p=x.data()+ptrdiff_t(row)*x.stride_bytes(0); ptrdiff_t stride=x.stride_bytes(1);
    for (size_t j=0;j<x.extent(1);++j) out[j]=double(load<T>(p+ptrdiff_t(j)*stride));
}
template<class T, class I, class O> void sparse_row(const SparseInput& x, L layout, size_t row, double* out) {
    const auto* values=x.values(); const auto* indices=x.indices(); const auto* offsets=x.offsets();
    if (layout==L::csr) {
        size_t first=size_t(load<O>(offsets+row*sizeof(O))), last=size_t(load<O>(offsets+(row+1)*sizeof(O)));
        for (size_t k=first;k<last;++k) out[size_t(load<I>(indices+k*sizeof(I)))]=double(load<T>(values+k*sizeof(T)));
    } else for (size_t j=0;j<x.columns();++j) {
        size_t lo=size_t(load<O>(offsets+j*sizeof(O))), hi=size_t(load<O>(offsets+(j+1)*sizeof(O))), end=hi;
        while (lo<hi) { size_t k=lo+(hi-lo)/2; load<I>(indices+k*sizeof(I))<row ? lo=k+1 : hi=k; }
        if (lo<end && size_t(load<I>(indices+lo*sizeof(I)))==row) out[j]=double(load<T>(values+lo*sizeof(T)));
    }
}
template<class T> void sparse_row(const SparseInput& x, L layout, size_t row, double* out) {
    if (x.index_size()==4 && x.offset_size()==4) sparse_row<T,uint32_t,uint32_t>(x,layout,row,out);
    else if (x.index_size()==4 && x.offset_size()==8) sparse_row<T,uint32_t,uint64_t>(x,layout,row,out);
    else if (x.index_size()==8 && x.offset_size()==4) sparse_row<T,uint64_t,uint32_t>(x,layout,row,out);
    else sparse_row<T,uint64_t,uint64_t>(x,layout,row,out);
}

template<bool Checked = true, class X, class Visit>
HostMatrixStatus accumulate(const X& x, size_t rows, size_t cols, size_t first, size_t last,
                    CountGroups groups, const CountBuffers& b, Visit visit) {
    return visit(x, first, last, [&](size_t i, size_t j, double v) {
        if constexpr (Checked) if (!__builtin_isfinite(v) || v < 0) return false;
        b.row_total[i] += v; b.column_total[j] += v;
        b.row_detected[i] += v != 0; b.column_detected[j] += v != 0;
        for (size_t g = 0; g < groups.count; ++g)
            if (groups.masks[g*cols+j]) b.group_total[g*rows+i] += v;
        return true;
    });
}
template<bool Checked = true, class X, class Visit>
HostMatrixStatus statistics(const X& x, size_t rows, size_t cols, const uint8_t* mask,
                    double* mean, double* variance, size_t cap, uint64_t* stored,
                    size_t scratch_cap, size_t* observations, Visit visit) {
    if (cap < cols) return {HostMatrixCode::insufficient_capacity,0,cols};
    if (scratch_cap < cols) return {HostMatrixCode::insufficient_capacity,0,cols};
    if (!observations || (cols && (!mean || !variance || !stored))) return {HostMatrixCode::invalid_argument};
    size_t n = 0;
    for (size_t i = 0; i < rows; ++i) {
        if constexpr (Checked) if (mask && mask[i] > 1) return {HostMatrixCode::invalid_value, i};
        n += !mask || mask[i];
    }
    *observations = n;
    for (size_t j = 0; j < cols; ++j) { mean[j] = 0; variance[j] = 0; stored[j] = 0; }
    auto st = visit(x, 0, rows, [&](size_t i, size_t j, double v) {
        if constexpr (Checked) if (!__builtin_isfinite(v)) return false;
        if (!mask || mask[i]) mean[j] += v;
        return true;
    });
    if (!st) return st;
    for (size_t j = 0; j < cols; ++j) mean[j] = n ? mean[j]/double(n) : __builtin_nan("");
    st = visit(x, 0, rows, [&](size_t i, size_t j, double v) {
        if (!mask || mask[i]) {
            variance[j] += (v-mean[j])*(v-mean[j]);
            ++stored[j];
        }
        return true;
    });
    if (!st) return st;
    for (size_t j = 0; j < cols; ++j)
        variance[j] = n ? (variance[j]+double(n-stored[j])*mean[j]*mean[j])/double(n > 1 ? n-1 : 1)
                        : __builtin_nan("");
    return {};
}
template<class X, class Visit>
HostMatrixStatus partial(const X& x, size_t rows, size_t cols, size_t first, size_t last,
                 const uint8_t* mask, StatsPartial& out, uint64_t* count,
                 size_t capacity, Visit visit) {
    if (first > last || last > rows) return {HostMatrixCode::invalid_argument};
    if (out.capacity < cols) return {HostMatrixCode::insufficient_capacity,0,cols};
    if (capacity < cols) return {HostMatrixCode::insufficient_capacity,0,cols};
    if (cols && (!out.mean || !out.m2 || !count)) return {HostMatrixCode::invalid_argument};
    size_t n = 0;
    for (size_t i = first; i < last; ++i) {
        if (mask && mask[i] > 1) return {HostMatrixCode::invalid_value, i};
        n += !mask || mask[i];
    }
    out.observations=n; out.columns=cols;
    for (size_t j=0;j<cols;++j) { out.mean[j]=0; out.m2[j]=0; count[j]=0; }
    auto st=visit(x,first,last,[&](size_t i,size_t j,double v) {
        if (!__builtin_isfinite(v)) return false;
        if (!mask || mask[i]) {
            auto k = ++count[j];
            double d = v-out.mean[j];
            out.mean[j] += d/double(k);
            out.m2[j] += d*(v-out.mean[j]);
        }
        return true;
    });
    if (!st) return st;
    for (size_t j=0;j<cols;++j) {
        size_t k = count[j];
        if (k < n) {
            double mean = out.mean[j];
            out.m2[j] += mean*mean*(double(k)*double(n-k)/double(n));
            out.mean[j] = mean*double(k)/double(n);
        }
    }
    return {};
}
}

HostMatrixStatus detail::check_count_buffers(size_t rows, size_t cols, CountGroups g, const CountBuffers& b) {
    if (b.row_capacity < rows) return {HostMatrixCode::insufficient_capacity, 0, rows};
    if (b.column_capacity < cols) return {HostMatrixCode::insufficient_capacity, 0, cols};
    if ((rows && (!b.row_total || !b.row_detected)) ||
        (cols && (!b.column_total || !b.column_detected))) return {HostMatrixCode::invalid_argument};
    if (g.count && ((cols && !g.masks) || (rows && !b.group_total) ||
        rows > SIZE_MAX/g.count || cols > SIZE_MAX/g.count)) return {HostMatrixCode::invalid_argument};
    if (b.group_capacity < rows*g.count) return {HostMatrixCode::insufficient_capacity, 0, rows*g.count};
    for (size_t k = 0; k < cols*g.count; ++k)
        if (g.masks[k] > 1) return {HostMatrixCode::invalid_value, k};
    return {};
}

HostMatrixStatus detail::accumulate_counts(const DenseInput& x, D d, size_t first, size_t last,
                                   CountGroups groups, const CountBuffers& b, bool trusted) {
    if (x.rank() != 2) return {HostMatrixCode::invalid_argument};
    size_t rows = x.extent(0), cols = x.extent(1);
    if (first > last || last > rows) return {HostMatrixCode::invalid_argument};
    return numeric(d, [&]<class T>() {
        if (trusted) return accumulate<false>(x, rows, cols, first, last, groups, b,
            [](const auto& a, size_t f, size_t l, auto fn) { return entries<T,false>(a,f,l,fn); });
        if (x.element_size() != sizeof(T) || (rows && cols && !x.data()))
            return HostMatrixStatus{HostMatrixCode::invalid_argument};
        return accumulate(x, rows, cols, first, last, groups, b,
            [](const auto& a, size_t f, size_t l, auto fn) { return entries<T>(a,f,l,fn); });
    });
}

HostMatrixStatus detail::accumulate_counts(const SparseInput& x, D d, L layout, size_t first,
                                   size_t last, CountGroups groups, const CountBuffers& b,
                                   bool trusted) {
    size_t rows = x.rows(), cols = x.columns();
    if (first > last || last > rows) return {HostMatrixCode::invalid_argument};
    return numeric(d, [&]<class T>() {
        if (trusted) return accumulate<false>(x, rows, cols, first, last, groups, b,
            [&](const auto& a, size_t f, size_t l, auto fn) { return entries<T,false>(a,layout,f,l,fn); });
        if (x.value_size() != sizeof(T)) return HostMatrixStatus{HostMatrixCode::invalid_argument};
        return accumulate(x, rows, cols, first, last, groups, b,
            [&](const auto& a, size_t f, size_t l, auto fn) { return entries<T>(a,layout,f,l,fn); });
    });
}

void detail::read_count_row_unchecked(const DenseInput& x, D d, size_t row, double* out) {
    numeric(d, [&]<class T>() { dense_row<T>(x, row, out); return HostMatrixStatus{}; });
}

void detail::read_count_row_unchecked(const SparseInput& x, D d, L layout, size_t row, double* out) {
    numeric(d, [&]<class T>() { sparse_row<T>(x, layout, row, out); return HostMatrixStatus{}; });
}

HostMatrixStatus detail::check_sparse_structure(const SparseInput& x,Layout l) {
    // An empty row interval checks all major/minor entries without loading values.
    return entries<uint8_t>(x,l,0,0,[](size_t,size_t,double) { return true; });
}
void zero_counts(size_t rows,size_t cols,size_t groups,const CountBuffers& b) {
    for (size_t i=0;i<rows;++i) { b.row_total[i]=0; b.row_detected[i]=0; }
    for (size_t j=0;j<cols;++j) { b.column_total[j]=0; b.column_detected[j]=0; }
    for (size_t k=0;k<rows*groups;++k) b.group_total[k]=0;
}
void merge_counts(size_t cols,double* total,uint64_t* detected,const double* a,const uint64_t* b) { for (size_t j=0;j<cols;++j) { total[j]+=a[j]; detected[j]+=b[j]; } }
HostMatrixStatus detail::validate_matrix(const DenseInput& x,D d,bool nonnegative) {
    if (x.rank()!=2) return {HostMatrixCode::invalid_argument};
    return numeric(d,[&]<class T>() { if (x.element_size()!=sizeof(T) || (x.extent(0) && x.extent(1) && !x.data())) return HostMatrixStatus{HostMatrixCode::invalid_argument}; return entries<T>(x,0,x.extent(0),[&](size_t,size_t,double v) {return __builtin_isfinite(v) && (!nonnegative || v>=0);}); });
}
HostMatrixStatus detail::validate_matrix(const SparseInput& x,D d,L l,bool nonnegative) {
    return numeric(d,[&]<class T>() { if (x.value_size()!=sizeof(T)) return HostMatrixStatus{HostMatrixCode::invalid_argument}; return entries<T>(x,l,0,x.rows(),[&](size_t,size_t,double v) {return __builtin_isfinite(v) && (!nonnegative || v>=0);}); });
}
HostMatrixStatus detail::stats_partial(const DenseInput& x,D d,size_t first,size_t last,const uint8_t* mask,StatsPartial& out,uint64_t* count,size_t capacity) {
    if (x.rank()!=2) return {HostMatrixCode::invalid_argument};
    return numeric(d,[&]<class T>() { if (x.element_size()!=sizeof(T) || (x.extent(0) && x.extent(1) && !x.data())) return HostMatrixStatus{HostMatrixCode::invalid_argument}; return partial(x,x.extent(0),x.extent(1),first,last,mask,out,count,capacity,[](const auto& a,size_t f,size_t l,auto fn) {return entries<T>(a,f,l,fn);}); });
}
HostMatrixStatus detail::stats_partial(const SparseInput& x,D d,L l,size_t first,size_t last,const uint8_t* mask,StatsPartial& out,uint64_t* count,size_t capacity) {
    return numeric(d,[&]<class T>() { if (x.value_size()!=sizeof(T)) return HostMatrixStatus{HostMatrixCode::invalid_argument}; return partial(x,x.rows(),x.columns(),first,last,mask,out,count,capacity,[&](const auto& a,size_t f,size_t z,auto fn) {return entries<T>(a,l,f,z,fn);}); });
}
HostMatrixStatus stats_merge(StatsPartial& a,const StatsPartial& b) {
    if (a.columns!=b.columns || a.capacity<a.columns || b.capacity<b.columns || (a.columns && (!a.mean || !a.m2 || !b.mean || !b.m2))) return {HostMatrixCode::invalid_argument};
    if (a.observations>SIZE_MAX-b.observations) return {HostMatrixCode::invalid_argument};
    size_t na=a.observations,nb=b.observations,n=na+nb;
    for (size_t j=0;j<a.columns;++j) { if (!nb) continue; if (!na) {a.mean[j]=b.mean[j]; a.m2[j]=b.m2[j]; continue;} double d=b.mean[j]-a.mean[j]; a.mean[j]+=d*double(nb)/double(n); a.m2[j]+=b.m2[j]+d*d*(double(na)*double(nb)/double(n)); }
    a.observations=n; return {};
}
HostMatrixStatus stats_finish(StatsPartial& p,double* variance,size_t capacity) {
    if (capacity<p.columns) return {HostMatrixCode::insufficient_capacity,0,p.columns};
    if (p.capacity<p.columns || (p.columns && (!variance || !p.mean || !p.m2))) return {HostMatrixCode::invalid_argument};
    for (size_t j=0;j<p.columns;++j) {
        if (!p.observations) { p.mean[j]=__builtin_nan(""); variance[j]=__builtin_nan(""); }
        else variance[j]=p.m2[j]/double(p.observations>1?p.observations-1:1);
    }
    return {};
}
HostMatrixStatus detail::feature_stats(const DenseInput& x,D d,const uint8_t* mask,double* mean,double* variance,size_t cap,uint64_t* scratch,size_t n,size_t* obs) {
    if (x.rank()!=2) return {HostMatrixCode::invalid_argument}; return numeric(d,[&]<class T>() { if (x.element_size()!=sizeof(T)) return HostMatrixStatus{HostMatrixCode::invalid_argument}; if (x.extent(0) && x.extent(1) && !x.data()) return HostMatrixStatus{HostMatrixCode::invalid_argument}; return statistics(x,x.extent(0),x.extent(1),mask,mean,variance,cap,scratch,n,obs,[](const auto& a,size_t f,size_t l,auto fn){return entries<T>(a,f,l,fn);}); });
}
HostMatrixStatus detail::feature_stats(const SparseInput& x,D d,L l,const uint8_t* mask,double* mean,double* variance,size_t cap,uint64_t* scratch,size_t n,size_t* obs) {
    return numeric(d,[&]<class T>() { if (x.value_size()!=sizeof(T)) return HostMatrixStatus{HostMatrixCode::invalid_argument}; return statistics(x,x.rows(),x.columns(),mask,mean,variance,cap,scratch,n,obs,[&](const auto& a,size_t f,size_t z,auto fn){return entries<T>(a,l,f,z,fn);}); });
}
HostMatrixStatus detail::feature_stats_unchecked(const DenseInput& x,D d,const uint8_t* mask,double* mean,double* variance,size_t cap,uint64_t* scratch,size_t n,size_t* obs) {
    if (x.rank()!=2) return {HostMatrixCode::invalid_argument}; return numeric(d,[&]<class T>() { return statistics<false>(x,x.extent(0),x.extent(1),mask,mean,variance,cap,scratch,n,obs,[](const auto& a,size_t f,size_t l,auto fn){return entries<T,false>(a,f,l,fn);}); });
}
HostMatrixStatus detail::feature_stats_unchecked(const SparseInput& x,D d,L l,const uint8_t* mask,double* mean,double* variance,size_t cap,uint64_t* scratch,size_t n,size_t* obs) {
    return numeric(d,[&]<class T>() { return statistics<false>(x,x.rows(),x.columns(),mask,mean,variance,cap,scratch,n,obs,[&](const auto& a,size_t f,size_t z,auto fn){return entries<T,false>(a,l,f,z,fn);}); });
}

}

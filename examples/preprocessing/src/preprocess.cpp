module;
#include <stddef.h>
#include <stdint.h>
#include <Cellerator/ops/matrix/detail/host_axis_traversal.hh>
module cellerator.example.preprocessing;

namespace cellerator::preprocess {
using detail::DenseInput;
using detail::DenseOutput;
using detail::SparseInput;
using detail::SparseOutput;
using detail::DType;
using detail::Layout;

QcStatus for_blocks(size_t total, size_t block, void (*operation)(void*, size_t, size_t), void* context) {
    if (!block || !operation) return {QcCode::invalid_argument};
    for (size_t first = 0; first < total;) {
        size_t count = total-first < block ? total-first : block;
        operation(context,first,count); first += count;
    }
    return {};
}

namespace {
namespace axis = cellerator::ops::matrix::detail;
using axis::rows;
using axis::columns;
using axis::traverse;
using axis::validate;

// Dense and compressed overloads share the same arithmetic owner.
template<class X, class Y>
QcStatus apply_factors(const X& x, DType t, Layout l, const Y& y, DType u,
                       const NormalizationBuffers& b) {
    if constexpr (__is_same(X, DenseInput))
        return axis::divide_rows_into(x,t,y,u,b.factors,b.factors_capacity,true);
    else if constexpr (__is_same(Y, DenseOutput))
        return axis::divide_rows_into(x,t,l,y,u,b.factors,b.factors_capacity,true);
    else
        return axis::divide_rows_into(x,t,l,y,u,l,b.factors,b.factors_capacity,true);
}

void sift(double* p, size_t n, size_t root) {
    while (root < n/2) {
        size_t child = 2*root+1;
        if (child+1 < n && p[child] < p[child+1]) ++child;
        if (!(p[root] < p[child])) return;
        double t = p[root]; p[root] = p[child]; p[child] = t; root = child;
    }
}
void sort(double* p, size_t n) {
    for (size_t k = n/2; k; --k) sift(p,n,k-1);
    for (size_t k = n; k > 1; --k) {
        double t = p[0]; p[0] = p[k-1]; p[k-1] = t; sift(p,k-1,0);
    }
}
template<bool Checked, class X> QcStatus factors(const X& x, DType t, Layout l, const NormalizationOptions& o, NormalizationBuffers& b) {
    auto s = validate(x,t,l,Checked); if (!s) return s;
    size_t m = rows(x), n = columns(x);
    if (b.factors_capacity < m) return {QcCode::insufficient_capacity,0,m};
    if (b.included_capacity < n) return {QcCode::insufficient_capacity,0,n};
    if (!o.target_is_set && b.scratch_capacity < m) return {QcCode::insufficient_capacity,0,m};
    if ((m && !b.factors) || (n && !b.included) || (!o.target_is_set && m && !b.scratch)) return {QcCode::invalid_argument};
    if ((o.target_is_set && (!__builtin_isfinite(o.target_sum) || o.target_sum <= 0)) || !__builtin_isfinite(o.max_fraction) || o.max_fraction < 0 || o.max_fraction > 1) return {QcCode::invalid_argument};
    for (size_t i = 0; i < m; ++i) b.factors[i] = 0;
    for (size_t j = 0; j < n; ++j) b.included[j] = 1;
    QcStatus result;
    traverse(x,t,l,[&](size_t i, size_t, double v, size_t k) {
        if constexpr (Checked) if (!__builtin_isfinite(v) || v < 0) { if (result) result = {QcCode::invalid_value,k}; return; }
        b.factors[i] += v;
    });
    if (!result) return result;
    if (o.exclude_highly_expressed) {
        traverse(x,t,l,[&](size_t i, size_t j, double v, size_t) { if (v > o.max_fraction*b.factors[i]) b.included[j] = 0; });
        for (size_t i = 0; i < m; ++i) b.factors[i] = 0;
        traverse(x,t,l,[&](size_t i, size_t j, double v, size_t) { if (b.included[j]) b.factors[i] += v; });
    }
    double target = o.target_is_set ? o.target_sum : 1;
    if (!o.target_is_set) {
        size_t count = 0;
        for (size_t i = 0; i < m; ++i) if (b.factors[i] > 0) b.scratch[count++] = b.factors[i];
        sort(b.scratch,count);
        if (count) { size_t k = count/2; target = count%2 ? b.scratch[k] : .5*b.scratch[k-1]+.5*b.scratch[k]; }
    }
    for (size_t i = 0; i < m; ++i) {
        if constexpr (Checked) if (!__builtin_isfinite(b.factors[i])) return {QcCode::invalid_value,i};
        b.factors[i] /= target;
    }
    b.target_sum = target; return {};
}
template<class X, class Y> QcStatus normalize(const X& x, DType t, Layout l, const Y& y, DType u, const NormalizationOptions& o, NormalizationBuffers& b) {
    auto s = axis::check_transform_output(x,t,l,y,u,o.trusted); if (!s) return s;
    s = o.trusted ? factors<false>(x,t,l,o,b) : factors<true>(x,t,l,o,b); if (!s) return s;
    return apply_factors(x,t,l,y,u,b);
}
template<bool Checked> QcStatus stats(const DenseInput& x, DType t, Layout, const uint8_t* mask, double* mean, double* variance, size_t capacity, uint64_t* scratch, size_t scratch_capacity, size_t* n) {
    if constexpr (Checked) return ops::reduction::detail::feature_stats(x,t,mask,mean,variance,capacity,scratch,scratch_capacity,n);
    else return ops::reduction::detail::feature_stats_unchecked(x,t,mask,mean,variance,capacity,scratch,scratch_capacity,n);
}
template<bool Checked> QcStatus stats(const SparseInput& x, DType t, Layout l, const uint8_t* mask, double* mean, double* variance, size_t capacity, uint64_t* scratch, size_t scratch_capacity, size_t* n) {
    if constexpr (Checked) return ops::reduction::detail::feature_stats(x,t,l,mask,mean,variance,capacity,scratch,scratch_capacity,n);
    else return ops::reduction::detail::feature_stats_unchecked(x,t,l,mask,mean,variance,capacity,scratch,scratch_capacity,n);
}
template<class X, class Y> QcStatus fit_scale(const X& x, DType t, Layout l, const Y& y, DType u, const ScaleOptions& o, double* mean, double* sd, size_t capacity, uint64_t* scratch, size_t scratch_capacity) {
    auto s = axis::check_transform_output(x,t,l,y,u,o.trusted); if (!s) return s;
    if (o.clip && (!__builtin_isfinite(o.max_value) || o.max_value < 0)) return {QcCode::invalid_argument};
    size_t n = 0;
    s = o.trusted ? stats<false>(x,t,l,o.observations,mean,sd,capacity,scratch,scratch_capacity,&n)
                  : stats<true>(x,t,l,o.observations,mean,sd,capacity,scratch,scratch_capacity,&n);
    if (!s) return s;
    for (size_t j = 0; j < columns(x); ++j) sd[j] = sd[j] == 0 ? 1 : __builtin_sqrt(sd[j]);
    return axis::standardize_prechecked(x,t,l,y,u,o,mean,sd,capacity);
}
} // namespace

QcStatus detail::normalization_factors(const DenseInput& x, DType t, const NormalizationOptions& o, NormalizationBuffers& b) { return o.trusted ? factors<false>(x,t,Layout::dense,o,b) : factors<true>(x,t,Layout::dense,o,b); }
QcStatus detail::normalization_factors(const SparseInput& x, DType t, Layout l, const NormalizationOptions& o, NormalizationBuffers& b) { return o.trusted ? factors<false>(x,t,l,o,b) : factors<true>(x,t,l,o,b); }
QcStatus detail::normalize_into(const DenseInput& x, DType t, const DenseOutput& y, DType u, const NormalizationOptions& o, NormalizationBuffers& b) { return normalize(x,t,Layout::dense,y,u,o,b); }
QcStatus detail::normalize_into(const SparseInput& x, DType t, Layout l, const DenseOutput& y, DType u, const NormalizationOptions& o, NormalizationBuffers& b) { return normalize(x,t,l,y,u,o,b); }
QcStatus detail::normalize_into(const SparseInput& x, DType t, Layout l, const SparseOutput& y, DType u, Layout destination, const NormalizationOptions& o, NormalizationBuffers& b) { if (l != destination) return {QcCode::invalid_argument}; return normalize(x,t,l,y,u,o,b); }
QcStatus detail::scale_into(const DenseInput& x, DType t, const DenseOutput& y, DType u, const ScaleOptions& o, double* m, double* d, size_t c, uint64_t* w, size_t wc) { return fit_scale(x,t,Layout::dense,y,u,o,m,d,c,w,wc); }
QcStatus detail::scale_into(const SparseInput& x, DType t, Layout l, const DenseOutput& y, DType u, const ScaleOptions& o, double* m, double* d, size_t c, uint64_t* w, size_t wc) { return fit_scale(x,t,l,y,u,o,m,d,c,w,wc); }
QcStatus detail::scale_into(const SparseInput& x, DType t, Layout l, const SparseOutput& y, DType u, Layout destination, const ScaleOptions& o, double* m, double* d, size_t c, uint64_t* w, size_t wc) { if (l != destination || o.zero_center) return {QcCode::invalid_argument}; return fit_scale(x,t,l,y,u,o,m,d,c,w,wc); }
} // namespace cellerator::preprocess

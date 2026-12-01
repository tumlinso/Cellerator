module;
#include <stddef.h>
#include <stdint.h>
#include <Cellerator/ops/reduction/count_statistics.hh>
module cellerator.example.preprocessing;

namespace cellerator::preprocess {
using detail::DenseInput;
using detail::SparseInput;
using detail::DType;
using detail::Layout;
namespace {
namespace reduction = cellerator::ops::reduction;
using D = DType;
using L = Layout;

reduction::CountBuffers counts(const QcBuffers& b) {
    return {b.cell_total, b.cell_detected, b.cells_capacity,
            b.gene_total, b.gene_detected, b.genes_capacity,
            b.group_total, b.group_capacity};
}
// In-place ascending heap sort; top fractions use suffix sums.
void sort(double* a, size_t n) {
    for (size_t start = n/2; start > 0;) {
        size_t root = --start;
        for (;;) { size_t child = root*2+1; if (child >= n) break; if (child+1 < n && a[child] < a[child+1]) ++child; if (a[root] >= a[child]) break; double t = a[root]; a[root] = a[child]; a[child] = t; root = child; }
    }
    for (size_t end = n; end > 1;) {
        --end; double t = a[0]; a[0] = a[end]; a[end] = t; size_t root = 0;
        for (;;) { size_t child = root*2+1; if (child >= end) break; if (child+1 < end && a[child] < a[child+1]) ++child; if (a[root] >= a[child]) break; t = a[root]; a[root] = a[child]; a[child] = t; root = child; }
    }
}

template<class ReadRow>
void top_fractions(size_t cols, size_t first, size_t last, const QcOptions& o,
                   const QcBuffers& b, double* scratch, ReadRow read_row) {
    if (!o.tops) return;
    for (size_t i = first; i < last; ++i) {
        for (size_t j = 0; j < cols; ++j) scratch[j] = 0;
        read_row(i, scratch);
        sort(scratch, cols);
        double total = 0;
        for (size_t k = 1; k <= cols; ++k) {
            total += scratch[cols-k];
            for (size_t q = 0; q < o.tops; ++q)
                if (o.percent_top[q] == k) b.top_percent[i*o.tops+q] = 100*total/b.cell_total[i];
        }
    }
}

QcStatus accumulate(const DenseInput& x, D d, size_t first, size_t last, const QcOptions& o,
                    const QcBuffers& b, double* scratch, bool trusted) {
    auto st = reduction::detail::accumulate_counts(x, d, first, last, {o.masks, o.groups},
                                                   counts(b), trusted);
    if (st) top_fractions(x.extent(1), first, last, o, b, scratch, [&](size_t i, double* p) {
        reduction::detail::read_count_row_unchecked(x, d, i, p);
    });
    return st;
}

QcStatus accumulate(const SparseInput& x, D d, L layout, size_t first, size_t last,
                    const QcOptions& o, const QcBuffers& b, double* scratch, bool trusted) {
    auto st = reduction::detail::accumulate_counts(x, d, layout, first, last, {o.masks, o.groups},
                                                   counts(b), trusted);
    if (st) top_fractions(x.columns(), first, last, o, b, scratch, [&](size_t i, double* p) {
        reduction::detail::read_count_row_unchecked(x, d, layout, i, p);
    });
    return st;
}

}
QcStatus qc_check(size_t rows,size_t cols,const QcOptions& o,const QcBuffers& b,size_t scratch) {
    auto status = reduction::detail::check_count_buffers(rows, cols, {o.masks, o.groups}, counts(b));
    if (!status) return status;
    if (o.tops && (!o.percent_top || (rows && !b.top_percent))) return {QcCode::invalid_argument};
    if (o.tops && rows > SIZE_MAX/o.tops) return {QcCode::invalid_argument};
    if (b.top_capacity < rows*o.tops) return {QcCode::insufficient_capacity,0,rows*o.tops};
    if (rows && o.tops && scratch < cols) return {QcCode::insufficient_capacity,0,cols};
    for (size_t k = 0; k < o.tops; ++k) { if (!o.percent_top[k] || o.percent_top[k] > cols) return {QcCode::invalid_argument,k}; for (size_t j=0;j<k;++j) if (o.percent_top[k] == o.percent_top[j]) return {QcCode::invalid_argument,k}; }
    return {};
}

void qc_zero(size_t rows, size_t cols, size_t groups, const QcBuffers& b) {
    reduction::zero_counts(rows, cols, groups, counts(b));
}

void qc_merge(size_t cols, double* total, uint64_t* detected, const double* a, const uint64_t* b) {
    reduction::merge_counts(cols, total, detected, a, b);
}
void qc_finish(size_t rows,size_t cols,const QcOptions& o,const QcBuffers& b) {
    for (size_t i=0;i<rows;++i) { if (b.log_cell_total) b.log_cell_total[i]=__builtin_log1p(b.cell_total[i]); if (b.log_cell_detected) b.log_cell_detected[i]=__builtin_log1p(double(b.cell_detected[i])); }
    for (size_t j=0;j<cols;++j) { double mean=rows?b.gene_total[j]/double(rows):__builtin_nan(""); if (b.mean) b.mean[j]=mean; if (b.dropout) b.dropout[j]=rows?100*(1-double(b.gene_detected[j])/double(rows)):__builtin_nan(""); if (b.log_gene_total) b.log_gene_total[j]=__builtin_log1p(b.gene_total[j]); if (b.log_gene_mean) b.log_gene_mean[j]=__builtin_log1p(mean); }
    for (size_t g=0;g<o.groups;++g) for (size_t i=0;i<rows;++i) { size_t k=g*rows+i; if (b.group_percent) b.group_percent[k]=100*b.group_total[k]/b.cell_total[i]; if (b.group_log_total) b.group_log_total[k]=__builtin_log1p(b.group_total[k]); }
}
QcStatus detail::qc_accumulate(const DenseInput& x,D d,size_t first,size_t last,const QcOptions& o,const QcBuffers& b,double* scratch,size_t scratch_elements) {
    if (x.rank()!=2) return {QcCode::invalid_argument}; size_t rows=x.extent(0),cols=x.extent(1);
    if (first>last || last>rows) return {QcCode::invalid_argument};
    auto st=qc_check(rows,cols,o,b,scratch_elements); if (!st) return st;
    if (first<last && cols && o.tops && !scratch) return {QcCode::invalid_argument};

    return accumulate(x, d, first, last, o, b, scratch, false);
}
QcStatus detail::qc_accumulate(const SparseInput& x,D d,L layout,size_t first,size_t last,const QcOptions& o,const QcBuffers& b,double* scratch,size_t scratch_elements) {
    if (first>last || last>x.rows()) return {QcCode::invalid_argument};
    auto st=qc_check(x.rows(),x.columns(),o,b,scratch_elements); if (!st) return st;
    if (first<last && x.columns() && o.tops && !scratch) return {QcCode::invalid_argument};

    return accumulate(x, d, layout, first, last, o, b, scratch, false);
}

QcStatus detail::qc_accumulate_unchecked(const DenseInput& x, D d, size_t first, size_t last,
                                         const QcOptions& o, const QcBuffers& b, double* scratch) {
    if (x.rank() != 2 || (first < last && x.extent(1) && o.tops && !scratch))
        return {QcCode::invalid_argument};
    return accumulate(x, d, first, last, o, b, scratch, true);
}

QcStatus detail::qc_accumulate_unchecked(const SparseInput& x, D d, L layout, size_t first,
                                         size_t last, const QcOptions& o, const QcBuffers& b,
                                         double* scratch) {
    if (first < last && x.columns() && o.tops && !scratch) return {QcCode::invalid_argument};
    return accumulate(x, d, layout, first, last, o, b, scratch, true);
}

QcStatus detail::qc(const DenseInput& x,D d,const QcOptions& o,const QcBuffers& b,double* scratch,size_t n) {
    if (x.rank()!=2) return {QcCode::invalid_argument}; auto st=qc_check(x.extent(0),x.extent(1),o,b,n); if (!st) return st; if (x.extent(0) && x.extent(1) && o.tops && !scratch) return {QcCode::invalid_argument}; qc_zero(x.extent(0),x.extent(1),o.groups,b); st=qc_accumulate(x,d,0,x.extent(0),o,b,scratch,n); if (st) qc_finish(x.extent(0),x.extent(1),o,b); return st;
}
QcStatus detail::qc(const SparseInput& x,D d,L l,const QcOptions& o,const QcBuffers& b,double* scratch,size_t n) {
    auto st=qc_check(x.rows(),x.columns(),o,b,n); if (!st) return st; if (x.rows() && x.columns() && o.tops && !scratch) return {QcCode::invalid_argument}; qc_zero(x.rows(),x.columns(),o.groups,b); st=qc_accumulate(x,d,l,0,x.rows(),o,b,scratch,n); if (st) qc_finish(x.rows(),x.columns(),o,b); return st;
}
QcStatus filter(const double* totals,const uint64_t* detected,size_t n,const FilterBounds& b,uint8_t* keep,size_t cap) {
    if (cap<n) return {QcCode::insufficient_capacity,0,n}; if (n && (!totals || !detected || !keep)) return {QcCode::invalid_argument};
    if ((b.has_min_counts && !__builtin_isfinite(b.min_counts)) || (b.has_max_counts && !__builtin_isfinite(b.max_counts)) || (b.has_min_counts && b.has_max_counts && b.min_counts>b.max_counts) || (b.has_min_detected && b.has_max_detected && b.min_detected>b.max_detected)) return {QcCode::invalid_argument};
    for (size_t i=0;i<n;++i) keep[i]=(!b.has_min_counts || totals[i]>=b.min_counts) && (!b.has_max_counts || totals[i]<=b.max_counts) && (!b.has_min_detected || detected[i]>=b.min_detected) && (!b.has_max_detected || detected[i]<=b.max_detected);
    return {};
}

}

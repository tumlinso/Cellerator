#pragma once

#include <stddef.h>
#include <stdint.h>
#include <Cellerator/ops/matrix/host_status.hh>
#include <Cellerator/tensor/detail/native_views.hh>

namespace cellerator::ops::reduction {

using matrix::HostMatrixCode;
using matrix::HostMatrixStatus;

// Each group is a contiguous Boolean mask over columns. A column can belong
// to several groups. Each group writes one row total per input row.
struct CountGroups {
    const uint8_t* masks = nullptr;
    size_t count = 0;
};

// Capacities count elements. Arrays are disjoint and caller-owned.
struct CountBuffers {
    double* row_total = nullptr;
    uint64_t* row_detected = nullptr;
    size_t row_capacity = 0;
    double* column_total = nullptr;
    uint64_t* column_detected = nullptr;
    size_t column_capacity = 0;
    double* group_total = nullptr;
    size_t group_capacity = 0;
};

void zero_counts(size_t rows, size_t columns, size_t groups, const CountBuffers&);
void merge_counts(size_t columns, double* totals, uint64_t* detected,
                  const double* partial_totals, const uint64_t* partial_detected);

// Welford partials represent selected rows in [first,last). Each partial
// borrows per-column mean and M2 arrays. Concurrent workers need disjoint
// arrays and scratch. The caller chooses the order of merging partials.
struct StatsPartial {
    size_t observations = 0, columns = 0;
    double* mean = nullptr;
    double* m2 = nullptr;
    size_t capacity = 0;
};

namespace detail {
using ::cellerator::tensor::detail::DType;
using ::cellerator::tensor::detail::Layout;
using ::cellerator::tensor::detail::dtype;
using ::cellerator::tensor::detail::erase;
using ::cellerator::tensor::detail::layout;
using DenseInput = ::cellerator::tensor::detail::DenseBytes<const unsigned char>;
using SparseInput = ::cellerator::tensor::detail::SparseBytes<const unsigned char>;
template<class I, class T, class O>
SparseInput source(cellerator::tensor::base::CompressedView<I,T,O> x) {
    return erase(cellerator::tensor::base::CompressedView<I,const T,O>{x.structure,x.values});
}

HostMatrixStatus check_count_buffers(size_t rows, size_t columns, CountGroups, const CountBuffers&);
HostMatrixStatus validate_matrix(const DenseInput&, DType, bool nonnegative);
HostMatrixStatus validate_matrix(const SparseInput&, DType, Layout, bool nonnegative);
// The caller checks the output extents and group masks before accumulating.
HostMatrixStatus accumulate_counts(const DenseInput&, DType, size_t first, size_t last,
                           CountGroups, const CountBuffers&, bool trusted);
HostMatrixStatus accumulate_counts(const SparseInput&, DType, Layout, size_t first, size_t last,
                           CountGroups, const CountBuffers&, bool trusted);
void read_count_row_unchecked(const DenseInput&, DType, size_t row, double*);
void read_count_row_unchecked(const SparseInput&, DType, Layout, size_t row, double*);
HostMatrixStatus stats_partial(const DenseInput&, DType, size_t first, size_t last, const uint8_t* mask, StatsPartial&, uint64_t* scratch, size_t scratch_elements);
HostMatrixStatus stats_partial(const SparseInput&, DType, Layout, size_t first, size_t last, const uint8_t* mask, StatsPartial&, uint64_t* scratch, size_t scratch_elements);
HostMatrixStatus check_sparse_structure(const SparseInput&, Layout);
HostMatrixStatus feature_stats(const DenseInput&, DType, const uint8_t* mask, double* mean, double* variance, size_t capacity, uint64_t* scratch, size_t scratch_elements, size_t* observations);
HostMatrixStatus feature_stats(const SparseInput&, DType, Layout, const uint8_t* mask, double* mean, double* variance, size_t capacity, uint64_t* scratch, size_t scratch_elements, size_t* observations);
HostMatrixStatus feature_stats_unchecked(const DenseInput&, DType, const uint8_t* mask, double* mean, double* variance, size_t capacity, uint64_t* scratch, size_t scratch_elements, size_t* observations);
HostMatrixStatus feature_stats_unchecked(const SparseInput&, DType, Layout, const uint8_t* mask, double* mean, double* variance, size_t capacity, uint64_t* scratch, size_t scratch_elements, size_t* observations);

}

// Counts detect nonzero values and accumulate in FP64 over rows [first,last).
// Implicit sparse zeros contribute neither counts nor sums. Zero the output
// before the first block. Invalid matrix values may leave partial results.
// Trusted calls require valid buffers, masks, canonical structure and finite
// nonnegative values.
template<class T, class S>
HostMatrixStatus accumulate_counts(cellerator::memory::const_matrix_view<T,S> x,
                           size_t first, size_t last, CountGroups groups,
                           const CountBuffers& output, bool trusted = false) {
    auto a = detail::erase(x);
    if (!trusted) {
        auto status = detail::check_count_buffers(a.extent(0), a.extent(1), groups, output);
        if (!status) return status;
    }
    return detail::accumulate_counts(a, detail::dtype<T>(), first, last, groups, output, trusted);
}

template<class I, class T, class O>
HostMatrixStatus accumulate_counts(cellerator::tensor::base::CompressedView<I,T,O> x,
                           size_t first, size_t last, CountGroups groups,
                           const CountBuffers& output, bool trusted = false) {
    auto a = detail::source(x);
    if (!trusted) {
        auto status = detail::check_count_buffers(a.rows(), a.columns(), groups, output);
        if (!status) return status;
    }
    return detail::accumulate_counts(a, detail::dtype<T>(), detail::layout(x),
                                     first, last, groups, output, trusted);
}
template<class T, class S>
HostMatrixStatus validate_matrix(cellerator::memory::const_matrix_view<T,S> x, bool nonnegative) {
    return detail::validate_matrix(detail::erase(x),detail::dtype<T>(),nonnegative);
}
template<class I, class T, class O>
HostMatrixStatus validate_matrix(cellerator::tensor::base::CompressedView<I,T,O> x, bool nonnegative) {
    return detail::validate_matrix(detail::source(x),detail::dtype<T>(),detail::layout(x),nonnegative);
}
template<class T, class S>
HostMatrixStatus stats_partial(cellerator::memory::const_matrix_view<T,S> x, size_t first, size_t last, const uint8_t* mask, StatsPartial& result, uint64_t* scratch, size_t capacity) {
    return detail::stats_partial(detail::erase(x),detail::dtype<T>(),first,last,mask,result,scratch,capacity);
}
template<class I, class T, class O>
HostMatrixStatus stats_partial(cellerator::tensor::base::CompressedView<I,T,O> x, size_t first, size_t last, const uint8_t* mask, StatsPartial& result, uint64_t* scratch, size_t capacity) {
    return detail::stats_partial(detail::source(x),detail::dtype<T>(),detail::layout(x),first,last,mask,result,scratch,capacity);
}
HostMatrixStatus stats_merge(StatsPartial&, const StatsPartial&);
// Finalizing an empty partial sets its mean and the output variance to NaN.
HostMatrixStatus stats_finish(StatsPartial&, double* variance, size_t capacity);
// Scratch holds one uint64_t per column. A mask, if supplied, holds one Boolean
// byte per row. Sparse inputs use sorted unique indices. The statistics include
// implicit zeros. Sample variance is NaN for no observations and zero for one.
template<class T, class S>
HostMatrixStatus feature_stats(cellerator::memory::const_matrix_view<T,S> x, const uint8_t* mask, double* mean, double* variance, size_t capacity,
    uint64_t* scratch, size_t scratch_capacity, size_t* observations) {
    return detail::feature_stats(detail::erase(x),detail::dtype<T>(),mask,mean,variance,capacity,scratch,scratch_capacity,observations);
}
template<class I, class T, class O>
HostMatrixStatus feature_stats(cellerator::tensor::base::CompressedView<I,T,O> x, const uint8_t* mask, double* mean, double* variance, size_t capacity,
    uint64_t* scratch, size_t scratch_capacity, size_t* observations) {
    return detail::feature_stats(detail::source(x),detail::dtype<T>(),detail::layout(x),mask,mean,variance,capacity,scratch,scratch_capacity,observations);
}
// Assumes finite values and canonical sparse structure; capacity checks remain.
template<class T, class S>
HostMatrixStatus feature_stats_unchecked(cellerator::memory::const_matrix_view<T,S> x, const uint8_t* mask, double* mean, double* variance, size_t capacity,
    uint64_t* scratch, size_t scratch_capacity, size_t* observations) {
    return detail::feature_stats_unchecked(detail::erase(x),detail::dtype<T>(),mask,mean,variance,capacity,scratch,scratch_capacity,observations);
}
template<class I, class T, class O>
HostMatrixStatus feature_stats_unchecked(cellerator::tensor::base::CompressedView<I,T,O> x, const uint8_t* mask, double* mean, double* variance, size_t capacity,
    uint64_t* scratch, size_t scratch_capacity, size_t* observations) {
    return detail::feature_stats_unchecked(detail::source(x),detail::dtype<T>(),detail::layout(x),mask,mean,variance,capacity,scratch,scratch_capacity,observations);
}

} // namespace cellerator::ops::reduction

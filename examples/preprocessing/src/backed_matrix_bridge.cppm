module;
#include <Cellerator/ops/reduction/count_statistics.hh>

export module cellerator.preprocess;

export namespace cellerator::preprocess {

using QcCode = ::cellerator::ops::matrix::HostMatrixCode;
using QcStatus = ::cellerator::ops::matrix::HostMatrixStatus;
using ::cellerator::ops::reduction::StatsPartial;
using ::cellerator::ops::reduction::stats_finish;
using ::cellerator::ops::reduction::stats_merge;
using ::cellerator::ops::reduction::stats_partial;

struct QcOptions {};

struct QcBuffers {
    double* cell_total;
    uint64_t* cell_detected;
    size_t cells_capacity;
    double* gene_total;
    uint64_t* gene_detected;
    size_t genes_capacity;
};

inline void qc_zero(size_t cells, size_t genes, size_t, const QcBuffers& b) {
    ops::reduction::zero_counts(cells, genes, 0,
        {b.cell_total, b.cell_detected, b.cells_capacity,
         b.gene_total, b.gene_detected, b.genes_capacity});
}

template<class I, class T, class O>
QcStatus qc_accumulate(tensor::base::CompressedView<I,T,O> x, size_t first, size_t last,
                       const QcOptions&, const QcBuffers& b, double*, size_t) {
    return ops::reduction::accumulate_counts(x, first, last, {},
        {b.cell_total, b.cell_detected, b.cells_capacity,
         b.gene_total, b.gene_detected, b.genes_capacity});
}

}

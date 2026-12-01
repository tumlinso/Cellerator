#pragma once

#include <Cellerator/io/source.hh>

namespace cellerator::io::autoload {

struct CellSparsePlan {
    ReadPlan input{};
    ReadPlan output{};
    MatrixInfo info{};
    bool copy = false;
};

// The output is always cells by features. Cell-major sparse inputs alias the
// input buffers, feature-major sparse and dense inputs need distinct output.
Status prepare_cell_sparse(Source, Range cells, CellSparsePlan *,
                           ReadCounters * = nullptr) noexcept;
Status read_cell_sparse(Source, const CellSparsePlan &, Destination input,
                        Buffers normalized, MatrixView *,
                        ReadCounters * = nullptr) noexcept;

} // namespace cellerator::io::autoload

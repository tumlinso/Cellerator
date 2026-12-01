#pragma once

#include <Cellerator/common/scalar_type.hh>
#include <Cellerator/memory/status.hh>

#include <stddef.h>
#include <stdint.h>

namespace cellerator::execution::streaming {

using numeric::ScalarType;
using numeric::scalar_bytes;

struct CellRange {
    uint64_t first = 0, count = 0;
};

struct SourceInfo {
    uint64_t cells = 0, features = 0, feature_axis = 0;
    ScalarType value{}, index{}, offset{};
};

struct SparseBuffers {
    void *values = nullptr, *indices = nullptr, *offsets = nullptr;
    size_t value_bytes = 0, index_bytes = 0, offset_bytes = 0;
};

struct ReadStats {
    uint64_t compressed_bytes = 0, decoded_bytes = 0;
};

// Native-major cell ranges, with one ordered feature list per cell. The
// destination arrays are host-resident and typed according to info. The
// first offset is zero and the last equals the requirements result.
// Callbacks execute serially on the same source worker. The caller keeps
// the source and its backing file generation live through all reads.
struct FetchSource {
    void *context = nullptr;
    SourceInfo info{};
    memory::status (*requirements)(void *, CellRange, uint64_t *entries) noexcept = nullptr;
    memory::status (*read_into)(void *, CellRange, SparseBuffers, ReadStats *) noexcept = nullptr;
    memory::status (*cell_lengths)(void *, CellRange, uint64_t *lengths, size_t capacity) noexcept = nullptr;
};

} // namespace cellerator::execution::streaming

#pragma once

#include <stddef.h>
#include <stdint.h>

namespace atlas_sampling {

struct FoldStats {
    double kernel_seconds = 0, total_seconds = 0;
    uint64_t exchanged_bytes = 0;
};

class CudaFold {
public:
    CudaFold();
    ~CudaFold();
    CudaFold(const CudaFold&) = delete;
    CudaFold& operator=(const CudaFold&) = delete;

    bool provision(int device, size_t max_blocks, size_t block_rows, size_t width);
    // Host input and output may be pageable. Returns after the output copy.
    bool reduce(const double* rows, size_t blocks, double* sums, FoldStats&);

private:
    struct Storage;
    Storage* storage_ = nullptr;
};

} // namespace atlas_sampling

#include "cuda_fold.hh"

#include <cuda_runtime.h>
#include <chrono>
#include <new>

namespace atlas_sampling {
namespace {

__global__ void fold(const double* rows, size_t block_rows, size_t width,
                     size_t outputs, double* sums) {
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < outputs; i += stride) {
        const double* first = rows + (i / width) * block_rows * width + i % width;
        double sum = 0;
        for (size_t r = 0; r < block_rows; ++r) sum += first[r * width];
        sums[i] = sum;
    }
}

} // namespace

struct CudaFold::Storage {
    int device;
    size_t input_capacity = 0, output_capacity = 0;
    size_t max_blocks = 0, block_rows = 0, width = 0;
    double* rows = nullptr;
    double* sums = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t begin = nullptr, end = nullptr;

    ~Storage() {
        if (cudaSetDevice(device) != cudaSuccess) return;
        if (end) cudaEventDestroy(end);
        if (begin) cudaEventDestroy(begin);
        if (stream) cudaStreamDestroy(stream);
        if (sums) cudaFree(sums);
        if (rows) cudaFree(rows);
    }
};

CudaFold::CudaFold() = default;
CudaFold::~CudaFold() { delete storage_; }

bool CudaFold::provision(int device, size_t max_blocks, size_t block_rows, size_t width) {
    if (!max_blocks || !block_rows || !width || max_blocks > SIZE_MAX / width) return false;
    const size_t outputs = max_blocks * width;
    if (block_rows >= SIZE_MAX / sizeof(double) ||
        outputs > (SIZE_MAX / sizeof(double)) / (block_rows + 1)) return false;
    const size_t inputs = outputs * block_rows;
    if (!storage_ || storage_->device != device || storage_->input_capacity < inputs ||
        storage_->output_capacity < outputs) {
        if (cudaSetDevice(device) != cudaSuccess) return false;
        auto* next = new (std::nothrow) Storage{device};
        if (!next) return false;
        if (cudaMalloc(&next->rows, inputs * sizeof(double)) != cudaSuccess ||
            cudaMalloc(&next->sums, outputs * sizeof(double)) != cudaSuccess ||
            cudaStreamCreateWithFlags(&next->stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreate(&next->begin) != cudaSuccess ||
            cudaEventCreate(&next->end) != cudaSuccess) {
            delete next;
            return false;
        }
        next->input_capacity = inputs;
        next->output_capacity = outputs;
        delete storage_;
        storage_ = next;
    }
    storage_->max_blocks = max_blocks;
    storage_->block_rows = block_rows;
    storage_->width = width;
    return true;
}

bool CudaFold::reduce(const double* rows, size_t blocks, double* sums, FoldStats& stats) {
    stats = {};
    if (!storage_ || blocks > storage_->max_blocks) return false;
    if (!blocks) return true;
    if (!rows || !sums) return false;
    const auto& s = *storage_;
    const auto start = std::chrono::steady_clock::now();
    if (cudaSetDevice(s.device) != cudaSuccess) return false;
    const size_t outputs = blocks * s.width;
    const size_t output_bytes = outputs * sizeof(double), input_bytes = output_bytes * s.block_rows;
    constexpr unsigned threads = 128;
    const size_t groups = (outputs + threads - 1) / threads;
    const unsigned grid = groups < 65535 ? unsigned(groups) : 65535;
    if (cudaMemcpyAsync(s.rows, rows, input_bytes, cudaMemcpyHostToDevice, s.stream) != cudaSuccess) return false;
    if (cudaEventRecord(s.begin, s.stream) != cudaSuccess) {
        cudaStreamSynchronize(s.stream);
        return false;
    }
    fold<<<grid, threads, 0, s.stream>>>(s.rows, s.block_rows, s.width, outputs, s.sums);
    const bool queued = cudaGetLastError() == cudaSuccess &&
        cudaEventRecord(s.end, s.stream) == cudaSuccess &&
        cudaMemcpyAsync(sums, s.sums, output_bytes, cudaMemcpyDeviceToHost, s.stream) == cudaSuccess;
    if (cudaStreamSynchronize(s.stream) != cudaSuccess || !queued) return false;
    float milliseconds = 0;
    if (cudaEventElapsedTime(&milliseconds, s.begin, s.end) != cudaSuccess) return false;
    stats.kernel_seconds = double(milliseconds) * 0.001;
    stats.total_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    stats.exchanged_bytes = input_bytes + output_bytes;
    return true;
}

} // namespace atlas_sampling

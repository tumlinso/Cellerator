#pragma once

#include <Cellerator/tensor/torch_sell.hh>

#include <ATen/cuda/CUDAEvent.h>

namespace cellerator::tensor::detail {

struct SellPacketStorage final : c10::intrusive_ptr_target {
    SellPacketStorage(base::device::SlicedEllLayout layout, at::Tensor payload,
                     bool row_map, uint32_t column_base);

    base::device::SlicedEllComputeView bind(const void *data) const;
    void wait(c10::cuda::CUDAStream reader);
    void mark_ready(c10::cuda::CUDAStream writer);
    void check_immutable() const;

    base::device::SlicedEllLayout layout;
    at::Tensor payload;
    base::device::SlicedEllComputeView resident;
    at::cuda::CUDAEvent ready;
    cudaStream_t writer = nullptr;
    uint32_t column_base;
    uint32_t version;
    bool row_map;
    bool torch_cuda_allocation;
};

} // namespace cellerator::tensor::detail

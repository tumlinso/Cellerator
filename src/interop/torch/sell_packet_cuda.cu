#include "sell_packet_validation.hh"

namespace cellerator::tensor::detail {
namespace {

constexpr unsigned threads = 128;

unsigned packet_blocks(const SlicedEllComputeView &a) noexcept {
    const size_t slices = size_t(a.shape.slice_count) + 1;
    size_t items = a.shape.slots > slices ? a.shape.slots : slices;
    if (a.physical_to_logical && a.shape.rows > items) items = a.shape.rows;
    const size_t blocks = (items - 1)/threads + 1;
    return unsigned(blocks < 1024 ? blocks : 1024);
}

__global__ void pack_sell_packet(SlicedEllComputeView a, SellPacketComponents input,
                                 SellPacketValidation *result) {
    const auto s = a.shape;
    const size_t start = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x)*blockDim.x;
    unsigned issues = 0;
    for (size_t i = start; i <= s.slice_count; i += stride)
        issues |= pack_sell_index<uint32_t>(input.row_offsets, a.slice_row_offsets, i, false);
    for (size_t i = start; i < s.slice_count; i += stride) {
        issues |= pack_sell_index<uint32_t>(input.widths, a.slice_widths, i, false);
        issues |= pack_sell_index<uint32_t>(input.slot_offsets, a.slice_slot_offsets, i, false);
    }
    for (size_t i = start; i < s.slots; i += stride) {
        issues |= a.column_bytes == sizeof(uint16_t)
            ? pack_sell_index<uint16_t>(input.columns, a.col_idx, i, true)
            : pack_sell_index<uint32_t>(input.columns, a.col_idx, i, true);
        const size_t j = i*input.value_stride;
        if (a.value_bytes == sizeof(uint16_t))
            static_cast<uint16_t *>(const_cast<void *>(a.val))[i] = static_cast<const uint16_t *>(input.values)[j];
        else
            static_cast<uint32_t *>(const_cast<void *>(a.val))[i] = static_cast<const uint32_t *>(input.values)[j];
    }
    if (a.physical_to_logical)
        for (size_t i = start; i < s.rows; i += stride)
            issues |= pack_sell_index<uint32_t>(input.row_map, a.physical_to_logical, i, false);
    if (issues) atomicOr(&result->issues, issues);
}

__global__ void check_sell_packet(SlicedEllComputeView a, SellPacketValidation *result) {
    const auto s = a.shape;
    const size_t start = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x)*blockDim.x;
    const unsigned height = sell_slice_rows(a);
    unsigned issues = 0;
    if (!start) {
        result->slice_rows = height;
        issues |= sell_check_coverage(a);
    }
    for (size_t i = start; i < s.slice_count; i += stride)
        issues |= sell_check_slice(a, unsigned(i), height);
    unsigned long long entries = 0;
    for (size_t i = start; i < s.slots; i += stride)
        issues |= sell_check_column(a, i, entries);
    if (a.physical_to_logical) {
        auto *seen = reinterpret_cast<unsigned *>(result + 1);
        for (size_t i = start; i < s.rows; i += stride) {
            const auto row = a.physical_to_logical[i];
            if (row >= s.rows || atomicExch(seen + row, 1u)) issues |= sell_bad_permutation;
        }
    }
    for (unsigned offset = 16; offset; offset /= 2)
        entries += __shfl_down_sync(0xffffffffu, entries, offset);
    if (!(threadIdx.x%32) && entries) atomicAdd(&result->entries, entries);
    if (issues) atomicOr(&result->issues, issues);
}

} // namespace

cudaError_t validate_sell_cuda(SlicedEllComputeView a, const SellPacketComponents *components,
                              SellPacketValidation *workspace, SellPacketValidation *host,
                              cudaStream_t stream) noexcept {
    const size_t flags = a.physical_to_logical ? size_t(a.shape.rows)*sizeof(uint32_t) : 0;
    auto error = cudaMemsetAsync(workspace, 0, sizeof(*workspace) + flags, stream);
    if (error != cudaSuccess) return error;
    const auto blocks = packet_blocks(a);
    if (components) {
        pack_sell_packet<<<blocks, threads, 0, stream>>>(a, *components, workspace);
        error = cudaGetLastError();
        if (error != cudaSuccess) return error;
    }
    check_sell_packet<<<blocks, threads, 0, stream>>>(a, workspace);
    error = cudaGetLastError();
    return error == cudaSuccess
        ? cudaMemcpyAsync(host, workspace, sizeof(*host), cudaMemcpyDeviceToHost, stream) : error;
}

} // namespace cellerator::tensor::detail

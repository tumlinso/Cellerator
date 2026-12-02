#include <Cellerator/ops/matrix/tile_mix_cuda.cuh>
#include <Cellerator/tensor/tile_access_cuda.cuh>
#include "tile_mix_host.hh"

namespace cellerator::ops::matrix {
namespace {

using tile_mix_host::ByteRange;
using tile_mix_host::bytes;
using tile_mix_host::device_view;
using tile_mix_host::disjoint;
using tile_mix_host::valid_span;

constexpr unsigned operand_width = tensor::tile_width;
constexpr unsigned operand_elements = tensor::tile_elements;
static_assert(MixHalfTile::rows == operand_width && MixHalfTile::columns == operand_width);

bool operand_extents(TileOperandSource source, size_t &value_count,
    size_t &observation_count, size_t &gradient_count) noexcept {
    value_count = observation_count = gradient_count = 0;
    if (!source.cell_count) return true;
    size_t cell_span;
    if (!tensor::tile_state_value_count(source.row_count, source.channel_count,
        source.row_stride, source.block_stride, &cell_span)
        || __builtin_mul_overflow(size_t(source.cell_count), source.row_count, &observation_count)
        || __builtin_mul_overflow(observation_count, source.channel_count, &gradient_count)) return false;
    if (!cell_span) return true;
    return (source.cell_count == 1 || source.cell_stride >= cell_span)
        && !__builtin_mul_overflow(size_t(source.cell_count - 1), source.cell_stride, &value_count)
        && !__builtin_add_overflow(value_count, cell_span, &value_count);
}

bool valid_operand_views(TileOperandSource source, TileOperandList list, int device, bool values,
    size_t &gradient_count) noexcept {
    size_t value_count, observation_count;
    return device >= 0 && list.requests.count <= UINT32_MAX && list.active_count.count <= 1
        && operand_extents(source, value_count, observation_count, gradient_count)
        && (!values || device_view(source.values, device, value_count))
        && device_view(source.observed, device, source.observed.count ? observation_count : 0)
        && device_view(source.maps, device) && device_view(source.row_slots, device)
        && device_view(list.requests, device) && device_view(list.active_count, device);
}

template<bool Adjoint>
__device__ bool bind_operand(TileOperandSource source, TileOperandRequest request,
    tensor::TileStateView<__half> &state, tensor::TileRowMap &rows) noexcept {
    if (!source.row_count || request.cell >= source.cell_count || request.map >= source.maps.count
        || !tensor::tile_block_channels(source.channel_count, request.channel_block)) return false;
    if (!tensor::bind_tile_rows(source.maps.data[request.map], source.row_slots.data,
                                source.row_slots.count, &rows)) return false;
    const uint8_t *observed = source.observed.count
        ? source.observed.data + size_t(request.cell)*source.row_count : nullptr;
    const __half *values = nullptr;
    if constexpr (!Adjoint) values = source.values.data + size_t(request.cell)*source.cell_stride;
    state = {values, observed,
        source.row_count, source.channel_count, source.row_stride, source.block_stride};
    return true;
}

template<bool Adjoint>
__global__ void tile_operand_kernel(TileOperandSource source, TileOperandList list,
    MixHalfTile *output, const float *tile_gradient, float *state_gradient) {
    constexpr unsigned warps = tile_mix_detail::warps_per_block;
    const uint32_t index = blockIdx.x*warps + threadIdx.x/32;
    const unsigned lane = threadIdx.x%32;
    const size_t count = list.active_count.count ? *list.active_count.data : list.requests.count;
    if (index >= count || count > list.requests.count) return;

    const TileOperandRequest request = list.requests.data[index];
    tensor::TileStateView<__half> state{};
    tensor::TileRowMap rows{};
    const bool valid = bind_operand<Adjoint>(source, request, state, rows);
    if constexpr (Adjoint) {
        if (!valid) return;
        const unsigned first_channel = request.channel_block*operand_width;
        const float *upstream = tile_gradient + size_t(index)*operand_elements;
        for (unsigned i = lane; i < operand_elements; i += 32) {
            const uint32_t row = tensor::tile_live_row(state, rows, i/operand_width);
            const unsigned channel = first_channel + i%operand_width;
            if (row != tensor::no_tile_row && channel < source.channel_count) {
                const size_t owner = size_t(request.cell)*source.row_count + row;
                atomicAdd(state_gradient + owner*source.channel_count + channel, upstream[i]);
            }
        }
    } else {
        __half *tile = output[index].data();
        if (valid) tensor::tile_load_operand_warp(state, rows, request.channel_block, tile, lane);
        else for (unsigned i = lane; i < operand_elements; i += 32) tile[i] = __float2half_rn(0);
    }
}

unsigned operand_grid(size_t capacity) noexcept {
    constexpr unsigned warps = tile_mix_detail::warps_per_block;
    return (capacity + warps - 1)/warps;
}

template<bool Live>
__global__ void tile_cross_products_kernel(TileCrossBanks banks, const uint32_t *offsets,
    const TileCrossPair *pairs, TileMixCount capacity, const TileMixCount *published,
    MixHalfTile *output) {
    constexpr unsigned warps = tile_mix_detail::warps_per_block;
    const uint32_t g = blockIdx.x*warps + threadIdx.x/32;
    TileMixCount count = capacity;
    if constexpr (Live) count = *published;
    if (g >= count.groups || count.groups > capacity.groups || count.pairs > capacity.pairs)
        return;
    sum_tile_cross_products(banks.k.data, banks.q.data, pairs, offsets[g], offsets[g + 1],
                            output[g].data());
}

template<bool Live>
cudaError_t launch_cross(TileCrossBanks banks, TileCrossList list, const TileMixCount *published,
    memory::array_view<MixHalfTile> output, cudaStream_t stream) noexcept {
    const size_t groups = list.offsets.count ? list.offsets.count - 1 : 0;
    const size_t count = Live ? 1 : 0;
    if (groups > UINT32_MAX || list.pairs.count > UINT32_MAX || output.count < groups
        || !valid_span(published, count)
        || (!Live && !groups && list.pairs.count)) return cudaErrorInvalidValue;
    if (!groups) return cudaSuccess;

    const int device = output.where.device_ordinal;
    if (device < 0 || !device_view(output, device) || !device_view(list.offsets, device)
        || !device_view(list.pairs, device) || !device_view(banks.k, device)
        || !device_view(banks.q, device)
        || (!Live && list.pairs.count && (!banks.k.count || !banks.q.count)))
        return cudaErrorInvalidValue;
    const ByteRange writes[] = {bytes(output)};
    const ByteRange reads[] = {bytes(banks.k), bytes(banks.q), bytes(list.offsets), bytes(list.pairs),
        bytes(published, count)};
    if (!disjoint(writes, reads)) return cudaErrorInvalidValue;

    constexpr unsigned warps = tile_mix_detail::warps_per_block;
    const unsigned blocks = (groups + warps - 1)/warps;
    const TileMixCount capacity{0, uint32_t(groups), uint32_t(list.pairs.count)};
    tile_cross_products_kernel<Live><<<blocks, 32*warps, 0, stream>>>(
        banks, list.offsets.data, list.pairs.data, capacity, published, output.data);
    return cudaPeekAtLastError();
}

} // namespace

cudaError_t enqueue_tile_operands(TileOperandSource source, TileOperandList list,
    memory::array_view<MixHalfTile> output, cudaStream_t stream) noexcept {
    const size_t capacity = list.requests.count;
    if (!capacity) return cudaSuccess;
    int device;
    const cudaError_t current = cudaGetDevice(&device);
    if (current != cudaSuccess) return current;
    size_t gradient_count;
    if (!valid_operand_views(source, list, device, true, gradient_count)
        || !device_view(output, device, capacity)) return cudaErrorInvalidValue;
    const ByteRange writes[] = {bytes(output)};
    const ByteRange reads[] = {bytes(source.values), bytes(source.observed), bytes(source.maps),
        bytes(source.row_slots), bytes(list.requests), bytes(list.active_count)};
    if (!disjoint(writes, reads)) return cudaErrorInvalidValue;

    constexpr unsigned threads = 32*tile_mix_detail::warps_per_block;
    tile_operand_kernel<false><<<operand_grid(capacity), threads, 0, stream>>>(
        source, list, output.data, nullptr, nullptr);
    return cudaPeekAtLastError();
}

cudaError_t enqueue_tile_operand_adjoint(TileOperandSource source, TileOperandList list,
    memory::const_array_view<float> tile_gradient, memory::array_view<float> state_gradient,
    cudaStream_t stream) noexcept {
    const size_t capacity = list.requests.count;
    if (!capacity) return cudaSuccess;
    int device;
    const cudaError_t current = cudaGetDevice(&device);
    if (current != cudaSuccess) return current;
    size_t gradient_count, tile_gradient_count;
    if (!valid_operand_views(source, list, device, false, gradient_count)
        || __builtin_mul_overflow(capacity, operand_elements, &tile_gradient_count)
        || !device_view(tile_gradient, device, tile_gradient_count)
        || !device_view(state_gradient, device, gradient_count)) return cudaErrorInvalidValue;
    const ByteRange writes[] = {bytes(state_gradient)};
    const ByteRange reads[] = {bytes(source.observed), bytes(source.maps),
        bytes(source.row_slots), bytes(list.requests), bytes(list.active_count), bytes(tile_gradient)};
    if (!disjoint(writes, reads)) return cudaErrorInvalidValue;

    constexpr unsigned threads = 32*tile_mix_detail::warps_per_block;
    tile_operand_kernel<true><<<operand_grid(capacity), threads, 0, stream>>>(
        source, list, nullptr, tile_gradient.data, state_gradient.data);
    return cudaPeekAtLastError();
}

cudaError_t tile_mix_detail::check_mix_launch(TileMixBanks banks, TileMixList list,
    const TileMixCount *published, bool live, memory::array_view<MixHalfTile> output,
    memory::array_view<MixHalfTile> preactivation, bool save) noexcept {
    const size_t jobs = list.jobs.count;
    const size_t count = live ? 1 : 0;
    if (jobs > UINT32_MAX || output.count < jobs || (save && preactivation.count < jobs)
        || !valid_span(published, count)) return cudaErrorInvalidValue;
    if (!jobs) return cudaSuccess;

    const int device = output.where.device_ordinal;
    if (device < 0 || !device_view(output, device) || !device_view(list.jobs, device)
        || (save && !device_view(preactivation, device)) || !device_view(banks.x, device)
        || !device_view(banks.l, device) || !device_view(banks.r, device)
        || (!live && (!banks.x.count || !banks.l.count || !banks.r.count)))
        return cudaErrorInvalidValue;
    const ByteRange writes[] = {bytes(output), bytes(preactivation.data, save ? preactivation.count : 0)};
    const ByteRange reads[] = {bytes(banks.x), bytes(banks.l), bytes(banks.r), bytes(list.jobs),
        bytes(published, count)};
    return disjoint(writes, reads) ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t enqueue_tile_mix(TileMixBanks banks, TileMixList list,
    memory::array_view<MixHalfTile> output, cudaStream_t stream) noexcept {
    return enqueue_tile_mix(banks, list, output, stream, TileMixIdentity{});
}

cudaError_t enqueue_tile_mix_live(TileMixBanks banks, TileMixList list,
    const TileMixCount *published, memory::array_view<MixHalfTile> output,
    cudaStream_t stream) noexcept {
    return enqueue_tile_mix_live(banks, list, published, output, stream, TileMixIdentity{});
}

cudaError_t enqueue_tile_mix_save(TileMixBanks banks, TileMixList list,
    memory::array_view<MixHalfTile> output, memory::array_view<MixHalfTile> preactivation,
    cudaStream_t stream) noexcept {
    return enqueue_tile_mix_save(banks, list, output, preactivation, stream, TileMixIdentity{});
}

cudaError_t enqueue_tile_mix_save_live(TileMixBanks banks, TileMixList list,
    const TileMixCount *published, memory::array_view<MixHalfTile> output,
    memory::array_view<MixHalfTile> preactivation, cudaStream_t stream) noexcept {
    return enqueue_tile_mix_save_live(banks, list, published, output, preactivation, stream,
                                     TileMixIdentity{});
}

cudaError_t enqueue_tile_cross_products(TileCrossBanks banks, TileCrossList list,
    memory::array_view<MixHalfTile> output, cudaStream_t stream) noexcept {
    return launch_cross<false>(banks, list, nullptr, output, stream);
}

cudaError_t enqueue_tile_cross_products_live(TileCrossBanks banks, TileCrossList list,
    const TileMixCount *published, memory::array_view<MixHalfTile> output,
    cudaStream_t stream) noexcept {
    return launch_cross<true>(banks, list, published, output, stream);
}

} // namespace cellerator::ops::matrix

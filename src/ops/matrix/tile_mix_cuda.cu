#include <Cellerator/ops/matrix/tile_mix_cuda.cuh>
#include "tile_mix_host.hh"

namespace cellerator::ops::matrix {
namespace {

using tile_mix_host::ByteRange;
using tile_mix_host::bytes;
using tile_mix_host::device_view;
using tile_mix_host::disjoint;
using tile_mix_host::valid_span;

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

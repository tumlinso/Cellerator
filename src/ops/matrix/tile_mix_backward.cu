#include <Cellerator/ops/matrix/tile_mix_backward.cuh>
#include "tile_mix_host.hh"

namespace cellerator::ops::matrix {
namespace {

using tile_mix_detail::backward_threads;
using tile_mix_detail::extent;
using tile_mix_detail::values;
using tile_mix_detail::warps_per_block;
using tile_mix_detail::HalfAccumulator;
using tile_mix_detail::FloatAccumulator;
using tile_mix_host::ByteRange;
using tile_mix_host::bytes;
using tile_mix_host::device_view;
using tile_mix_host::disjoint;
using tile_mix_host::valid_span;
namespace wmma = nvcuda::wmma;

bool valid_reverse(TileReverseIndex index, size_t occurrences, size_t slots, int device) noexcept {
    return validate_tile_reverse_index(index, occurrences, slots, device) == cudaSuccess
        && device_view(index.slots, device) && device_view(index.offsets, device)
        && device_view(index.count, device) && device_view(index.keys, device);
}

bool valid_gradient(TileGradientView sink, size_t slots, int device) noexcept {
    if (sink.f16.count) return !sink.f32.count && device_view(sink.f16, device, slots);
    return slots <= SIZE_MAX/values && device_view(sink.f32, device, slots*values, 32);
}

ByteRange gradient_bytes(TileGradientView sink) noexcept {
    return sink.f16.count ? bytes(sink.f16) : bytes(sink.f32);
}

cudaError_t current_volta(int &device) noexcept {
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    cudaDeviceProp props{};
    status = cudaGetDeviceProperties(&props, device);
    if (status != cudaSuccess) return status;
    return props.major == 7 && props.minor == 0 ? cudaSuccess : cudaErrorNotSupported;
}

struct Operands { const __half *left, *right; };

template<class LeftOrder, class RightOrder, class ReadOperands>
__device__ __forceinline__ void sum_slot(TileReverseIndex reverse, TileGradientView sink,
    uint32_t run, const ReadOperands &operands) {
    const uint32_t slot = reverse.slots.data[run];
    const uint32_t begin = reverse.offsets.data[run], end = reverse.offsets.data[run + 1];
    wmma::fragment<wmma::matrix_a, extent, extent, extent, __half, LeftOrder> a;
    wmma::fragment<wmma::matrix_b, extent, extent, extent, __half, RightOrder> b;
    FloatAccumulator c;
    wmma::fill_fragment(c, 0.0f);
    for (uint32_t i = begin; i < end - 1; ++i) {
        const Operands op = operands(uint32_t(reverse.keys.data[i]));
        wmma::load_matrix_sync(a, op.left, extent);
        wmma::load_matrix_sync(b, op.right, extent);
        wmma::mma_sync(c, a, b, c);
    }
    const Operands op = operands(uint32_t(reverse.keys.data[end - 1]));
    wmma::load_matrix_sync(a, op.left, extent);
    wmma::load_matrix_sync(b, op.right, extent);
    if (sink.f16.count) {
        HalfAccumulator d;
        wmma::mma_sync(d, a, b, c);
        wmma::store_matrix_sync(sink.f16.data[slot].data(), d, extent, wmma::mem_row_major);
    } else {
        wmma::mma_sync(c, a, b, c);
        wmma::store_matrix_sync(sink.f32.data + size_t(slot)*values, c, extent, wmma::mem_row_major);
    }
}

template<TileMixRole Role>
__global__ void mixer_slots(TileMixBanks banks, const TileMixJob *jobs, const MixHalfTile *upstream,
    TileReverseIndex reverse, TileGradientView sink, const MixHalfTile *activated,
    const MixHalfTile *handoff) {
    const uint32_t run = blockIdx.x*warps_per_block + threadIdx.x/32;
    if (run >= reverse.slots.count || run >= *reverse.count.data) return;
    const auto operands = [&](uint32_t i) {
        if constexpr (Role == TileMixRole::l) {
            // dL = G * H^T.
            return Operands{upstream[i].data(), activated[i].data()};
        } else if constexpr (Role == TileMixRole::x) {
            // dX = D * R^T.
            return Operands{handoff[i].data(), banks.r.data[jobs[i].r].data()};
        } else {
            // dR = X^T * D.
            return Operands{banks.x.data[jobs[i].x].data(), handoff[i].data()};
        }
    };
    if constexpr (Role == TileMixRole::r) sum_slot<wmma::col_major, wmma::row_major>(reverse, sink, run, operands);
    else sum_slot<wmma::row_major, wmma::col_major>(reverse, sink, run, operands);
}

__device__ __forceinline__ uint32_t group_of(const uint32_t *offsets, uint32_t n, uint32_t pair) {
    // Upper-bound the pair index against group endpoints. Empty groups can
    // share endpoints and must never own the occurrence.
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        const uint32_t m = lo + (hi - lo)/2;
        if (offsets[m + 1] <= pair) lo = m + 1;
        else hi = m;
    }
    return lo;
}

template<bool Live, TileMixRole Role>
__global__ void cross_slots(TileCrossBanks banks, TileCrossList list, const MixHalfTile *upstream,
    TileReverseIndex reverse, TileGradientView sink, const TileMixCount *live) {
    const uint32_t run = blockIdx.x*warps_per_block + threadIdx.x/32;
    const uint32_t groups = Live ? live->groups : uint32_t(list.offsets.count - 1);
    if (!groups || groups >= list.offsets.count || run >= reverse.slots.count || run >= *reverse.count.data) return;
    const auto operands = [&](uint32_t i) {
        const auto *g = upstream[group_of(list.offsets.data, groups, i)].data();
        const TileCrossPair pair = list.pairs.data[i];
        if constexpr (Role == TileMixRole::k) return Operands{banks.q.data[pair.q].data(), g};
        else return Operands{banks.k.data[pair.k].data(), g};
    };
    if constexpr (Role == TileMixRole::k) sum_slot<wmma::row_major, wmma::col_major>(reverse, sink, run, operands);
    else sum_slot<wmma::row_major, wmma::row_major>(reverse, sink, run, operands);
}

unsigned blocks_for(size_t occurrences, size_t bank_slots) noexcept {
    const size_t n = occurrences < bank_slots ? occurrences : bank_slots;
    return unsigned((n + warps_per_block - 1)/warps_per_block);
}

} // namespace

namespace tile_mix_detail {

cudaError_t validate_tile_mix_backward(TileMixBanks banks, TileMixList list,
    memory::const_array_view<MixHalfTile> upstream, memory::const_array_view<MixHalfTile> preactivation,
    TileMixReverseLists reverse, TileMixGradients gradients, TileMixBackwardWorkspace workspace,
    const TileMixCount *live) noexcept {
    const size_t n = list.jobs.count;
    if (n == 0) return cudaSuccess;
    int device = -1;
    const cudaError_t status = current_volta(device);
    if (status != cudaSuccess) return status;
    const size_t count = live ? 1 : 0;
    if (n > INT32_MAX || !valid_span(live, count) || (!live && (!banks.x.count || !banks.l.count || !banks.r.count))
        || !device_view(list.jobs, device)
        || !device_view(banks.x, device) || !device_view(banks.l, device) || !device_view(banks.r, device)
        || !device_view(upstream, device, n)
        || (preactivation.count && !device_view(preactivation, device, n))
        || !device_view(workspace.activated, device, n) || !device_view(workspace.handoff, device, n)
        || !valid_gradient(gradients.x, banks.x.count, device) || !valid_gradient(gradients.l, banks.l.count, device)
        || !valid_gradient(gradients.r, banks.r.count, device)
        || !valid_reverse(reverse.x, n, banks.x.count, device) || !valid_reverse(reverse.l, n, banks.l.count, device)
        || !valid_reverse(reverse.r, n, banks.r.count, device))
        return cudaErrorInvalidValue;

    const ByteRange writes[] = {gradient_bytes(gradients.x), gradient_bytes(gradients.l), gradient_bytes(gradients.r),
        bytes(workspace.activated), bytes(workspace.handoff)};
    const ByteRange reads[] = {bytes(banks.x), bytes(banks.l), bytes(banks.r), bytes(list.jobs),
        bytes(upstream), bytes(preactivation), bytes(live, count),
        bytes(reverse.x.slots), bytes(reverse.x.offsets), bytes(reverse.x.count), bytes(reverse.x.keys),
        bytes(reverse.l.slots), bytes(reverse.l.offsets), bytes(reverse.l.count), bytes(reverse.l.keys),
        bytes(reverse.r.slots), bytes(reverse.r.offsets), bytes(reverse.r.count), bytes(reverse.r.keys)};
    return disjoint(writes, reads) ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t enqueue_tile_mix_adjoint(TileMixBanks banks, TileMixList list,
    const MixHalfTile *upstream, TileMixReverseLists reverse, TileMixGradients gradients,
    TileMixBackwardWorkspace workspace, cudaStream_t stream) noexcept {
    const auto launch = [&]<TileMixRole Role>(size_t slots, TileReverseIndex index, TileGradientView sink) {
        const unsigned blocks = blocks_for(list.jobs.count, slots);
        if (!blocks) return cudaSuccess;
        mixer_slots<Role><<<blocks, backward_threads, 0, stream>>>(banks, list.jobs.data, upstream,
            index, sink, workspace.activated.data, workspace.handoff.data);
        return cudaPeekAtLastError();
    };
    cudaError_t status = launch.template operator()<TileMixRole::x>(banks.x.count, reverse.x, gradients.x);
    if (status != cudaSuccess) return status;
    status = launch.template operator()<TileMixRole::l>(banks.l.count, reverse.l, gradients.l);
    if (status != cudaSuccess) return status;
    return launch.template operator()<TileMixRole::r>(banks.r.count, reverse.r, gradients.r);
}

} // namespace tile_mix_detail

cudaError_t enqueue_tile_mix_backward(TileMixBanks banks, TileMixList list,
    memory::const_array_view<MixHalfTile> upstream, memory::const_array_view<MixHalfTile> preactivation,
    TileMixReverseLists reverse, TileMixGradients gradients, TileMixBackwardWorkspace workspace,
    cudaStream_t stream, const TileMixCount *live) noexcept {
    return enqueue_tile_mix_backward(banks, list, upstream, preactivation, reverse, gradients,
                                     workspace, TileMixIdentity{}, stream, live);
}

cudaError_t enqueue_tile_cross_backward(TileCrossBanks banks, TileCrossList list,
    memory::const_array_view<MixHalfTile> upstream, TileCrossReverseLists reverse,
    TileCrossGradients gradients, cudaStream_t stream, const TileMixCount *live) noexcept {
    if (!list.pairs.count) return cudaSuccess;
    int device = -1;
    const cudaError_t ready = current_volta(device);
    if (ready != cudaSuccess) return ready;
    const size_t n = list.pairs.count, offsets = list.offsets.count, count = live ? 1 : 0;
    if (n > INT32_MAX || offsets < 2 || offsets - 1 > UINT32_MAX || !valid_span(live, count)
        || (!live && (!banks.k.count || !banks.q.count))
        || !device_view(list.offsets, device) || !device_view(list.pairs, device)
        || !device_view(banks.k, device) || !device_view(banks.q, device)
        || !device_view(upstream, device, offsets - 1)
        || !valid_gradient(gradients.k, banks.k.count, device) || !valid_gradient(gradients.q, banks.q.count, device)
        || !valid_reverse(reverse.k, n, banks.k.count, device) || !valid_reverse(reverse.q, n, banks.q.count, device))
        return cudaErrorInvalidValue;

    const ByteRange writes[] = {gradient_bytes(gradients.k), gradient_bytes(gradients.q)};
    const ByteRange reads[] = {bytes(banks.k), bytes(banks.q), bytes(list.offsets), bytes(list.pairs),
        bytes(upstream), bytes(live, count),
        bytes(reverse.k.slots), bytes(reverse.k.offsets), bytes(reverse.k.count), bytes(reverse.k.keys),
        bytes(reverse.q.slots), bytes(reverse.q.offsets), bytes(reverse.q.count), bytes(reverse.q.keys)};
    if (!disjoint(writes, reads)) return cudaErrorInvalidValue;

    const auto launch = [&]<TileMixRole Role>(size_t slots, TileReverseIndex index, TileGradientView sink) {
        const unsigned blocks = blocks_for(n, slots);
        if (!blocks) return cudaSuccess;
        if (live) cross_slots<true, Role><<<blocks, backward_threads, 0, stream>>>(
            banks, list, upstream.data, index, sink, live);
        else cross_slots<false, Role><<<blocks, backward_threads, 0, stream>>>(
            banks, list, upstream.data, index, sink, nullptr);
        return cudaPeekAtLastError();
    };
    const cudaError_t status = launch.template operator()<TileMixRole::k>(banks.k.count, reverse.k, gradients.k);
    if (status != cudaSuccess) return status;
    return launch.template operator()<TileMixRole::q>(banks.q.count, reverse.q, gradients.q);
}

} // namespace cellerator::ops::matrix

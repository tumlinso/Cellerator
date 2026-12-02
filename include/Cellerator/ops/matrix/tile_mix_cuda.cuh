#pragma once

#include <Cellerator/ops/matrix/tile_mix_types.cuh>
#include <cuda_runtime_api.h>

#if defined(__CUDACC__)
#include <mma.h>
#endif

namespace cellerator::ops::matrix {

struct TileMixIdentity {
    CELLERATOR_HOST_DEVICE __half operator()(__half x) const noexcept { return x; }
    CELLERATOR_HOST_DEVICE float derivative(__half) const noexcept { return 1.0f; }
};

// Load the active requests into a caller-owned tile bank in request order.
// Rows may repeat or cross physical tiles. Missing/padding rows, channel
// tails, and out-of-range request coordinates load zero. Indexed maps with
// an out-of-range row span load an all-zero tile. An oversized active count
// writes nothing. The unused bank suffix is untouched. Pass this bank to
// the mixer or cross product. Already contiguous banks can go straight to
// those consumers.
// Views must be on the current device. Reads may alias, writes are disjoint.
// Publish any active count on this stream or before its dependency event.
// Retain the list, source data, and output through their last stream use.
cudaError_t enqueue_tile_operands(TileOperandSource source, TileOperandList list,
    memory::array_view<MixHalfTile> output, cudaStream_t stream) noexcept;

// Add the FP32 tile gradients [request][lane][channel within block] into a
// tight FP32 [cell][canonical row][channel] output. The mask, row tables,
// active requests, and shape must match forward. Primal values are ignored.
// Each active tile gradient must be initialized, with zero for unused inputs.
// The caller initializes state_gradient. Aliases and duplicate rows accumulate.
// Padding, missing rows, malformed requests, and inactive entries add nothing.
// The gradient output is disjoint from all inputs. FP32 atomic summation can
// vary in rounding order between runs.
cudaError_t enqueue_tile_operand_adjoint(TileOperandSource source, TileOperandList list,
    memory::const_array_view<float> tile_gradient, memory::array_view<float> state_gradient,
    cudaStream_t stream) noexcept;

// X can hold one cell's selected features, with one 16-channel embedding per row.
// X*R mixes channels within each feature. L*H mixes features at a fixed channel.
// R can itself be built by summing K^T*Q over the tiles selected for this cell.
// Evidence in another tile can then change how the same feature vector is interpreted.
// Output rows can represent updated features or latent program vectors for a later op.
// The caller supplies those identities and chooses which tiles participate.
//
// All operands and outputs are row-major FP16 16x16 tiles. Each MMA accumulates
// in FP32. U = half(X*R), H = activation(U), and Y = half(L*H). The optional
// save path writes U in job order. Activations are pure, uniform pointwise maps
// from __half to __half. The backward hook also supplies a float derivative(__half).
//
// Fixed lists must be validated before submission. Live counts must come from
// publication of the same resident list and banks. Order publication and the
// operation on the supplied stream or via an event. Read views may overlap.
// Each output view must be disjoint from the inputs and other writable views.
// All views and live counts remain valid and unmodified by other operations
// through stream completion. The stream and nonempty device views belong to
// the current SM70 device. Only the active output prefix is written. Empty
// fixed lists are no-ops. When chaining live operations, the caller routes
// downstream reads to slots the upstream producer has actually written.
cudaError_t enqueue_tile_mix(TileMixBanks banks, TileMixList list,
    memory::array_view<MixHalfTile> output, cudaStream_t stream) noexcept;

cudaError_t enqueue_tile_mix_live(TileMixBanks banks, TileMixList list,
    const TileMixCount *published, memory::array_view<MixHalfTile> output,
    cudaStream_t stream) noexcept;

cudaError_t enqueue_tile_mix_save(TileMixBanks banks, TileMixList list,
    memory::array_view<MixHalfTile> output, memory::array_view<MixHalfTile> preactivation,
    cudaStream_t stream) noexcept;

cudaError_t enqueue_tile_mix_save_live(TileMixBanks banks, TileMixList list,
    const TileMixCount *published, memory::array_view<MixHalfTile> output,
    memory::array_view<MixHalfTile> preactivation, cudaStream_t stream) noexcept;

// Output g sums K^T*Q over pairs [offsets[g], offsets[g+1]) in list order.
// Each row of K contributes an outer product with the corresponding row of Q.
// The packing therefore chooses which feature occurrences condition a shared
// channel map. The group accumulates in FP32 and writes once in FP16. Empty
// groups write zero. The fixed and live lifetime and output rules also apply.
cudaError_t enqueue_tile_cross_products(TileCrossBanks banks, TileCrossList list,
    memory::array_view<MixHalfTile> output, cudaStream_t stream) noexcept;

cudaError_t enqueue_tile_cross_products_live(TileCrossBanks banks, TileCrossList list,
    const TileMixCount *published, memory::array_view<MixHalfTile> output,
    cudaStream_t stream) noexcept;

#if defined(__CUDACC__)
namespace tile_mix_detail {

namespace wmma = nvcuda::wmma;
inline constexpr unsigned extent = MixHalfTile::rows;
inline constexpr unsigned values = extent*extent;
inline constexpr unsigned warps_per_block = 4;
static_assert(extent == 16 && sizeof(MixHalfTile) == values*sizeof(__half));

using HalfAccumulator = wmma::fragment<wmma::accumulator, extent, extent, extent, __half>;
using FloatAccumulator = wmma::fragment<wmma::accumulator, extent, extent, extent, float>;
template<class Order = wmma::row_major>
using LeftTile = wmma::fragment<wmma::matrix_a, extent, extent, extent, __half, Order>;
using RightTile = wmma::fragment<wmma::matrix_b, extent, extent, extent, __half, wmma::row_major>;

__device__ __forceinline__ void preactivate_tile(const __half *x, const __half *r,
                                                HalfAccumulator &u) {
    LeftTile<> a;
    RightTile b;
    FloatAccumulator zero;
    wmma::fill_fragment(zero, 0.0f);
    wmma::load_matrix_sync(a, x, extent);
    wmma::load_matrix_sync(b, r, extent);
    wmma::mma_sync(u, a, b, zero);
}

template<bool Save, class Activation>
__device__ __forceinline__ void mix(const __half *x, const __half *l, const __half *r,
    __half *output, __half *scratch, __half *preactivation, const Activation &activation) {
    HalfAccumulator h;
    preactivate_tile(x, r, h);
    if constexpr (Save) wmma::store_matrix_sync(preactivation, h, extent, wmma::mem_row_major);
    if constexpr (!__is_same(Activation, TileMixIdentity)) {
#pragma unroll
        for (int i = 0; i < h.num_elements; ++i) h.x[i] = activation(h.x[i]);
    }
    wmma::store_matrix_sync(scratch, h, extent, wmma::mem_row_major);
    __syncwarp();

    LeftTile<> a;
    RightTile b;
    FloatAccumulator zero;
    wmma::fill_fragment(zero, 0.0f);
    wmma::load_matrix_sync(a, l, extent);
    wmma::load_matrix_sync(b, scratch, extent);
    wmma::mma_sync(h, a, b, zero);
    wmma::store_matrix_sync(output, h, extent, wmma::mem_row_major);
}

} // namespace tile_mix_detail

// All 32 lanes call together with matching arguments. Each pointer is 32-byte
// aligned. scratch is a disjoint 512-byte shared slice private to this warp.
// Order reuse of that slice and accesses to output with a caller warp barrier.
template<class Activation = TileMixIdentity>
__device__ __forceinline__ void mix_tile(const __half *x, const __half *l, const __half *r,
    __half *output, __half *scratch, const Activation &activation = {}) {
    tile_mix_detail::mix<false>(x, l, r, output, scratch, nullptr, activation);
}

template<class Activation = TileMixIdentity>
__device__ __forceinline__ void mix_tile_save(const __half *x, const __half *l, const __half *r,
    __half *output, __half *scratch, __half *preactivation, const Activation &activation = {}) {
    tile_mix_detail::mix<true>(x, l, r, output, scratch, preactivation, activation);
}

// Sum the ordered K^T*Q products over [begin, end), with one contribution per
// pair occurrence. The final MMA produces FP16 after FP32 accumulation. An
// empty range writes zero. Supply begin <= end and valid bank slots for every pair.
// All 32 lanes call together with matching arguments.
// output is 32-byte aligned and disjoint from the input banks and metadata.
// Order any same-kernel access to the result with a caller warp barrier.
__device__ __forceinline__ void sum_tile_cross_products(const MixHalfTile *k,
    const MixHalfTile *q, const TileCrossPair *pairs, uint32_t begin, uint32_t end,
    __half *output) {
    using namespace tile_mix_detail;
    HalfAccumulator d;
    if (begin == end) wmma::fill_fragment(d, __float2half_rn(0.0f));
    else {
        LeftTile<wmma::col_major> a;
        RightTile b;
        FloatAccumulator c;
        wmma::fill_fragment(c, 0.0f);
        // Loading K column-major reads its transpose from the same row-major bytes.
        for (uint32_t i = begin; i < end - 1; ++i) {
            const TileCrossPair pair = pairs[i];
            wmma::load_matrix_sync(a, k[pair.k].data(), extent);
            wmma::load_matrix_sync(b, q[pair.q].data(), extent);
            wmma::mma_sync(c, a, b, c);
        }
        const TileCrossPair pair = pairs[end - 1];
        wmma::load_matrix_sync(a, k[pair.k].data(), extent);
        wmma::load_matrix_sync(b, q[pair.q].data(), extent);
        wmma::mma_sync(d, a, b, c);
    }
    wmma::store_matrix_sync(output, d, extent, wmma::mem_row_major);
}

namespace tile_mix_detail {

cudaError_t check_mix_launch(TileMixBanks banks, TileMixList list,
    const TileMixCount *published, bool live, memory::array_view<MixHalfTile> output,
    memory::array_view<MixHalfTile> preactivation, bool save) noexcept;

template<bool Live, bool Save, class Activation>
__global__ void tile_mix_kernel(TileMixBanks banks, const TileMixJob *jobs, uint32_t capacity,
    const TileMixCount *published, MixHalfTile *output, MixHalfTile *preactivation,
    Activation activation) {
    const unsigned warp = threadIdx.x/32;
    const uint32_t j = blockIdx.x*warps_per_block + warp;
    uint32_t count = capacity;
    if constexpr (Live) count = published->jobs;
    if (j >= count || count > capacity) return;

    __shared__ __align__(32) __half scratch[warps_per_block][values];
    const TileMixJob job = jobs[j];
    const auto *x = banks.x.data[job.x].data();
    const auto *l = banks.l.data[job.l].data();
    const auto *r = banks.r.data[job.r].data();
    if constexpr (Save)
        mix_tile_save(x, l, r, output[j].data(), scratch[warp], preactivation[j].data(), activation);
    else mix_tile(x, l, r, output[j].data(), scratch[warp], activation);
}

template<bool Live, bool Save, class Activation>
cudaError_t launch_mix(TileMixBanks banks, TileMixList list, const TileMixCount *published,
    memory::array_view<MixHalfTile> output, memory::array_view<MixHalfTile> preactivation,
    cudaStream_t stream, Activation activation) noexcept {
    static_assert(__is_trivially_copyable(Activation));
    const cudaError_t status = check_mix_launch(banks, list, published, Live, output,
                                                preactivation, Save);
    if (status != cudaSuccess || !list.jobs.count) return status;
    const uint32_t capacity = uint32_t(list.jobs.count);
    const unsigned blocks = (size_t(capacity) + warps_per_block - 1)/warps_per_block;
    tile_mix_kernel<Live, Save><<<blocks, 32*warps_per_block, 0, stream>>>(
        banks, list.jobs.data, capacity, published, output.data, preactivation.data, activation);
    return cudaPeekAtLastError();
}

} // namespace tile_mix_detail

// A custom activation is passed to the kernel by value and specialized inline.
template<class Activation>
cudaError_t enqueue_tile_mix(TileMixBanks banks, TileMixList list,
    memory::array_view<MixHalfTile> output, cudaStream_t stream, Activation activation) noexcept {
    return tile_mix_detail::launch_mix<false, false>(banks, list, nullptr, output, {}, stream,
                                                     activation);
}

template<class Activation>
cudaError_t enqueue_tile_mix_live(TileMixBanks banks, TileMixList list,
    const TileMixCount *published, memory::array_view<MixHalfTile> output,
    cudaStream_t stream, Activation activation) noexcept {
    return tile_mix_detail::launch_mix<true, false>(banks, list, published, output, {}, stream,
                                                    activation);
}

template<class Activation>
cudaError_t enqueue_tile_mix_save(TileMixBanks banks, TileMixList list,
    memory::array_view<MixHalfTile> output, memory::array_view<MixHalfTile> preactivation,
    cudaStream_t stream, Activation activation) noexcept {
    return tile_mix_detail::launch_mix<false, true>(banks, list, nullptr, output, preactivation,
                                                    stream, activation);
}

template<class Activation>
cudaError_t enqueue_tile_mix_save_live(TileMixBanks banks, TileMixList list,
    const TileMixCount *published, memory::array_view<MixHalfTile> output,
    memory::array_view<MixHalfTile> preactivation, cudaStream_t stream, Activation activation) noexcept {
    return tile_mix_detail::launch_mix<true, true>(banks, list, published, output, preactivation,
                                                   stream, activation);
}
#endif

} // namespace cellerator::ops::matrix

#pragma once

namespace cellerator::ops::matrix::tile_mix_detail {

inline constexpr unsigned backward_threads = warps_per_block*32;

cudaError_t validate_tile_mix_backward(TileMixBanks banks, TileMixList list,
    memory::const_array_view<MixHalfTile> upstream, memory::const_array_view<MixHalfTile> preactivation,
    TileMixReverseLists reverse, TileMixGradients gradients, TileMixBackwardWorkspace workspace,
    const TileMixCount *live) noexcept;

cudaError_t enqueue_tile_mix_adjoint(TileMixBanks banks, TileMixList list,
    const MixHalfTile *upstream, TileMixReverseLists reverse, TileMixGradients gradients,
    TileMixBackwardWorkspace workspace, cudaStream_t stream) noexcept;

template<bool Live, bool Save, class Activation>
__global__ void prepare_mixer_adjoint(TileMixBanks banks, TileMixList list,
    const MixHalfTile *upstream, const MixHalfTile *preactivation, MixHalfTile *activated,
    MixHalfTile *handoff, Activation phi, const TileMixCount *live) {
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint32_t i = blockIdx.x*warps_per_block + warp;
    const uint32_t count = Live ? live->jobs : uint32_t(list.jobs.count);
    if (count > list.jobs.count || i >= count) return;

    const TileMixJob job = list.jobs.data[i];
    if (job.x >= banks.x.count || job.l >= banks.l.count || job.r >= banks.r.count) return;

    const __half *u = nullptr;
    if constexpr (Save) {
        u = preactivation[i].data();
    } else {
        __shared__ __align__(32) __half shared_u[warps_per_block][values];
        HalfAccumulator z;
        preactivate_tile(banks.x.data[job.x].data(), banks.r.data[job.r].data(), z);
        wmma::store_matrix_sync(shared_u[warp], z, extent, wmma::mem_row_major);
        __syncwarp();
        u = shared_u[warp];
    }

    LeftTile<wmma::col_major> l;
    RightTile g;
    FloatAccumulator zero;
    wmma::fill_fragment(zero, 0.0f);
    wmma::load_matrix_sync(l, banks.l.data[job.l].data(), extent);
    wmma::load_matrix_sync(g, upstream[i].data(), extent);
    if constexpr (__is_same(Activation, TileMixIdentity)) {
        HalfAccumulator d;
        wmma::mma_sync(d, l, g, zero);
        wmma::store_matrix_sync(handoff[i].data(), d, extent, wmma::mem_row_major);
        for (unsigned j = lane; j < values; j += 32) activated[i].data()[j] = u[j];
    } else {
        FloatAccumulator d;
        __shared__ __align__(32) float shared_d[warps_per_block][values];
        wmma::mma_sync(d, l, g, zero);
        wmma::store_matrix_sync(shared_d[warp], d, extent, wmma::mem_row_major);
        __syncwarp();
        for (unsigned j = lane; j < values; j += 32) {
            activated[i].data()[j] = phi(u[j]);
            handoff[i].data()[j] = __float2half_rn(shared_d[warp][j]*phi.derivative(u[j]));
        }
    }
}

} // namespace cellerator::ops::matrix::tile_mix_detail

namespace cellerator::ops::matrix {

// The forward activation must expose float derivative(__half) const in device
// code. It is evaluated at the half preactivation that forward consumed.
template<class Activation>
cudaError_t enqueue_tile_mix_backward(TileMixBanks banks, TileMixList list,
    memory::const_array_view<MixHalfTile> upstream, memory::const_array_view<MixHalfTile> preactivation,
    TileMixReverseLists reverse, TileMixGradients gradients, TileMixBackwardWorkspace workspace,
    Activation activation, cudaStream_t stream, const TileMixCount *live = nullptr) noexcept {
    using namespace tile_mix_detail;
    static_assert(__is_trivially_copyable(Activation));
    const cudaError_t valid = validate_tile_mix_backward(banks, list, upstream, preactivation,
        reverse, gradients, workspace, live);
    if (valid != cudaSuccess || list.jobs.count == 0) return valid;

    const unsigned blocks = unsigned((list.jobs.count + warps_per_block - 1) / warps_per_block);
    const auto launch = [&]<bool Live, bool Save>() {
        prepare_mixer_adjoint<Live, Save><<<blocks, backward_threads, 0, stream>>>(
            banks, list, upstream.data, preactivation.data, workspace.activated.data,
            workspace.handoff.data, activation, live);
    };
    if (live) {
        if (preactivation.count) launch.template operator()<true, true>();
        else launch.template operator()<true, false>();
    } else if (preactivation.count) {
        launch.template operator()<false, true>();
    } else {
        launch.template operator()<false, false>();
    }
    const cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) return status;
    return enqueue_tile_mix_adjoint(banks, list, upstream.data, reverse, gradients, workspace, stream);
}

} // namespace cellerator::ops::matrix

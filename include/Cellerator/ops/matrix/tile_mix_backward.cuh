#pragma once

#include <Cellerator/ops/matrix/tile_mix_cuda.cuh>
#include <Cellerator/ops/matrix/tile_mix_worklist.cuh>

namespace cellerator::ops::matrix {

// Set one view per role. FP32 storage is contiguous [slot][row][column]
// and the view counts float elements. Each view covers its whole primal bank.
struct TileGradientView {
    memory::array_view<MixHalfTile> f16;
    memory::array_view<float> f32;
};

struct TileMixGradients { TileGradientView x, l, r; };
struct TileCrossGradients { TileGradientView k, q; };
struct TileMixReverseLists { TileReverseIndex x, l, r; };
struct TileCrossReverseLists { TileReverseIndex k, q; };

struct TileMixBackwardWorkspace {
    memory::array_view<MixHalfTile> activated;
    memory::array_view<MixHalfTile> handoff;
};

// Upstream gradients are half tiles in job or group order. Supply the exact
// validated list, reverse indices, operand values, and activation used for
// forward. Live counts and operand banks stay stable through completion.
// Each gradient role overwrites touched slots after its full FP32 reduction.
// Untouched slots keep their contents. Output views and workspace are disjoint
// from one another and all reads. Immutable primal bank views may share bytes.
// When roles share parameters, the owner combines their separate gradients.
// Workspace arrays cover the mixer job capacity. An empty preactivation view
// recomputes U = half(X*R). A supplied view contains saved U in job order.
// Forward's half rounding uses an identity straight-through derivative. The
// mixer rounds D = (L^T*G) * phi'(U) to half before computing dX and dR.
cudaError_t enqueue_tile_mix_backward(TileMixBanks banks, TileMixList list,
    memory::const_array_view<MixHalfTile> upstream, memory::const_array_view<MixHalfTile> preactivation,
    TileMixReverseLists reverse, TileMixGradients gradients, TileMixBackwardWorkspace workspace,
    cudaStream_t stream, const TileMixCount *live = nullptr) noexcept;

// Same stream and gradient ownership contract as the mixer. Each pair in a
// group contributes Q*G^T to dK and K*G to dQ for the group's upstream G.
cudaError_t enqueue_tile_cross_backward(TileCrossBanks banks, TileCrossList list,
    memory::const_array_view<MixHalfTile> upstream, TileCrossReverseLists reverse,
    TileCrossGradients gradients, cudaStream_t stream, const TileMixCount *live = nullptr) noexcept;

} // namespace cellerator::ops::matrix

#if defined(__CUDACC__)
#include <Cellerator/ops/matrix/tile_mix/backward.cuh>
#endif

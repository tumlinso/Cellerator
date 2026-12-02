#pragma once

#include <Cellerator/ops/matrix/tile_mix_types.cuh>
#include <Cellerator/ops/routing/tile_router.hh>
#include <cuda_runtime_api.h>

namespace cellerator::ops::routing {

struct TileRouteCudaInput {
    uint32_t cell_count, channel_count;
    memory::const_array_view<TileMembers> members;
    memory::const_array_view<TileMenu> menus;
    uint32_t gene_count;
    memory::const_array_view<__half> features;
    memory::const_array_view<uint8_t> observed;
    uint32_t seed_count;
    size_t seed_stride;
    memory::const_array_view<uint32_t> seeds;
};

struct TileRoutePreparedRows {
    memory::const_array_view<tensor::TileOperandRows> maps;
    memory::const_array_view<uint32_t> row_slots;
};

struct TileRouteCudaExperts {
    memory::const_array_view<matrix::MixHalfTile> left, right;
};

struct TileRouteCudaStorage {
    memory::array_view<uint32_t> visited;
    memory::array_view<TileRouteCounts> counts;
    memory::array_view<TileCandidate> candidates;
    memory::array_view<matrix::MixHalfTile> states;
};

// Evaluate each cell's bounded destination menus from only its opened tiles.
// Model members and menus have equal counts and use matching logical tile IDs.
// Input features are contiguous [cell][gene][channel] with 1..16 channels.
// The optional byte mask is contiguous [cell][gene] and applies to all
// occurrences of a gene. Pad missing rows, masked rows, and unused channels
// with zero. Supply distinct seeds in visit order. A zero seed stride shares
// the same seed list across cells. Otherwise the stride is at least seed_count.
//
// Experts with both views empty score the gathered tile directly. Supplying
// both views (one FP16 tile per logical ID) scores the result of L*(X*R),
// using the existing mixer. The rank-one gate readout accumulates in FP32.
// Nominate only finite scores strictly above min_gain, using the maximum for
// repeated destinations. Equal scores favor the lower destination ID.
//
// Provide counts[cell_count] and visited/candidates[cell_count][budget]. The
// optional states[cell_count][budget] stores the FP16 values used for scoring
// in visit order and can be used as a tile bank. The valid visited/state prefix
// per cell is counts[cell].opened. Score outgoing menus only when the budget
// leaves room to open another tile. A zero-seed batch writes zero counts only.
// Malformed seed IDs or duplicate seeds also yield zero counts for that cell.
//
// Supply a prepared model with valid members, menu extents, and destinations.
// Malformed membership slots contribute zero, malformed menus are skipped,
// and out-of-range destinations cannot be visited. All used views belong to
// the current device. Writable ranges are disjoint from all reads and other
// writes. Keep storage, contents, and the stream valid through completion.
cudaError_t enqueue_tile_routes(TileRouteCudaInput input, TileRouteCudaExperts experts,
    uint32_t budget, float min_gain, TileRouteCudaStorage storage, cudaStream_t stream) noexcept;

// Prepared layouts supply one relocatable map per logical tile and leave
// input.members empty. Validate host-readable maps and row slots with
// tensor::validate_tile_maps before publishing the arrays to the device.
// An implicit full-width aligned operand can be borrowed by the mixer when
// the observation mask is absent. Indexed maps always retain their lane order.
// A malformed map span yields an all-padding operand. The maps and slots
// reside on the current device and remain immutable through stream completion.
// Other inputs and outputs follow the contract above.
cudaError_t enqueue_tile_routes(TileRouteCudaInput input, TileRoutePreparedRows prepared,
    TileRouteCudaExperts experts, uint32_t budget, float min_gain,
    TileRouteCudaStorage storage, cudaStream_t stream) noexcept;

} // namespace cellerator::ops::routing

#pragma once

#include <Cellerator/ops/matrix/tile_mix_types.cuh>
#include <cuda_runtime_api.h>

namespace cellerator::ops::matrix {

// Validate host-accessible lists before uploading them for fixed execution.
// Only the counts in the banks are used. Cross offsets include a zero origin
// and a terminator at pairs.count. An empty list may omit the zero origin.
cudaError_t validate_tile_mix_list(TileMixBanks banks, TileMixList list) noexcept;
cudaError_t validate_tile_cross_list(TileCrossBanks banks, TileCrossList list) noexcept;

enum class TileWorklistStatus : uint32_t { valid, invalid_device_worklist };

// Check the active prefix of a device-produced list on the caller's stream.
// Use the published record for a live launch. Invalid data writes a zero record
// and invalid_device_worklist to status[0]. Unused count fields are zero on success.
// The candidate has one device record. It, the list, published[0], and status[0]
// occupy disjoint storage on the current device. Order the producer, publication,
// and consumers by stream or events, retaining both counts and list through use.
// A producer that enforces the same slot, prefix and offset bounds by construction
// can supply its completed record directly to a live consumer on that dependency.
cudaError_t publish_tile_mix_count(TileMixBanks banks, TileMixList list,
    const TileMixCount *candidate, memory::array_view<TileMixCount> published,
    memory::array_view<uint32_t> status, cudaStream_t stream) noexcept;
cudaError_t publish_tile_cross_count(TileCrossBanks banks, TileCrossList list,
    const TileMixCount *candidate, memory::array_view<TileMixCount> published,
    memory::array_view<uint32_t> status, cudaStream_t stream) noexcept;

enum class TileMixRole : uint8_t { x, l, r, k, q };

// The first *count entries name touched bank slots in ascending order.
// offsets[i:i+1] indexes keys for slot i. The high 32 bits identify the slot.
// The low 32 bits are the exact forward job or pair ordinal, in forward order.
// Repeated references occupy distinct ordinals. Empty indices write offsets[0]=0.
struct TileReverseIndex {
    memory::array_view<uint32_t> slots, offsets, count;
    memory::array_view<uint64_t> keys;
};

// For an occurrence capacity E and bank size B, provide E keys, min(E,B) slots,
// min(E,B)+1 offsets, and one count. Workspace sizing includes sort and scan
// storage. The maximum supported E is INT_MAX. A zero capacity needs no scratch.
cudaError_t tile_reverse_workspace_bytes(size_t occurrences, size_t *bytes) noexcept;
cudaError_t validate_tile_reverse_index(TileReverseIndex index, size_t occurrences,
    size_t bank_slots, int device) noexcept;

// Prepare one reverse index from the exact forward list, using supplied device
// storage. A null live count uses the fixed extents. Otherwise use the validated
// published device record and provision scratch for list capacity. The builders
// assume the forward list was validated and its counts and membership agree.
// Scratch is 256-byte aligned. Views, count, and scratch occupy disjoint ranges.
// Queue scratch reuse on the same stream or order it by an event. Keep the
// index and matching forward metadata alive and immutable through backward.
// Reuse the index across value updates while the active counts, membership,
// and occurrence order stay fixed. Rebuild it when any of those change.
cudaError_t prepare_tile_mix_reverse(TileMixBanks banks, TileMixList list,
    TileMixRole role, const TileMixCount *live, TileReverseIndex index,
    memory::array_view<unsigned char> scratch, cudaStream_t stream) noexcept;
cudaError_t prepare_tile_cross_reverse(TileCrossBanks banks, TileCrossList list,
    TileMixRole role, const TileMixCount *live, TileReverseIndex index,
    memory::array_view<unsigned char> scratch, cudaStream_t stream) noexcept;

} // namespace cellerator::ops::matrix

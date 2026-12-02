#pragma once

#include <Cellerator/tensor/tile_access.hh>
#include <cuda_fp16.h>

#if defined(__CUDACC__)
namespace cellerator::tensor {

// All 32 lanes call with the same validated state, map, block, and disjoint
// destination. lane is the caller's warp lane. A pair of lanes reads one row
// in adjacent 16-byte chunks. Callers order the destination's next use.
// The Indexed specialization requires a non-null ordered row array.
template<bool Indexed = false>
__device__ __forceinline__ void tile_load_operand_warp(TileStateView<__half> state,
    TileRowMap map, unsigned block, __half *dst, unsigned lane) noexcept {
    constexpr unsigned lanes = 32, chunk_values = tile_width/2;
    constexpr size_t chunk_bytes = chunk_values*sizeof(__half);
    static_assert(sizeof(uint4) == chunk_bytes);
    if (state.row_count && state.row_stride%chunk_values == 0
        && tile_block_channels(state.channel_count, block) == tile_width) {
        const __half *block_values = state.values + block*state.block_stride;
        if ((uintptr_t(block_values) | uintptr_t(dst))%chunk_bytes == 0) {
            uint32_t row = no_tile_row;
            if (lane%2 == 0) row = tile_live_row<__half, Indexed>(state, map, lane/2);
            row = __shfl_sync(0xffffffffu, row, lane - lane%2);
            uint4 chunk{};
            if (row != no_tile_row) {
                const void *source = block_values + row*state.row_stride + lane%2*chunk_values;
                __builtin_memcpy(&chunk, __builtin_assume_aligned(source, chunk_bytes), chunk_bytes);
            }
            void *destination = dst + lane*chunk_values;
            __builtin_memcpy(__builtin_assume_aligned(destination, chunk_bytes), &chunk, chunk_bytes);
            return;
        }
    }
    tile_load_operand<__half, Indexed>(state, map, block, dst, lane, lanes);
}

} // namespace cellerator::tensor
#endif

#pragma once

#include <Cellerator/memory/tiled/Tile.hh>
#include <Cellerator/memory/view.hh>
#include <cuda_fp16.h>
#include <stddef.h>
#include <stdint.h>

namespace cellerator::ops::matrix {

// A physical row is one feature occurrence, and its columns are embedding channels.
// The same feature can occupy rows in several tiles. The caller's packing map
// owns those identities and any scatter from occurrence rows back to features.
using MixHalfTile = memory::Tile<__half>;
static_assert(sizeof(MixHalfTile) == 512);

// Bank slots may repeat within or across jobs. The output slot is the job ordinal.
// Backward sums contributions for each repeated physical bank slot.
struct TileMixJob { uint32_t x, l, r; };
struct TileCrossPair { uint32_t k, q; };

// Device metadata uses indices so a layout can be rebound to another batch.
// A row offset addresses sixteen uint32_t entries (UINT32_MAX pads a lane).
// UINT32_MAX as the offset selects rows first_row + lane instead.
struct TileOperandRows { uint32_t row_offset, first_row; };
struct TileOperandRequest { uint32_t cell, map, channel_block; };

// Strides count half elements. A channel block has up to sixteen channels
// at unit stride. Values may be row-major or channel-block-major within a
// cell. An optional [cell][row] byte mask gates every occurrence of a row.
struct TileOperandSource {
    memory::const_array_view<__half> values;
    memory::const_array_view<uint8_t> observed;
    memory::const_array_view<TileOperandRows> maps;
    memory::const_array_view<uint32_t> row_slots;
    uint32_t cell_count, row_count, channel_count;
    size_t cell_stride, row_stride, block_stride;
};

struct TileOperandList {
    memory::const_array_view<TileOperandRequest> requests;
    // Omit for a fixed list. Otherwise this one device value publishes an
    // active prefix within requests.count.
    memory::const_array_view<uint32_t> active_count;
};

// A producer publishes the active prefix on the consumer stream or before its event.
// Keep the lists, counts and bank storage alive until their last consumer completes.
struct TileMixCount { uint32_t jobs, groups, pairs; };

struct TileMixBanks { memory::const_array_view<MixHalfTile> x, l, r; };
struct TileCrossBanks { memory::const_array_view<MixHalfTile> k, q; };
struct TileMixList { memory::const_array_view<TileMixJob> jobs; };

// Group g owns pairs [offsets[g], offsets[g+1]). Equal endpoints select an empty sum.
// Offsets start at zero and end at the active pair count. With zero groups and
// zero pairs the caller may omit the offset array entirely.
struct TileCrossList {
    memory::const_array_view<uint32_t> offsets;
    memory::const_array_view<TileCrossPair> pairs;
};

} // namespace cellerator::ops::matrix

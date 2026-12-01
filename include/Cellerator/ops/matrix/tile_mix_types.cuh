#pragma once

#include <Cellerator/memory/tiled/Tile.hh>
#include <Cellerator/memory/view.hh>
#include <cuda_fp16.h>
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

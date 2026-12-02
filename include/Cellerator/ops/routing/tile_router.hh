#pragma once

#include <Cellerator/tensor/tile_access.hh>
#include <stddef.h>
#include <stdint.h>

namespace cellerator::ops::routing {

inline constexpr uint32_t tile_route_width = tensor::tile_width;
inline constexpr uint32_t no_tile_gene = tensor::no_tile_row;

// A source pays for these sixteen feature occurrences together. A canonical
// gene can occur in several sources. A no_tile_gene row is padding.
struct TileMembers { uint32_t gene[tile_route_width]; };

// z = row^T H channel, score = bias + linear*z + absolute*abs(z), in FP32.
// H is the current source's feature-by-channel state. An edge predicts the
// value of opening its destination without reading that destination's features.
// For example, take the difference of two rows in one channel and score its
// magnitude. Two genes with no individual routing signal can then tell this
// cell to open a gateway whose own expert will nominate the useful next tile.
struct TileGate {
    float row[tile_route_width], channel[tile_route_width];
    float bias, linear, absolute;
};
struct TileEdge { uint32_t destination; TileGate gate; };
struct TileMenu { uint32_t count; TileEdge edges[tile_route_width]; };
struct TileModel {
    const TileMembers *members;
    const TileMenu *menus;
    uint32_t tile_count, gene_count;
};

enum class TileRouteStatus : uint8_t { ok, invalid, capacity, read_failed };
struct TileCandidate { uint32_t tile; float gain; };
struct TileRouteCounts { uint32_t opened; uint64_t scored; };

// Read a 16x16 state for this cell, after applying the supplied membership
// and any source expert. observed_rows counts available feature occurrences
// before the expert. A measured zero can be observed. For masked prediction
// the reader must hide the canonical target in every occurrence and input.
struct TileStateReader {
    void *context;
    bool (*read)(void *, uint32_t cell, uint32_t tile, const TileMembers &,
                 float *state, uint32_t *observed_rows);
};
struct TileGeneReader {
    void *context;
    bool (*read)(void *, uint32_t cell, uint32_t gene, float *channels, bool *observed);
};

// A TileStateReader adapter for canonical feature embeddings. Pass the address
// of a TileGeneReader for context. Missing and padding rows are zero-filled.
bool gather_tile_route_state(void *context, uint32_t cell, uint32_t tile,
    const TileMembers &, float *state, uint32_t *observed_rows) noexcept;

float tile_gate_score(const TileGate &, const float *state) noexcept;

// Validate all membership IDs, destination IDs, menu extents and weights once
// per model revision. The model and reader used within a traversal are frozen.
TileRouteStatus validate_tile_model(TileModel) noexcept;

// Open distinct seeds in order, then the highest-gain unopened destination.
// Repeated nominations use their maximum. Equal scores prefer a smaller tile
// ID. Only finite scores strictly above min_gain can open a tile. Every visit
// reads one state. Its outgoing scores are needed only while budget remains.
// No catalogue-sized scratch or clearing is needed. Supply budget slots for
// frontier and visited, disjoint from each other, seeds, counts and all inputs.
// On a reader or reached-model error, counts covers completed visits only.
TileRouteStatus route_tile_cell(TileModel model, uint32_t cell, TileStateReader reader,
    const uint32_t *seeds, uint32_t seed_count, uint32_t budget, float min_gain,
    TileCandidate *frontier, size_t frontier_capacity, uint32_t *visited,
    size_t visited_capacity, TileRouteCounts *counts) noexcept;

// Replay one proposed packing and its outgoing gates together while every
// other tile still comes from the frozen model. The ordinary inference path
// above binds the original arrays directly. Neither path copies a catalogue.
struct TileRouteOverride { uint32_t tile; const TileMembers *members; const TileMenu *menu; };
TileRouteStatus route_tile_cell(TileModel model, TileRouteOverride trial, uint32_t cell,
    TileStateReader reader, const uint32_t *seeds, uint32_t seed_count, uint32_t budget,
    float min_gain, TileCandidate *frontier, size_t frontier_capacity, uint32_t *visited,
    size_t visited_capacity, TileRouteCounts *counts) noexcept;

} // namespace cellerator::ops::routing

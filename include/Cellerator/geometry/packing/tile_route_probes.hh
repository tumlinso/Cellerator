#pragma once

#include <Cellerator/ops/routing/tile_router.hh>
#include <stddef.h>
#include <stdint.h>

namespace cellerator::geometry::packing {

enum class TileProbeBaseline : uint8_t { stop, continue_route, force };

struct TileProbeCase {
    uint32_t cell;
    const uint32_t* prefix;
    uint32_t prefix_count;
    uint32_t alternate = UINT32_MAX;
};

struct TileProbeOptions {
    uint32_t budget;
    float min_gain;
    TileProbeBaseline baseline;
    double tile_cost = 0;
    double score_cost = 0;
};

// Evaluate the supervised loss using exactly the returned visit sequence.
// False denotes a missing target. The readout and tile-state reader must
// replay the same frozen model and cell inputs independently for each branch.
struct TileProbeReadout {
    void* context;
    bool (*loss)(void*, uint32_t cell, const uint32_t* visited, uint32_t opened,
                 double* loss);
};

struct TileProbeWorkspace {
    uint32_t* forced;
    size_t forced_capacity;
    uint32_t* visited;
    size_t visited_capacity;
    ops::routing::TileCandidate* frontier;
    size_t frontier_capacity;
};

// Optional second panel for a learner whose zero is stopping at the prefix.
struct TileProbeStopPanel {
    float* gain = nullptr;
    uint8_t* known = nullptr;
    size_t capacity = 0;
};

// Rows follow cases and columns follow the supplied distinct destination IDs.
// Each branch visits the same prefix in order, forces its candidate next,
// then continues the normal router up to the common cap. The baseline can
// stop after the prefix, continue unforced, or force the case's alternate.
// The prefix is fixed by intervention. Its openings and menu scores are
// common work, even when a forced replay can skip those scores. Charge only
// new openings and menu scores evaluated from those newly opened tiles.
// Explicit stop can spend less of the common budget. Gain is the decrease
// in loss minus the increase in this continuation cost.
//
// The optional stop panel measures the same candidate runs against explicit
// stop, even when the main panel uses another baseline. Use the stop panel
// when zero means stopping, as in fit_predictive_tile. Each panel has its
// own known flags. Missing losses, exhausted cases and destinations already
// in the prefix have known=0 in that panel.
// Supply budget entries each for forced, visited, and frontier. The single
// capacity for each panel covers its gain and known. Scratch and outputs occupy
// disjoint storage from each other and all inputs. Consume a panel after an
// ok result. Use a consistent canonical-feature mask across all branches.
ops::routing::TileRouteStatus measure_tile_route_gains(
    ops::routing::TileModel model, ops::routing::TileStateReader reader,
    const TileProbeCase* cases, size_t case_count,
    const uint32_t* destinations, size_t destination_count, TileProbeOptions options,
    TileProbeReadout readout, TileProbeWorkspace workspace,
    float* gain, uint8_t* known, size_t panel_capacity,
    TileProbeStopPanel stop = {}) noexcept;

// The immutable admissible index contains increasing distinct IDs in
// [0,tile_count). The caller includes the current source, open tiles and its
// menu in excluded. Examine up to proposal_count supplied proposals in order,
// then draw from the index with the supplied seed. Skip duplicates, excluded
// IDs and ineligible proposals. A dense exclusion set can return fewer than
// random_limit IDs within draw_budget draws. The output needs capacity for
// proposal_limit + random_limit distinct entries and must be disjoint.
ops::routing::TileRouteStatus explore_tile_destinations(
    uint32_t tile_count, const uint32_t* admissible, size_t admissible_count,
    const uint32_t* proposals, size_t proposal_count,
    const uint32_t* excluded, size_t excluded_count, uint64_t seed,
    size_t proposal_limit, size_t random_limit, size_t draw_budget,
    uint32_t* output, size_t output_capacity, size_t* count) noexcept;

} // namespace cellerator::geometry::packing

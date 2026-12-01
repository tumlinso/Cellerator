#pragma once

#include <Cellerator/geometry/packing/predictive_tiles.hh>
#include <Cellerator/geometry/packing/tile_route_probes.hh>

namespace cellerator::geometry::packing {

struct TileReplayCase {
    uint32_t cell;
    const uint32_t *seeds;
    uint32_t seed_count;
};

struct TileReplayOptions {
    uint32_t budget;
    double tile_cost = 0;
    double score_cost = 0;
};

struct TileReplayWorkspace {
    ops::routing::TileCandidate *frontier;
    size_t frontier_capacity;
    uint32_t *visited;
    size_t visited_capacity;
};

struct TileReplayMetrics {
    double mean_loss, mean_opened, mean_scored, mean_source_observed_rows;
    size_t source_visits;
};

struct TileReplayResult {
    TileReplayMetrics incumbent, trial;
    size_t compared, missing;
    double occurrence_cost, improvement;
    bool accepted;
};

// Replay the intact incumbent and the model with this source's membership
// and menu replaced. Both use each cell's ordinary seeds, the same budget,
// and fit.options.threshold. Seeds never force a candidate action. The
// reader must replay each branch from the same input, including the same
// canonical target mask. A missing target must be missing for both branches.
// Known targets require a loss even when a branch opens no useful tile.
//
// Cases have ascending unique cell IDs and exclude fit.fit.cells. They may
// reuse the surrogate selection split. Keep another split for reporting
// generalization. Means use only known pairs. Source occupancy uses the
// subset of known pairs where that branch actually opened the source.
//
// Accept a trial that reaches the source, meets the occupancy floor and
// improves mean task loss plus actual opened-tile and edge-score cost by
// more than the incremental copy cost and fit.options.min_improvement.
// Supply budget entries each for frontier and visited. Scratch may be
// overwritten and must be disjoint from all inputs and results. Install the
// fitted membership and menu together only after acceptance. Result is
// replaced only on success. Without known pairs the result abstains.
ops::routing::TileRouteStatus qualify_tile_packing(const TilePackingFit &fit,
    const TileFitResult &trial, const TileReplayCase *cases, size_t case_count,
    TileReplayOptions options, TileProbeReadout readout, TileReplayWorkspace workspace,
    TileReplayResult &result) noexcept;

} // namespace cellerator::geometry::packing

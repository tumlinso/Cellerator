#pragma once

#include <Cellerator/ops/routing/tile_router.hh>
#include <stddef.h>
#include <stdint.h>

namespace cellerator::geometry::packing {

// Each row describes a cell whose continuation reached the source tile.
// Gain is the change in task utility minus work cost, measured relative to
// choosing no local destination. Stop-relative probes provide this estimate
// in isolation. Rows and columns are shared by all layout trials.
struct TileFitSamples {
    const uint32_t *cells;
    const float *gain;
    size_t count;
    const uint8_t *known = nullptr;
};

struct TileRowChange { uint32_t row, gene; };
struct TileMembershipEdit { uint32_t count; TileRowChange rows[2]; };

struct TileFitOptions {
    uint32_t fanout = ops::routing::tile_route_width;
    float threshold = 0;
    float min_observed_rows = 0;
    float occurrence_cost = 0;
    float min_improvement = 0;
    uint32_t max_gene_occurrences = 0;
    bool fixed_utility = false;
};

struct TilePackingFit {
    ops::routing::TileModel model;
    uint32_t source;
    ops::routing::TileStateReader reader;
    const uint32_t *destinations;
    uint32_t destination_count;
    TileFitSamples fit, selection;
    const TileMembershipEdit *edits;
    uint32_t edit_count;
    const uint32_t *gene_occurrences;
    TileFitOptions options;
};

struct TileFitWorkspaceSize { size_t values, indices, gates; };
struct TileFitWorkspace {
    float *values;
    size_t value_count;
    uint32_t *indices;
    size_t index_count;
    ops::routing::TileGate *gates;
    size_t gate_count;
};

struct TileFitResult {
    ops::routing::TileMembers members;
    ops::routing::TileMenu menu;
    double incumbent_gain, selected_gain;
    double incumbent_objective, selected_objective;
    size_t fit_cells, selection_cells;
    float selected_observed_rows;
    bool changed;
};

ops::routing::TileRouteStatus tile_fit_workspace_size(const TilePackingFit &fit,
    TileFitWorkspaceSize &size) noexcept;

// Each split has ascending unique cell IDs. The splits are disjoint. Gains and
// optional known flags are [sample][destination], row major. A zero known flag
// excludes that cell from all alternatives so candidates share the same trials.
// Supply at least one complete case per split. Include the incumbent menu's
// destinations in the candidate panel. The destination scores compete with a
// stop action when none strictly exceeds threshold. A dynamic gate tries a
// single row, a sum, or a contrast in each channel, with fitted signed and
// absolute terms. A fixed-utility trial fits just a bias. With zero edits only
// the menu and its gates can change.
//
// An edit replaces one or two distinct rows of the incumbent, with no_tile_gene
// for padding. A gene occupies at most one row within a tile. The same gene can
// occupy a row in several tiles. When either overlap option is set, supply one
// current occurrence total per canonical gene, including the source. A zero
// max_gene_occurrences leaves overlap uncapped. occurrence_cost prices the net
// change in extra copies per cell. min_observed_rows specifies a mean count of
// occupied, observed rows (0 through 16) on the complete selection cases.
//
// State readers must be deterministic for a frozen input and report the count
// of observed rows. For masked supervision the reader applies one canonical
// mask across all occurrences. The probes supply matched utility estimates for
// their frozen context. The result is replaced only on success. A surrogate
// improvement must exceed min_improvement. Use qualify_tile_packing to test its
// complete policy before installing the membership and menu together. Scratch
// may be overwritten and must be disjoint from all input and result storage.
ops::routing::TileRouteStatus fit_predictive_tile(const TilePackingFit &fit,
    TileFitWorkspace workspace, TileFitResult &result) noexcept;

} // namespace cellerator::geometry::packing

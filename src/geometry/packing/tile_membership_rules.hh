#pragma once

#include <Cellerator/geometry/packing/predictive_tiles.hh>

namespace cellerator::geometry::packing::tile_membership {

inline bool valid_members(const ops::routing::TileMembers &members, uint32_t gene_count) noexcept {
    using namespace ops::routing;
    for (uint32_t i = 0; i < tile_route_width; ++i) {
        const uint32_t gene = members.gene[i];
        if (gene == no_tile_gene) continue;
        if (gene >= gene_count) return false;
        for (uint32_t j = 0; j < i; ++j) if (members.gene[j] == gene) return false;
    }
    return true;
}

inline bool valid_menu(const ops::routing::TileMenu &menu, uint32_t source, uint32_t tile_count,
                       uint32_t fanout) noexcept {
    using ops::routing::tile_route_width;
    if (menu.count > fanout || menu.count > tile_route_width) return false;
    for (uint32_t i = 0; i < menu.count; ++i) {
        const auto &edge = menu.edges[i];
        if (edge.destination >= tile_count || edge.destination == source) return false;
        for (uint32_t j = 0; j < i; ++j)
            if (menu.edges[j].destination == edge.destination) return false;
        const auto &g = edge.gate;
        if (!__builtin_isfinite(g.bias) || !__builtin_isfinite(g.linear)
            || !__builtin_isfinite(g.absolute)) return false;
        for (uint32_t row = 0; row < tile_route_width; ++row)
            if (!__builtin_isfinite(g.row[row]) || !__builtin_isfinite(g.channel[row])) return false;
    }
    return true;
}

inline bool needs_occurrences(const TileFitOptions &options) noexcept {
    return options.max_gene_occurrences || options.occurrence_cost != 0;
}

inline bool valid_occurrences(const TilePackingFit &fit, const ops::routing::TileMembers &base) noexcept {
    using ops::routing::no_tile_gene;
    if (!needs_occurrences(fit.options)) return true;
    if (!fit.gene_occurrences) return false;
    for (uint32_t g : base.gene)
        if (g != no_tile_gene && !fit.gene_occurrences[g]) return false;
    return true;
}

inline bool copy_cost(const TilePackingFit &fit, const ops::routing::TileMembers &base,
                      const ops::routing::TileMembers &trial, double &cost) noexcept {
    using ops::routing::no_tile_gene;
    cost = 0;
    if (!needs_occurrences(fit.options)) return true;
    int copies = 0;
    for (uint32_t g : trial.gene) {
        if (g == no_tile_gene) continue;
        bool present = false;
        for (uint32_t old : base.gene) present |= old == g;
        if (present) continue;
        const uint32_t n = fit.gene_occurrences[g], cap = fit.options.max_gene_occurrences;
        if (n == UINT32_MAX || (cap && n >= cap)) return false;
        copies += n != 0;
    }
    for (uint32_t old : base.gene) {
        if (old == no_tile_gene || fit.gene_occurrences[old] <= 1) continue;
        bool present = false;
        for (uint32_t g : trial.gene) present |= g == old;
        copies -= !present;
    }
    cost = double(copies)*fit.options.occurrence_cost;
    return true;
}

} // namespace cellerator::geometry::packing::tile_membership

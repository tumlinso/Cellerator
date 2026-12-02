#include <Cellerator/ops/routing/tile_router.hh>

namespace cellerator::ops::routing {
namespace {

bool contains(const uint32_t *ids, uint32_t n, uint32_t id) noexcept {
    for (uint32_t i = 0; i < n; ++i) if (ids[i] == id) return true;
    return false;
}

bool valid_members(const TileMembers &members, uint32_t genes) noexcept {
    return tensor::validate_tile_rows({members.gene, 0}, genes);
}

bool valid_gate(const TileGate &g) noexcept {
    if (!__builtin_isfinite(g.bias) || !__builtin_isfinite(g.linear)
        || !__builtin_isfinite(g.absolute)) return false;
    for (unsigned i = 0; i < tile_route_width; ++i)
        if (!__builtin_isfinite(g.row[i]) || !__builtin_isfinite(g.channel[i])) return false;
    return true;
}

bool better(TileCandidate a, TileCandidate b) noexcept {
    return a.gain > b.gain || (a.gain == b.gain && a.tile < b.tile);
}

// Keep at most the remaining visit budget. A discarded nomination can become
// competitive later only through a higher score, which inserts it again.
void nominate(TileCandidate *queue, uint32_t &n, uint32_t limit, TileCandidate offer) noexcept {
    if (n == limit && !better(offer, queue[n - 1])) return;
    uint32_t i = 0;
    while (i < n && queue[i].tile != offer.tile) ++i;
    if (i < n) {
        if (offer.gain <= queue[i].gain) return;
    } else if (n < limit) ++n;
    else --i;
    while (i && better(offer, queue[i - 1])) {
        queue[i] = queue[i - 1];
        --i;
    }
    queue[i] = offer;
}

} // namespace

bool gather_tile_route_state(void *context, uint32_t cell, uint32_t, const TileMembers &members,
    float *state, uint32_t *observed_rows) noexcept {
    auto *genes = static_cast<TileGeneReader *>(context);
    if (!state || !observed_rows || !genes || !genes->read) return false;
    const tensor::TileRowMap rows{members.gene, 0};
    uint32_t count = 0;
    for (unsigned r = 0; r < tile_route_width; ++r) {
        const uint32_t gene = tensor::tile_row_slot(rows, r, no_tile_gene);
        float *row = state + r*tile_route_width;
        bool observed = false;
        if (gene != no_tile_gene && !genes->read(genes->context, cell, gene, row, &observed))
            return false;
        if (observed) ++count;
        else for (unsigned c = 0; c < tile_route_width; ++c) row[c] = 0;
    }
    *observed_rows = count;
    return true;
}

float tile_gate_score(const TileGate &g, const float *state) noexcept {
    float rows[tile_route_width];
    for (unsigned r = 0; r < tile_route_width; ++r) {
        float dot = 0;
        for (unsigned c = 0; c < tile_route_width; ++c)
            dot += state[r*tile_route_width + c]*g.channel[c];
        rows[r] = g.row[r]*dot;
    }
    // This reduction order also fits sixteen cooperating CUDA lanes per edge.
    for (unsigned stride = tile_route_width/2; stride; stride /= 2)
        for (unsigned r = 0; r < stride; ++r) rows[r] += rows[r + stride];
    const float z = rows[0];
    return g.bias + g.linear*z + g.absolute*__builtin_fabsf(z);
}

TileRouteStatus validate_tile_model(TileModel model) noexcept {
    if (model.tile_count && (!model.members || !model.menus)) return TileRouteStatus::invalid;
    for (uint32_t t = 0; t < model.tile_count; ++t) {
        const TileMenu &menu = model.menus[t];
        if (!valid_members(model.members[t], model.gene_count) || menu.count > tile_route_width)
            return TileRouteStatus::invalid;
        for (uint32_t j = 0; j < menu.count; ++j)
            if (menu.edges[j].destination >= model.tile_count || !valid_gate(menu.edges[j].gate))
                return TileRouteStatus::invalid;
    }
    return TileRouteStatus::ok;
}

namespace {

template<bool trial_enabled>
TileRouteStatus route(TileModel model, TileRouteOverride trial, uint32_t cell, TileStateReader reader,
    const uint32_t *seeds, uint32_t seed_count, uint32_t budget, float min_gain,
    TileCandidate *frontier, size_t frontier_capacity, uint32_t *visited,
    size_t visited_capacity, TileRouteCounts *counts) noexcept {
    if (!counts) return TileRouteStatus::invalid;
    *counts = {};
    if constexpr (trial_enabled)
        if (trial.tile >= model.tile_count || !trial.members || !trial.menu) return TileRouteStatus::invalid;
    if (seed_count > budget || !__builtin_isfinite(min_gain)) return TileRouteStatus::invalid;
    if (!seed_count) return TileRouteStatus::ok;
    if (frontier_capacity < budget || visited_capacity < budget) return TileRouteStatus::capacity;
    if (!seeds || !visited || !frontier || !reader.read || !model.menus || !model.members)
        return TileRouteStatus::invalid;
    for (uint32_t i = 0; i < seed_count; ++i)
        if (seeds[i] >= model.tile_count || contains(seeds, i, seeds[i])) return TileRouteStatus::invalid;

    uint32_t n = 0;
    for (uint32_t i = 0; i < budget && (i < seed_count || n); ++i) {
        uint32_t t;
        if (i < seed_count) t = seeds[i];
        else {
            t = frontier[0].tile;
            for (uint32_t j = 1; j < n; ++j) frontier[j - 1] = frontier[j];
            --n;
        }
        const TileMembers *member_rows = model.members + t;
        const TileMenu *outgoing = model.menus + t;
        if constexpr (trial_enabled) {
            if (t == trial.tile) {
                member_rows = trial.members;
                outgoing = trial.menu;
            }
        }
        const TileMembers &members = *member_rows;
        if (!valid_members(members, model.gene_count)) return TileRouteStatus::invalid;
        const uint32_t opened = i + 1;
        const uint32_t remaining = budget - (seed_count > opened ? seed_count : opened);
        const TileMenu &menu = *outgoing;
        if (remaining) {
            if (menu.count > tile_route_width) return TileRouteStatus::invalid;
            for (uint32_t j = 0; j < menu.count; ++j)
                if (menu.edges[j].destination >= model.tile_count) return TileRouteStatus::invalid;
        }
        float state[tile_route_width*tile_route_width];
        uint32_t observed = 0;
        if (!reader.read(reader.context, cell, t, members, state, &observed) || observed > tile_route_width)
            return TileRouteStatus::read_failed;
        visited[i] = t;
        ++counts->opened;
        if (!remaining) continue;
        if (n > remaining) n = remaining;
        const uint32_t nonseed_count = opened > seed_count ? opened - seed_count : 0;
        for (uint32_t j = 0; j < menu.count; ++j) {
            const TileEdge &edge = menu.edges[j];
            const float gain = tile_gate_score(edge.gate, state);
            if (__builtin_isfinite(gain) && gain > min_gain
                && !contains(seeds, seed_count, edge.destination)
                && !contains(visited + seed_count, nonseed_count, edge.destination))
                nominate(frontier, n, remaining, {edge.destination, gain});
        }
        counts->scored += menu.count;
    }
    return TileRouteStatus::ok;
}

} // namespace

TileRouteStatus route_tile_cell(TileModel model, uint32_t cell, TileStateReader reader,
    const uint32_t *seeds, uint32_t seed_count, uint32_t budget, float min_gain,
    TileCandidate *frontier, size_t frontier_capacity, uint32_t *visited,
    size_t visited_capacity, TileRouteCounts *counts) noexcept {
    return route<false>(model, {}, cell, reader, seeds, seed_count, budget, min_gain,
        frontier, frontier_capacity, visited, visited_capacity, counts);
}

TileRouteStatus route_tile_cell(TileModel model, TileRouteOverride trial, uint32_t cell,
    TileStateReader reader, const uint32_t *seeds, uint32_t seed_count, uint32_t budget,
    float min_gain, TileCandidate *frontier, size_t frontier_capacity, uint32_t *visited,
    size_t visited_capacity, TileRouteCounts *counts) noexcept {
    return route<true>(model, trial, cell, reader, seeds, seed_count, budget, min_gain,
        frontier, frontier_capacity, visited, visited_capacity, counts);
}

} // namespace cellerator::ops::routing

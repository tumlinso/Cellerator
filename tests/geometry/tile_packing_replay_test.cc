#include <Cellerator/geometry/packing/tile_packing_replay.hh>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

namespace packing = cellerator::geometry::packing;
namespace route = cellerator::ops::routing;
constexpr uint32_t source = 0, b = 1, c = 2, d = 3, budget = 3;
constexpr uint32_t width = route::tile_route_width;

void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

struct Fixture {
    double only_c = 0.75;
    uint32_t missing_cell = UINT32_MAX;
    bool hide_gene_1 = false, control_dependent_missing = false;
};

bool read_state(void *raw, uint32_t, uint32_t, const route::TileMembers &members, float *state,
                uint32_t *observed) {
    const auto &fixture = *static_cast<const Fixture *>(raw);
    *observed = 0;
    for (uint32_t r = 0; r < width; ++r) {
        const uint32_t gene = members.gene[r];
        const bool visible = gene != route::no_tile_gene && !(fixture.hide_gene_1 && gene == 1);
        *observed += visible;
        for (uint32_t k = 0; k < width; ++k) state[r*width + k] = visible && !k ? float(gene) : 0;
    }
    return true;
}

bool loss(void *raw, uint32_t cell, const uint32_t *visited, uint32_t n, double *value) {
    const auto &fixture = *static_cast<const Fixture *>(raw);
    if (cell == fixture.missing_cell) return false;
    bool has_b = false, has_c = false;
    for (uint32_t i = 0; i < n; ++i) {
        has_b |= visited[i] == b;
        has_c |= visited[i] == c;
    }
    if (has_c && fixture.control_dependent_missing) return false;
    *value = has_b && has_c ? 0 : has_b ? 0.25 : has_c ? fixture.only_c : 1;
    return true;
}

route::TileMenu gate_to(uint32_t tile) {
    route::TileMenu menu{};
    menu.count = 1;
    menu.edges[0].destination = tile;
    menu.edges[0].gate.bias = 1;
    return menu;
}

} // namespace

int main() try {
    route::TileMembers members[4];
    for (auto &m : members) for (uint32_t &g : m.gene) g = route::no_tile_gene;
    members[source].gene[0] = 0;
    members[c].gene[0] = 1;
    route::TileMenu menus[4]{};
    menus[source] = gate_to(b);
    Fixture fixture;
    const route::TileModel model{members, menus, 4, 2};
    const route::TileStateReader reader{&fixture, read_state};
    const packing::TileProbeReadout readout{&fixture, loss};
    route::TileCandidate frontier[budget];
    uint32_t forced[budget], visited[budget];
    const packing::TileProbeWorkspace probe_work{forced, budget, visited, budget, frontier, budget};
    const packing::TileReplayWorkspace replay_work{frontier, budget, visited, budget};
    const uint32_t seeds[]{source}, destinations[]{b, c}, train[]{0, 1}, selection[]{2, 3};
    const packing::TileProbeCase probes[]{{0, seeds, 1}, {1, seeds, 1}, {2, seeds, 1}, {3, seeds, 1}};
    const packing::TileReplayCase cases[]{{2, seeds, 1}, {3, seeds, 1}};

    // Forcing C into the prefix leaves A's nomination of B in the frontier.
    // A policy that replaces A's sole edge with C loses that continuation.
    float gain[8], stop[8];
    uint8_t known[8], stop_known[8];
    require(packing::measure_tile_route_gains(model, reader, probes, 4, destinations, 2,
        {budget, 0, packing::TileProbeBaseline::continue_route}, readout, probe_work,
        gain, known, 8, {stop, stop_known, 8}) == route::TileRouteStatus::ok, "paired probes");
    for (unsigned i = 0; i < 8; i += 2) {
        require(known[i] && known[i + 1] && stop_known[i] && stop_known[i + 1], "complete probe pair");
        require(gain[i] == 0 && gain[i + 1] == 0.25f, "forced C keeps B");
        require(stop[i] == 0.75f && stop[i + 1] == 1, "stop-relative pair");
    }

    const uint32_t copies[]{1, 1};
    packing::TilePackingFit fit{model, source, reader, destinations, 2,
        {train, stop, 2, stop_known}, {selection, stop + 4, 2, stop_known + 4},
        nullptr, 0, copies, {.fanout = 1}};
    packing::TileFitWorkspaceSize size{};
    require(packing::tile_fit_workspace_size(fit, size) == route::TileRouteStatus::ok, "fit sizing");
    std::vector<float> values(size.values);
    std::vector<uint32_t> indices(size.indices);
    std::vector<route::TileGate> gates(size.gates);
    packing::TileFitResult proposal{};
    require(packing::fit_predictive_tile(fit,
        {values.data(), size.values, indices.data(), size.indices, gates.data(), size.gates},
        proposal) == route::TileRouteStatus::ok && proposal.changed
        && proposal.menu.edges[0].destination == c, "surrogate proposes C");

    packing::TileReplayResult measured{};
    auto replay = [&](packing::TileReplayOptions options = {budget}) {
        return packing::qualify_tile_packing(fit, proposal, cases, 2, options, readout, replay_work,
                                            measured);
    };
    require(replay() == route::TileRouteStatus::ok && !measured.accepted
        && measured.improvement == -0.5, "installed C-only policy is worse");
    require(measured.compared == 2 && !measured.missing
        && measured.incumbent.mean_loss == 0.25 && measured.trial.mean_loss == 0.75
        && measured.incumbent.mean_opened == 2 && measured.trial.mean_opened == 2,
        "replay uses complete ordinary routes");
    require(menus[source].edges[0].destination == b, "original model still supplies incumbent");

    // Install an actual useful completion through C and test whole-route costs.
    fixture.only_c = 0.125;
    menus[c] = gate_to(d);
    proposal.members.gene[0] = 1;
    constexpr packing::TileReplayOptions charged{budget, 0.03125, 0.03125};
    require(replay(charged) == route::TileRouteStatus::ok && measured.accepted
        && measured.improvement == 0.0625, "positive loss improvement after routing costs");
    require(measured.incumbent.mean_scored == 1 && measured.trial.mean_scored == 2
        && measured.trial.mean_opened == 3, "score and visit costs count actual work");

    fit.options.occurrence_cost = 0.0625f;
    require(replay(charged) == route::TileRouteStatus::ok && !measured.accepted
        && measured.improvement == 0 && measured.occurrence_cost == 0.0625,
        "replica cost enforces strict improvement");
    fit.options.occurrence_cost = 0;
    fit.options.max_gene_occurrences = 1;
    require(replay(charged) == route::TileRouteStatus::invalid
        && measured.occurrence_cost == 0.0625, "copy cap preserves result on failure");
    fit.options.max_gene_occurrences = 2;

    fixture.hide_gene_1 = true;
    fit.options.min_observed_rows = 1;
    require(replay(charged) == route::TileRouteStatus::ok && !measured.accepted
        && measured.trial.mean_source_observed_rows == 0 && measured.incumbent.mean_source_observed_rows == 1,
        "trial observed-row floor uses the actual trial layout");
    fixture.hide_gene_1 = false;
    fixture.missing_cell = 3;
    require(replay(charged) == route::TileRouteStatus::ok && measured.accepted
        && measured.compared == 1 && measured.missing == 1 && measured.trial.source_visits == 1,
        "paired missing target exclusion");
    fixture.control_dependent_missing = true;
    require(replay(charged) == route::TileRouteStatus::invalid && measured.accepted,
        "branch-dependent target availability fails");
    fixture.control_dependent_missing = false;

    const packing::TileReplayCase leaked{train[0], seeds, 1};
    require(packing::qualify_tile_packing(fit, proposal, &leaked, 1, charged, readout, replay_work,
        measured) == route::TileRouteStatus::invalid && measured.accepted, "reject replay with training ID");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "tile packing replay: %s\n", e.what());
    return 1;
}

#include <Cellerator/geometry/packing/tile_packing_replay.hh>
#include "tile_membership_rules.hh"

namespace cellerator::geometry::packing {
namespace {

using namespace ops::routing;
using namespace tile_membership;

bool valid_cases(const TileReplayCase *cases, size_t count, TileFitSamples train,
                 uint32_t budget) noexcept {
    if (!cases || !count || (train.count && !train.cells)) return false;
    for (size_t i = 1; i < train.count; ++i)
        if (train.cells[i - 1] >= train.cells[i]) return false;
    size_t j = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto &c = cases[i];
        if ((i && cases[i - 1].cell >= c.cell) || c.seed_count > budget
            || (c.seed_count && !c.seeds)) return false;
        while (j < train.count && train.cells[j] < c.cell) ++j;
        if (j < train.count && train.cells[j] == c.cell) return false;
    }
    return true;
}

struct SourceRead {
    TileStateReader reader;
    uint32_t source, observed = 0;
    bool reached = false;
};

bool read_source(void *context, uint32_t cell, uint32_t tile, const TileMembers &members,
                 float *state, uint32_t *observed) noexcept {
    auto &r = *static_cast<SourceRead *>(context);
    if (!r.reader.read(r.reader.context, cell, tile, members, state, observed)) return false;
    if (tile == r.source) {
        uint32_t assigned = 0;
        for (uint32_t g : members.gene) assigned += g != no_tile_gene;
        if (*observed > assigned) return false;
        r.observed = *observed;
        r.reached = true;
    }
    return true;
}

struct Branch {
    TileRouteCounts counts;
    double loss;
    uint32_t source_observed_rows;
    bool reached_source, known;
};

TileRouteStatus replay(const TilePackingFit &fit, const TileRouteOverride *change,
    const TileReplayCase &c, uint32_t budget, TileProbeReadout readout, TileReplayWorkspace work,
    Branch &branch) noexcept {
    SourceRead capture{fit.reader, fit.source};
    const TileStateReader reader{&capture, read_source};
    const float threshold = fit.options.threshold;
    branch = {};
    const auto status = change ? route_tile_cell(fit.model, *change, c.cell, reader, c.seeds,
        c.seed_count, budget, threshold, work.frontier, work.frontier_capacity, work.visited,
        work.visited_capacity, &branch.counts) : route_tile_cell(fit.model, c.cell, reader, c.seeds,
        c.seed_count, budget, threshold, work.frontier, work.frontier_capacity, work.visited,
        work.visited_capacity, &branch.counts);
    if (status != TileRouteStatus::ok) return status;
    branch.reached_source = capture.reached;
    branch.source_observed_rows = capture.observed;
    branch.known = readout.loss(readout.context, c.cell, work.visited, branch.counts.opened,
                                &branch.loss);
    return !branch.known || __builtin_isfinite(branch.loss) ? TileRouteStatus::ok : TileRouteStatus::invalid;
}

void add(TileReplayMetrics &m, const Branch &branch) noexcept {
    m.mean_loss += branch.loss;
    m.mean_opened += branch.counts.opened;
    m.mean_scored += double(branch.counts.scored);
    m.mean_source_observed_rows += branch.source_observed_rows;
    m.source_visits += branch.reached_source;
}

void normalize(TileReplayMetrics &m, double compared) noexcept {
    m.mean_loss /= compared;
    m.mean_opened /= compared;
    m.mean_scored /= compared;
    if (m.source_visits) m.mean_source_observed_rows /= double(m.source_visits);
}

} // namespace

ops::routing::TileRouteStatus qualify_tile_packing(const TilePackingFit &fit,
    const TileFitResult &trial, const TileReplayCase *cases, size_t case_count,
    TileReplayOptions options, TileProbeReadout readout, TileReplayWorkspace work,
    TileReplayResult &result) noexcept {
    const auto &model = fit.model;
    const auto &policy = fit.options;
    if (!model.members || !model.menus || fit.source >= model.tile_count || !fit.reader.read
        || !readout.loss || !__builtin_isfinite(policy.threshold) || policy.fanout > tile_route_width
        || !(policy.min_observed_rows >= 0 && policy.min_observed_rows <= tile_route_width)
        || !__builtin_isfinite(policy.occurrence_cost) || policy.occurrence_cost < 0
        || !__builtin_isfinite(policy.min_improvement) || policy.min_improvement < 0
        || !__builtin_isfinite(options.tile_cost) || options.tile_cost < 0
        || !__builtin_isfinite(options.score_cost) || options.score_cost < 0
        || !valid_cases(cases, case_count, fit.fit, options.budget)) return TileRouteStatus::invalid;
    if (work.frontier_capacity < options.budget || work.visited_capacity < options.budget)
        return TileRouteStatus::capacity;
    if (options.budget && (!work.frontier || !work.visited)) return TileRouteStatus::invalid;

    const auto &base = model.members[fit.source];
    TileReplayResult measured{};
    if (!valid_members(base, model.gene_count) || !valid_members(trial.members, model.gene_count)
        || !valid_menu(model.menus[fit.source], fit.source, model.tile_count, policy.fanout)
        || !valid_menu(trial.menu, fit.source, model.tile_count, policy.fanout)
        || !valid_occurrences(fit, base) || !copy_cost(fit, base, trial.members, measured.occurrence_cost))
        return TileRouteStatus::invalid;

    const TileRouteOverride change{fit.source, &trial.members, &trial.menu};
    double improvement = 0;
    for (size_t i = 0; i < case_count; ++i) {
        Branch a, b;
        auto status = replay(fit, nullptr, cases[i], options.budget, readout, work, a);
        if (status != TileRouteStatus::ok) return status;
        status = replay(fit, &change, cases[i], options.budget, readout, work, b);
        if (status != TileRouteStatus::ok) return status;
        if (a.known != b.known) return TileRouteStatus::invalid;
        if (!a.known) { ++measured.missing; continue; }

        add(measured.incumbent, a);
        add(measured.trial, b);
        ++measured.compared;
        improvement += a.loss - b.loss
            + options.tile_cost*(double(a.counts.opened) - double(b.counts.opened))
            + options.score_cost*(double(a.counts.scored) - double(b.counts.scored));
    }
    if (measured.compared) {
        const double n = double(measured.compared);
        normalize(measured.incumbent, n);
        normalize(measured.trial, n);
        measured.improvement = improvement/n - measured.occurrence_cost;
        if (!__builtin_isfinite(measured.improvement) || !__builtin_isfinite(measured.incumbent.mean_loss)
            || !__builtin_isfinite(measured.trial.mean_loss)) return TileRouteStatus::invalid;
        measured.accepted = measured.trial.source_visits
            && measured.trial.mean_source_observed_rows >= policy.min_observed_rows
            && measured.improvement > policy.min_improvement;
    }
    result = measured;
    return TileRouteStatus::ok;
}

} // namespace cellerator::geometry::packing

#include <Cellerator/geometry/packing/predictive_tiles.hh>
#include <Cellerator/geometry/packing/tile_member_proposals.hh>
#include <Cellerator/geometry/packing/tile_packing_replay.hh>
#include <Cellerator/geometry/packing/tile_route_probes.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

namespace packing = cellerator::geometry::packing;
namespace route = cellerator::ops::routing;

constexpr uint32_t source = 0, gateway = 19, signal = 74, direct = 105, inert = 123;
constexpr uint32_t target = 0, gene_a = 1, gene_b = 2, strong_proxy = 3, weak_proxy = 4;
constexpr uint32_t first_nuisance = 8, gene_count = 32, tile_count = 128;
constexpr uint32_t width = route::tile_route_width, split_size = 64, budget = 3, fanout = 2;
constexpr uint32_t shortlist_begin = split_size, replay_begin = 2*split_size, holdout_begin = 3*split_size;
constexpr float threshold = 0.01f;
constexpr double tile_cost = 1.0/256;
constexpr uint32_t missing = UINT32_MAX;
constexpr std::array<uint32_t, 1> seeds{source};

void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

bool near(double a, double b) { return std::abs(a - b) < 1e-6; }

struct Model {
    std::vector<route::TileMembers> members;
    std::vector<route::TileMenu> menus;

    Model() : members(tile_count), menus(tile_count) {
        for (auto &tile : members) std::ranges::fill(tile.gene, route::no_tile_gene);
        // The nuisance and routing genes all have identical nonzero support.
        // The supplied layout keeps the initial order with nuisance genes first.
        for (uint32_t r = 0; r + 1 < width; ++r) members[source].gene[r] = first_nuisance + r;
        members[source].gene[width - 1] = target;
        members[gateway].gene[0] = gene_a;
        members[gateway].gene[1] = target;
        members[signal].gene[0] = strong_proxy;
        members[signal].gene[1] = target;
        members[direct].gene[0] = weak_proxy;
        members[direct].gene[1] = target;
        members[inert].gene[0] = first_nuisance;
        menus[source].count = 1;
        menus[source].edges[0].destination = direct;
        menus[source].edges[0].gate.bias = 0.09f;
        menus[gateway].count = 1;
        menus[gateway].edges[0].destination = signal;
        menus[gateway].edges[0].gate.bias = 1;
    }

    route::TileModel view() const { return {members.data(), menus.data(), tile_count, gene_count}; }
};

struct Cell {
    std::array<float, gene_count> normalized{};
    bool discordant = false;

    double loss(double prediction) const {
        const double error = normalized[target] - prediction;
        return error*error;
    }
};

struct Visit {
    uint32_t tile;
    uint32_t observed;
    float value;
};

struct Fixture {
    std::array<Cell, 4*split_size> cells;
    std::array<Visit, budget> visits;
    uint32_t current_cell = missing, visit_count = 0;
    uint32_t read_limit = replay_begin, missing_supervision = missing;
    uint32_t masked_occurrences = 0;

    Fixture() {
        for (uint32_t i = 0; i < cells.size(); ++i) {
            // Each split covers all combinations of six independent binary factors.
            // Permute their order and change nuisance amplitudes across splits.
            const uint32_t split = i/split_size, bits = (37*(i%split_size) + 11*split)%split_size;
            auto &cell = cells[i];
            const bool a = bits & 1, b = bits & 2;
            cell.discordant = a != b;
            const float outcome = bits & 4 ? 0.5f : -0.5f;
            const float strong_noise = bits & 16 ? 0.03125f : -0.03125f;
            const float weak_noise = bits & 32 ? 0.125f : -0.125f;
            cell.normalized[target] = 0.5f + outcome;
            cell.normalized[gene_a] = a ? 0.75f : 0.25f;
            cell.normalized[gene_b] = b ? 0.75f : 0.25f;
            // These are separate noisy readings of the simulated outcome, with
            // the signal tile informative only on discordant cells.
            cell.normalized[strong_proxy] = cell.discordant ? 0.5f + 0.875f*outcome + strong_noise : 0.5f;
            cell.normalized[weak_proxy] = 0.5f + 0.25f*outcome + weak_noise;
            for (uint32_t g = first_nuisance; g < gene_count; ++g) {
                const bool hi = bool(bits & 8) != bool(g & 1);
                const float amplitude = 0.125f + 0.03125f*float(split + g%3);
                cell.normalized[g] = 0.5f + (hi ? amplitude : -amplitude);
            }
        }
    }

    route::TileStateReader reader() { return {this, read}; }
    packing::TileProbeReadout readout() { return {this, loss}; }

    static bool read_gene(void *context, uint32_t cell, uint32_t gene, float *channels, bool *observed) {
        auto &fixture = *static_cast<Fixture *>(context);
        if (gene >= gene_count) return false;
        // One canonical mask covers all four occurrences of the target.
        *observed = gene != target;
        if (*observed) {
            std::fill_n(channels, width, 0.0f);
            channels[0] = fixture.cells[cell].normalized[gene];
        } else ++fixture.masked_occurrences;
        return true;
    }

    static bool read(void *context, uint32_t cell, uint32_t tile,
        const route::TileMembers &members, float *state, uint32_t *observed_rows) {
        auto &fixture = *static_cast<Fixture *>(context);
        if (cell >= fixture.read_limit) return false;
        if (tile == source) {
            fixture.current_cell = cell;
            fixture.visit_count = 0;
        }
        if (cell != fixture.current_cell || fixture.visit_count >= budget) return false;
        route::TileGeneReader genes{context, read_gene};
        if (!route::gather_tile_route_state(&genes, cell, tile, members, state, observed_rows)) return false;
        for (uint32_t r = 0; r < width; ++r) {
            if (members.gene[r] == target)
                for (uint32_t c = 0; c < width; ++c) if (state[r*width + c] != 0) return false;
        }
        fixture.visits[fixture.visit_count++] = {tile, *observed_rows, state[0]};
        return true;
    }

    static bool loss(void *context, uint32_t cell, const uint32_t *visited, uint32_t opened,
        double *value) {
        const auto &fixture = *static_cast<const Fixture *>(context);
        if (cell == fixture.missing_supervision) return false;
        if (cell != fixture.current_cell || opened != fixture.visit_count) return false;
        double prediction = 0.5;
        for (uint32_t i = 0; i < opened; ++i) {
            const auto &visit = fixture.visits[i];
            if (visit.tile != visited[i]) return false;
            if (visited[i] == direct || visited[i] == signal) prediction = visit.value;
        }
        *value = fixture.cells[cell].loss(prediction);
        return true;
    }
};

std::vector<uint32_t> destinations() {
    constexpr std::array<uint32_t, 3> admissible{gateway, direct, inert};
    constexpr std::array<uint32_t, 2> excluded{source, direct};
    constexpr std::array<uint32_t, 3> proposals{direct, tile_count - 1, source};
    std::array<uint32_t, 3> explored{}, replayed{};
    size_t explored_count = 0, replayed_count = 0;
    const auto run = [&](auto &output, size_t &count) {
        return packing::explore_tile_destinations(tile_count, admissible.data(), admissible.size(),
            proposals.data(), proposals.size(), excluded.data(), excluded.size(),
            0xb16c311e, 1, 2, 24, output.data(), output.size(), &count);
    };
    require(run(explored, explored_count) == route::TileRouteStatus::ok, "explore off-menu tiles");
    require(run(replayed, replayed_count) == route::TileRouteStatus::ok && explored == replayed
        && explored_count == replayed_count, "exploration is reproducible");
    require(explored_count == 2 && std::count(explored.begin(), explored.end(), gateway) == 1
        && std::count(explored.begin(), explored.end(), inert) == 1, "bounded off-menu proposal domain");
    std::vector<uint32_t> result{direct};
    result.insert(result.end(), explored.begin(), explored.begin() + explored_count);
    return result;
}

struct Panels {
    std::vector<uint32_t> cells;
    std::vector<float> gain;
    std::vector<uint8_t> known;

    packing::TileFitSamples split(uint32_t start, size_t candidates) const {
        return {cells.data() + start, gain.data() + start*candidates, split_size,
            known.data() + start*candidates};
    }
};

struct ProbeStorage {
    std::array<uint32_t, budget> forced{}, visited{};
    std::array<route::TileCandidate, budget> frontier{};

    packing::TileProbeWorkspace view() {
        return {forced.data(), forced.size(), visited.data(), visited.size(), frontier.data(), frontier.size()};
    }
};

Panels measure(Fixture &fixture, const Model &model, const std::vector<uint32_t> &candidates) {
    Panels panel;
    panel.cells.resize(replay_begin);
    std::iota(panel.cells.begin(), panel.cells.end(), 0);
    std::vector<packing::TileProbeCase> cases;
    for (uint32_t cell : panel.cells) cases.push_back({cell, seeds.data(), uint32_t(seeds.size())});
    panel.gain.resize(cases.size()*candidates.size());
    panel.known.resize(panel.gain.size());
    ProbeStorage scratch;
    const packing::TileProbeOptions options{budget, threshold, packing::TileProbeBaseline::stop, tile_cost};
    require(packing::measure_tile_route_gains(model.view(), fixture.reader(), cases.data(), cases.size(),
        candidates.data(), candidates.size(), options, fixture.readout(), scratch.view(),
        panel.gain.data(), panel.known.data(), panel.gain.size()) == route::TileRouteStatus::ok,
        "measure paired continuation gains from prediction error");
    for (uint32_t i = 0; i < cases.size(); ++i)
        for (uint32_t j = 0; j < candidates.size(); ++j) {
            const size_t k = i*candidates.size() + j;
            const auto &cell = fixture.cells[i];
            const double error = cell.loss(cell.normalized[candidates[j] == gateway ? strong_proxy : weak_proxy]);
            const double expected = 0.25 - error - (candidates[j] == direct ? tile_cost : 2*tile_cost);
            require(panel.known[k] && near(panel.gain[k], expected), "paired continuation value matches fixture");
        }
    return panel;
}

void check_short_probe(Fixture &fixture, const Model &model) {
    uint32_t xor_cell = 0;
    while (!fixture.cells[xor_cell].discordant) ++xor_cell;
    const packing::TileProbeCase test{xor_cell, seeds.data(), uint32_t(seeds.size()), direct};
    ProbeStorage scratch;
    float gain = 0;
    uint8_t known = 0;
    auto run = [&](uint32_t limit, packing::TileProbeBaseline baseline) {
        const packing::TileProbeOptions options{limit, threshold, baseline};
        require(packing::measure_tile_route_gains(model.view(), fixture.reader(), &test, 1, &gateway, 1,
            options, fixture.readout(), scratch.view(), &gain, &known, 1) == route::TileRouteStatus::ok,
            "run one paired gateway probe");
    };
    run(2, packing::TileProbeBaseline::stop);
    require(known && near(gain, 0), "gateway alone has zero gain");
    run(3, packing::TileProbeBaseline::force);
    const auto &cell = fixture.cells[xor_cell];
    require(known && near(gain, cell.loss(cell.normalized[weak_proxy]) - cell.loss(cell.normalized[strong_proxy])),
        "paired gain compares the gateway continuation and direct readout");
    fixture.missing_supervision = xor_cell;
    run(3, packing::TileProbeBaseline::stop);
    require(!known, "missing supervision leaves an unknown gain");
    fixture.missing_supervision = missing;
}

std::vector<packing::TileMembershipEdit> propose_members(const Fixture &fixture, const Model &model,
    const Panels &panel, const std::vector<uint32_t> &candidates) {
    namespace tensor = cellerator::tensor::base;
    std::array<uint8_t, gene_count> eligible;
    eligible.fill(1);
    // Keep the supervised endpoint and the two decoder observations out of
    // the source's admissible inputs. Each row records the measured nonzeros.
    for (uint32_t id : {target, strong_proxy, weak_proxy}) eligible[id] = 0;
    std::vector<uint32_t> missed, genes;
    std::array<uint64_t, split_size + 1> offsets{};
    const uint32_t incumbent = model.menus[source].edges[0].destination;
    const auto incumbent_column = std::ranges::find(candidates, incumbent);
    require(incumbent_column != candidates.end(), "probe panel includes the incumbent destination");
    const auto incumbent_col = incumbent_column - candidates.begin();
    for (uint32_t id = 0; id < shortlist_begin; ++id) {
        const float *gain = panel.gain.data() + id*candidates.size();
        if (*std::max_element(gain, gain + candidates.size()) > gain[incumbent_col]) missed.push_back(id);
        for (uint32_t g = 0; g < gene_count; ++g)
            if (eligible[g] && fixture.cells[id].normalized[g] > 0) genes.push_back(g);
        offsets[id + 1] = genes.size();
    }
    // Retrieve genes from training cells where another continuation paid off.
    // All comparable genes remain eligible, including genes with zero marginal gain.
    const tensor::CompressedStructureView<uint32_t, uint64_t> postings{split_size, gene_count,
        genes.size(), tensor::CompressedAxis::row, offsets.data(), genes.data()};
    const auto &current = model.members[source];
    const packing::TileMemberPoolInput pool_input{postings, missed.data(), missed.size(), eligible.data(), &current};
    constexpr packing::TileMemberPoolBudget sample{0x3ad9b17f, 256, 16};
    std::array<uint32_t, sample.limit> pool{};
    packing::TileMemberPoolResult sampled{};
    require(missed.size() == split_size/2 && packing::sample_tile_member_pool(pool_input, sample,
        pool.data(), pool.size(), sampled) == route::TileRouteStatus::ok, "sample training postings");
    require(sampled.count == 11 && sampled.attempts <= sample.attempts, "bounded pool includes nuisance genes");
    std::printf("training postings cases=%zu pool=%u attempts=%u\n", missed.size(), sampled.count, sampled.attempts);

    constexpr uint32_t mutable_rows = (1u << 0) | (1u << 3) | (1u << 7) | (1u << 12);
    constexpr packing::TileMemberProposalBudget search{0x3ad9b17f, 44, 384, 44, 160};
    std::vector<packing::TileMembershipEdit> result(search.single_limit + search.pair_limit);
    const packing::TileMemberProposalInput input{current, gene_count, pool.data(), sampled.count,
        mutable_rows, eligible.data()};
    packing::TileMemberProposalResult summary{};
    require(packing::propose_tile_members(input, search, result.data(), result.size(), summary)
        == route::TileRouteStatus::ok, "nominate bounded row edits");
    require(summary.count <= result.size() && summary.pairs && summary.singles
        && summary.single_attempts <= search.single_attempts && summary.pair_attempts <= search.pair_attempts,
        "membership proposals honor attempt and output bounds");
    std::printf("row edits singles=%u pairs=%u\n", summary.singles, summary.pairs);
    result.resize(summary.count);
    return result;
}

struct Fit { packing::TileFitResult tile; packing::TileReplayResult replay; };

Fit fit(Fixture &fixture, const Model &model, const Panels &panel,
    const std::vector<uint32_t> &candidates, bool fixed,
    const std::vector<packing::TileMembershipEdit> &edits = {}, uint32_t copies = 0) {
    std::array<uint32_t, gene_count> occurrences{};
    for (const auto &tile : model.members)
        for (uint32_t g : tile.gene) if (g != route::no_tile_gene) ++occurrences[g];
    packing::TileFitOptions options;
    options.fanout = fanout;
    options.threshold = threshold;
    options.min_observed_rows = width - 1;
    options.min_improvement = 0.0001f;
    options.max_gene_occurrences = copies;
    options.fixed_utility = fixed;
    const packing::TilePackingFit request{model.view(), source, fixture.reader(), candidates.data(),
        uint32_t(candidates.size()), panel.split(0, candidates.size()), panel.split(shortlist_begin, candidates.size()),
        edits.data(), uint32_t(edits.size()), occurrences.data(), options};
    packing::TileFitWorkspaceSize size{};
    require(packing::tile_fit_workspace_size(request, size) == route::TileRouteStatus::ok, "size packing fit");
    std::vector<float> values(size.values);
    std::vector<uint32_t> indices(size.indices);
    std::vector<route::TileGate> gates(size.gates);
    const packing::TileFitWorkspace storage{values.data(), values.size(), indices.data(), indices.size(),
        gates.data(), gates.size()};
    Fit result{};
    require(packing::fit_predictive_tile(request, storage, result.tile) == route::TileRouteStatus::ok, "learn tile");
    require(result.tile.fit_cells == split_size && result.tile.selection_cells == split_size, "fit uses proper splits");

    // Let the proposed membership change the actual traversal. Publish only
    // when the frozen policy beats the incumbent on fresh routed cells.
    fixture.read_limit = holdout_begin;
    std::array<packing::TileReplayCase, split_size> replay{};
    for (uint32_t i = 0; i < replay.size(); ++i) replay[i] = {replay_begin + i, seeds.data(), uint32_t(seeds.size())};
    std::array<route::TileCandidate, budget> frontier{};
    std::array<uint32_t, budget> visits{};
    const packing::TileReplayWorkspace replay_storage{frontier.data(), frontier.size(), visits.data(), visits.size()};
    const auto qualify = [&](uint32_t limit, packing::TileReplayResult &qualification) {
        require(packing::qualify_tile_packing(request, result.tile, replay.data(), replay.size(),
            {limit, tile_cost}, fixture.readout(), replay_storage, qualification) == route::TileRouteStatus::ok,
            "qualify the installed policy by replay");
        require(qualification.compared == split_size && qualification.missing == 0, "replay pairs every validation cell");
    };
    qualify(budget, result.replay);
    if (copies == 2) {
        packing::TileReplayResult short_replay{};
        qualify(budget - 1, short_replay);
        require(!short_replay.accepted && short_replay.improvement < 0,
            "replay rejects the surrogate when the gateway cannot continue");
        const packing::TileReplayCase fit_cell{0, seeds.data(), uint32_t(seeds.size())};
        auto untouched = result.replay;
        require(packing::qualify_tile_packing(request, result.tile, &fit_cell, 1,
            {budget, tile_cost}, fixture.readout(), replay_storage, untouched) == route::TileRouteStatus::invalid
            && untouched.compared == result.replay.compared && untouched.accepted == result.replay.accepted,
            "replay excludes gate-fitting cells and preserves the result on rejection");
        std::printf("installed-policy replay cells=%zu improvement=%.7f short-budget improvement=%.7f\n",
            result.replay.compared, result.replay.improvement, short_replay.improvement);
    }
    fixture.read_limit = replay_begin;
    return result;
}

void adopt(Model &model, const Fit &result) {
    require(result.replay.accepted && result.tile.changed, "publish only a replay-qualified tile");
    model.members[source] = result.tile.members;
    model.menus[source] = result.tile.menu;
}

struct Metrics { double error = 0; uint64_t opened = 0, scored = 0, occupied = 0; };

Metrics test(Fixture &fixture, const Model &model, bool adaptive, const char *name) {
    require(route::validate_tile_model(model.view()) == route::TileRouteStatus::ok, "validate the fitted model");
    Metrics result;
    std::array<route::TileCandidate, budget> frontier{};
    for (uint32_t cell = holdout_begin; cell < fixture.cells.size(); ++cell) {
        std::array<uint32_t, budget> visited{};
        route::TileRouteCounts counts{};
        require(route::route_tile_cell(model.view(), cell, fixture.reader(), seeds.data(),
            uint32_t(seeds.size()), budget, threshold, frontier.data(), frontier.size(), visited.data(),
            visited.size(), &counts) == route::TileRouteStatus::ok, "run held-out cell routing");
        const bool use_direct = adaptive && !fixture.cells[cell].discordant;
        const std::array<uint32_t, budget> expected{source, use_direct ? direct : gateway, signal};
        require(counts.opened == (use_direct ? 2 : 3)
            && std::equal(visited.data(), visited.data() + counts.opened, expected.data()), "verify exact held-out route");
        require(counts.scored == model.menus[source].count + (use_direct ? 0 : 1)
            && counts.scored <= budget*fanout && counts.scored < tile_count, "score only opened menus");
        uint32_t occupied = 0;
        for (uint32_t i = 0; i < counts.opened; ++i) occupied += fixture.visits[i].observed;
        const uint32_t expected_occupancy = width - 1 + (use_direct ? 1 : 2);
        require(occupied == expected_occupancy, "only observed rows count toward occupancy");
        double loss = 0;
        require(Fixture::loss(&fixture, cell, visited.data(), counts.opened, &loss), "decode held-out target");
        result.error += loss;
        result.opened += counts.opened;
        result.scored += counts.scored;
        result.occupied += occupied;
    }
    std::printf("%s mse=%.7f opened=%.2f scored=%.2f occupied_rows=%.2f\n", name,
        result.error/split_size, double(result.opened)/split_size, double(result.scored)/split_size,
        double(result.occupied)/split_size);
    return result;
}

} // namespace

int main() try {
    Fixture fixture;
    const Model baseline;
    check_short_probe(fixture, baseline);
    const auto candidates = destinations();
    const auto panel = measure(fixture, baseline, candidates);
    const auto edits = propose_members(fixture, baseline, panel, candidates);

    Model initial_fixed = baseline, initial_adaptive = baseline;
    adopt(initial_fixed, fit(fixture, baseline, panel, candidates, true));
    adopt(initial_adaptive, fit(fixture, baseline, panel, candidates, false));
    const auto blocked = fit(fixture, baseline, panel, candidates, false, edits, 1);
    require(std::ranges::equal(blocked.tile.members.gene, baseline.members[source].gene), "copy cap blocks overlap");
    const auto qualified = fit(fixture, baseline, panel, candidates, false, edits, 2);
    const auto &selected = qualified.tile;
    require(selected.changed && std::ranges::count(selected.members.gene, gene_a) == 1
        && std::ranges::count(selected.members.gene, gene_b) == 1, "learn both jointly informative rows");
    require(selected.menu.count == fanout && baseline.members[gateway].gene[0] == gene_a
        && near(selected.selected_observed_rows, width - 1), "retain occupancy and allowed cross-tile copies");

    Model learned_adaptive = baseline, learned_fixed = baseline;
    require(near(qualified.replay.improvement, 0.07373046875)
        && near(qualified.replay.trial.mean_source_observed_rows, width - 1), "replay measures paid policy gain");
    adopt(learned_adaptive, qualified);
    // Freeze the selected rows and refit only constant gates for the crossed control.
    learned_fixed.members[source] = selected.members;
    adopt(learned_fixed, fit(fixture, learned_fixed, panel, candidates, true));

    fixture.read_limit = uint32_t(fixture.cells.size());
    const auto initial_fixed_metrics = test(fixture, initial_fixed, false, "supplied layout + fixed routes");
    const auto initial_adaptive_metrics = test(fixture, initial_adaptive, false, "supplied layout + state-dependent routes");
    const auto learned_fixed_metrics = test(fixture, learned_fixed, false, "learned layout + fixed routes");
    const auto learned_adaptive_metrics = test(fixture, learned_adaptive, true, "learned layout + state-dependent routes");
    // The strong signal contributes (1^2 + 3^2)/(2*32^2) average error when
    // available. The weak signal contributes (0.25^2 + 0.5^2)/2 on all cells.
    constexpr double strong_error = 5.0/1024, weak_error = 5.0/32;
    constexpr double static_error = (strong_error + 0.25)/2;
    constexpr double adaptive_error = (strong_error + weak_error)/2;
    require(near(initial_fixed_metrics.error/split_size, static_error)
        && near(initial_adaptive_metrics.error/split_size, static_error)
        && near(learned_fixed_metrics.error/split_size, static_error)
        && near(learned_adaptive_metrics.error/split_size, adaptive_error), "held-out factorial comparison");
    require(learned_adaptive_metrics.opened < initial_fixed_metrics.opened && fixture.masked_occurrences > 0,
        "useful routing reduces visited tiles and reads safely through repeated membership");
    return 0;
} catch (const std::exception &error) {
    std::fprintf(stderr, "predictive tile packing: %s\n", error.what());
    return 1;
}

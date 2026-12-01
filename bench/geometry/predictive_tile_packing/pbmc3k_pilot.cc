// Standalone CPU qualification of budgeted routing on a checksum-pinned fixture.
// Run via run_pbmc3k_pilot.sh. This is a predictive accuracy experiment.
#include <Cellerator/geometry/packing/predictive_tiles.hh>
#include <Cellerator/geometry/packing/tile_member_proposals.hh>
#include <Cellerator/geometry/packing/tile_packing_replay.hh>
#include <Cellerator/geometry/packing/tile_route_probes.hh>
#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace p = cellerator::geometry::packing;
namespace r = cellerator::ops::routing;
constexpr uint32_t source_cells = 2700, source_genes = 32738, source_nnz = 2286884;
constexpr uint32_t cells = 512, group_size = 128, width = 16;
constexpr uint32_t selection_size = group_size/2;
constexpr uint32_t tile_count = 5, destinations_count = tile_count - 1, selected_genes = 96;
constexpr uint32_t bias_dim = width + 1, budget = 2, fanout = 2;
constexpr double tile_cost = .01, ridge = 1.0;
constexpr uint32_t seed_tile = 0;

void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

void require(r::TileRouteStatus status, const char *message) {
    if (status != r::TileRouteStatus::ok) throw std::runtime_error(message);
}

uint64_t splitmix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30))*0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27))*0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

template<class T>
std::vector<T> load_array(const std::string &path, size_t n) {
    std::vector<T> result(n);
    std::ifstream file(path, std::ios::binary);
    require(bool(file.read(reinterpret_cast<char *>(result.data()), n*sizeof(T))), "short CSR array");
    require(file.peek() == std::char_traits<char>::eof(), "oversized CSR array");
    return result;
}

template<class T>
void write_array(const std::string &path, const std::vector<T> &values) {
    std::ofstream file(path, std::ios::binary);
    require(bool(file.write(reinterpret_cast<const char *>(values.data()), values.size()*sizeof(T))),
        "could not record selected CSR array");
}

struct Data {
    std::vector<float> x;
    std::array<float, cells> target{};
    std::array<uint32_t, selected_genes> gene{};
    uint32_t target_column{};
    float at(uint32_t cell, uint32_t gene_id) const { return x[size_t(cell)*selected_genes + gene_id]; }
};

Data prepare(const std::string &dir) {
    const auto values = load_array<float>(dir + "/data.bin", source_nnz);
    const auto indices = load_array<int32_t>(dir + "/indices.bin", source_nnz);
    const auto offsets = load_array<int32_t>(dir + "/indptr.bin", source_cells + 1);
    require(offsets.front() == 0 && offsets.back() == source_nnz, "CSR terminals");
    std::vector<uint32_t> rows(source_cells);
    std::iota(rows.begin(), rows.end(), 0);
    std::sort(rows.begin(), rows.end(), [](uint32_t a, uint32_t b) {
        return splitmix(7 ^ a) < splitmix(7 ^ b);
    });
    rows.resize(cells);
    std::sort(rows.begin(), rows.end());
    std::vector<uint64_t> selected_offsets{0};
    std::vector<uint32_t> selected_indices;
    std::vector<float> selected_values;
    for (uint32_t row : rows) {
        require(offsets[row] >= 0 && offsets[row] <= offsets[row + 1]
            && uint32_t(offsets[row + 1]) <= source_nnz, "CSR bounds");
        for (uint32_t i = offsets[row]; i < uint32_t(offsets[row + 1]); ++i) {
            require(indices[i] >= 0 && uint32_t(indices[i]) < source_genes && values[i] > 0
                && std::isfinite(values[i]) && std::floor(values[i]) == values[i], "fixture value");
            selected_indices.push_back(indices[i]);
            selected_values.push_back(values[i]);
        }
        selected_offsets.push_back(selected_values.size());
    }
    require(selected_values.size() == 433808, "manifest subset NNZ");
    write_array(dir + "/selected_rows.bin", rows);
    write_array(dir + "/selected_indices.bin", selected_indices);
    write_array(dir + "/selected_values.bin", selected_values);
    write_array(dir + "/selected_offsets.bin", selected_offsets);
    std::sort(rows.begin(), rows.end(), [](uint32_t a, uint32_t b) {
        constexpr uint64_t salt = 0xed778d092edc81e2ull;
        return splitmix(salt ^ a) < splitmix(salt ^ b);
    });
    write_array(dir + "/holdout_rows.bin", std::vector<uint32_t>(rows.end() - group_size, rows.end()));

    // Canonical target and feature screen use the readout-calibration fold alone.
    std::vector<uint32_t> support(source_genes), ranking(source_genes), last_seen(source_genes, UINT32_MAX);
    std::iota(ranking.begin(), ranking.end(), 0);
    for (uint32_t i = 0; i < group_size; ++i) {
        for (int32_t k = offsets[rows[i]]; k < offsets[rows[i] + 1]; ++k) {
            const uint32_t gene = indices[k];
            if (last_seen[gene] == i) continue;
            last_seen[gene] = i;
            ++support[gene];
        }
    }
    std::sort(ranking.begin(), ranking.end(), [&](uint32_t a, uint32_t b) {
        return support[a] > support[b] || (support[a] == support[b] && a < b);
    });
    constexpr uint32_t target_rank = 64;
    Data data;
    data.target_column = ranking[target_rank - 1];
    uint32_t screened = 0;
    for (uint32_t g : ranking)
        if (g != data.target_column && screened < selected_genes) data.gene[screened++] = g;
    std::vector<uint32_t> local(source_genes, UINT32_MAX);
    for (uint32_t g = 0; g < selected_genes; ++g) local[data.gene[g]] = g;
    data.x.resize(size_t(cells)*selected_genes);
    for (uint32_t i = 0; i < cells; ++i) {
        double denominator = 0;
        float target = 0;
        for (int32_t k = offsets[rows[i]]; k < offsets[rows[i] + 1]; ++k) {
            if (uint32_t(indices[k]) == data.target_column) target += values[k];
            else denominator += values[k];
        }
        require(denominator > 0, "zero non-target library size");
        // Excluding the target also prevents its counts leaking through row size.
        const double scale = 1e4/denominator;
        for (int32_t k = offsets[rows[i]]; k < offsets[rows[i] + 1]; ++k) {
            const uint32_t g = local[indices[k]];
            if (g != UINT32_MAX) data.x[size_t(i)*selected_genes + g] += values[k];
        }
        for (uint32_t g = 0; g < selected_genes; ++g)
            data.x[size_t(i)*selected_genes + g] = std::log1p(scale*data.at(i, g));
        data.target[i] = std::log1p(scale*target);
    }
    return data;
}

using Packing = std::array<r::TileMembers, tile_count>;
using Menus = std::array<r::TileMenu, tile_count>;

Packing group_by_support(const Data &data) {
    std::bitset<group_size> detected[selected_genes];
    for (uint32_t g = 0; g < selected_genes; ++g)
        for (uint32_t i = 0; i < group_size; ++i) detected[g][i] = data.at(i, g) > 0;
    bool used[selected_genes]{};
    Packing result{};
    for (auto &tile : result) {
        uint32_t anchor = 0;
        while (used[anchor]) ++anchor;
        tile.gene[0] = anchor;
        used[anchor] = true;
        for (uint32_t j = 1; j < width; ++j) {
            double best = -1;
            unsigned add = selected_genes;
            for (uint32_t g = 0; g < selected_genes; ++g) {
                if (used[g]) continue;
                const double overlap = double((detected[anchor] & detected[g]).count())
                    /double((detected[anchor] | detected[g]).count());
                if (overlap > best) {
                    add = g;
                    best = overlap;
                }
            }
            tile.gene[j] = add;
            used[add] = true;
        }
    }
    return result;
}

struct Predictor {
    const Data *data;
    const Packing *packing;
    double mean = 0;
    double coefficient[tile_count][bias_dim]{};

    double prediction(uint32_t cell, uint32_t tile) const {
        if (!tile) return mean;
        double result = coefficient[tile][0];
        for (uint32_t j = 0; j < width; ++j)
            result += coefficient[tile][j + 1]*data->at(cell, (*packing)[tile].gene[j]);
        return result;
    }
};

Predictor calibrate(const Data &data, const Packing &packing) {
    Predictor result{&data, &packing};
    for (uint32_t i = 0; i < group_size; ++i) result.mean += data.target[i]/group_size;
    for (uint32_t t = 1; t < tile_count; ++t) {
        double matrix[bias_dim][bias_dim + 1]{};
        for (uint32_t j = 1; j < bias_dim; ++j) matrix[j][j] = ridge;
        for (uint32_t i = 0; i < group_size; ++i) {
            double v[bias_dim + 1]{1};
            for (uint32_t j = 0; j < width; ++j) v[j + 1] = data.at(i, packing[t].gene[j]);
            v[bias_dim] = data.target[i];
            for (uint32_t j = 0; j < bias_dim; ++j)
                for (uint32_t k = 0; k <= bias_dim; ++k) matrix[j][k] += v[j]*v[k];
        }
        for (uint32_t j = 0; j < bias_dim; ++j) {
            require(matrix[j][j] > 0, "ridge elimination pivot");
            const double denominator = matrix[j][j];
            for (uint32_t k = j; k <= bias_dim; ++k) matrix[j][k] /= denominator;
            for (uint32_t row = j + 1; row < bias_dim; ++row) {
                const double multiply = matrix[row][j];
                for (uint32_t k = j; k <= bias_dim; ++k)
                    matrix[row][k] -= multiply*matrix[j][k];
            }
        }
        for (uint32_t j = bias_dim; j--;) {
            double b = matrix[j][bias_dim];
            for (uint32_t k = j + 1; k < bias_dim; ++k) b -= matrix[j][k]*result.coefficient[t][k];
            result.coefficient[t][j] = b;
        }
    }
    return result;
}

bool read_row(void *context, uint32_t cell, uint32_t gene, float *channels, bool *observed) {
    const auto &data = *static_cast<const Data *>(context);
    if (cell >= cells || gene >= selected_genes) return false;
    channels[0] = data.at(cell, gene);
    for (uint32_t c = 1; c < width; ++c) channels[c] = 0;
    *observed = true;
    return true;
}

bool loss(void *context, uint32_t cell, const uint32_t *visited, uint32_t opened, double *value) {
    const auto &model = *static_cast<const Predictor *>(context);
    if (!opened || opened > budget || cell >= cells || visited[0] != seed_tile) return false;
    const double residual = model.data->target[cell] - model.prediction(cell, visited[opened - 1]);
    *value = residual*residual;
    return true;
}

struct Samples {
    std::array<uint32_t, group_size> ids{};
    std::array<float, group_size*destinations_count> gain{};
    std::array<uint8_t, group_size*destinations_count> known{};
    p::TileFitSamples view(size_t n) const { return {ids.data(), gain.data(), n, known.data()}; }
};

Samples sample(r::TileModel model, r::TileStateReader reader, const uint32_t *destinations,
    uint32_t begin, uint32_t n, Predictor &readout) {
    Samples samples;
    std::array<p::TileProbeCase, group_size> cases{};
    for (uint32_t i = 0; i < n; ++i) {
        samples.ids[i] = begin + i;
        cases[i] = {begin + i, &seed_tile, 1};
    }
    uint32_t forced[budget], visited[budget];
    r::TileCandidate frontier[budget];
    require(p::measure_tile_route_gains(model, reader, cases.data(), n,
        destinations, destinations_count, {budget, 0, p::TileProbeBaseline::stop, tile_cost, 0},
        {&readout, loss}, {forced, budget, visited, budget, frontier, budget},
        samples.gain.data(), samples.known.data(), samples.gain.size()), "gain probes");
    for (uint32_t i = 0; i < n*destinations_count; ++i)
        require(samples.known[i] == 1, "unknown gain on complete fixture");
    return samples;
}

void emit_array(std::ostream &out, const uint32_t *v, uint32_t n) {
    out << '[';
    for (uint32_t j = 0; j < n; ++j) out << (j ? ", " : "") << v[j];
    out << ']';
}

struct Heldout {
    double squared = 0;
    uint32_t opened = 0, scored = 0, occupied = 0, selected[tile_count]{};
};

Heldout measure_holdout(r::TileModel model, r::TileStateReader reader, Predictor &readout) {
    Heldout result;
    for (uint32_t i = 3*group_size; i < cells; ++i) {
        uint32_t visits[budget];
        r::TileCandidate frontier[budget];
        r::TileRouteCounts counts;
        require(r::route_tile_cell(model, i, reader, &seed_tile, 1, budget, 0,
            frontier, budget, visits, budget, &counts), "held-out routing");
        require(counts.opened >= 1 && counts.opened <= budget && counts.scored <= fanout,
            "routing bound");
        result.opened += counts.opened;
        result.scored += counts.scored;
        for (uint32_t j = 0; j < counts.opened; ++j) {
            ++result.selected[visits[j]];
            for (uint32_t g : model.members[visits[j]].gene) result.occupied += readout.data->at(i, g) > 0;
        }
        double y;
        require(loss(&readout, i, visits, counts.opened, &y), "held-out loss");
        result.squared += y;
    }
    return result;
}

void evaluate(const char *name, Packing packing, Menus menus, r::TileStateReader reader,
    const uint32_t *destinations, const Samples &train, const Samples &selection, Predictor &readout,
    const p::TileMembershipEdit *edits, uint32_t n, const uint32_t *occurrences, bool fixed) {
    const p::TileFitOptions options{fanout, 0, 16, 0, 0, 2, fixed};
    const r::TileModel model{packing.data(), menus.data(), tile_count, selected_genes};
    const p::TilePackingFit request{model, seed_tile, reader, destinations, destinations_count,
        train.view(group_size), selection.view(selection_size), edits, n, occurrences, options};
    p::TileFitWorkspaceSize size;
    require(p::tile_fit_workspace_size(request, size), "fit sizes");
    std::vector<float> values(size.values);
    std::vector<uint32_t> indices(size.indices);
    std::vector<r::TileGate> gates(size.gates);
    p::TileFitResult fit{};
    require(p::fit_predictive_tile(request,
        {values.data(), values.size(), indices.data(), indices.size(), gates.data(), gates.size()}, fit),
        "fit predictive tile");
    std::array<p::TileReplayCase, selection_size> replay_cases;
    for (uint32_t i = 0; i < replay_cases.size(); ++i)
        replay_cases[i] = {2*group_size + selection_size + i, &seed_tile, 1};
    uint32_t replay_visits[budget];
    r::TileCandidate replay_frontier[budget];
    p::TileReplayResult replay{};
    require(p::qualify_tile_packing(request, fit, replay_cases.data(), replay_cases.size(),
        {budget, tile_cost, 0}, {&readout, loss},
        {replay_frontier, budget, replay_visits, budget}, replay), "replay installed policy");
    require(replay.compared == selection_size && replay.missing == 0, "replay samples");
    if (replay.accepted) {
        packing[seed_tile] = fit.members;
        menus[seed_tile] = fit.menu;
    }
    require(r::validate_tile_model(model), "fitted model");

    uint32_t proposed = 0;
    for (uint32_t i = 0; i < width; ++i)
        proposed += fit.members.gene[i] != (*readout.packing)[seed_tile].gene[i];
    const Heldout heldout = measure_holdout(model, reader, readout);
    std::cout << "    {\"variant\":\"" << name << "\",\"mse\":" << heldout.squared/group_size
              << ",\"mse_plus_tile_cost\":" << (heldout.squared + tile_cost*heldout.opened)/group_size
              << ",\"mean_opened\":" << double(heldout.opened)/group_size
              << ",\"mean_scores\":" << double(heldout.scored)/group_size
              << ",\"mean_nonzero_rows_per_opened_tile\":" << double(heldout.occupied)/heldout.opened
              << ",\"selection_gain\":" << fit.selected_gain
              << ",\"proposed_rows\":" << proposed
              << ",\"replay_accepted\":" << (replay.accepted ? "true" : "false")
              << ",\"replay_priced_improvement\":" << replay.improvement
              << ",\"changed_rows\":" << (replay.accepted ? proposed : 0)
              << ",\"selected_counts\":";
    emit_array(std::cout, heldout.selected, tile_count);
    std::cout << ",\"source_membership\":";
    uint32_t canonical[width], menu[width];
    for (uint32_t j = 0; j < width; ++j) canonical[j] = readout.data->gene[packing[seed_tile].gene[j]];
    const auto &active_menu = menus[seed_tile];
    for (uint32_t j = 0; j < active_menu.count; ++j) menu[j] = active_menu.edges[j].destination;
    emit_array(std::cout, canonical, width);
    std::cout << ",\"menu\":";
    emit_array(std::cout, menu, active_menu.count);
    std::cout << '}';
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    try {
        Data data = prepare(argv[1]);
        auto packing = group_by_support(data);
        Menus menus{};
        const r::TileModel model{packing.data(), menus.data(), tile_count, selected_genes};
        auto readout = calibrate(data, packing);
        r::TileGeneReader gene_reader{&data, read_row};
        const r::TileStateReader reader{&gene_reader, r::gather_tile_route_state};
        const uint32_t eligible[] = {1, 2, 3, 4};
        uint32_t destinations[destinations_count];
        size_t destination_n = 0;
        require(p::explore_tile_destinations(tile_count, eligible, destinations_count, eligible, 2,
            &seed_tile, 1, 17, 2, 2, 16, destinations, destinations_count, &destination_n),
            "explore destination menu");
        require(destination_n == destinations_count, "prespecified four-destination probe panel");
        auto train = sample(model, reader, destinations, group_size, group_size, readout);
        auto selection = sample(model, reader, destinations, 2*group_size, selection_size, readout);

        uint32_t occurrences[selected_genes]{};
        for (const auto &tile : packing) for (uint32_t g : tile.gene) ++occurrences[g];
        uint32_t pool[width], pool_n = 0;
        for (uint32_t g = 0; g < selected_genes; ++g)
            if (!occurrences[g]) pool[pool_n++] = g;
        require(pool_n == width, "sixteenth-screened unplaced gene pool");
        p::TileMembershipEdit edits[48];
        p::TileMemberProposalResult proposals{};
        require(p::propose_tile_members({packing[0], selected_genes, pool, pool_n, 0xffffu, nullptr,
            occurrences, 2}, {0xb267b, 32, 16, 32, 16}, edits, 48, proposals), "generate member edits");
        require(proposals.count > 0, "empty edits");

        std::cout << std::setprecision(12) << "{\n  \"cells\":" << cells
                  << ",\"split_sizes\":{\"readout_calibration\":" << group_size
                  << ",\"gate_fit\":" << group_size << ",\"surrogate_selection\":" << selection_size
                  << ",\"policy_replay\":" << selection_size << ",\"final_holdout\":" << group_size << "},"
                  << "\"target_source_column_zero_based\":" << data.target_column
                  << ",\"target_training_support_rank\":64,\"screened_non_target_features\":96,"
                  << "\"budget\":" << budget << ",\"fanout_cap\":" << fanout
                  << ",\"tile_cost\":" << tile_cost << ",\"proposed_edits\":" << proposals.count
                  << ",\"single_edits\":" << proposals.singles << ",\"paired_edits\":" << proposals.pairs
                  << ",\n  \"variants\":[\n";
        evaluate("support_fixed", packing, menus, reader, destinations, train, selection, readout,
            nullptr, 0, occurrences, true);
        std::cout << ",\n";
        evaluate("support_routed", packing, menus, reader, destinations, train, selection, readout,
            nullptr, 0, occurrences, false);
        std::cout << ",\n";
        evaluate("eligible_edits_fixed", packing, menus, reader, destinations, train, selection, readout,
            edits, proposals.count, occurrences, true);
        std::cout << ",\n";
        evaluate("eligible_edits_routed", packing, menus, reader, destinations, train, selection, readout,
            edits, proposals.count, occurrences, false);
        // Conventional fixed comparator chosen on training gains alone. Always
        // open its chosen destination at the same overall route and fan-out caps.
        double fit_gain[destinations_count]{};
        uint32_t best = 0;
        for (uint32_t j = 0; j < destinations_count; ++j) {
            for (uint32_t i = 0; i < group_size; ++i)
                fit_gain[j] += train.gain[i*destinations_count + j];
            if (fit_gain[j] > fit_gain[best] || (fit_gain[j] == fit_gain[best]
                    && destinations[j] < destinations[best])) best = j;
        }
        menus[seed_tile].count = 1;
        menus[seed_tile].edges[0].destination = destinations[best];
        menus[seed_tile].edges[0].gate.bias = 1;
        const auto fixed = measure_holdout(model, reader, readout);
        require(fixed.opened == budget*group_size && fixed.scored == group_size, "fixed route");
        // Post hoc diagnostic that may use the held-out label to choose a tile.
        double seed_only = 0, oracle = 0;
        for (uint32_t i = 3*group_size; i < cells; ++i) {
            const auto error = [&](uint32_t tile) {
                const double e = data.target[i] - readout.prediction(i, tile);
                return e*e;
            };
            double best = error(0);
            seed_only += best;
            for (uint32_t t = 1; t < tile_count; ++t) best = std::min(best, error(t));
            oracle += best;
        }
        std::cout << "\n  ],\n  \"seed_only_mse\":" << seed_only/group_size
                  << ",\"posthoc_oracle_mse\":" << oracle/group_size
                  << ",\"fixed_extra_tile\":{\"destination\":" << destinations[best]
                  << ",\"mse\":" << fixed.squared/group_size
                  << ",\"mse_plus_tile_cost\":" << (fixed.squared + tile_cost*fixed.opened)/group_size
                  << ",\"mean_opened\":" << double(fixed.opened)/group_size
                  << ",\"mean_scores\":" << double(fixed.scored)/group_size << "}\n}\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}

#include "rds_panel.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {
using atlas_sampling::RdsPanel;
using atlas_sampling::ReadStats;
constexpr uint32_t rows = 512, feature = 37;
constexpr size_t pilot_n = 24, target_n = 16, bands_n = 48, audit_n = 24;
constexpr size_t replay_n = 512, length_bins = 8;
constexpr uint64_t seeds[] = {198041, 198521, 199199, 202261, 203056, 205019, 206051, 207479};

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void add(ReadStats& a, const ReadStats& b) {
    a.compressed_bytes += b.compressed_bytes;
    a.decoded_bytes += b.decoded_bytes;
    a.entries += b.entries;
    a.seconds += b.seconds;
}

struct Groups {
    std::vector<uint32_t> cell;
    std::vector<size_t> size;
};

struct Frame {
    RdsPanel& source;
    size_t full, tail;
    double weight, tail_weight;
    std::span<const double> exact;
    bool compact;
};

struct Wave {
    std::vector<uint32_t> ids;
    std::vector<double> values, means;
};

Wave acquire(const Frame& f, std::vector<uint32_t> ids, ReadStats& cost) {
    std::sort(ids.begin(), ids.end());
    require(std::adjacent_find(ids.begin(), ids.end()) == ids.end(), "duplicate wave window");
    Wave out{std::move(ids), {}, {}};
    out.means.resize(out.ids.size());
    if (f.compact && !f.exact.empty()) {
        for (size_t i = 0; i < out.ids.size(); ++i) out.means[i] = f.exact[out.ids[i]];
        return out;
    }
    out.values.resize(out.ids.size()*rows);
    if (f.exact.empty()) {
        ReadStats part;
        require(f.source.read(out.ids.data(), out.ids.size(), &feature, 1, out.values.data(), part),
                "RDS wave failed");
        add(cost, part);
    }
    for (size_t i = 0; i < out.ids.size(); ++i) {
        const size_t b = out.ids[i], n = b == f.full ? f.tail : rows;
        double* y = out.values.data()+i*rows;
        if (!f.exact.empty()) std::copy_n(f.exact.data()+b*rows, n, y);
        long double sum = 0;
        for (size_t j = 0; j < n; ++j) sum += y[j];
        out.means[i] = double(sum/n);
    }
    return out;
}

Groups depth_groups(const Frame& f) {
    Groups g;
    std::vector<uint64_t> length(f.source.cells());
    require(f.source.cell_lengths(length.data(), length.size()), "missing indexed cell lengths");
    const size_t eligible = f.full*rows;
    std::vector<uint64_t> sorted(length.begin(), length.begin()+eligible);
    std::sort(sorted.begin(), sorted.end());
    std::array<uint64_t, length_bins-1> cuts{};
    for (size_t i = 0; i < cuts.size(); ++i) cuts[i] = sorted[(i+1)*eligible/length_bins];
    g.cell.resize(eligible);
    g.size.resize(length_bins);
    for (size_t i = 0; i < eligible; ++i) {
        const size_t bin = std::upper_bound(cuts.begin(), cuts.end(), length[i])-cuts.begin();
        g.cell[i] = uint32_t(bin);
        ++g.size[bin];
    }
    return g;
}

Groups state_groups(const Frame& f, const char* path, ReadStats& names) {
    Groups g;
    std::ifstream in(path);
    std::string line;
    require(bool(std::getline(in, line)) && line == "barcode\tstate", "invalid routing table header");
    std::vector<std::string> barcodes;
    std::unordered_map<std::string, size_t> index;
    barcodes.reserve(f.source.cells());
    g.cell.reserve(f.full*rows);
    while (std::getline(in, line)) {
        const size_t tab = line.find('\t');
        require(tab != std::string::npos && tab && tab+1 < line.size() &&
                barcodes.size() < f.source.cells(), "invalid routing table row");
        barcodes.push_back(line.substr(0, tab));
        if (barcodes.size() > f.full*rows) continue;
        auto [bin, inserted] = index.try_emplace(line.substr(tab+1), index.size());
        if (inserted) g.size.push_back(0);
        g.cell.push_back(uint32_t(bin->second));
        ++g.size[bin->second];
    }
    require(in.eof() && barcodes.size() == f.source.cells() &&
            f.source.verify_cell_names(barcodes.data(), barcodes.size(), names),
            "routing barcodes do not match RDS column order");
    return g;
}

std::vector<double> predict_groups(const Frame& f, const Groups& groups,
                                   const Wave& pilot, double prior_mean) {
    std::vector<size_t> exposure(groups.size.size());
    std::vector<double> rates(groups.size.size());
    for (size_t i = 0; i < pilot_n; ++i) {
        const size_t start = size_t(pilot.ids[i])*rows;
        for (size_t j = 0; j < rows; ++j) {
            const auto k = groups.cell[start+j];
            rates[k] += pilot.values[i*rows+j];
            ++exposure[k];
        }
    }
    for (size_t k = 0; k < rates.size(); ++k) {
        const double prior = 4.0*groups.size[k]/f.full;
        rates[k] = prior > 0 ? (rates[k]+prior*prior_mean)/(exposure[k]+prior) : 0;
    }
    std::vector<double> predicted(f.full);
    for (size_t b = 0; b < f.full; ++b) {
        double total = 0;
        for (size_t j = 0; j < rows; ++j) total += rates[groups.cell[b*rows+j]];
        predicted[b] = total/rows;
    }
    return predicted;
}

std::vector<double> predict_nearby(const Frame& f, const Wave& pilot, double mean) {
    std::vector<double> predicted(f.full);
    for (size_t b = 0; b < f.full; ++b) {
        double mass = .25, sum = .25*mean;
        for (size_t j = 0; j < pilot_n; ++j) {
            const double d = (double(b)-pilot.ids[j])/3;
            const double w = 1/(1+d*d);
            mass += w;
            sum += w*pilot.means[j];
        }
        predicted[b] = sum/mass;
    }
    return predicted;
}

struct Moment {
    size_t n = 0, hits = 0;
    double mean = 0, m2 = 0;
    void add(double x, bool hit) {
        const double d = x-mean;
        mean += d/double(++n);
        m2 += d*(x-mean);
        hits += hit;
    }
    double se(size_t N) const {
        return std::sqrt((1-double(n)/N)*std::max(0.0, m2)/(double(n)*(n-1)));
    }
};

double log_choose(size_t n, size_t k) {
    return std::lgamma(double(n)+1)-std::lgamma(double(k)+1)-std::lgamma(double(n-k)+1);
}

size_t positive_upper(size_t N, size_t n, size_t hits) {
    const double denominator = log_choose(N, n);
    size_t upper = hits;
    for (size_t K = hits+1; K <= N-n+hits; ++K) {
        const size_t lo = n > N-K ? n-(N-K) : 0;
        double probability = 0;
        for (size_t k = lo; k <= hits; ++k)
            probability += std::exp(log_choose(K,k)+log_choose(N-K,n-k)-denominator);
        if (probability < .05) break;
        upper = K;
    }
    return upper;
}

void log_windows(std::ostream& out, uint64_t seed, std::string_view route, const Wave& wave,
                 std::span<const unsigned char> targeted = {}) {
    for (size_t i = 0; i < wave.ids.size(); ++i)
        out << seed << '\t' << route << '\t' << wave.ids[i] << '\t'
            << (targeted.empty() ? route : targeted[wave.ids[i]] ? "target" : "audit")
            << '\t' << wave.means[i] << '\n';
}

void run(const Frame& f, uint64_t seed, const Groups& depth, const Groups& state,
         std::ostream& trace, std::ostream* windows, double truth) {
    const size_t take = f.compact ? bands_n : target_n, total = pilot_n+take+audit_n;
    std::vector<uint32_t> order(f.full), audit_order(f.full);
    std::iota(order.begin(), order.end(), 0);
    std::iota(audit_order.begin(), audit_order.end(), 0);
    std::mt19937_64 sampling(seed), auditing(seed ^ 0x294f4a7c145b7e95ull);
    std::shuffle(order.begin(), order.end(), sampling);
    std::shuffle(audit_order.begin(), audit_order.end(), auditing);
    auto keys = [&](size_t n) {
        std::vector<uint32_t> ids(order.begin(), order.begin()+n);
        if (f.tail) ids.push_back(uint32_t(f.full));
        return ids;
    };
    ReadStats pilot_cost;
    const auto pilot = acquire(f, keys(pilot_n), pilot_cost);
    if (windows) log_windows(*windows, seed, "pilot", pilot);
    const auto tail = f.tail ? f.tail_weight*pilot.means.back() : 0;
    const auto fit_sum = std::accumulate(pilot.means.begin(), pilot.means.begin()+pilot_n, 0.0);
    const auto fit_hits = std::count_if(pilot.means.begin(), pilot.means.begin()+pilot_n,
                                        [](double y) { return y > 0; });

    auto emit = [&](std::string_view route, bool adaptive, size_t target_hits, size_t audit_hits,
                    size_t population, size_t upper, double known, double model, double raw,
                    double adjusted, double raw_se, double adjusted_se, const ReadStats& io) {
        trace << seed << '\t' << route << '\t' << fit_hits << '\t' << target_hits << '\t' << audit_hits
              << '\t' << population << '\t' << upper << '\t' << known << '\t' << model << '\t'
              << raw << '\t' << adjusted << '\t' << raw_se << '\t' << adjusted_se << '\t'
              << (adaptive ? pilot_cost.compressed_bytes : 0) << '\t'
              << io.compressed_bytes << '\t' << io.decoded_bytes << '\t' << io.seconds << '\t' << truth << '\n';
    };

    ReadStats srs_cost;
    const auto srs = acquire(f, keys(total), srs_cost);
    if (windows) log_windows(*windows, seed, "random", srs);
    Moment sample;
    for (size_t i = 0; i < total; ++i) sample.add(srs.means[i], srs.means[i] > 0);
    const double x = tail+f.weight*f.full*sample.mean;
    const double se = f.weight*f.full*sample.se(f.full);
    emit("random", false, sample.hits-fit_hits, 0, 0, 0, tail+f.weight*sample.n*sample.mean,
         x, x, x, se, se, srs_cost);

    auto refine = [&](std::string_view route, const std::vector<double>& predicted) {
        std::vector<uint32_t> targets(order.begin()+pilot_n, order.end());
        if (f.compact) {
            // Pick whole source bands in order of their mean prediction.
            // This spends the additional reads on long runs of windows.
            constexpr size_t band = 12;
            std::vector<Moment> band_score((f.full+band-1)/band);
            for (uint32_t b : targets) band_score[b/band].add(predicted[b], false);
            std::sort(targets.begin(), targets.end(), [&](uint32_t a, uint32_t b) {
                const double ma = band_score[a/band].mean, mb = band_score[b/band].mean;
                return ma == mb ? a < b : ma > mb;
            });
        } else {
            std::stable_sort(targets.begin(), targets.end(), [&](uint32_t a, uint32_t b) {
                return predicted[a] > predicted[b];
            });
        }
        targets.resize(take);
        std::vector<unsigned char> seen(f.full), target(f.full);
        for (size_t i = 0; i < pilot_n; ++i) seen[order[i]] = 1;
        for (uint32_t b : targets) seen[b] = target[b] = 1;
        const size_t R = f.full-pilot_n-take;
        double predict_rest = 0;
        for (size_t b = 0; b < f.full; ++b) if (!seen[b]) predict_rest += predicted[b];
        auto selected = targets;
        // Complete the physical plan only after the target set is fixed.
        // The first audit_n unused IDs from an independent permutation form
        // a uniform probability sample of the complement of the fit and target.
        for (uint32_t b : audit_order) {
            if (!seen[b]) selected.push_back(b);
            if (selected.size() == take+audit_n) break;
        }
        ReadStats cost = pilot_cost;
        const auto wave = acquire(f, std::move(selected), cost);
        if (windows) log_windows(*windows, seed, route, wave, target);
        size_t target_hits = 0;
        double actual = fit_sum;
        Moment audit, residual;
        for (size_t i = 0; i < wave.ids.size(); ++i) {
            const uint32_t b = wave.ids[i];
            const double y = wave.means[i];
            if (target[b]) { actual += y; target_hits += y > 0; }
            else { audit.add(y, y > 0); residual.add(y-predicted[b], y > 0); }
        }
        require(audit.n == audit_n, "audit quota not met");
        const double known = tail+f.weight*actual;
        const double modeled = known+f.weight*predict_rest;
        emit(route, true, target_hits, audit.hits, R, positive_upper(R, audit.n, audit.hits),
             known, modeled, known+f.weight*R*audit.mean, modeled+f.weight*R*residual.mean,
             f.weight*R*audit.se(R), f.weight*R*residual.se(R), cost);
    };
    const double mean = fit_sum/pilot_n;
    if (f.compact) refine("bands", predict_nearby(f, pilot, mean));
    else {
        refine("nearby", predict_nearby(f, pilot, mean));
        refine("depth", predict_groups(f, depth, pilot, mean));
        if (!state.cell.empty()) refine("state", predict_groups(f, state, pilot, mean));
    }
}

double load_exact_windows(const Frame& f, const char* path, std::vector<double>& exact) {
    std::ifstream in(path);
    std::string header;
    require(bool(std::getline(in, header)) && header == "window\tcells\tdpm1\trare",
            "invalid exact comparison header");
    exact.resize(f.full+(f.tail != 0));
    long double sum = 0;
    for (size_t b = 0; b < exact.size(); ++b) {
        size_t id, n;
        double other;
        require(bool(in >> id >> n >> other >> exact[b]) && id == b &&
                n == (b == f.full ? f.tail : rows) && exact[b] >= 0 && exact[b] <= 1,
                "invalid exact comparison window");
        sum += static_cast<long double>(exact[b])*n;
    }
    require(!(in >> header) && in.eof(), "unexpected extra exact comparison data");
    return double(sum/f.source.cells());
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view mode = argc > 1 ? argv[1] : "";
        const bool compact = mode == "bands" || mode == "bands-replay";
        const bool replay = mode == "replay" || mode == "bands-replay";
        require(compact ? argc == (replay ? 6 : 5) :
                (argc == 5 || argc == 6) && (mode == "live" || mode == "replay"),
                "usage: cellerator_atlas_rare_adaptive live|replay SOURCE INDEX OUT [ROUTE_TSV]"
                " | bands SOURCE INDEX OUT | bands-replay SOURCE INDEX OUT EXACT_WINDOWS");
        namespace fs = std::filesystem;
        require(fs::is_regular_file(argv[3]), "provide an existing RDS seek index");
        RdsPanel source;
        ReadStats prep, name_io, exact_io;
        require(source.open(argv[2], argv[3], rows, 0, prep), "could not open indexed RDS");
        const size_t cells = source.cells(), full = cells/rows, tail = cells%rows;
        const size_t take = compact ? bands_n : target_n;
        require(full > pilot_n+take+audit_n && full <= 256 && source.features() > feature,
                "source outside pilot shape");
        Frame frame{source, full, tail, double(rows)/cells, double(tail)/cells, {}, compact};
        const auto depth = compact ? Groups{} : depth_groups(frame);
        const bool labeled = !compact && argc == 6;
        const auto state = labeled ? state_groups(frame, argv[5], name_io) : Groups{};
        const fs::path dir = argv[4];
        require(fs::create_directory(dir), "output directory must be new");
        std::vector<double> exact;
        double truth = std::numeric_limits<double>::quiet_NaN();
        if (compact && replay) {
            truth = load_exact_windows(frame, argv[5], exact);
            frame.exact = exact;
        } else if (replay) {
            const size_t windows = full+(tail != 0), wave = 8;
            exact.resize(windows*rows);
            for (size_t start = 0; start < windows; start += wave) {
                const size_t n = std::min(wave, windows-start);
                std::vector<uint32_t> ids(n);
                std::iota(ids.begin(), ids.end(), uint32_t(start));
                ReadStats step;
                require(source.read(ids.data(), n, &feature, 1, exact.data()+start*rows, step),
                        "ordered exact comparison read failed");
                add(exact_io, step);
            }
            long double sum = 0;
            for (size_t i = 0; i < cells; ++i) sum += exact[i];
            truth = double(sum/cells);
            frame.exact = exact;
        }
        std::ofstream trace(dir/"trace.tsv"), setup(dir/"setup.tsv"), windows;
        trace << std::setprecision(17)
              << "seed\troute\tpilot_hits\ttarget_hits\taudit_hits\taudit_population\tpositive_windows_upper95"
                 "\tknown_contribution\tmodel_estimate\tprobability_estimate\tresidual_estimate"
                 "\tprobability_se\tresidual_se\tpilot_gzip_bytes\tgzip_bytes\tdecoded_bytes\tread_seconds\texact_mean\n";
        setup << "cells\twindow_rows\tpilot_windows\ttarget_windows\taudit_windows\tindex_bytes\tindex_open_seconds"
                 "\tstate_groups\troute_tsv_bytes\tname_gzip_bytes\tname_decoded_bytes\texact_gzip_bytes\texact_decoded_bytes\n"
              << cells << '\t' << rows << '\t' << pilot_n << '\t' << take << '\t' << audit_n << '\t'
              << source.index_bytes() << '\t' << prep.seconds << '\t' << state.size.size() << '\t'
              << (labeled ? fs::file_size(argv[5]) : 0) << '\t' << name_io.compressed_bytes << '\t'
              << name_io.decoded_bytes << '\t' << exact_io.compressed_bytes << '\t' << exact_io.decoded_bytes << '\n';
        if (replay) {
            for (size_t i = 0; i < replay_n; ++i)
                run(frame, (compact ? 99172000 : 80612000)+i, depth, state, trace, nullptr, truth);
        } else {
            windows.open(dir/"windows.tsv");
            windows << std::setprecision(17) << "seed\troute\twindow\trole\tmean\n";
            for (uint64_t seed : seeds) run(frame, seed, depth, state, trace, &windows, truth);
            windows.close();
            require(bool(windows), "could not save window selections");
        }
        trace.close(); setup.close();
        require(bool(trace) && bool(setup), "could not save rare adaptive results");
        std::cout << dir << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

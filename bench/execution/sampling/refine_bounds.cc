#include "panel_bounds.hh"
#include "rds_panel.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using atlas_sampling::bound_rows;
using atlas_sampling::PanelBounds;
using atlas_sampling::ReadStats;
constexpr uint32_t feature[] = {6917, 37};
constexpr size_t width = std::size(feature), rare = 1, draw = 16;
constexpr uint64_t seeds[] = {198041, 198521, 199199, 202261, 203056, 205019, 206051, 207479};
constexpr double bin_slack = 1e-12;
using Panel = std::array<double, width>;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Window {
    bool read = false;
    Panel mean{};
};

struct Interval {
    double lo, hi;
    double estimate() const { return lo > 0 ? 2*lo*hi/(lo+hi) : 0; }
    double relative() const { return hi > 0 ? (hi-lo)/(hi+lo) : 0; }
};

struct Evidence {
    std::vector<Window> windows;
    ReadStats io;
};

size_t cell_count(uint32_t cells, size_t b) {
    return std::min<size_t>(bound_rows, cells-b*bound_rows);
}

Interval window_bound(const PanelBounds& bounds, size_t b, size_t g) {
    if (g == rare) return {0, double((bounds.rare_bits[b/8] >> (b%8)) & 1u)};
    return {std::max(0.0, double(bounds.dpm_bins[b])/256-bin_slack),
            std::min(1.0, double(unsigned(bounds.dpm_bins[b])+1)/256+bin_slack)};
}

void acquire(atlas_sampling::RdsPanel& source, std::vector<uint32_t> ids,
             Evidence& seen, const PanelBounds* bounds) {
    if (ids.empty()) return;
    std::sort(ids.begin(), ids.end());
    require(std::adjacent_find(ids.begin(), ids.end()) == ids.end(), "duplicate scheduled window");
    std::vector<double> values(ids.size()*bound_rows*width);
    ReadStats step;
    require(source.read(ids.data(), ids.size(), feature, width, values.data(), step), "RDS window read failed");
    seen.io.compressed_bytes += step.compressed_bytes;
    seen.io.decoded_bytes += step.decoded_bytes;
    seen.io.entries += step.entries;
    seen.io.seconds += step.seconds;
    for (size_t i = 0; i < ids.size(); ++i) {
        const size_t b = ids[i], count = cell_count(source.cells(), b);
        auto& w = seen.windows[b];
        require(!w.read, "source window scheduled twice in one route");
        const double* x = values.data()+i*bound_rows*width;
        for (size_t j = 0; j < count; ++j)
            for (size_t g = 0; g < width; ++g) w.mean[g] += x[j*width+g];
        for (size_t g = 0; g < width; ++g) {
            w.mean[g] = std::clamp(w.mean[g]/double(count), 0.0, 1.0);
            if (bounds) {
                const auto band = window_bound(*bounds, b, g);
                require(w.mean[g] >= band.lo && w.mean[g] <= band.hi, "source contradicts bounds");
            }
        }
        w.read = true;
    }
}

size_t hits(const Evidence& evidence, std::span<const uint32_t> ids) {
    return size_t(std::count_if(ids.begin(), ids.end(), [&](size_t b) {
        return evidence.windows[b].mean[rare] > 0;
    }));
}

std::array<Interval, width> bounds_of(const Evidence& evidence, uint32_t cells,
                                    const PanelBounds* bounds) {
    long double lo[width]{}, hi[width]{};
    for (size_t b = 0; b < evidence.windows.size(); ++b) {
        const auto& w = evidence.windows[b];
        const auto n = static_cast<long double>(cell_count(cells, b));
        for (size_t g = 0; g < width; ++g) {
            const auto band = w.read ? Interval{w.mean[g], w.mean[g]} :
                                      bounds ? window_bound(*bounds, b, g) : Interval{0,1};
            lo[g] += n*band.lo;
            hi[g] += n*band.hi;
        }
    }
    // Widen the reduction for finite-precision summation of window means.
    constexpr double reduction_slack = 1e-14;
    std::array<Interval, width> result{};
    for (size_t g = 0; g < width; ++g)
        result[g] = {std::max(0.0, double(lo[g]/cells)-reduction_slack),
                     std::min(1.0, double(hi[g]/cells)+reduction_slack)};
    return result;
}

bool record(std::ofstream& out, std::ofstream& windows, uint64_t seed, const char* route,
            const char* stage, size_t fit_hits, size_t audit_hits, const Evidence& evidence,
            uint32_t cells, const PanelBounds* bounds, std::span<const uint32_t> selected) {
    const auto bands = bounds_of(evidence, cells, bounds);
    const bool certified = bands[0].relative() <= .10 && bands[1].relative() <= .10;
    out << seed << '\t' << route << '\t' << stage << '\t' << fit_hits << '\t' << audit_hits
        << '\t' << selected.size() << '\t' << hits(evidence, selected)
        << '\t' << evidence.io.compressed_bytes << '\t' << evidence.io.decoded_bytes
        << '\t' << evidence.io.seconds;
    for (const auto& band : bands)
        out << '\t' << band.lo << '\t' << band.hi << '\t' << band.estimate()
            << '\t' << band.relative();
    out << '\t' << certified << '\n';
    for (uint32_t b : selected)
        windows << seed << '\t' << route << '\t' << stage << '\t' << b << '\t'
                << evidence.windows[b].mean[0] << '\t' << evidence.windows[b].mean[rare] << '\n';
    return certified;
}

void run(atlas_sampling::RdsPanel& source, const PanelBounds& catalog, uint64_t seed,
         std::ofstream& trace, std::ofstream& windows) {
    const uint32_t cells = source.cells();
    const size_t full = cells/bound_rows;
    Evidence initial{std::vector<Window>(catalog.dpm_bins.size()), {}};
    std::vector<uint32_t> order(full);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    std::vector<uint32_t> fit(order.begin(), order.begin()+draw);
    const std::vector<uint32_t> audit(order.begin()+draw, order.begin()+2*draw);
    if (full < initial.windows.size()) fit.push_back(uint32_t(full));
    acquire(source, fit, initial, nullptr);
    const size_t f = hits(initial, fit);
    record(trace, windows, seed, "shared", "fit", f, 0, initial, cells, nullptr, fit);
    acquire(source, audit, initial, nullptr);
    const size_t a = hits(initial, audit);
    record(trace, windows, seed, "cold", "audit", f, a, initial, cells, nullptr, audit);

    Evidence cold = initial;
    std::vector<uint32_t> neighbors;
    // An audit hit directs a small source-neighborhood check without a directory.
    for (uint32_t b : audit) {
        if (initial.windows[b].mean[rare] == 0) continue;
        for (int offset : {-1, 1, -2, 2}) {
            const int j = int(b)+offset;
            if (j < 0 || size_t(j) >= cold.windows.size() || cold.windows[j].read ||
                std::find(neighbors.begin(), neighbors.end(), uint32_t(j)) != neighbors.end())
                continue;
            neighbors.push_back(uint32_t(j));
            if (neighbors.size() == 8) break;
        }
        if (neighbors.size() == 8) break;
    }
    acquire(source, neighbors, cold, nullptr);
    record(trace, windows, seed, "cold", "neighbors", f, a, cold, cells, nullptr, neighbors);

    for (size_t b = 0; b < initial.windows.size(); ++b) {
        if (!initial.windows[b].read) continue;
        for (size_t g = 0; g < width; ++g) {
            const auto band = window_bound(catalog, b, g);
            require(initial.windows[b].mean[g] >= band.lo && initial.windows[b].mean[g] <= band.hi,
                    "observed check contradicts the catalog");
        }
    }
    if (record(trace, windows, seed, "catalog", "audit", f, a, initial, cells, &catalog, audit))
        return;

    // Only unresolved windows with possible rare signal can contribute error
    // to the rare readout. A single ordered wave resolves them.
    std::vector<uint32_t> rare_windows;
    for (uint32_t b = 0; b < initial.windows.size(); ++b)
        if (!initial.windows[b].read && window_bound(catalog, b, rare).hi > 0)
            rare_windows.push_back(b);
    acquire(source, rare_windows, initial, &catalog);
    record(trace, windows, seed, "catalog", "rare_support", f, a, initial, cells, &catalog, rare_windows);
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 5 && std::string_view(argv[1]) == "make") {
            require(atlas_sampling::make_panel_bounds(argv[2], argv[3], argv[4]), "could not build bounds");
            return 0;
        }
        require(argc == 5, "usage: cellerator_atlas_refine SOURCE INDEX BOUNDS NEW_OUTPUT_DIR"
                           " | make SOURCE EXACT_RUN_DIR BOUNDS");
        require(std::filesystem::is_regular_file(argv[2]), "provide an existing RDS index");
        const std::filesystem::path dir = argv[4];
        require(std::filesystem::create_directory(dir), "output directory must be new");
        atlas_sampling::RdsPanel source;
        ReadStats preparation;
        require(source.open(argv[1], argv[2], bound_rows, 0, preparation), "could not open indexed source");
        PanelBounds catalog;
        require(atlas_sampling::load_panel_bounds(argv[1], argv[3], catalog), "could not load bounds");
        require(source.cells() == catalog.cells && source.cells()/bound_rows >= 2*draw &&
                source.cells() <= 131072 && source.features() > feature[0], "source outside the probe shape");
        std::ofstream trace(dir/"trace.tsv"), windows(dir/"windows.tsv"), setup(dir/"setup.tsv");
        trace << std::setprecision(17) << "seed\troute\tstage\tfit_rare_hits\taudit_rare_hits"
              << "\tnew_windows\tnew_rare_hits\tgzip_bytes\tdecoded_bytes\tread_seconds"
              << "\tcommon_lo\tcommon_hi\tcommon_estimate\tcommon_relative_bound"
              << "\trare_lo\trare_hi\trare_estimate\trare_relative_bound\tcertified\n";
        windows << std::setprecision(17) << "seed\troute\tstage\twindow\tdpm1\trare\n";
        setup << "cells\twindow_rows\tindex_bytes\tcatalog_bytes\tindex_open_seconds\n"
              << source.cells() << '\t' << bound_rows << '\t' << source.index_bytes() << '\t'
              << std::filesystem::file_size(argv[3]) << '\t' << preparation.seconds << '\n';
        for (uint64_t seed : seeds) run(source, catalog, seed, trace, windows);
        trace.close(); windows.close(); setup.close();
        require(bool(trace) && bool(windows) && bool(setup), "could not save refinement results");
        std::cout << dir << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

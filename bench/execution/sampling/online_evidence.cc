#include "online_check.hh"
#include "rds_panel.hh"

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
constexpr uint32_t rows = 512;
constexpr uint32_t columns[] = {6917, 37};
constexpr size_t width = std::size(columns);
constexpr size_t last_look = atlas_sampling::online_looks[std::size(atlas_sampling::online_looks)-1];
constexpr uint64_t seeds[] = {198041, 198521, 199199, 202261, 203056, 205019, 206051, 207479};
using Panel = std::array<double, width>;
using Samples = std::array<std::vector<double>, width>;
using atlas_sampling::ReadStats;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void read_wave(atlas_sampling::RdsPanel& source, std::span<const uint32_t> wave,
               Samples& seen, Panel& tail, ReadStats& total, uint64_t seed,
               std::ofstream& windows) {
    const size_t full = source.cells()/rows, first = seen[0].size();
    const size_t tail_rows = first == 0 ? source.cells()%rows : 0;
    std::vector<uint32_t> physical(wave.begin(), wave.end());
    std::sort(physical.begin(), physical.end());
    require(std::adjacent_find(physical.begin(), physical.end()) == physical.end(), "duplicate window");
    if (tail_rows) physical.push_back(uint32_t(full));
    std::vector<double> values(physical.size()*rows*width);
    ReadStats cost;
    require(source.read(physical.data(), physical.size(), columns, width, values.data(), cost),
            "progressive RDS read failed");
    total.compressed_bytes += cost.compressed_bytes;
    total.decoded_bytes += cost.decoded_bytes;
    total.entries += cost.entries;
    total.seconds += cost.seconds;

    // No checkpoint is exposed until the complete physical wave arrives.
    for (size_t k = 0; k < physical.size(); ++k) {
        const bool is_tail = k == wave.size();
        const uint32_t window = is_tail ? uint32_t(full) : wave[k];
        const size_t slot = is_tail ? wave.size() :
            size_t(std::lower_bound(physical.begin(), physical.end(), window)-physical.begin());
        const size_t count = is_tail ? tail_rows : rows;
        const double* x = values.data()+slot*rows*width;
        long double sum[width]{};
        for (size_t i = 0; i < count; ++i)
            for (size_t g = 0; g < width; ++g) sum[g] += x[i*width+g];
        windows << seed << '\t' << first+wave.size() << '\t' << (is_tail ? -1 : int(first+k))
                << '\t' << slot << '\t' << window << '\t' << count;
        for (size_t g = 0; g < width; ++g) {
            const double mean = std::clamp(double(sum[g]/count), 0.0, 1.0);
            if (is_tail) tail[g] = mean;
            else seen[g].push_back(mean);
            windows << '\t' << mean;
        }
        windows << '\n';
    }
}

void run(atlas_sampling::RdsPanel& source, uint64_t seed, bool extended,
         std::ofstream& trace, std::ofstream& windows) {
    const size_t full = source.cells()/rows;
    const double tail_weight = double(source.cells()%rows)/source.cells();
    const double full_weight = 1 - tail_weight;
    std::vector<uint32_t> order(full);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    Samples seen;
    for (auto& sample : seen) sample.reserve(full);
    Panel tail{};
    ReadStats cost;
    size_t prior = 0;
    for (size_t n : atlas_sampling::online_looks) {
        read_wave(source, {order.data()+prior, n-prior}, seen, tail, cost, seed, windows);
        const size_t fit = prior == 0 ? atlas_sampling::online_initial_fit : prior;
        for (size_t g = 0; g < width; ++g) {
            const double* x = seen[g].data();
            const auto check = atlas_sampling::online_check(x, n, fit, full, tail_weight, tail[g]);
            const auto cs = cellerator::execution::tuning::block_mean_confidence_sequence(
                x, n, full, .05/width);
            const double lo = full_weight*cs.lower + tail_weight*tail[g];
            const double hi = full_weight*cs.upper + tail_weight*tail[g];
            const double bound = hi > 0 ? (hi-lo)/(hi+lo) : 0;
            const double center = lo > 0 ? 2*lo*hi/(lo+hi) : 0;
            trace << seed << '\t' << n << '\t' << fit << '\t' << columns[g]
                  << '\t' << n*rows+(source.cells()%rows) << '\t' << cost.compressed_bytes
                  << '\t' << cost.decoded_bytes << '\t' << cost.seconds << '\t' << check.fit_hits
                  << '\t' << check.audit_hits << '\t' << check.estimate << '\t' << check.audit_estimate
                  << '\t' << check.relative_margin << '\t' << check.ready << '\t' << lo << '\t' << hi
                  << '\t' << center << '\t' << bound << '\t' << (bound <= atlas_sampling::online_target)
                  << '\t' << (n==full) << '\n';
        }
        prior = n;
        // Keep the work curve past tentative stops. Only the first seed
        // measures the late looks and cost of completing the whole frame.
        if (!extended && n == 96) break;
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 4, "usage: cellerator_atlas_online SOURCE INDEX NEW_OUTPUT_DIR");
        require(std::filesystem::is_regular_file(argv[2]), "provide an existing RDS seek index");
        atlas_sampling::RdsPanel source;
        ReadStats prep;
        require(source.open(argv[1], argv[2], rows, 0, prep), "could not open indexed RDS");
        require(source.cells()/rows == last_look && source.features() > columns[0],
                "source outside the embryo-26 probe shape");
        const std::filesystem::path dir = argv[3];
        require(std::filesystem::create_directory(dir), "output directory must be new");
        std::ofstream trace(dir/"trace.tsv"), windows(dir/"windows.tsv"), setup(dir/"setup.tsv");
        trace << std::setprecision(17)
              << "seed\twindows\tfit_windows\tcolumn\tcells_read\tgzip_bytes\tdecoded_bytes\tread_seconds"
                 "\tfit_hits\taudit_hits\testimate\taudit_estimate\tempirical_margin\tempirical_ready"
                 "\tlower\tupper\tminimax_estimate\tcertified_margin\tcertified_ready\tcensus\n";
        windows << std::setprecision(17) << "seed\tlook\tdraw_rank\tphysical_slot\twindow\tcells\tdpm1\trare\n";
        setup << "cells\twindow_rows\tindex_bytes\tindex_open_seconds\n"
              << source.cells() << '\t' << rows << '\t' << source.index_bytes() << '\t' << prep.seconds << '\n';
        for (uint64_t seed : seeds) run(source, seed, seed == seeds[0], trace, windows);
        trace.close(); windows.close(); setup.close();
        require(bool(trace) && bool(windows) && bool(setup), "could not save online results");
        std::cout << dir << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

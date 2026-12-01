#include "online_check.hh"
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
#include <stdexcept>
#include <vector>

namespace {
using atlas_sampling::ReadStats;
constexpr uint32_t columns[] = {6917, 37};
constexpr size_t width = std::size(columns), rows = 512, read_wave = 8, replicates = 512;
constexpr size_t max_cells = 131072;
constexpr size_t planned[] = {8, 16, 24, 32, 48, 64, 96, 112, 128};
constexpr uint64_t cell_seed = 202611281, window_seed = 202611282;
using Panel = std::array<long double, width>;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

ReadStats read_reference(atlas_sampling::RdsPanel& source, double* values) {
    ReadStats total;
    const size_t blocks = (source.cells()+rows-1)/rows;
    uint32_t ids[read_wave];
    for (size_t b = 0; b < blocks; b += read_wave) {
        const size_t n = std::min(read_wave, blocks-b);
        std::iota(ids, ids+n, uint32_t(b));
        ReadStats one;
        require(source.read(ids, n, columns, width, values+b*rows*width, one),
                "ordered exact panel read failed");
        total.compressed_bytes += one.compressed_bytes;
        total.decoded_bytes += one.decoded_bytes;
        total.entries += one.entries;
        total.seconds += one.seconds;
    }
    return total;
}

struct Population {
    Panel mean{}, tail_total{}, cell_variance{}, window_variance{};
    std::array<size_t, width> positive_cells{}, positive_windows{};
    std::vector<double> window_means;
};

Population describe(const double* values, size_t cells) {
    const size_t windows = cells/rows, eligible = windows*rows;
    Population p;
    p.window_means.resize(windows*width);
    Panel full_total{};
    for (size_t b = 0; b < windows; ++b) {
        Panel total{};
        for (size_t c = b*rows; c < (b+1)*rows; ++c)
            for (size_t g = 0; g < width; ++g) {
                const double x = values[c*width+g];
                total[g] += x;
                p.positive_cells[g] += x > 0;
            }
        for (size_t g = 0; g < width; ++g) {
            full_total[g] += total[g];
            p.window_means[b*width+g] = double(total[g]/rows);
            p.positive_windows[g] += total[g] > 0;
        }
    }
    for (size_t c = eligible; c < cells; ++c)
        for (size_t g = 0; g < width; ++g) {
            const double x = values[c*width+g];
            p.tail_total[g] += x;
            p.positive_cells[g] += x > 0;
        }
    for (size_t g = 0; g < width; ++g) {
        p.mean[g] = (full_total[g]+p.tail_total[g])/cells;
        const long double mean = full_total[g]/eligible;
        long double cell_ss = 0, window_ss = 0;
        for (size_t c = 0; c < eligible; ++c) {
            const long double d = values[c*width+g]-mean;
            cell_ss += d*d;
        }
        for (size_t b = 0; b < windows; ++b) {
            const long double d = p.window_means[b*width+g]-mean;
            window_ss += d*d;
        }
        p.cell_variance[g] = cell_ss/(eligible-1);
        p.window_variance[g] = window_ss/(windows-1);
    }
    return p;
}

struct Error {
    long double sum = 0, squared = 0;
    size_t within = 0, zero = 0;
};

using PanelErrors = std::array<Error, width>;

struct PolicyOutcome {
    size_t accepted = 0, accurate = 0;
};

struct PolicyCalibration {
    PolicyOutcome look[std::size(atlas_sampling::online_looks)][width]{};
    size_t no_approximation[width]{};
};

void check_policy(const double* values, const uint32_t* order, size_t units, size_t cells,
                  const Population& p, PolicyCalibration& calibration) {
    const size_t tail = cells%rows;
    double draw[max_cells/rows];
    for (size_t g = 0; g < width; ++g) {
        for (size_t i = 0; i < units; ++i) draw[i] = values[order[i]*width+g];
        size_t fit = atlas_sampling::online_initial_fit;
        bool accepted = false;
        for (size_t i = 0; i < std::size(atlas_sampling::online_looks); ++i) {
            const size_t n = atlas_sampling::online_looks[i];
            if (n >= units) break;
            const auto c = atlas_sampling::online_check(draw, n, fit, units,
                double(tail)/cells, tail ? double(p.tail_total[g]/tail) : 0);
            if (c.ready) {
                auto& a = calibration.look[i][g];
                ++a.accepted;
                a.accurate += std::abs(c.estimate-p.mean[g]) <= atlas_sampling::online_target*p.mean[g];
                accepted = true;
                break;
            }
            fit = n;
        }
        calibration.no_approximation[g] += !accepted;
    }
}

std::vector<PanelErrors> resample(const double* values, size_t units, size_t unit_rows,
                                  size_t cells, const Population& p,
                                  const std::vector<size_t>& looks, uint64_t seed,
                                  PolicyCalibration* calibration = nullptr) {
    std::vector<PanelErrors> errors(looks.size());
    std::vector<uint32_t> order(units);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 rng(seed);
    for (size_t r = 0; r < replicates; ++r) {
        std::shuffle(order.begin(), order.end(), rng);
        if (calibration) check_policy(values, order.data(), units, cells, p, *calibration);
        Panel sample{};
        size_t seen = 0;
        for (size_t i = 0; i < looks.size(); ++i) {
            const size_t n = looks[i]*rows/unit_rows;
            for (; seen < n; ++seen)
                for (size_t g = 0; g < width; ++g) sample[g] += values[order[seen]*width+g];
            for (size_t g = 0; g < width; ++g) {
                // The population unit mean expands to all complete windows.
                // Both sampling designs observe the same short tail exactly.
                const long double mean = (sample[g]/n*(units*unit_rows)+p.tail_total[g])/cells;
                const long double e = p.mean[g] > 0 ? (mean-p.mean[g])/p.mean[g] : 0;
                auto& s = errors[i][g];
                s.sum += e;
                s.squared += e*e;
                s.within += std::abs(e) <= .10L;
                s.zero += mean == 0;
            }
        }
    }
    return errors;
}

void report(std::ofstream& out, const char* method, size_t cells, size_t unit_rows,
            const Population& p, const std::vector<size_t>& looks,
            const std::vector<PanelErrors>& errors, const Panel& variance) {
    const size_t eligible = cells/rows*rows, units = eligible/unit_rows;
    const long double mass = static_cast<long double>(eligible)/cells;
    for (size_t i = 0; i < looks.size(); ++i) {
        const size_t n = looks[i]*rows/unit_rows;
        const long double fpc = static_cast<long double>(units-n)/units;
        for (size_t g = 0; g < width; ++g) {
            const auto& e = errors[i][g];
            const long double se = mass*std::sqrt(fpc*variance[g]/n);
            out << method << '\t' << looks[i] << '\t' << n*unit_rows+cells-eligible << '\t' << columns[g]
                << '\t' << e.sum/replicates << '\t' << std::sqrt(e.squared/replicates)
                << '\t' << double(e.within)/replicates << '\t' << double(e.zero)/replicates
                << '\t' << (p.mean[g] > 0 ? se/p.mean[g] : 0) << '\n';
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 4, "usage: cellerator_atlas_randomization_reference SOURCE INDEX NEW_OUTPUT_DIR");
        namespace fs = std::filesystem;
        require(fs::is_regular_file(argv[2]), "provide an existing RDS index");
        const fs::path out = argv[3];
        require(fs::create_directory(out), "output directory must be new");

        ReadStats prep, exact;
        size_t cells;
        uint64_t index_bytes;
        std::vector<double> values;
        {
            atlas_sampling::RdsPanel source;
            require(source.open(argv[1], argv[2], rows, 0, prep), "could not open indexed source");
            cells = source.cells();
            index_bytes = source.index_bytes();
            require(cells >= 2*rows && cells <= max_cells && source.features() > columns[0],
                    "source outside the probe shape");
            values.resize((cells+rows-1)/rows*rows*width);
            exact = read_reference(source, values.data());
        }

        const Population p = describe(values.data(), cells);
        const size_t windows = cells/rows;
        std::vector<size_t> looks;
        for (size_t n : planned)
            if (n < windows) looks.push_back(n);
        looks.push_back(windows);
        const auto cell_errors = resample(values.data(), windows*rows, 1, cells, p, looks, cell_seed);
        PolicyCalibration calibration;
        const auto window_errors = resample(p.window_means.data(), windows, rows, cells, p, looks,
                                            window_seed, &calibration);

        std::ofstream matches(out/"matches.tsv"), truth(out/"truth.tsv"), setup(out/"setup.tsv"),
            window_truth(out/"window_truth.tsv"), policy(out/"policy.tsv");
        matches << std::setprecision(17) << "method\tfull_windows_equivalent\tsample_cells\tcolumn"
                << "\trelative_bias\trelative_rmse\twithin_10pct\tzero_fraction\tdesign_relative_se\n";
        report(matches, "cell_srs", cells, 1, p, looks, cell_errors, p.cell_variance);
        report(matches, "window_srs", cells, rows, p, looks, window_errors, p.window_variance);
        truth << std::setprecision(17) << "column\texact_mean\tpositive_cells\tpositive_full_windows"
              << "\twindow_vs_cell_design_effect\n";
        for (size_t g = 0; g < width; ++g) {
            const long double design_effect = p.cell_variance[g] > 0 ?
                rows*p.window_variance[g]/p.cell_variance[g] : 0;
            truth << columns[g] << '\t' << p.mean[g] << '\t' << p.positive_cells[g] << '\t'
                  << p.positive_windows[g] << '\t' << design_effect << '\n';
        }
        window_truth << std::setprecision(17) << "window\tcells\tdpm1\trare\n";
        for (size_t b = 0; b < windows; ++b)
            window_truth << b << '\t' << rows << '\t' << p.window_means[b*width] << '\t'
                         << p.window_means[b*width+1] << '\n';
        const size_t tail = cells%rows;
        if (tail)
            window_truth << windows << '\t' << tail << '\t' << p.tail_total[0]/tail << '\t'
                         << p.tail_total[1]/tail << '\n';
        policy << "column\tfirst_look\tstatus\treplicates\tcount\twithin_10pct\n";
        for (size_t g = 0; g < width; ++g) {
            for (size_t i = 0; i < std::size(atlas_sampling::online_looks); ++i) {
                const size_t n = atlas_sampling::online_looks[i];
                if (n >= windows) break;
                const auto& a = calibration.look[i][g];
                policy << columns[g] << '\t' << n << "\taccepted\t" << replicates << '\t'
                       << a.accepted << '\t' << a.accurate << '\n';
            }
            policy << columns[g] << "\t0\tno_approximation\t" << replicates << '\t'
                   << calibration.no_approximation[g] << "\t0\n";
        }
        setup << "cells\twindow_rows\tfull_windows\ttail_cells\treplicates\tcell_seed\twindow_seed"
              << "\tindex_bytes\tindex_open_seconds\texact_gzip_bytes\texact_decoded_bytes\texact_entries"
              << "\texact_read_seconds\n"
              << cells << '\t' << rows << '\t' << windows << '\t' << tail << '\t' << replicates
              << '\t' << cell_seed << '\t' << window_seed << '\t' << index_bytes << '\t' << prep.seconds
              << '\t' << exact.compressed_bytes << '\t' << exact.decoded_bytes << '\t' << exact.entries
              << '\t' << exact.seconds << '\n';
        matches.close(); truth.close(); setup.close(); window_truth.close(); policy.close();
        require(bool(matches) && bool(truth) && bool(setup) && bool(window_truth) && bool(policy),
                "could not save randomization reference");
        std::cout << out << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

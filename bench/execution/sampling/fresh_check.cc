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
constexpr uint32_t panel[] = {0, 9, 37, 113, 359, 719, 2719, 6917};
constexpr size_t width = std::size(panel), fit_size = 16, rare = 2, common = 7;
constexpr size_t limits[] = {16, 32, 64, 128, 256, 512, 768};
constexpr uint64_t seeds[] = {198041, 198521, 199199, 202261, 203056, 205019, 206051, 207479};
using Panel = std::array<double, width>;
using atlas_sampling::ReadStats;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Moment {
    double mean = 0, m2 = 0;
    size_t n = 0, hits = 0;

    void add(double x) {
        const double d = x - mean;
        mean += d / double(++n);
        m2 += d * (x - mean);
        hits += x > 0;
    }
};

double divergence(double x, double p) {
    if (p == 0) return x == 0 ? 0 : INFINITY;
    if (p == 1) return x == 1 ? 0 : INFINITY;
    const double a = x == 0 ? 0 : x * (std::log(x) - std::log(p));
    const double b = x == 1 ? 0 : (1-x) * (std::log1p(-x) - std::log1p(-p));
    return a+b;
}

// Hoeffding's convex-order comparison transfers the Bernoulli Chernoff
// bound to simple random samples of bounded fractional values without
// replacement. Return the outward endpoints of each bisection bracket.
double kl_limit(double mean, double budget, double endpoint) {
    double outside = endpoint, inside = mean;
    for (int i = 0; i < 52; ++i) {
        const double p = (inside+outside)/2;
        if (divergence(mean, p) > budget) outside = p;
        else inside = p;
    }
    return outside;
}

double log_choose(size_t n, size_t k) {
    return std::lgamma(double(n)+1) - std::lgamma(double(k)+1) - std::lgamma(double(n-k)+1);
}

double majority_p(size_t population, size_t sample, size_t hits, size_t limit) {
    const size_t most = std::min(sample, limit);
    const size_t least = sample > population-limit ? sample-(population-limit) : 0;
    const double denom = log_choose(population, sample);
    double p = 0;
    for (size_t k = std::max(hits, least); k <= most; ++k)
        p += std::exp(log_choose(limit, k) + log_choose(population-limit, sample-k) - denom);
    return std::min(1.0, p);
}

void read(atlas_sampling::RdsPanel& source, std::span<const uint32_t> blocks, uint32_t rows,
          std::vector<Panel>& means, ReadStats& totals) {
    std::vector<uint32_t> ordered(blocks.begin(), blocks.end());
    std::sort(ordered.begin(), ordered.end());
    std::vector<double> values(ordered.size()*rows*width);
    ReadStats cost;
    require(source.read(ordered.data(), ordered.size(), panel, width, values.data(), cost),
            "fresh RDS range read failed");
    totals.compressed_bytes += cost.compressed_bytes;
    totals.decoded_bytes += cost.decoded_bytes;
    totals.entries += cost.entries;
    totals.seconds += cost.seconds;
    means.assign(blocks.size(), {});
    for (size_t i = 0; i < blocks.size(); ++i) {
        const size_t offset = std::lower_bound(ordered.begin(), ordered.end(), blocks[i])-ordered.begin();
        const size_t n = std::min<size_t>(rows, source.cells() - size_t(blocks[i])*rows);
        const double* x = values.data()+offset*rows*width;
        for (size_t r = 0; r < n; ++r)
            for (size_t g = 0; g < width; ++g) means[i][g] += x[r*width+g];
        for (double& y : means[i]) y = std::clamp(y/double(n), 0.0, 1.0);
    }
}

void run(atlas_sampling::RdsPanel& source, uint32_t rows, uint64_t seed, bool extended, bool coalesced,
         std::ofstream& trace, std::ofstream& features) {
    const size_t full = source.cells()/rows, tail_rows = source.cells()%rows, left = full-fit_size;
    const double block_mass = double(rows)/source.cells(), tail_mass = double(tail_rows)/source.cells();
    const double left_mass = double(left)*block_mass;
    std::vector<uint32_t> order(full);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    std::vector<uint32_t> fit(order.begin(), order.begin()+fit_size);
    if (tail_rows) fit.push_back(uint32_t(full));

    // Conditional on the fit IDs, the remaining order is uniform. A combined
    // read reserves the first audit prefix in advance and keeps its outputs
    // out of the fit.
    const size_t fit_count = fit.size();
    if (coalesced)
        fit.insert(fit.end(), order.begin()+fit_size, order.begin()+fit_size+limits[0]);
    std::vector<Panel> means, buffered_audit;
    ReadStats cost;
    read(source, fit, rows, means, cost);
    if (coalesced) {
        buffered_audit.assign(means.begin()+fit_count, means.end());
        means.resize(fit_count);
    }
    Panel guess{}, known{};
    std::array<size_t, width> fit_hits{};
    for (size_t g = 0; g < width; ++g) {
        double sum = 0;
        for (size_t b = 0; b < fit_size; ++b) {
            sum += means[b][g];
            fit_hits[g] += means[b][g] > 0;
        }
        const double tail = tail_rows ? means.back()[g] : 0;
        known[g] = block_mass*sum + tail_mass*tail;
        guess[g] = block_mass*double(full)*sum/double(fit_size) + tail_mass*tail;
        fit_hits[g] += tail > 0;
    }
    const uint64_t initial_bytes = cost.compressed_bytes, initial_decoded = cost.decoded_bytes;
    std::array<Moment, width> auditor{};
    size_t seen = 0;
    const double alpha = .05 / double(width * std::size(limits));
    for (size_t look = 0; look < std::size(limits); ++look) {
        const size_t n = std::min(limits[look], left);
        if (n == seen) break;
        if (coalesced && !look) means.swap(buffered_audit);
        else read(source, {order.data()+fit_size+seen, n-seen}, rows, means, cost);
        seen = n;
        for (const Panel& x : means)
            for (size_t g = 0; g < width; ++g) auditor[g].add(x[g]);

        double gap_sq = 0, proxy_sq = 0, bound_sq = 0, max_proxy = 0, max_bound = 0, relative = INFINITY;
        for (size_t g = 0; g < width; ++g) {
            const auto& a = auditor[g];
            const double center = known[g] + left_mass*a.mean;
            const double se = left_mass * std::sqrt((1-double(n)/double(left)) *
                std::max(a.m2, 0.0)/(double(n)*double(n-1)));
            const double gap = std::abs(guess[g]-center), proxy = gap+2*se;
            const double lo = std::max(known[g]+block_mass*double(n)*a.mean,
                known[g]+left_mass*kl_limit(a.mean, std::log(2/alpha)/double(n), 0));
            const double hi = std::min(known[g]+block_mass*(double(n)*a.mean+double(left-n)),
                known[g]+left_mass*kl_limit(a.mean, std::log(2/alpha)/double(n), 1));
            const double bound = hi >= lo ? std::max(std::abs(guess[g]-lo), std::abs(guess[g]-hi))
                : std::max(std::abs(guess[g]-known[g]), std::abs(guess[g]-(known[g]+left_mass)));
            gap_sq += gap*gap;
            proxy_sq += proxy*proxy;
            bound_sq += bound*bound;
            max_proxy = std::max(max_proxy, proxy);
            max_bound = std::max(max_bound, bound);
            if (g == common && guess[g]>0) relative = proxy/guess[g];
            features << rows << '\t' << seed << '\t' << n << '\t' << panel[g] << '\t'
                     << guess[g] << '\t' << center << '\t' << proxy << '\t' << bound << '\t'
                     << fit_hits[g] << '\t' << a.hits << '\n';
        }
        const double rms_proxy = std::sqrt(proxy_sq/width), rms_bound = std::sqrt(bound_sq/width);
        const bool empirical = rms_proxy <= .02 && max_proxy <= .05;
        const bool certified = rms_bound <= .02 && max_bound <= .05;
        double p = -1;
        if (!look) {
            // One predeclared test for col 6917. The null is that at most half
            // the physical sampling units contain a positive value.
            const size_t half = (full+(tail_rows!=0))/2;
            p = fit_hits[common]>half ? 0 : majority_p(left, n, auditor[common].hits, half-fit_hits[common]);
        }
        trace << rows << '\t' << seed << '\t' << extended << '\t' << fit_size << '\t' << tail_rows
              << '\t' << n << '\t' << initial_bytes << '\t' << initial_decoded
              << '\t' << cost.compressed_bytes << '\t' << cost.decoded_bytes << '\t' << cost.seconds
              << '\t' << std::sqrt(gap_sq/width) << '\t' << rms_proxy << '\t' << rms_bound
              << '\t' << empirical << '\t' << certified << '\t' << relative << '\t' << p
              << '\t' << fit_hits[rare] << '\t' << auditor[rare].hits << '\n';
        if (certified || seen == left) break;
        if (coalesced ? relative <= .10 || n >= 32 : empirical && !extended) break;
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const bool coalesced = argc == 5 && std::string_view(argv[4]) == "--coalesced";
        require(argc == 4 || coalesced,
                "usage: cellerator_atlas_fresh_check SOURCE.rds EXISTING_INDEX NEW_OUTPUT_DIR [--coalesced]");
        require(std::filesystem::is_regular_file(argv[2]), "provide an existing RDS index");
        const std::filesystem::path dir = argv[3];
        require(std::filesystem::create_directory(dir), "output directory must be new");
        std::ofstream trace(dir/"check.tsv"), features(dir/"features.tsv"), setup(dir/"setup.tsv");
        trace << std::setprecision(17)
              << "rows\tseed\textended\tfit_blocks\ttail_cells\taudit_blocks\tinitial_gzip_bytes\tinitial_decoded_bytes"
                 "\ttotal_gzip_bytes\ttotal_decoded_bytes\tread_seconds\trms_gap\trms_proxy\trms_bound"
                 "\tempirical_stop\tcertified_stop\tcommon_relative_proxy\tcommon_majority_p"
                 "\trare_fit_hits\trare_audit_hits\n";
        features << std::setprecision(17)
                 << "rows\tseed\taudit_blocks\tcolumn\tfrozen\tfresh_estimate\tproxy\tbound\tfit_hits\taudit_hits\n";
        setup << "rows\tcells\tindex_bytes\tsetup_seconds\n";
        for (uint32_t rows : {32, 512}) {
            atlas_sampling::RdsPanel source;
            ReadStats preparation;
            require(source.open(argv[1], argv[2], rows, 0, preparation), "could not open indexed RDS");
            require(source.cells()/rows >= fit_size+16 && source.cells() <= 131072 &&
                    source.features() > panel[width-1], "source outside bounded probe shape");
            setup << rows << '\t' << source.cells() << '\t' << source.index_bytes() << '\t'
                  << preparation.seconds << '\n';
            for (uint64_t seed : seeds)
                run(source, rows, seed, !coalesced && seed==seeds[0], coalesced, trace, features);
        }
        trace.close(); features.close(); setup.close();
        require(bool(trace) && bool(features) && bool(setup), "could not save fresh checks");
        std::cout << dir << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

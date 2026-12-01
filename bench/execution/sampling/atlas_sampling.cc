#include "rds_panel.hh"
#include "progressive_blocks.hh"
#ifdef ATLAS_SAMPLING_CUDA
#include "cuda_fold.hh"
#endif

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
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
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <vector>

namespace {
namespace stats = cellerator::execution::tuning;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using atlas_sampling::ReadStats;

constexpr size_t width = 8;
constexpr uint32_t panel[width] = {0, 9, 37, 113, 359, 719, 2719, 6917};
constexpr size_t wave_blocks = 128;
using Panel = std::array<double, width>;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int number(std::string_view arg) {
    int value = 0;
    const auto result = std::from_chars(arg.data(), arg.data() + arg.size(), value);
    require(result.ec == std::errc{} && result.ptr == arg.data() + arg.size(), "expected an integer option");
    return value;
}

struct Cost {
    uint64_t compressed = 0, decoded = 0, entries = 0, exchange = 0;
    double read_seconds = 0, fold_seconds = 0, kernel_seconds = 0;
};

struct Source {
    atlas_sampling::RdsPanel rds;
    bool synthetic = false, rare = false;
    uint32_t rows = 0, cells = 0;
    size_t blocks = 0;
    uint64_t bytes = 0, index_bytes = 0;
    std::vector<double> values;

    size_t cell_count(size_t block) const {
        return std::min<size_t>(rows, cells - block * rows);
    }

    void read(std::span<const uint32_t> ids, Cost& cost) {
        if (ids.empty()) return;
        require(ids.size() <= wave_blocks, "read exceeds provisioned wave");
        if (synthetic) {
            const auto start = Clock::now();
            for (size_t i = 0; i < ids.size(); ++i) {
                const size_t block = ids[i], n = cell_count(block);
                double* p = values.data() + i * rows * width;
                for (size_t r = 0; r < rows; ++r) {
                    for (size_t g = 0; g < width; ++g) {
                        const double base = 0.018 * double(g+1)
                            + 0.003 * double((block/17+r/8+g)%7);
                        p[r*width+g] = r >= n ? 0 :
                            rare && block%97 == 0 && g == 0 ? 1 : base;
                    }
                }
                cost.decoded += n * width * sizeof(double);
                cost.entries += n * width;
            }
            cost.read_seconds += elapsed(start);
            return;
        }
        ReadStats io;
        require(rds.read(ids.data(), ids.size(), panel, width, values.data(), io),
                "RDS panel read failed");
        cost.compressed += io.compressed_bytes;
        cost.decoded += io.decoded_bytes;
        cost.entries += io.entries;
        cost.read_seconds += io.seconds;
    }
};

struct Query {
    const char* name;
    const char* contract;
    int64_t focal_cell = -1;
    std::vector<double> mass;
};

std::vector<Query> queries(const Source& source) {
    std::vector<Query> result = {
        {"regional", "regional", -1, {}},
        {"regional_reweighted", "regional", -1, {}},
        {"focal_window", "focal", source.cells/2, {}},
        {"sentinel", "focal", 0, {}}
    };
    const size_t n = source.blocks;
    for (auto& q : result) q.mass.resize(n);
    for (size_t b = 0; b < n; ++b) {
        const double count = double(source.cell_count(b));
        result[0].mass[b] = count;
        result[1].mass[b] = b < n/8 ? 0 : count * (b < n/2 ? 0.75 : 1.25);
        result[2].mass[b] = b >= n/4 && b < n-n/4 ? count : 0;
    }
    result[3].mass[0] = 1;
    for (auto& q : result) {
        const double mass = std::accumulate(q.mass.begin(), q.mass.end(), 0.0);
        for (double& w : q.mass) w /= mass;
    }
    return result;
}

struct Cache {
    std::vector<uint8_t> present;
    std::vector<Panel> mean;
    explicit Cache(size_t n) : present(n), mean(n) {}
};

std::vector<Panel> exact(Source& source, const std::vector<Query>& q, Cost& cost,
                         Cache& cache, double& summary_seconds) {
    std::vector<Panel> out(q.size());
    std::array<uint32_t, wave_blocks> ids{};
    for (size_t b = 0; b < source.blocks; b += wave_blocks) {
        const size_t n = std::min(wave_blocks, source.blocks-b);
        for (size_t i = 0; i < n; ++i) ids[i] = uint32_t(b+i);
        source.read({ids.data(), n}, cost);
        const auto start = Clock::now();
        for (size_t i = 0; i < n; ++i) {
            const size_t cells = source.cell_count(b+i);
            const double* x = source.values.data() + i*source.rows*width;
            for (size_t k = 0; k < q.size(); ++k) {
                const double w = q[k].mass[b+i] / double(cells);
                if (w == 0) continue;
                for (size_t r = 0; r < cells; ++r)
                    for (size_t g = 0; g < width; ++g) out[k][g] += w*x[r*width+g];
            }
        }
        cost.fold_seconds += elapsed(start);
        const auto summary_start = Clock::now();
        for (size_t i = 0; i < n; ++i) {
            const size_t count = source.cell_count(b+i);
            const double* x = source.values.data() + i*source.rows*width;
            auto& row = cache.mean[b+i];
            for (size_t r = 0; r < count; ++r)
                for (size_t g = 0; g < width; ++g) row[g] += x[r*width+g];
            for (double& y : row) y = std::clamp(y/double(count), 0.0, 1.0);
            cache.present[b+i] = 1;
        }
        summary_seconds += elapsed(summary_start);
    }
    return out;
}

// The file is read back within the same immutable source session.
uint64_t save_cache(const fs::path& path, const Cache& cache) {
    std::ofstream out(path);
    out << "atlas-block-means-v1 " << cache.mean.size() << ' ' << width << '\n'
        << std::setprecision(17);
    for (size_t b = 0; b < cache.mean.size(); ++b) {
        if (!cache.present[b]) continue;
        out << b;
        for (double x : cache.mean[b]) out << ' ' << x;
        out << '\n';
    }
    out.close();
    require(bool(out), "could not save cache");
    return fs::file_size(path);
}

Cache load_cache(const fs::path& path, size_t blocks) {
    std::ifstream in(path);
    size_t stored_blocks, stored_width;
    std::string version;
    require(bool(in >> version >> stored_blocks >> stored_width)
         && version == "atlas-block-means-v1" && stored_blocks == blocks && stored_width == width,
         "invalid cache header");
    Cache cache(blocks);
    size_t b;
    while (in >> b) {
        require(b < blocks && !cache.present[b], "invalid cache identity");
        for (double& x : cache.mean[b])
            require(bool(in >> x) && x >= 0 && x <= 1, "invalid cache value");
        cache.present[b] = 1;
    }
    require(in.eof(), "invalid cache record");
    return cache;
}

struct Look {
    size_t sampled = 0, known = 0, support = 0, cells_read = 0;
    Cost cost;
    double seconds = 0, rms_bound = 0, sentinel_bound = 0;
    bool accept = false;
    Panel estimate{}, lower{}, upper{};
};

struct Fold {
#ifdef ATLAS_SAMPLING_CUDA
    atlas_sampling::CudaFold gpu;
#endif
    bool cuda = false;
    double check = 0;
    std::vector<double> sums = std::vector<double>(wave_blocks * width);

    void open(int device, size_t rows) {
        if (device < 0) return;
#ifdef ATLAS_SAMPLING_CUDA
        require(gpu.provision(device, wave_blocks, rows, width), "could not provision CUDA fold");
        cuda = true;
#else
        (void)rows;
        require(false, "this probe was built without CUDA");
#endif
    }

    void means(Source& source, std::span<const uint32_t> ids, Cost& cost) {
        if (ids.empty()) return;
        const auto start = Clock::now();
#ifdef ATLAS_SAMPLING_CUDA
        if (cuda) {
            atlas_sampling::FoldStats timing;
            require(gpu.reduce(source.values.data(), ids.size(), sums.data(), timing), "CUDA fold failed");
            cost.exchange += timing.exchanged_bytes;
            cost.kernel_seconds += timing.kernel_seconds;
        }
#endif
        for (size_t i = 0; i < ids.size(); ++i) {
            const size_t n = source.cell_count(ids[i]);
            const double* x = source.values.data() + i*source.rows*width;
            Panel scalar{};
            for (size_t r = 0; r < n; ++r)
                for (size_t g = 0; g < width; ++g) scalar[g] += x[r*width+g];
            for (size_t g = 0; g < width; ++g) {
                double& y = sums[i*width+g];
                if (cuda) check = std::max(check, std::abs(y-scalar[g]));
                else y = scalar[g];
                y = std::clamp(y/double(n), 0.0, 1.0);
            }
        }
        cost.fold_seconds += elapsed(start);
    }
};

std::vector<Look> sample(Source& source, Fold& fold, const Query& query,
                         uint64_t seed, const Cache* before, Cache* after) {
    const auto start = Clock::now();
    std::vector<uint32_t> pending;
    size_t known_blocks = 0, cells_read = 0;
    Panel known{}, observed{};
    double high = 0, remaining = 0;
    for (uint32_t b = 0; b < source.blocks; ++b) {
        const double mass = query.mass[b];
        if (mass == 0) continue;
        pending.push_back(b);
        if (before && before->present[b]) {
            ++known_blocks;
            for (size_t g = 0; g < width; ++g) known[g] += mass*before->mean[b][g];
        } else {
            high = std::max(high, mass);
            remaining += mass;
        }
    }
    // Couple the replay orders before removing cache hits. The replay seed is
    // independent of the sample that filled the cache.
    std::mt19937_64 rng(seed);
    std::shuffle(pending.begin(), pending.end(), rng);
    if (before)
        std::erase_if(pending, [&](uint32_t block) { return before->present[block]; });
    const size_t m = pending.size();
    const size_t max_looks = 2 + (m+wave_blocks-1)/wave_blocks;
    // The declared trace contains seven sampling arms, including the sentinel.
    const double failure = 0.05 / double(max_looks * width * 7);
    stats::BlockMoment moment[width]{};
    std::array<uint32_t, wave_blocks> io_ids{};
    std::array<size_t, wave_blocks> positions{};
    std::vector<Look> looks;
    Cost cost;
    size_t sample_count = 0;
    while (true) {
        Look row;
        row.sampled = sample_count;
        row.known = known_blocks;
        row.support = m+known_blocks;
        row.cells_read = cells_read;
        row.cost = cost;
        double squared = 0;
        for (size_t g = 0; g < width; ++g) {
            const auto interval = stats::block_mean_interval(moment[g], m, high, failure);
            // Intersect with the exact observed sum and the known unopened mass.
            // The allowance covers sequential FP64 mass accumulation.
            const double slack = 8 * double(source.blocks) * std::numeric_limits<double>::epsilon();
            const double exact_lower = known[g]+observed[g]-slack;
            const double exact_upper = known[g]+observed[g]+std::max(0.0, remaining)+slack;
            const double lower = std::max(exact_lower, known[g]+double(m)*interval.lower-slack);
            const double upper = std::min(exact_upper, known[g]+double(m)*interval.upper+slack);
            // An empty statistical intersection supplies no stopping evidence.
            row.lower[g] = sample_count == m ? known[g]+observed[g] : lower <= upper ? lower : exact_lower;
            row.upper[g] = sample_count == m ? row.lower[g] : lower <= upper ? upper : exact_upper;
            row.estimate[g] = std::clamp(known[g]+double(m)*interval.estimate,
                                        row.lower[g], row.upper[g]);
            const double radius = std::max(row.estimate[g]-row.lower[g],
                                           row.upper[g]-row.estimate[g]);
            squared += radius*radius;
            if (g == 0 || query.name == std::string_view("sentinel"))
                row.sentinel_bound = std::max(row.sentinel_bound, radius);
        }
        row.rms_bound = std::sqrt(squared/double(width));
        row.accept = row.rms_bound <= .02 && row.sentinel_bound <= .05;
        row.seconds = elapsed(start);
        looks.push_back(row);
        if (row.accept || sample_count == m) break;

        const size_t n = std::min(m-sample_count, sample_count ? wave_blocks : size_t(16));
        for (size_t k = 0; k < n; ++k) io_ids[k] = pending[sample_count+k];
        std::sort(io_ids.begin(), io_ids.begin()+n);
        for (size_t k = 0; k < n; ++k) {
            positions[k] = size_t(std::lower_bound(io_ids.begin(), io_ids.begin()+n,
                                                   pending[sample_count+k])-io_ids.begin());
        }
        source.read({io_ids.data(), n}, cost);
        fold.means(source, {io_ids.data(), n}, cost);
        for (size_t k = 0; k < n; ++k) {
            const uint32_t b = pending[sample_count+k];
            const double* x = fold.sums.data()+positions[k]*width;
            const double mass = query.mass[b];
            for (size_t g = 0; g < width; ++g) {
                const double y = mass*x[g];
                observed[g] += y;
                stats::observe(moment[g], y);
                if (after) after->mean[b][g] = x[g];
            }
            if (after) after->present[b] = 1;
            remaining -= mass;
            cells_read += source.cell_count(b);
        }
        sample_count += n;
    }
    return looks;
}

bool write_trace(std::ofstream& out, const char* route, const Query& query,
                 const std::vector<Look>& looks, const Panel& reference) {
    bool certified = false;
    for (const auto& row : looks) {
        double squared = 0, max_sentinel = 0;
        bool covers = true;
        for (size_t g = 0; g < width; ++g) {
            const double e = std::abs(row.estimate[g]-reference[g]);
            squared += e*e;
            if (g == 0 || query.name == std::string_view("sentinel"))
                max_sentinel = std::max(max_sentinel, e);
            covers = covers && reference[g] >= row.lower[g]-1e-10
                            && reference[g] <= row.upper[g]+1e-10;
        }
        const double rms = std::sqrt(squared/double(width));
        certified = row.accept && rms <= .02 && max_sentinel <= .05;
        out << route << '\t' << query.name << '\t' << query.contract
            << '\t' << row.sampled << '\t' << row.known << '\t' << row.support
            << '\t' << row.cells_read << '\t' << row.cost.compressed << '\t' << row.cost.decoded
            << '\t' << row.cost.entries << '\t' << row.cost.exchange
            << '\t' << row.seconds << '\t' << row.cost.read_seconds
            << '\t' << row.cost.fold_seconds << '\t' << row.cost.kernel_seconds
            << '\t' << row.rms_bound << '\t' << row.sentinel_bound
            << '\t' << rms << '\t' << max_sentinel << '\t' << row.accept << '\t' << covers << '\n';
    }
    return certified;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc >= 3 && argc <= 8,
                "usage: cellerator_atlas_sampling <synthetic|rare|SOURCE.rds> NEW_OUTPUT_DIR "
                "[BLOCK_ROWS [MAX_CELLS [CUDA_DEVICE [INDEX_PATH [SEED]]]]]");
        const std::string path = argv[1];
        const fs::path dir = argv[2];
        const int rows = argc > 3 ? number(argv[3]) : 32;
        const int limit = argc > 4 ? number(argv[4]) : 100000;
        const int device = argc > 5 ? number(argv[5]) : -1;
        const int seed = argc > 7 ? number(argv[7]) : 198041;
        require(rows >= 8 && rows <= 128 && limit >= rows && limit <= 131072 && device >= -1 && seed >= 0,
                "probe limits: 8 to 128 rows, at most 131072 cells, device >= -1, seed >= 0");
        require(fs::create_directory(dir), "output directory must be new");
        const std::string index = argc > 6 ? argv[6] : (dir/"reader.idx").string();
        Source source;
        source.synthetic = path == "synthetic" || path == "rare";
        source.rare = path == "rare";
        source.rows = uint32_t(rows);
        ReadStats prep;
        if (source.synthetic) {
            source.cells = uint32_t(limit);
        } else {
            constexpr uint64_t spacing = 2*1024*1024;
            require(source.rds.open(path.c_str(), index.c_str(), source.rows, spacing, prep),
                    "could not prepare RDS and its index");
            require(panel[width-1] < source.rds.features(), "source has too few features for the panel");
            const uint32_t total = source.rds.cells();
            source.cells = total <= uint32_t(limit) ? total : uint32_t(limit/rows*rows);
            source.bytes = source.rds.source_bytes();
            source.index_bytes = source.rds.index_bytes();
        }
        require(source.cells > 0, "empty source");
        source.blocks = (size_t(source.cells)+source.rows-1)/source.rows;
        source.values.resize(wave_blocks*source.rows*width);
        const auto q = queries(source);
        Cost exact_cost;
        Cache exact_cache(source.blocks);
        double exact_summary_seconds = 0;
        const auto exact_start = Clock::now();
        const auto reference = exact(source, q, exact_cost, exact_cache, exact_summary_seconds);
        const double exact_seconds = elapsed(exact_start)-exact_summary_seconds;
        std::ofstream ref_file(dir/"reference.tsv");
        ref_file << std::setprecision(17) << "query\tcontract\tfocal_cell\tcolumn\tvalue\n";
        for (size_t k = 0; k < q.size(); ++k)
            for (size_t g = 0; g < width; ++g)
                ref_file << q[k].name << '\t' << q[k].contract << '\t' << q[k].focal_cell
                         << '\t' << (source.synthetic ? g : panel[g]) << '\t' << reference[k][g] << '\n';
        ref_file.close();
        require(bool(ref_file), "could not save the reference");
        std::ofstream weights(dir/"weights.tsv");
        weights << std::setprecision(17) << "query\tblock\tfirst_cell\tcells\tmass\n";
        for (const auto& query : q)
            for (size_t b = 0; b < source.blocks; ++b)
                if (query.mass[b] > 0)
                    weights << query.name << '\t' << b << '\t' << b*source.rows
                            << '\t' << source.cell_count(b) << '\t' << query.mass[b] << '\n';
        weights.close();
        require(bool(weights), "could not save query weights");

        Fold fold;
        fold.open(device, source.rows);
        std::ofstream trace(dir/"trace.tsv");
        trace << std::setprecision(17)
              << "route\tquery\tcontract\tsampled_blocks\tcached_blocks\tsupport_blocks\trequested_cells"
                 "\tcompressed_bytes\tdecoded_bytes\tentries\texchange_bytes\tseconds\tread_seconds"
                 "\tfold_seconds\tkernel_seconds\trms_bound\tsentinel_bound\trms_error\tsentinel_error"
                 "\tstop\tinterval_covers\n";
        Cache generated(source.blocks);
        const auto seed_looks = sample(source, fold, q[0], uint64_t(seed), nullptr, &generated);
        bool ok = write_trace(trace, "one_off", q[0], seed_looks, reference[0]);
        const auto save_start = Clock::now();
        const uint64_t cache_bytes = save_cache(dir/"summary.tsv", generated);
        const double cache_write_seconds = elapsed(save_start);
        const auto load_start = Clock::now();
        const Cache cached = load_cache(dir/"summary.tsv", source.blocks);
        const double cache_read_seconds = elapsed(load_start);
        require(cached.present == generated.present && cached.mean == generated.mean, "cache round trip differs");
        const auto exact_save = Clock::now();
        const uint64_t exact_cache_bytes = save_cache(dir/"exact_summary.tsv", exact_cache);
        const double exact_write_seconds = elapsed(exact_save);
        const auto exact_load = Clock::now();
        const Cache exact_cached = load_cache(dir/"exact_summary.tsv", source.blocks);
        const double exact_read_seconds = elapsed(exact_load);
        require(exact_cached.present == exact_cache.present && exact_cached.mean == exact_cache.mean,
                "exact cache round trip differs");
        for (size_t k = 1; k < q.size(); ++k) {
            const uint64_t query_seed = uint64_t(seed)+1009*k;
            const auto cold = sample(source, fold, q[k], query_seed, nullptr, nullptr);
            const auto warm = sample(source, fold, q[k], query_seed, &cached, nullptr);
            ok &= write_trace(trace, "empty_cache", q[k], cold, reference[k]);
            ok &= write_trace(trace, "summary_cache", q[k], warm, reference[k]);
            const auto ready = sample(source, fold, q[k], query_seed, &exact_cached, nullptr);
            require(ready.size() == 1 && ready.back().sampled == 0, "complete summary read source");
            ok &= write_trace(trace, "exact_summary_cache", q[k], ready, reference[k]);
        }
        require(fold.check <= 1e-10, "CPU and GPU block sums disagree");
        trace.close();
        require(bool(trace), "could not save the sample trace");
        struct stat input{};
        if (!source.synthetic) require(stat(path.c_str(), &input) == 0, "could not identify source file");
        std::ofstream run(dir/"run.tsv");
        run << std::setprecision(17) << "metric\tvalue\n"
            << "source\t" << path << "\nsource_inode\t" << input.st_ino
            << "\nsource_mtime_ns\t" << input.st_mtim.tv_sec << '.' << input.st_mtim.tv_nsec
            << "\nsource_bytes\t" << source.bytes << "\nindex_path\t" << (source.synthetic ? "" : index)
            << "\nindex_bytes\t" << source.index_bytes << "\nindex_prep_compressed_bytes\t"
            << prep.compressed_bytes << "\nindex_prep_decoded_bytes\t" << prep.decoded_bytes
            << "\nindex_prep_seconds\t" << prep.seconds
            << "\ncells\t" << source.cells << "\nblock_rows\t" << source.rows
            << "\nseed\t" << seed
            << "\nnormalization_target\t" << (source.synthetic ? 0 : 10000)
            << "\nexact_compressed_bytes\t" << exact_cost.compressed
            << "\nexact_decoded_bytes\t" << exact_cost.decoded
            << "\nexact_entries\t" << exact_cost.entries
            << "\nexact_read_seconds\t" << exact_cost.read_seconds
            << "\nexact_seconds\t" << exact_seconds
            << "\nexact_summary_bytes\t" << exact_cache_bytes
            << "\nexact_summary_fold_seconds\t" << exact_summary_seconds
            << "\nexact_summary_write_seconds\t" << exact_write_seconds
            << "\nexact_summary_read_seconds\t" << exact_read_seconds
            << "\nsummary_bytes\t" << cache_bytes
            << "\nsummary_write_seconds\t" << cache_write_seconds
            << "\nsummary_read_seconds\t" << cache_read_seconds
            << "\nmax_cpu_gpu_sum_error\t" << fold.check
            << "\nall_stopped_within_tolerance\t" << ok << '\n';
        run.close();
        require(bool(run), "could not save run details");
        std::cout << dir << " cells=" << source.cells << " exact_decoded=" << exact_cost.decoded
                  << " first_query_blocks=" << seed_looks.back().sampled << '/' << source.blocks
                  << " all_stopped_within_tolerance=" << ok << '\n';
        return ok ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

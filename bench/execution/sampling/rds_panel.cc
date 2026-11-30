#include "rds_panel.hh"

#include <Cellerator/memory/view.hh>
#include <Cellerator/tensor/base/compressed.hh>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <sys/stat.h>
#include <vector>

import cellerator.io.rds;

namespace atlas_sampling {
namespace {
namespace rds = cellerator::io::rds;
using Clock = std::chrono::steady_clock;
constexpr cellerator::memory::placement host{cellerator::memory::domain::host};

bool check(rds::Status status, const char* operation) {
    if (status == rds::Status::ok) return true;
    std::fprintf(stderr, "%s failed with RDS status %d\n", operation, int(status));
    return false;
}

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
} // namespace

struct RdsPanel::State {
    rds::RdsFile file;
    rds::ReadContext context;
    rds::FileInfo info;
    uint32_t block_rows = 0;
    std::vector<rds::ColumnRange> ranges;
    std::vector<rds::ReadRun> runs;
    std::vector<double> values;
    std::vector<int32_t> indices, offsets;
    std::vector<uint32_t> feature_to_panel, mapped_features;
};

RdsPanel::RdsPanel() = default;
RdsPanel::~RdsPanel() = default;

bool RdsPanel::open(const char* path, const char* index_path, uint32_t block_rows,
                    uint64_t checkpoint_bytes, ReadStats& preparation) {
    preparation = {};
    if (!path || !index_path || !block_rows) return false;
    const auto start = Clock::now();
    auto next = std::make_unique<State>();
    struct stat index_info{};
    if (::stat(index_path, &index_info) != 0) {
        if (errno != ENOENT) {
            std::perror("stat RDS index");
            return false;
        }
        rds::IoStats io{};
        const auto status = checkpoint_bytes
            ? rds::build_index(path, index_path, checkpoint_bytes, io)
            : rds::build_index(path, index_path, io);
        preparation = {io.compressed_bytes, io.decoded_bytes, 0, elapsed(start)};
        if (!check(status, "build RDS index")) return false;
    }
    if (!check(next->file.open(path, index_path), "open RDS source") ||
        !check(next->context.prepare_transfer(next->file, rds::TransferMode::numeric),
               "prepare RDS transfer")) return false;
    next->info = next->file.info();
    next->block_rows = block_rows;
    next->feature_to_panel.assign(next->info.rows, UINT32_MAX);
    state_ = std::move(next);
    preparation.seconds = elapsed(start);
    return true;
}

uint32_t RdsPanel::cells() const { return state_ ? state_->info.columns : 0; }
uint32_t RdsPanel::features() const { return state_ ? state_->info.rows : 0; }
uint64_t RdsPanel::source_bytes() const { return state_ ? state_->info.source_bytes : 0; }
uint64_t RdsPanel::index_bytes() const { return state_ ? state_->info.index_bytes : 0; }

bool RdsPanel::cell_lengths(uint64_t* out, size_t count) const {
    return state_ && count == cells() &&
        check(state_->file.cell_lengths({0, cells()}, {out, count, host}), "read indexed cell lengths");
}

bool RdsPanel::verify_cell_names(const std::string* expected, size_t count, ReadStats& cost) const {
    cost = {};
    if (!state_ || count != cells()) return false;
    const auto start = Clock::now();
    rds::ReadContext names;
    if (!check(names.prepare_transfer(state_->file), "prepare RDS names")) return false;
    size_t capacity = 0;
    for (size_t i = 0; i < count; ++i) capacity += expected[i].size()+1;
    std::vector<char> bytes(capacity);
    std::vector<rds::AxisName> found(count);
    size_t needed = 0;
    if (!check(names.read_names_into(rds::Axis::cells, {0, cells()}, {found.data(), count, host},
                                    {bytes.data(), bytes.size(), host}, needed), "read RDS names")) return false;
    const auto io = names.stats();
    cost = {io.compressed_bytes, io.decoded_bytes, 0, elapsed(start)};
    for (size_t i = 0; i < count; ++i)
        if (!found[i].text || expected[i].compare(0, expected[i].size(), found[i].text, found[i].size) != 0)
            return false;
    return true;
}

bool RdsPanel::read(const uint32_t* blocks, size_t count, const uint32_t* panel,
                    size_t width, double* out, ReadStats& cost) {
    cost = {};
    if (!state_) return false;
    if (!count) return true;
    auto& s = *state_;
    const size_t stride = s.block_rows;
    if (!blocks || !panel || !out || !width || width > s.info.rows ||
        count > SIZE_MAX / stride || count*stride > SIZE_MAX / sizeof(double) / width) return false;

    const auto start = Clock::now();
    s.ranges.resize(count);
    s.runs.resize(count);
    for (size_t j = 0; j < count; ++j) {
        const uint64_t first = uint64_t(blocks[j])*s.block_rows;
        if (first >= s.info.columns || (j && blocks[j] <= blocks[j-1])) return false;
        s.ranges[j] = {uint32_t(first), std::min(s.block_rows, s.info.columns - uint32_t(first))};
    }
    const bool same_panel = s.mapped_features.size() == width &&
                            std::equal(s.mapped_features.begin(), s.mapped_features.end(), panel);
    if (!same_panel) {
        for (uint32_t g : s.mapped_features) s.feature_to_panel[g] = UINT32_MAX;
        s.mapped_features.clear();
        for (size_t j = 0; j < width; ++j) {
            const uint32_t g = panel[j];
            if (g >= s.info.rows || s.feature_to_panel[g] != UINT32_MAX) return false;
            s.mapped_features.push_back(g);
            s.feature_to_panel[g] = uint32_t(j);
        }
    }

    rds::PreparedRead plan;
    if (!check(s.file.prepare_read(s.ranges.data(), count,
                                  {s.runs.data(), s.runs.size(), host}, plan),
               "prepare source-ordered RDS blocks")) return false;
    const auto req = plan.requirements();
    if (s.values.size() < req.entries) s.values.resize(req.entries);
    if (s.indices.size() < req.entries) s.indices.resize(req.entries);
    if (s.offsets.size() < req.offsets) s.offsets.resize(req.offsets);
    const auto before = s.context.stats();
    rds::CscView matrix;
    const auto status = s.context.read_into(plan,
        {s.values.data(), s.values.size(), host}, {s.indices.data(), s.indices.size(), host},
        {s.offsets.data(), s.offsets.size(), host}, matrix);
    const auto after = s.context.stats();
    cost = {after.compressed_bytes - before.compressed_bytes,
            after.decoded_bytes - before.decoded_bytes, req.entries, elapsed(start)};
    if (!check(status, "read RDS blocks")) return false;

    std::fill_n(out, count*stride*width, 0.0);
    constexpr double scale = 10000.0;
    const double log_scale = std::log1p(scale);
    for (size_t row = 0; row < req.columns; ++row) {
        double* dst = out + row*width;
        double total = 0.0;
        // read_into has already checked canonical indices in these columns.
        for (int32_t i = matrix.structure.major_ptr[row]; i < matrix.structure.major_ptr[row+1]; ++i) {
            const int32_t g = matrix.structure.minor_idx[i];
            const double x = matrix.values[i];
            if (!std::isfinite(x) || x < 0.0) {
                std::fprintf(stderr, "invalid raw RDS count at batch cell %zu\n", row);
                return false;
            }
            total += x;
            const uint32_t feature = s.feature_to_panel[size_t(g)];
            if (feature != UINT32_MAX) dst[feature] = x;
        }
        if (!std::isfinite(total)) {
            std::fprintf(stderr, "RDS library total overflow at batch cell %zu\n", row);
            return false;
        }
        if (total > 0.0) {
            for (size_t j = 0; j < width; ++j)
                if (dst[j] > 0.0) dst[j] = std::log1p(scale*(dst[j] / total)) / log_scale;
        }
    }
    cost.seconds = elapsed(start);
    return true;
}

} // namespace atlas_sampling

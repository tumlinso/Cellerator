#include "panel_bounds.hh"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <utility>

namespace atlas_sampling {
namespace {

constexpr uint32_t source_rows = 32, cell_limit = 131072;
constexpr uint64_t magic = 0x31444e42504c4c45ull;
constexpr std::array<uint32_t, 8> columns = {0, 9, 37, 113, 359, 719, 2719, 6917};
using Identity = std::array<uint64_t, 7>;
using Header = std::array<uint64_t, 10>;
namespace fs = std::filesystem;

bool identity(const char* path, Identity& out) {
    struct stat s{};
    if (stat(path, &s) != 0 || !S_ISREG(s.st_mode) || s.st_size < 0) return false;
    out = {uint64_t(s.st_dev), uint64_t(s.st_ino), uint64_t(s.st_size),
           uint64_t(s.st_mtim.tv_sec), uint64_t(s.st_mtim.tv_nsec),
           uint64_t(s.st_ctim.tv_sec), uint64_t(s.st_ctim.tv_nsec)};
    return true;
}

bool fail(const char* reason) {
    std::fprintf(stderr, "panel bounds: %s\n", reason);
    return false;
}

bool manifest(const fs::path& run, const char* source, const Identity& id, uint32_t& cells) {
    constexpr std::array<std::string_view, 7> keys = {"source", "source_inode", "source_bytes",
        "source_mtime_ns", "cells", "block_rows", "normalization_target"};
    std::array<std::string, keys.size()> values;
    std::ifstream in(run/"run.tsv");
    std::string line;
    if (!std::getline(in, line) || line != "metric\tvalue") return false;
    while (std::getline(in, line)) {
        const size_t tab = line.find('\t');
        if (tab == std::string::npos) return false;
        const auto key = std::find(keys.begin(), keys.end(), std::string_view(line).substr(0, tab));
        if (key == keys.end()) continue;
        auto& value = values[key-keys.begin()];
        if (!value.empty() || tab+1 == line.size()) return false;
        value = line.substr(tab+1);
    }
    const auto& n = values[4];
    const auto parsed = std::from_chars(n.data(), n.data()+n.size(), cells);
    return in.eof() && values[0] == source && values[1] == std::to_string(id[1])
        && values[2] == std::to_string(id[2])
        && values[3] == std::to_string(id[3])+"."+std::to_string(id[4])
        && parsed.ec == std::errc{} && parsed.ptr == n.data()+n.size()
        && cells > 0 && cells <= cell_limit && values[5] == "32" && values[6] == "10000";
}

bool read_weights(const fs::path& run, uint32_t cells) {
    std::ifstream in(run/"weights.tsv");
    std::string line, query;
    if (!std::getline(in, line) || line != "query\tblock\tfirst_cell\tcells\tmass") return false;
    for (uint32_t first = 0; first < cells; first += source_rows) {
        uint32_t b, i, n;
        double mass;
        const uint32_t count = std::min(source_rows, cells-first);
        if (!(in >> query >> b >> i >> n >> mass) || query != "regional"
            || b != first/source_rows || i != first || n != count
            || !(std::abs(mass-double(count)/cells) <= 1e-14)) return false;
    }
    if (in >> query) return query != "regional";
    return in.eof();
}

bool read_reference(const fs::path& run, std::array<double, columns.size()>& reference) {
    std::ifstream in(run/"reference.tsv");
    std::string line, query, contract;
    if (!std::getline(in, line) || line != "query\tcontract\tfocal_cell\tcolumn\tvalue") return false;
    for (size_t g = 0; g < columns.size(); ++g) {
        int64_t focal;
        uint32_t column;
        if (!(in >> query >> contract >> focal >> column >> reference[g]) ||
            query != "regional" || contract != "regional" || focal != -1 || column != columns[g] ||
            !(reference[g] >= 0 && reference[g] <= 1)) return false;
    }
    if (in >> query) return query != "regional";
    return in.eof();
}

uint64_t body_checksum(const Header& header, const PanelBounds& b) {
    uint64_t h = 14695981039346656037ull;
    const auto* bytes = reinterpret_cast<const unsigned char*>(header.data());
    for (size_t i = 0; i < header.size()*sizeof(uint64_t); ++i)
        h = (h ^ bytes[i])*1099511628211ull;
    for (uint8_t x : b.dpm_bins) h = (h ^ x)*1099511628211ull;
    for (uint8_t x : b.rare_bits) h = (h ^ x)*1099511628211ull;
    return h;
}

} // namespace

bool make_panel_bounds(const char* source, const char* exact_run_dir, const char* output) {
    Identity id{};
    if (!identity(source, id)) return fail("source is unavailable");
    const fs::path run(exact_run_dir);
    PanelBounds bounds{};
    std::array<double, columns.size()> reference{};
    if (!manifest(run, source, id, bounds.cells)
        || !read_weights(run, bounds.cells) || !read_reference(run, reference))
        return fail("exact run provenance does not match the source, shape or panel");

    const uint32_t cells = bounds.cells;
    const uint32_t blocks = (cells+source_rows-1)/source_rows;
    const uint32_t windows = (cells+bound_rows-1)/bound_rows;
    std::ifstream in(run/"exact_summary.tsv");
    std::string version;
    uint32_t stored_blocks, stored_width;
    if (!(in >> version >> stored_blocks >> stored_width) || version != "atlas-block-means-v1"
        || stored_blocks != blocks || stored_width != columns.size())
        return fail("exact block summary header does not match");

    bounds.dpm_bins.resize(windows);
    bounds.rare_bits.resize((windows+7)/8);
    std::array<long double, columns.size()> total{};
    long double dpm_sum = 0;
    for (uint32_t b = 0; b < blocks; ++b) {
        uint32_t stored;
        if (!(in >> stored) || stored != b) return fail("missing or out-of-order summary block");
        const uint32_t first = b*source_rows, n = std::min(source_rows, cells-first);
        const uint32_t window = first/bound_rows;
        for (size_t g = 0; g < columns.size(); ++g) {
            double z;
            if (!(in >> z) || !(z >= 0 && z <= 1)) return fail("invalid exact block value");
            total[g] += static_cast<long double>(z)*n;
            if (g == 2 && z>0) bounds.rare_bits[window/8] |= uint8_t(1u<<(window%8));
            if (g == 7) dpm_sum += static_cast<long double>(z)*n;
        }
        if (first+n == cells || (first+n)%bound_rows == 0) {
            const uint32_t window_cells = first+n-window*bound_rows;
            bounds.dpm_bins[window] = uint8_t(std::min(255, int(256*dpm_sum/window_cells)));
            dpm_sum = 0;
        }
    }
    if (in >> version || !in.eof()) return fail("unexpected trailing block summary data");
    for (size_t g = 0; g < columns.size(); ++g)
        if (!(std::abs(total[g]/cells-reference[g]) <= 1e-11L))
            return fail("exact block summaries and regional reference disagree");

    Identity after{};
    if (!identity(source, after) || after != id) return fail("source changed during preparation");
    // Host-local cache keyed by device, inode, size, mtime and ctime.
    Header header = {magic, 1, id[0], id[1], id[2], id[3], id[4], id[5], id[6], cells};
    const uint64_t checksum = body_checksum(header, bounds);
    auto* file = std::fopen(output, "wbx");
    if (!file) return fail("could not create new bound sidecar");
    const bool written =
        std::fwrite(header.data(), sizeof(uint64_t), header.size(), file) == header.size()
        && std::fwrite(bounds.dpm_bins.data(), 1, bounds.dpm_bins.size(), file) == bounds.dpm_bins.size()
        && std::fwrite(bounds.rare_bits.data(), 1, bounds.rare_bits.size(), file) == bounds.rare_bits.size()
        && std::fwrite(&checksum, sizeof(checksum), 1, file) == 1;
    if (std::fclose(file) == 0 && written) return true;
    std::remove(output);
    return fail("could not finish bound sidecar");
}

bool load_panel_bounds(const char* source, const char* path, PanelBounds& out) {
    Identity id{};
    if (!identity(source, id)) return fail("source is unavailable");
    std::ifstream in(path, std::ios::binary);
    Header header{};
    in.read(reinterpret_cast<char*>(header.data()), header.size()*sizeof(uint64_t));
    if (!in || header[0] != magic || header[1] != 1
        || !std::equal(id.begin(), id.end(), header.begin()+2)
        || header.back() == 0 || header.back() > cell_limit)
        return fail("bound sidecar source identity or version does not match");
    PanelBounds next{};
    next.cells = uint32_t(header.back());
    const uint32_t windows = (next.cells+bound_rows-1)/bound_rows;
    next.dpm_bins.resize(windows);
    next.rare_bits.resize((windows+7)/8);
    uint64_t checksum;
    in.read(reinterpret_cast<char*>(next.dpm_bins.data()), next.dpm_bins.size());
    in.read(reinterpret_cast<char*>(next.rare_bits.data()), next.rare_bits.size());
    in.read(reinterpret_cast<char*>(&checksum), sizeof(checksum));
    if (!in || in.peek() != std::char_traits<char>::eof() || checksum != body_checksum(header, next))
        return fail("bound sidecar length or integrity check failed");
    out = std::move(next);
    return true;
}

} // namespace atlas_sampling

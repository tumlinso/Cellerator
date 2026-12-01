#include <Cellerator/io/native.hh>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <tuple>
#include <vector>

namespace {

namespace io = cellerator::io;
namespace native = io::native;
using Clock = std::chrono::steady_clock;
using Storage = std::unique_ptr<void, decltype(&std::free)>;

void check(bool valid, const char *why) {
    if (valid) return;
    std::fprintf(stderr, "%s\n", why);
    std::exit(1);
}

void check(io::Status result, const char *why) { check(result == io::Status::ok, why); }

auto range_key(const native::ManifestEntry &entry) {
    return std::tuple(entry.part.source, entry.part.rows.first, entry.part.rows.count);
}

std::vector<native::ManifestEntry> inventory(const std::filesystem::path &path, uint64_t prefix) {
    uint64_t revision;
    size_t count;
    check(native::read_manifest(path.c_str(), &revision, nullptr, 0, &count), "inspect manifest size");
    std::vector<native::ManifestEntry> entries(count);
    check(native::read_manifest(path.c_str(), &revision, entries.data(), entries.size(), &count), "read manifest");
    entries.resize(count);
    std::erase_if(entries, [prefix](const auto &entry) { return entry.part.rows.first >= prefix; });
    std::sort(entries.begin(), entries.end(), [](const auto &a, const auto &b) { return range_key(a) < range_key(b); });
    return entries;
}

struct Part {
    native::PartInfo info;
    Storage bytes{nullptr, &std::free};
};

Part load(const std::filesystem::path &directory, const native::ManifestEntry &entry) {
    const auto extent = entry.part.bytes;
    Storage bytes(std::aligned_alloc(native::part_alignment,
        (extent+native::part_alignment-1)/native::part_alignment*native::part_alignment), &std::free);
    check(bool(bytes), "allocate payload");
    native::PartInfo info{};
    check(native::read_part((directory / entry.path).c_str(), &info, bytes.get(), extent), "verify and load part");
    check(info.source == entry.part.source && info.source_generation == entry.part.source_generation &&
        info.rows.first == entry.part.rows.first && info.rows.count == entry.part.rows.count &&
        info.entries == entry.part.entries && info.revision == entry.part.revision && info.compact_columns &&
        info.validation == io::Validation::source_verified,
        "read the expected compact-column part");
    return {info, std::move(bytes)};
}

struct Pair {
    Part baseline, changed;
    io::Range one;
};

struct Output {
    std::vector<uint16_t> values;
    std::vector<uint32_t> indices;
    std::vector<uint64_t> offsets;

    Output(size_t rows, size_t entries) : values(entries), indices(entries), offsets(rows+1) {}
    io::Buffers buffers() {
        return {values.data(), indices.data(), offsets.data(),
                values.size()*sizeof(uint16_t), indices.size()*sizeof(uint32_t), offsets.size()*sizeof(uint64_t)};
    }
};

uint64_t read(const Part &part, io::Range cells, io::Buffers output) {
    io::MatrixView view{};
    check(native::read_rows(part.info, part.bytes.get(), part.info.bytes, cells, output, &view), "read cached rows");
    return view.entries;
}

uint64_t verify(const Pair &pair, io::Range cells, Output &baseline, Output &changed) {
    const auto entries = read(pair.baseline, cells, baseline.buffers());
    check(entries == read(pair.changed, cells, changed.buffers()), "compare entry counts");
    check(std::equal(baseline.values.begin(), baseline.values.begin()+entries, changed.values.begin()) &&
        std::equal(baseline.indices.begin(), baseline.indices.begin()+entries, changed.indices.begin()) &&
        std::equal(baseline.offsets.begin(), baseline.offsets.begin()+cells.count+1, changed.offsets.begin()),
        "compare values, canonical feature indices and row offsets");
    return entries;
}

double replay(const std::vector<Pair> &pairs, bool changed, bool single, unsigned repeats,
              io::Buffers output, uint64_t entries) {
    uint64_t seen = 0;
    const auto start = Clock::now();
    for (unsigned repeat = 0; repeat < repeats; ++repeat) {
        for (const auto &pair : pairs) {
            const auto &part = changed ? pair.changed : pair.baseline;
            seen += read(part, single ? pair.one : part.info.rows, output);
        }
    }
    const auto end = Clock::now();
    check(seen == repeats*entries, "check timed entry count");
    return std::chrono::duration<double, std::nano>(end-start).count()/(pairs.size()*repeats);
}

void benchmark(const std::vector<Pair> &pairs, bool single, uint64_t entries, io::Buffers output) {
    constexpr size_t rounds = 11;
    const unsigned repeats = single ? 150 : 16;
    double baseline[rounds], changed[rounds], ratios[rounds];
    for (size_t r = 0; r < rounds; ++r) {
        const auto one = [&](bool variant) {
            (void)replay(pairs, variant, single, 2, output, entries);
            return replay(pairs, variant, single, repeats, output, entries);
        };
        if (r%2) {
            changed[r] = one(true);
            baseline[r] = one(false);
        } else {
            baseline[r] = one(false);
            changed[r] = one(true);
        }
        ratios[r] = changed[r]/baseline[r];
        std::printf("{\"request\":\"%s\",\"round\":%zu,\"baseline_ns_per_request\":%.3f,"
            "\"candidate_ns_per_request\":%.3f}\n", single ? "single" : "range", r, baseline[r], changed[r]);
    }
    std::sort(baseline, baseline+rounds);
    std::sort(changed, changed+rounds);
    std::sort(ratios, ratios+rounds);
    std::printf("{\"request\":\"%s\",\"entries_per_pass\":%llu,\"baseline_median_ns\":%.3f,"
        "\"candidate_median_ns\":%.3f,\"median_paired_ratio\":%.6f}\n", single ? "single" : "range",
        static_cast<unsigned long long>(entries), baseline[rounds/2], changed[rounds/2], ratios[rounds/2]);
}

} // namespace

int main(int argc, char **argv) {
    check(argc == 3, "usage: embryo_row_replay BASELINE_MANIFEST CANDIDATE_MANIFEST");
    const std::filesystem::path baseline = argv[1], candidate = argv[2];
    constexpr uint64_t prefix = 32768, samples_per_source = 48;
    auto old = inventory(baseline, prefix);
    auto changed = inventory(candidate, prefix);
    check(!old.empty() && old.size() == changed.size(), "check identical part count");
    for (size_t j = 0; j < old.size(); ++j)
        check(range_key(old[j]) == range_key(changed[j]) && old[j].part.entries == changed[j].part.entries &&
            old[j].part.source_generation == changed[j].part.source_generation &&
            old[j].part.layout == changed[j].part.layout && old[j].part.column_base == changed[j].part.column_base &&
            old[j].part.slots == changed[j].part.slots, "check identical coverage and layout");

    std::vector<Pair> pairs;
    size_t max_rows = 0, max_entries = 0, baseline_bytes = 0, candidate_bytes = 0;
    for (size_t begin = 0; begin < old.size();) {
        size_t end = begin+1;
        const auto source = old[begin].part.source;
        while (end < old.size() && old[end].part.source == source) ++end;
        const size_t samples = std::min<size_t>(end-begin, samples_per_source);
        for (size_t i = 0; i < samples; ++i) {
            const size_t j = begin+(2*i+1)*(end-begin)/(2*samples);
            const auto &part = old[j].part;
            const auto n = part.rows.count;
            const auto d = n > 2 ? 1+(j*0x9e3779b97f4a7c15ull)%(n-2) : n/2;
            pairs.push_back({load(baseline.parent_path(), old[j]), load(candidate.parent_path(), changed[j]),
                             {part.rows.first+d, 1}});
            max_rows = std::max<size_t>(max_rows, n);
            max_entries = std::max<size_t>(max_entries, part.entries);
            baseline_bytes += part.bytes;
            candidate_bytes += changed[j].part.bytes;
        }
        begin = end;
    }
    Output reference(max_rows, max_entries), scratch(max_rows, max_entries);
    uint64_t full_entries = 0, single_entries = 0;
    for (const auto &pair : pairs) {
        full_entries += verify(pair, pair.baseline.info.rows, reference, scratch);
        single_entries += verify(pair, pair.one, reference, scratch);
    }
    std::printf("{\"parts\":%zu,\"baseline_payload_bytes\":%zu,\"candidate_payload_bytes\":%zu}\n",
        pairs.size(), baseline_bytes, candidate_bytes);
    benchmark(pairs, false, full_entries, scratch.buffers());
    benchmark(pairs, true, single_entries, scratch.buffers());
}

#include <Cellerator/execution/planning/packet_upload.hh>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {
using namespace cellerator::execution::planning;
using cellerator::memory::status;

void require(bool condition, const char *what) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", what);
        std::exit(1);
    }
}

struct Plan {
    std::vector<PacketSpan> spans;
    std::vector<size_t> epochs;
    std::vector<PacketTransfer> transfers;
    PacketUploadPlan plan;
    PacketUploadScore score;

    Plan(size_t count, size_t depth) : spans(count), epochs(count+1) {
        size_t bound;
        require(packet_transfer_bound(count, depth, &bound) == status::success, "get transfer storage bound");
        transfers.resize(bound);
        plan = {spans.data(), epochs.data(), transfers.data(), bound};
    }
};

// Independently account for coverage, old readers and the copy/compute
// timeline. This checker may materialize one count per aligned byte range.
void validate(const Plan &result, const std::vector<size_t> &bytes, const PacketUploadOptions &opt) {
    const size_t count = bytes.size();
    require(result.epochs.front() == 0 && result.epochs.back() == result.plan.segment_count &&
            result.plan.segment_count <= result.plan.segment_capacity, "epoch sentinels");
    std::vector<std::vector<unsigned char>> coverage(count);
    std::vector<double> ready(count);
    for (size_t p = 0; p < count; ++p) {
        const auto span = result.spans[p];
        require(span.bytes == bytes[p] && span.offset % opt.alignment == 0 &&
                span.offset <= opt.arena_bytes-span.bytes, "placed span fits fixed arena");
        coverage[p].resize(span.bytes/opt.alignment);
    }
    double copy = 0, reader = 0, exposed = 0, selected_start = 0;
    for (size_t epoch = 0; epoch < count; ++epoch) {
        size_t previous = epoch;
        require(result.epochs[epoch+1] <= result.plan.segment_count &&
                result.epochs[epoch] <= result.epochs[epoch+1], "epoch span inside segment array");
        for (size_t j = result.epochs[epoch]; j < result.epochs[epoch+1]; ++j) {
            const auto part = result.transfers[j];
            require(part.packet >= previous && part.packet < count && part.packet - epoch <= opt.lookahead,
                    "copy priority and lookahead");
            previous = part.packet;
            const auto span = result.spans[part.packet];
            require(part.bytes && part.offset % opt.alignment == 0 && part.bytes % opt.alignment == 0 &&
                    part.bytes <= span.bytes && part.offset <= span.bytes-part.bytes, "transfer within packet");
            const size_t start = span.offset+part.offset, end = start+part.bytes;
            for (size_t p = epoch; p < part.packet; ++p) {
                const auto old = result.spans[p];
                require(end <= old.offset || start >= old.offset+old.bytes, "copy doesn't cross a preceding reader");
            }
            for (size_t i = part.offset/opt.alignment; i < (part.offset+part.bytes)/opt.alignment; ++i)
                require(++coverage[part.packet][i] == 1, "no duplicate bytes");
            copy = std::max(copy, reader)+double(part.bytes)+opt.segment_cost;
            ready[part.packet] = copy;
        }
        for (auto extent : coverage[epoch]) require(extent == 1, "packet fully copied by its reader epoch");
        const double start = std::max(ready[epoch], reader);
        if (epoch == opt.score_packet) selected_start = start;
        exposed += start-reader;
        reader = start + (opt.reader_costs ? opt.reader_costs[epoch] : double(bytes[epoch]));
    }
    require(std::abs(result.score.next_start-selected_start) < 1e-6 &&
            std::abs(result.score.exposed-exposed) < 1e-6 && std::abs(result.score.elapsed-reader) < 1e-6,
            "modeled timings match emitted plan");
}

void split_example() {
    const std::vector<size_t> bytes{5*1024, 6*1024};
    PacketUploadOptions opt{8*1024, 32, 1};
    Plan result(bytes.size(), opt.lookahead);
    require(plan_packet_uploads(bytes.data(), bytes.size(), opt, &result.plan, &result.score) == status::success,
            "plan an overlapping successor");
    validate(result, bytes, opt);
    require(result.epochs[1] == 2 && result.epochs[2] == 3 &&
            result.transfers[1].bytes == 3*1024 && result.transfers[2].bytes == 3*1024 &&
            result.transfers[1].offset == 3*1024 && result.transfers[2].offset == 0,
            "split one complete successor across old-reader boundary");
}

void grouped_workload() {
    constexpr size_t aligned[] = {1975840, 3951648, 987936, 4939552};
    std::vector<size_t> bytes(24);
    std::vector<double> durations(bytes.size());
    for (size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = aligned[i%4];
        durations[i] = 2*double(bytes[i]);
    }
    const PacketUploadOptions greedy{8u<<20, 32, 1, durations.data(), 4096.0, 2};
    auto opt = greedy;
    opt.lookahead = 2;
    Plan baseline(bytes.size(), greedy.lookahead), result(bytes.size(), opt.lookahead);
    require(plan_packet_uploads(bytes.data(), bytes.size(), greedy, &baseline.plan, &baseline.score) == status::success &&
            plan_packet_uploads(bytes.data(), bytes.size(), opt, &result.plan, &result.score) == status::success,
            "plan current and grouped schedules");
    validate(result, bytes, opt);
    require(result.score.exposed < baseline.score.exposed/2 && result.score.next_start <= baseline.score.next_start,
            "the group overlaps more of the continued upload while preserving the next reader");
    bool early = false;
    for (size_t epoch = 0; epoch + 2 < bytes.size(); ++epoch)
        for (size_t j = result.epochs[epoch]; j < result.epochs[epoch+1]; ++j)
            if (result.transfers[j].packet == epoch + 2) early = true;
    require(early, "some group actually uploads beyond the immediate successor");
}

void protects_next_reader() {
    auto verify = [](const std::vector<size_t> &bytes, const double *costs, size_t target,
                     bool prioritized, double baseline_start) {
        PacketUploadOptions opt{256, 32, 1, costs, 0, target, prioritized};
        Plan baseline(bytes.size(), opt.lookahead), result(bytes.size(), 3);
        require(plan_packet_uploads(bytes.data(), bytes.size(), opt, &baseline.plan, &baseline.score) == status::success &&
                baseline.score.next_start == baseline_start, "establish exact successor control time");
        opt.lookahead = 3;
        require(plan_packet_uploads(bytes.data(), bytes.size(), opt, &result.plan, &result.score) == status::success,
                "compare placements serving the next reader");
        validate(result, bytes, opt);
        require(result.score.next_start <= baseline.score.next_start,
                "whole-plan choice protects the first handoff or explicit next reader");
    };
    const double first[]{448, 128, 64, 128, 320, 224, 512};
    verify({224, 64, 64, 160, 128, 192, 256}, first, 1, false, 704);
    const double later[]{352, 160, 64, 64, 480, 320};
    verify({64, 128, 96, 64, 160, 96}, later, 2, true, 576);
}

void changing_sizes() {
    unsigned seed = 0x85e1124fu;
    auto random = [&]() { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; };
    for (size_t i = 0; i < 145; ++i) {
        const size_t count = 1+random()%31;
        const size_t alignment = size_t(1) << (random()%9), units = 1+random()%47;
        std::vector<size_t> bytes(count);
        std::vector<double> costs(count);
        for (size_t p = 0; p < count; ++p) {
            bytes[p] = (1+random()%units)*alignment;
            costs[p] = random()%71+0.125*double(random()%35);
        }
        const PacketUploadOptions opt{units*alignment, alignment, i%(max_packet_lookahead+1), costs.data(),
                                      double(random()%41), random()%count};
        Plan result(count, opt.lookahead);
        require(plan_packet_uploads(bytes.data(), count, opt, &result.plan, &result.score) == status::success,
                "plan with irregular packets and timing estimates");
        validate(result, bytes, opt);
    }
}

void invalid_inputs() {
    size_t bound;
    require(packet_transfer_bound(0, 0, &bound) == status::success && !bound, "empty bound");
    require(packet_transfer_bound(std::numeric_limits<size_t>::max(), 2, &bound) == status::arithmetic_overflow,
            "transfer storage overflow");
    size_t bytes[] = {32, 64};
    PacketUploadOptions opt{64};
    Plan result(2, opt.lookahead);
    opt.arena_bytes = 40;
    require(plan_packet_uploads(bytes, 2, opt, &result.plan) == status::invalid_alignment, "reject unaligned arena");
    opt.arena_bytes = 32;
    require(plan_packet_uploads(bytes, 2, opt, &result.plan) == status::capacity_exceeded, "reject oversized packet");
    opt.arena_bytes = 64;
    bytes[0] = 31;
    require(plan_packet_uploads(bytes, 2, opt, &result.plan) == status::invalid_alignment, "reject unaligned packet");
    bytes[0] = 0;
    require(plan_packet_uploads(bytes, 2, opt, &result.plan) == status::invalid_argument, "reject zero-length packet");
    bytes[0] = 32;
    double costs[]{0.0, -1.0};
    opt.reader_costs = costs;
    require(plan_packet_uploads(bytes, 2, opt, &result.plan) == status::invalid_argument, "reject negative reader cost");
    opt.reader_costs = nullptr;
    opt.segment_cost = std::numeric_limits<double>::quiet_NaN();
    require(plan_packet_uploads(bytes, 2, opt, &result.plan) == status::invalid_argument, "reject NaN copy cost");
    opt.segment_cost = 0;
    result.plan.segment_capacity = 1;
    require(plan_packet_uploads(bytes, 2, opt, &result.plan) == status::capacity_exceeded &&
            !result.plan.segment_count, "report insufficient transfer workspace");
    Plan empty(0, 0);
    require(plan_packet_uploads(nullptr, 0, opt, &empty.plan, &empty.score) == status::success && empty.epochs[0] == 0,
            "empty plan is valid");
}
} // namespace

int main() {
    split_example();
    grouped_workload();
    protects_next_reader();
    changing_sizes();
    invalid_inputs();
}

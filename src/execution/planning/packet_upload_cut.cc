#include <Cellerator/execution/planning/packet_upload_cut.hh>

namespace cellerator::execution::planning {
namespace {

bool starts_earlier(const PacketUploadScore &a, const PacketUploadScore &b) noexcept {
    if (a.next_start != b.next_start) return a.next_start < b.next_start;
    if (a.elapsed != b.elapsed) return a.elapsed < b.elapsed;
    return a.exposed < b.exposed;
}

} // namespace

memory::status choose_packet_upload_cut(const size_t *bytes, size_t count, size_t batch,
                                         const PacketUploadCut *cuts, size_t cut_count,
                                         const PacketUploadOptions &options,
                                         PacketUploadCutWorkspace work,
                                         PacketUploadPlan *plan, PacketUploadCutSelection *selection) noexcept {
    using memory::status;
    if (!bytes || batch >= count || !plan || !selection) return status::invalid_argument;
    PacketUploadOptions trial = options;
    trial.score_packet = batch;
    trial.prioritize_score_packet = true;
    PacketUploadCutSelection best{};
    if (!cut_count) {
        const auto result = plan_packet_uploads(bytes, count, trial, plan, &best.score);
        if (result == status::success) {
            best.packet_count = count;
            *selection = best;
        }
        return result;
    }

    size_t split_count, bound;
    if (__builtin_add_overflow(count, size_t(1), &split_count)) return status::arithmetic_overflow;
    if (!cuts || !work.bytes || !work.reader_costs) return status::invalid_argument;
    const auto sized = packet_transfer_bound(split_count, options.lookahead, &bound);
    if (sized != status::success) return sized;
    if (work.capacity < split_count || plan->segment_capacity < bound) return status::capacity_exceeded;
    for (size_t i = 0; i < cut_count; ++i) {
        const auto &c = cuts[i];
        if (!c.cut.left_slices || !c.cut.left_bytes || !c.cut.right_bytes ||
            !(c.left_reader_cost >= 0.0) || !__builtin_isfinite(c.left_reader_cost) ||
            !(c.right_reader_cost >= 0.0) || !__builtin_isfinite(c.right_reader_cost)) return status::invalid_argument;
    }

    auto result = plan_packet_uploads(bytes, count, trial, plan, &best.score);
    if (result == status::success) best.packet_count = count;
    else if (result != status::capacity_exceeded) return result;

    trial.reader_costs = work.reader_costs;
    for (size_t i = 0; i < count; ++i) {
        if (i == batch) continue;
        const size_t j = i + (i > batch);
        work.bytes[j] = bytes[i];
        work.reader_costs[j] = options.reader_costs ? options.reader_costs[i] : double(bytes[i]);
    }
    const auto evaluate = [&](const PacketUploadCut &option, PacketUploadScore *score) noexcept {
        work.bytes[batch] = option.cut.left_bytes;
        work.bytes[batch+1] = option.cut.right_bytes;
        work.reader_costs[batch] = option.left_reader_cost;
        work.reader_costs[batch+1] = option.right_reader_cost;
        return plan_packet_uploads(work.bytes, split_count, trial, plan, score);
    };

    size_t chosen = cut_count;
    for (size_t i = 0; i < cut_count; ++i) {
        PacketUploadScore score{};
        result = evaluate(cuts[i], &score);
        if (result == status::capacity_exceeded) continue;
        if (result != status::success) return result;
        if (!best.packet_count || starts_earlier(score, best.score)) {
            best = {split_count, cuts[i].cut, score};
            chosen = i;
        }
    }
    if (!best.packet_count) return status::capacity_exceeded;
    if (chosen < cut_count) result = evaluate(cuts[chosen], nullptr);
    else {
        trial.reader_costs = options.reader_costs;
        result = plan_packet_uploads(bytes, count, trial, plan);
    }
    if (result == status::success) *selection = best;
    return result;
}

} // namespace cellerator::execution::planning

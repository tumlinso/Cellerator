#include <Cellerator/geometry/packing/tile_route_probes.hh>
#include <Cellerator/geometry/discovery/gene_candidate_hash.cuh>
#include <float.h>

namespace cellerator::geometry::packing {
namespace {

using ops::routing::TileModel;
using ops::routing::TileRouteCounts;
using ops::routing::TileRouteStatus;
using ops::routing::TileStateReader;
using ops::routing::route_tile_cell;

bool contains(const uint32_t* ids, size_t n, uint32_t id) noexcept {
    for (size_t i = 0; i < n; ++i) if (ids[i] == id) return true;
    return false;
}

bool distinct_ids(const uint32_t* ids, size_t n, uint32_t bound) noexcept {
    if (n > bound || (n && !ids)) return false;
    for (size_t i = 0; i < n; ++i)
        if (ids[i] >= bound || contains(ids, i, ids[i])) return false;
    return true;
}

bool indexed(const uint32_t* ids, size_t n, uint32_t id) noexcept {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo)/2;
        if (ids[mid] < id) lo = mid + 1;
        else hi = mid;
    }
    return lo < n && ids[lo] == id;
}

struct Branch { double loss; TileRouteCounts counts; bool known; };

TileRouteStatus probe(TileModel model, TileStateReader reader, const TileProbeCase& item,
    uint32_t seed_count, uint32_t budget, TileProbeOptions options,
    TileProbeReadout readout, TileProbeWorkspace work, Branch& result) noexcept {
    result = {};
    if (budget) {
        const auto status = route_tile_cell(model, item.cell, reader, work.forced, seed_count,
            budget, options.min_gain, work.frontier, work.frontier_capacity, work.visited,
            work.visited_capacity, &result.counts);
        if (status != TileRouteStatus::ok) return status;
    }
    result.known = readout.loss(readout.context, item.cell, work.visited,
                                result.counts.opened, &result.loss);
    // The router scores forced seeds only if a decision remains after them.
    // Remove any such prefix work to compare from the same decision point.
    result.counts.opened -= item.prefix_count;
    if (budget > seed_count)
        for (uint32_t i = 0; i < item.prefix_count; ++i)
            result.counts.scored -= model.menus[item.prefix[i]].count;
    return !result.known || __builtin_isfinite(result.loss) ? TileRouteStatus::ok : TileRouteStatus::invalid;
}

bool record_gain(const Branch& baseline, const Branch& candidate, TileProbeOptions options,
    float& gain, uint8_t& known) noexcept {
    if (!baseline.known || !candidate.known) return true;
    const double delta = baseline.loss - candidate.loss
        + options.tile_cost*(double(baseline.counts.opened) - double(candidate.counts.opened))
        + options.score_cost*(double(baseline.counts.scored) - double(candidate.counts.scored));
    if (!(delta >= -FLT_MAX && delta <= FLT_MAX)) return false;
    gain = float(delta);
    known = 1;
    return true;
}

} // namespace

ops::routing::TileRouteStatus measure_tile_route_gains(TileModel model, TileStateReader reader,
    const TileProbeCase* cases, size_t case_count, const uint32_t* destinations,
    size_t destination_count, TileProbeOptions options, TileProbeReadout readout,
    TileProbeWorkspace work, float* gain, uint8_t* known, size_t panel_capacity,
    TileProbeStopPanel stop) noexcept {
    if (options.baseline != TileProbeBaseline::stop
        && options.baseline != TileProbeBaseline::continue_route
        && options.baseline != TileProbeBaseline::force) return TileRouteStatus::invalid;
    if (!__builtin_isfinite(options.min_gain)
        || !__builtin_isfinite(options.tile_cost) || options.tile_cost < 0
        || !__builtin_isfinite(options.score_cost) || options.score_cost < 0
        || (case_count && !cases) || !distinct_ids(destinations, destination_count, model.tile_count))
        return TileRouteStatus::invalid;
    if (!case_count || !destination_count) return TileRouteStatus::ok;
    if (case_count > SIZE_MAX/destination_count) return TileRouteStatus::capacity;
    const size_t entries = case_count*destination_count;
    if (entries > SIZE_MAX/sizeof(*gain) || entries > panel_capacity) return TileRouteStatus::capacity;
    if (!gain || !known || !readout.loss) return TileRouteStatus::invalid;
    const bool measure_stop = stop.gain || stop.known || stop.capacity;
    if (measure_stop && (!stop.gain || !stop.known)) return TileRouteStatus::invalid;
    if (measure_stop && entries > stop.capacity) return TileRouteStatus::capacity;

    const uint32_t budget = options.budget;
    if (budget) {
        if (work.forced_capacity < budget || work.visited_capacity < budget
            || work.frontier_capacity < budget)
            return TileRouteStatus::capacity;
        if (!work.forced || !work.visited || !work.frontier || !reader.read
            || !model.members || !model.menus) return TileRouteStatus::invalid;
    }
    for (size_t i = 0; i < case_count; ++i) {
        const auto& item = cases[i];
        if (item.prefix_count > budget || !distinct_ids(item.prefix, item.prefix_count, model.tile_count))
            return TileRouteStatus::invalid;
        if (options.baseline == TileProbeBaseline::force && item.prefix_count < budget
            && (item.alternate >= model.tile_count || contains(item.prefix, item.prefix_count, item.alternate)))
            return TileRouteStatus::invalid;
    }

    for (size_t i = 0; i < entries; ++i) { gain[i] = 0; known[i] = 0; }
    if (measure_stop)
        for (size_t i = 0; i < entries; ++i) { stop.gain[i] = 0; stop.known[i] = 0; }
    for (size_t i = 0; i < case_count; ++i) {
        const auto& item = cases[i];
        const uint32_t n = item.prefix_count;
        if (n == budget) continue;
        for (uint32_t j = 0; j < n; ++j) work.forced[j] = item.prefix[j];
        const bool force = options.baseline == TileProbeBaseline::force;
        const uint32_t base_budget = options.baseline == TileProbeBaseline::stop ? n : budget;
        if (force) work.forced[n] = item.alternate;
        Branch baseline;
        auto status = probe(model, reader, item, n + uint32_t(force), base_budget, options,
                            readout, work, baseline);
        if (status != TileRouteStatus::ok) return status;
        Branch stopped = baseline;
        if (measure_stop && options.baseline != TileProbeBaseline::stop) {
            status = probe(model, reader, item, n, n, options, readout, work, stopped);
            if (status != TileRouteStatus::ok) return status;
        }
        if (!baseline.known && !(measure_stop && stopped.known)) continue;
        for (size_t j = 0; j < destination_count; ++j) {
            const uint32_t id = destinations[j];
            if (contains(item.prefix, n, id)) continue;
            work.forced[n] = id;
            Branch candidate;
            status = probe(model, reader, item, n + 1, budget, options, readout, work, candidate);
            if (status != TileRouteStatus::ok) return status;
            const size_t k = i*destination_count + j;
            if (!record_gain(baseline, candidate, options, gain[k], known[k])
                || (measure_stop && !record_gain(stopped, candidate, options, stop.gain[k], stop.known[k])))
                return TileRouteStatus::invalid;
        }
    }
    return TileRouteStatus::ok;
}

ops::routing::TileRouteStatus explore_tile_destinations(
    uint32_t tile_count, const uint32_t* admissible, size_t admissible_count,
    const uint32_t* proposals, size_t proposal_count, const uint32_t* excluded,
    size_t excluded_count, uint64_t seed, size_t proposal_limit, size_t random_limit,
    size_t draw_budget, uint32_t* output, size_t output_capacity, size_t* count) noexcept {
    if (!count || admissible_count > tile_count || (admissible_count && !admissible)
        || (proposal_count && !proposals) || (excluded_count && !excluded))
        return TileRouteStatus::invalid;
    if (proposal_limit > output_capacity || random_limit > output_capacity - proposal_limit)
        return TileRouteStatus::capacity;
    if ((proposal_limit || random_limit) && !output) return TileRouteStatus::invalid;

    size_t n = 0;
    for (size_t i = 0; i < proposal_count && n < proposal_limit; ++i) {
        const uint32_t id = proposals[i];
        if (id < tile_count && !contains(excluded, excluded_count, id) && !contains(output, n, id)
            && indexed(admissible, admissible_count, id)) output[n++] = id;
    }
    const size_t until = n + random_limit;
    if (admissible_count) {
        using discovery::gene_candidates::detail::splitmix64_v1;
        using discovery::gene_candidates::detail::splitmix_gamma;
        for (size_t i = 0; i < draw_budget && n < until && n < admissible_count; ++i) {
            const uint32_t id = admissible[splitmix64_v1(seed)%admissible_count];
            seed += splitmix_gamma;
            if (id < tile_count && !contains(excluded, excluded_count, id) && !contains(output, n, id))
                output[n++] = id;
        }
    }
    *count = n;
    return TileRouteStatus::ok;
}

} // namespace cellerator::geometry::packing

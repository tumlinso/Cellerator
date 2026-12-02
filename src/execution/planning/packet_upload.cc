#include <Cellerator/execution/planning/packet_upload.hh>
#include <float.h>
#include <stdint.h>

namespace cellerator::execution::planning {
namespace {
using memory::status;
constexpr size_t width = max_packet_lookahead + 1;
constexpr size_t trial_extent = 3*max_packet_lookahead + 1;

size_t later(size_t a, size_t b) noexcept { return a > b ? a : b; }
size_t earlier(size_t a, size_t b) noexcept { return a < b ? a : b; }
size_t first_epoch(size_t packet, size_t lookahead) noexcept { return packet > lookahead ? packet - lookahead : 0; }

// Partition the one selected destination by the latest old reader of each
// byte. Walk the start/end boundaries in increasing order and join adjacent
// ranges with the same dependency. A reader before `first` has already been
// ordered by the epoch fence.
template<class Emit>
void packet_transfers(const PacketSpan *spans, size_t packet, size_t first, Emit emit) noexcept {
    const auto span = spans[packet];
    const size_t end = span.offset + span.bytes;
    size_t start = span.offset, previous = first;
    for (size_t pos = start; pos < end;) {
        size_t epoch = first, next = end;
        for (size_t i = first; i < packet; ++i) {
            const auto prior = spans[i];
            const size_t limit = prior.offset + prior.bytes;
            if (prior.offset > pos) next = earlier(next, prior.offset);
            else if (limit > pos) {
                next = earlier(next, limit);
                epoch = i + 1;
            }
        }
        if (pos == span.offset) previous = epoch;
        if (epoch != previous) {
            emit(previous, PacketTransfer{packet, start-span.offset, pos-start});
            start = pos;
            previous = epoch;
        }
        pos = next;
    }
    emit(previous, PacketTransfer{packet, start-span.offset, end-start});
}

struct Timeline {
    double copy = 0, reader = 0, exposed = 0, starts = 0;
    double ready[width]{};

    void upload(size_t packet, double cost) noexcept {
        copy = (copy > reader ? copy : reader) + cost;
        ready[packet % width] = copy;
    }

    double read(size_t packet, const PacketSpan *spans, const PacketUploadOptions &opt) noexcept {
        double &at = ready[packet % width];
        if (at > reader) {
            exposed += at-reader;
            reader = at;
        }
        const double start = reader;
        starts += start;
        reader += opt.reader_costs ? opt.reader_costs[packet] : double(spans[packet].bytes);
        at = 0;
        return start;
    }
};

struct Trial {
    double first = 0, exposed = 0, starts = 0;
    size_t segments = 0;

    bool precedes(const Trial &other) const noexcept {
        if (first != other.first) return first < other.first;
        if (exposed != other.exposed) return exposed < other.exposed;
        if (starts != other.starts) return starts < other.starts;
        return segments < other.segments;
    }
};

Trial estimate(const PacketSpan *spans, size_t lo, size_t hi, size_t target,
               const PacketUploadOptions &opt) noexcept {
    double work[trial_extent][width]{};
    size_t segments = 0;
    for (size_t p = lo; p < hi; ++p) {
        const size_t first = later(lo, first_epoch(p, opt.lookahead));
        packet_transfers(spans, p, first, [&](size_t e, PacketTransfer s) {
            work[e-lo][p-e] += double(s.bytes) + opt.segment_cost;
            ++segments;
        });
    }
    Timeline time;
    double first = 0;
    for (size_t e = lo; e < hi; ++e) {
        for (size_t j = 0; j < width; ++j)
            if (work[e-lo][j]) time.upload(e+j, work[e-lo][j]);
        const double start = time.read(e, spans, opt);
        if (e == target) first = start;
    }
    return {first, time.exposed, time.starts, segments};
}

// Pack a group tightly against either edge. Reverse address order is useful
// when the following packet can overlap some of the first group's older bytes
// before it can touch the newer bytes.
void place_group(PacketSpan *spans, size_t first, size_t end, size_t total, size_t arena,
                 unsigned order) noexcept {
    size_t pos = order & 1 ? arena-total : 0;
    for (size_t i = first; i < end; ++i) {
        auto &span = spans[order & 2 ? end-1-(i-first) : i];
        span.offset = pos;
        pos += span.bytes;
    }
}

void improve_group(PacketSpan *spans, size_t p, size_t count, const PacketUploadOptions &opt) noexcept {
    const size_t lo = first_epoch(p, opt.lookahead);
    const size_t end = p + earlier(count-p, opt.lookahead+1);
    const size_t hi = end + earlier(count-end, opt.lookahead);
    const size_t target = opt.prioritize_score_packet && opt.score_packet >= lo && opt.score_packet < hi
        ? opt.score_packet : p;
    size_t original[width], selected[width];
    for (size_t i = p; i < end; ++i) original[i-p] = selected[i-p] = spans[i].offset;
    Trial best = estimate(spans, lo, hi, target, opt);
    auto evaluate = [&]() noexcept {
        const auto candidate = estimate(spans, lo, hi, target, opt);
        if (!candidate.precedes(best)) return;
        best = candidate;
        for (size_t i = p; i < end; ++i) selected[i-p] = spans[i].offset;
    };
    const size_t arena = opt.arena_bytes;
    size_t left = 0;
    for (size_t m = p; m < end; ++m) {
        if (spans[m].bytes > arena-left) break;
        left += spans[m].bytes;
        for (unsigned a = 0; a < (m == p ? 2u : 4u); ++a) {
            place_group(spans, p, m+1, left, arena, a);
            for (size_t i = m+1; i < end; ++i) spans[i].offset = original[i-p];
            evaluate();
            size_t right = 0;
            for (size_t n = m+1; n < end; ++n) {
                if (spans[n].bytes > arena-right) break;
                right += spans[n].bytes;
                for (unsigned b = (a & 1) ^ 1; b < (n == m+1 ? 2u : 4u); b += 2) {
                    place_group(spans, m+1, n+1, right, arena, b);
                    evaluate();
                }
            }
        }
    }
    for (size_t i = p; i < end; ++i) spans[i].offset = selected[i-p];
}

void alternating(PacketSpan *spans, const size_t *bytes, size_t count, size_t arena) noexcept {
    for (size_t p = 0; p < count; ++p) spans[p] = {p % 2 ? arena-bytes[p] : 0, bytes[p]};
}

// Score the complete plan on the same single copy lane and ordered compute
// stream used by the executor. Only the next `lookahead` ready times carry
// across epochs.
Trial measure(const PacketSpan *spans, size_t count, const PacketUploadOptions &opt,
              PacketUploadScore *out) noexcept {
    Timeline time;
    double costs[width][width]{};
    const size_t target = opt.prioritize_score_packet ? opt.score_packet : earlier(1, count-1);
    double first = 0, observed = 0;
    size_t segments = 0;
    for (size_t e = 0; e < count; ++e) {
        const size_t reach = earlier(count-1-e, opt.lookahead);
        const size_t p = e + reach;
        // Each packet joins the horizon once, when it can first upload.
        for (size_t k = !e ? 0 : p; k <= p; ++k) {
            const size_t first = first_epoch(k, opt.lookahead);
            if (first != e) continue;
            packet_transfers(spans, k, first, [&](size_t epoch, PacketTransfer s) {
                costs[epoch % width][k-epoch] += double(s.bytes) + opt.segment_cost;
                ++segments;
            });
        }
        auto &work = costs[e % width];
        for (size_t j = 0; j <= reach; ++j) {
            if (work[j]) time.upload(e+j, work[j]);
            work[j] = 0;
        }
        const double start = time.read(e, spans, opt);
        if (e == target) first = start;
        if (e == opt.score_packet) observed = start;
    }
    if (out) *out = {observed, time.exposed, time.reader};
    return {first, time.exposed, time.starts, segments};
}
} // namespace

status packet_transfer_bound(size_t count, size_t lookahead, size_t *out) noexcept {
    if (!out || lookahead > max_packet_lookahead) return status::invalid_argument;
    const size_t touched = count ? earlier(lookahead, count-1) : 0;
    return __builtin_mul_overflow(count, 2*touched+1, out) ? status::arithmetic_overflow : status::success;
}

status plan_packet_uploads(const size_t *bytes, size_t count, const PacketUploadOptions &options,
                           PacketUploadPlan *out, PacketUploadScore *score) noexcept {
    if (!out || !out->epoch_offsets || (count && (!bytes || !out->spans || !out->segments)) ||
        options.lookahead > max_packet_lookahead || !options.arena_bytes || !options.alignment ||
        (options.alignment & (options.alignment-1)) || (count && options.score_packet >= count) ||
        !(options.segment_cost >= 0.0 && options.segment_cost < DBL_MAX)) return status::invalid_argument;
    if (options.arena_bytes % options.alignment) return status::invalid_alignment;
    if (count > SIZE_MAX / sizeof(PacketSpan) || count >= SIZE_MAX / sizeof(size_t))
        return status::arithmetic_overflow;
    size_t bound;
    const auto capacity = packet_transfer_bound(count, options.lookahead, &bound);
    if (capacity != status::success || bound > SIZE_MAX / sizeof(PacketTransfer)) return status::arithmetic_overflow;
    out->segment_count = 0;
    if (!count) {
        out->epoch_offsets[0] = 0;
        if (score) *score = {};
        return status::success;
    }
    // Bound the timing arithmetic even for supplied doubles near DBL_MAX.
    const double limit = DBL_MAX / (double(count)*double(count)*double(4*width));
    if (options.segment_cost > limit) return status::arithmetic_overflow;
    for (size_t p = 0; p < count; ++p) {
        if (!bytes[p]) return status::invalid_argument;
        if (bytes[p] > options.arena_bytes) return status::capacity_exceeded;
        if (bytes[p] % options.alignment) return status::invalid_alignment;
        if (options.reader_costs && !(options.reader_costs[p] >= 0.0 && options.reader_costs[p] <= limit))
            return status::invalid_argument;
    }

    auto *spans = out->spans;
    auto opt = options;
    opt.lookahead = earlier(opt.lookahead, count-1);
    alternating(spans, bytes, count, opt.arena_bytes);
    if (opt.lookahead > 1) {
        auto baseline = opt;
        baseline.lookahead = 1;
        const auto initial = measure(spans, count, baseline, nullptr);
        // Local passes explore adjacent groups in both traversal directions.
        // If speculative copies hurt the modeled stream, retain the matched
        // one-successor placement rather than require deeper lookahead.
        for (size_t p = 0; p < count; ++p) improve_group(spans, p, count, opt);
        for (size_t p = count; p-- > 0;) improve_group(spans, p, count, opt);
        for (size_t p = 0; p < count; ++p) improve_group(spans, p, count, opt);
        if (!measure(spans, count, opt, nullptr).precedes(initial)) {
            opt = baseline;
            alternating(spans, bytes, count, opt.arena_bytes);
        }
    }

    PacketUploadScore modeled;
    const auto result = measure(spans, count, opt, score ? &modeled : nullptr);
    if (result.segments > out->segment_capacity) return status::capacity_exceeded;
    auto *offsets = out->epoch_offsets;
    for (size_t p = 0; p <= count; ++p) offsets[p] = 0;
    // Count segments ending up in each epoch, then fill them in packet order.
    for (size_t p = 0; p < count; ++p)
        packet_transfers(spans, p, first_epoch(p, opt.lookahead), [&](size_t e, PacketTransfer) { ++offsets[e]; });
    size_t prefix = 0;
    for (size_t e = 0; e < count; ++e) {
        const size_t n = offsets[e];
        offsets[e] = prefix;
        prefix += n;
    }
    for (size_t p = 0; p < count; ++p)
        packet_transfers(spans, p, first_epoch(p, opt.lookahead),
                         [&](size_t e, PacketTransfer s) { out->segments[offsets[e]++] = s; });
    for (size_t e = count; e; --e) offsets[e] = offsets[e-1];
    offsets[0] = 0;
    out->segment_count = prefix;
    if (score) *score = modeled;
    return status::success;
}

} // namespace cellerator::execution::planning

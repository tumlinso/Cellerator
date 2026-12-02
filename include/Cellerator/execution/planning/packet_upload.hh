#pragma once

#include <Cellerator/memory/status.hh>
#include <stddef.h>

namespace cellerator::execution::planning {

struct PacketSpan { size_t offset, bytes; };
struct PacketTransfer { size_t packet, offset, bytes; }; // Offset within packet.

// The caller supplies one span per packet and one more epoch offset than
// packets. Epoch zero can upload immediately. Copies in epoch e are ordered
// after the final reader of packet e-1 on the copy stream. Every
// upload segment has a fixed destination and occurs by its own reader epoch.
struct PacketUploadPlan {
    PacketSpan *spans = nullptr;
    size_t *epoch_offsets = nullptr;
    PacketTransfer *segments = nullptr;
    size_t segment_capacity = 0, segment_count = 0;
};

inline constexpr size_t max_packet_lookahead = 4;

struct PacketUploadOptions {
    size_t arena_bytes = 0, alignment = 32, lookahead = 2;
    // Transfer-byte units. Estimate each final reader using its duration
    // times copy bandwidth. A null array uses each packet's aligned bytes.
    const double *reader_costs = nullptr;
    double segment_cost = 4096.0;
    size_t score_packet = 0;
    bool prioritize_score_packet = false;
};

struct PacketUploadScore {
    double next_start = 0, exposed = 0, elapsed = 0;
};

// Maximum segment storage for count packets. No planning allocation; the
// caller provisions all output arrays. Lookahead zero permits demand copies.
memory::status packet_transfer_bound(size_t count, size_t lookahead, size_t *out) noexcept;

// Fit known aligned packet bytes in a fixed arena. `lookahead` limits how many
// packets ahead of the next reader can upload. Group search favors the next
// reader's start time, then exposed upload cost on one copy lane and one
// strictly ordered reader lane. The final choice compares the first handoff
// with the alternating one-successor plan. A prioritized score_packet takes
// precedence in the local window containing it and in the final comparison.
// The model omits host preparation and submission costs.
// A non-null score reports the modeled start of score_packet, cumulative
// exposed upload cost (including first fill), and elapsed through last reader.
memory::status plan_packet_uploads(const size_t *bytes, size_t count, const PacketUploadOptions &options,
                                    PacketUploadPlan *out, PacketUploadScore *score = nullptr) noexcept;

} // namespace cellerator::execution::planning

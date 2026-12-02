#pragma once

#include <Cellerator/execution/planning/packet_cut.hh>
#include <Cellerator/execution/planning/packet_upload.hh>

namespace cellerator::execution::planning {

struct PacketUploadCut {
    PacketCut cut{};
    double left_reader_cost = 0, right_reader_cost = 0;
};

struct PacketUploadCutWorkspace {
    size_t *bytes = nullptr;
    double *reader_costs = nullptr;
    size_t capacity = 0;
};

struct PacketUploadCutSelection {
    size_t packet_count = 0;
    PacketCut cut{}; // left_slices is zero for the unsplit batch.
    PacketUploadScore score{};
};

// Score the unsplit batch and operation-approved two-shard choices with the
// same placement search. Neighbor bytes and their reader order stay fixed.
// Each cut uses the exact sizes of two independently consumable packets.
// The operation supplies their reader costs in the planner's transfer-byte
// units, including any extra launch or reduction work. The modeled start of
// the batch's first reader takes priority, then elapsed time, then exposed
// upload cost. Ties keep the unsplit batch or the first supplied cut.
//
// With cuts, supply disjoint workspace and plan arrays for count+1 packets.
// Plan storage is scratch during selection. On success it holds the chosen
// schedule and selection.packet_count tells how many entries to execute.
memory::status choose_packet_upload_cut(const size_t *bytes, size_t count, size_t batch,
                                        const PacketUploadCut *cuts, size_t cut_count,
                                        const PacketUploadOptions &options,
                                        PacketUploadCutWorkspace workspace,
                                        PacketUploadPlan *plan, PacketUploadCutSelection *selection) noexcept;

} // namespace cellerator::execution::planning

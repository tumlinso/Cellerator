#pragma once

#include <Cellerator/tensor/torch_sell.hh>
#include <stddef.h>

namespace cellerator::tensor {

namespace detail { struct PlannedSellBatchState; }

// Prepare a fixed-order schedule for a finite sequence of pinned CPU packets.
// Each next() retires the preceding occurrence, after the caller has enqueued
// its final reader (including backward). Close drains already submitted work.
// Device operations on a retired or closed occurrence fail.
class SellPlannedBatches final {
public:
    SellPlannedBatches(at::Device device, size_t arena_bytes, size_t lookahead,
                        const SellPacket *packets, size_t count);
    ~SellPlannedBatches();
    SellPlannedBatches(const SellPlannedBatches &) = delete;
    SellPlannedBatches &operator=(const SellPlannedBatches &) = delete;

    SellTensor next(); // Returns an undefined tensor at end.
    void close();

private:
    c10::intrusive_ptr<detail::PlannedSellBatchState> state_;
};

} // namespace cellerator::tensor

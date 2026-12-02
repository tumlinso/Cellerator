// Benchmark-only control. Pre-sized unequal slots with one successor in flight.
#include <Cellerator/memory/striped/StripedBuffer.hh>
#include <Cellerator/tensor/torch_sell.hh>
#include <torch/csrc/utils/pybind.h>

#include <pybind11/stl.h>
#include <algorithm>
#include <cstdint>
#include <exception>
#include <utility>
#include <vector>

namespace ct = cellerator::tensor;
namespace mem = cellerator::memory;
namespace py = pybind11;
using mem::cuda::Event;
using mem::cuda::Stream;

namespace {

struct Slots : c10::intrusive_ptr_target {
    std::vector<ct::SellPacket> hosts;
    mem::StripedBuffer arena;
    Stream copy;
    Event ready[2], reader[2];
    size_t offsets[2];
    size_t submitted = 0, current = 0;
    bool active = false;

    Slots(std::vector<ct::SellPacket> inputs, size_t capacity, int device)
        : hosts(std::move(inputs)), arena(capacity, device), copy(device),
          ready{Event(device), Event(device)}, reader{Event(device), Event(device)}, offsets{0, 0} {
        size_t maxima[2]{};
        for (size_t i = 0; i < hosts.size(); ++i) {
            const auto &packet = hosts[i];
            TORCH_CHECK(packet.device().is_cpu() && packet.is_pinned(), "expected pinned SELL control input");
            maxima[i%2] = std::max(maxima[i%2], packet.bytes());
        }
        TORCH_CHECK(maxima[0] <= capacity && maxima[1] <= capacity-maxima[0],
                    "unequal slots cannot fit physical capacity");
        offsets[1] = capacity-maxima[1];
    }

    ~Slots() override {
        try {
            copy.synchronize();
            for (auto &event : reader) if (event.recorded()) event.synchronize();
        } catch (...) {
        }
    }

    void submit(size_t target) {
        while (submitted < hosts.size() && submitted <= target) {
            const size_t slot = submitted%2;
            if (submitted >= 2 && reader[slot].recorded()) copy.wait(reader[slot]);
            const auto &packet = hosts[submitted++];
            arena.upload_async(packet.data(), packet.bytes(), copy, offsets[slot]);
            ready[slot].record(copy);
        }
    }

    const void *acquire(size_t packet, c10::cuda::CUDAStream stream) {
        TORCH_CHECK(active && packet == current, "reader is outside the unequal-slot control step");
        const auto compute = Stream::borrow(stream.stream(), stream.device_index());
        compute.wait(ready[packet%2]);
        if (reader[packet%2].recorded()) compute.wait(reader[packet%2]);
        return static_cast<const unsigned char *>(arena.view().data)+offsets[packet%2];
    }
};

struct SlotLease final : ct::SellResidency {
    c10::intrusive_ptr<Slots> slots;
    size_t packet;

    SlotLease(const c10::intrusive_ptr<Slots> &state, size_t index) : slots(state), packet(index) {}

    const void *acquire(c10::cuda::CUDAStream reader) override { return slots->acquire(packet, reader); }
    void release(c10::cuda::CUDAStream stream) noexcept override {
        try {
            auto reader = Stream::borrow(stream.stream(), stream.device_index());
            slots->reader[packet%2].record(reader);
        } catch (...) {
            std::terminate();
        }
    }
};

class UnequalSlots {
public:
    UnequalSlots(std::vector<ct::SellPacket> inputs, size_t capacity, int device)
        : slots_(c10::make_intrusive<Slots>(std::move(inputs), capacity, device)) {}

    ct::SellTensor bind(size_t step) {
        auto &slots = *slots_;
        TORCH_CHECK(step < slots.hosts.size() && step == (slots.active ? slots.current+1 : 0),
                    "unequal slot control steps must advance in order");
        slots.active = true; slots.current = step;
        slots.submit(step+1);
        return ct::sparse_sell_tensor(slots.hosts[step], at::Device(at::kCUDA, slots.arena.device()),
                                      c10::make_intrusive<SlotLease>(slots_, step));
    }

private:
    c10::intrusive_ptr<Slots> slots_;
};

} // namespace

PYBIND11_MODULE(_scheduled_slots, module) {
    module.def("address", [](const ct::SellPacket &packet) { return reinterpret_cast<uintptr_t>(packet.data()); });
    py::class_<UnequalSlots>(module, "UnequalSlots")
        .def(py::init<std::vector<ct::SellPacket>, size_t, int>())
        .def("bind", &UnequalSlots::bind);
}

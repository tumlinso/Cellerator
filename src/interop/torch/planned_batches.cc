#include <Cellerator/tensor/torch_planned_batches.hh>

#include "batch_lock.hh"

#include <Cellerator/execution/streaming/cuda_uploads.cuh>
#include <c10/cuda/CUDAFunctions.h>
#include <new>

namespace cellerator::tensor::detail {
namespace {

namespace planning = execution::planning;
using execution::streaming::CudaUploads;
using execution::streaming::UploadSlot;
using memory::cuda::Event;
using memory::cuda::Stream;
using memory::status;

constexpr size_t alignment = base::device::SlicedEllLayout::alignment;

void require_success(status result, const char *operation) {
    TORCH_CHECK(result == status::success, "scheduled SELL batches could not ", operation,
                " (staging status ", static_cast<unsigned>(result), ")");
}

at::Device indexed_device(at::Device device) {
    TORCH_CHECK(device.is_cuda(), "scheduled SELL batches require a CUDA destination");
    return device.has_index() ? device : at::Device(at::kCUDA, c10::cuda::current_device());
}

struct PlanEvents {
    Event ready, last_reader;
    explicit PlanEvents(int device) : ready(device), last_reader(device) {}
};

struct PlanArena {
    memory::StripedBuffer storage;
    Stream copy;
    CudaUploads uploads;

    PlanArena(size_t bytes, int device) : storage(bytes, device), copy(device) {}
    ~PlanArena() { uploads.drain(); }
};

// GPU resources and preparation storage exist only while the iterator is open.
// An escaped tensor retains the small state and its own prepared packet.
struct PlannedWork {
    PlanArena *arena = nullptr;
    SellPacket *packets = nullptr, *leases = nullptr;
    size_t *packet_bytes = nullptr;
    planning::PacketUploadPlan plan{};
    UploadSlot *slots = nullptr;
    PlanEvents *events = nullptr;
    size_t events_ready = 0;

    ~PlannedWork() {
        delete arena;
        while (events_ready) events[--events_ready].~PlanEvents();
        ::operator delete(events);
        delete[] slots;
        delete[] plan.segments;
        delete[] plan.epoch_offsets;
        delete[] plan.spans;
        delete[] packet_bytes;
        delete[] leases;
        delete[] packets;
    }

    void prepare(int device, size_t capacity, size_t lookahead, const SellPacket *source, size_t count) {
        TORCH_CHECK(source && count < SIZE_MAX, "scheduled SELL batches require a valid packet sequence");
        size_t segment_capacity;
        require_success(planning::packet_transfer_bound(count, lookahead, &segment_capacity), "size upload plan");
        packet_bytes = new size_t[count];
        for (size_t i = 0; i < count; ++i) {
            TORCH_CHECK(source[i].is_pinned(), "scheduled SELL batches require pinned CPU packets at index ", i,
                        "; call packet.pin_memory() during preparation");
            packet_bytes[i] = source[i].bytes();
            TORCH_CHECK(packet_bytes[i] <= capacity, "SELL packet at index ", i, " requires ", packet_bytes[i],
                        " bytes and fixed arena capacity is ", capacity, " bytes");
        }
        plan.spans = new planning::PacketSpan[count];
        plan.epoch_offsets = new size_t[count + 1];
        plan.segments = new planning::PacketTransfer[segment_capacity];
        plan.segment_capacity = segment_capacity;
        require_success(planning::plan_packet_uploads(packet_bytes, count, {capacity, alignment, lookahead}, &plan),
                        "plan uploads");

        packets = new SellPacket[count];
        leases = new SellPacket[count];
        slots = new UploadSlot[count];
        size_t event_bytes;
        TORCH_CHECK(!__builtin_mul_overflow(count, sizeof(PlanEvents), &event_bytes), "too many scheduled SELL packets");
        events = static_cast<PlanEvents *>(::operator new(event_bytes));
        for (size_t i = 0; i < count; ++i) {
            auto *event = ::new (events + i) PlanEvents(device);
            ++events_ready;
            packets[i] = leases[i] = source[i];
            slots[i] = {{source[i].data(), packet_bytes[i], leases + i, release_host}, &event->ready, &event->last_reader};
        }
        arena = new PlanArena(capacity, device);
        require_success(arena->uploads.prepare(arena->storage, arena->copy, plan, slots, count, alignment), "bind upload plan");
        require_success(arena->uploads.submit(), "queue first uploads");
    }

    static void release_host(void *lease) noexcept { *static_cast<SellPacket *>(lease) = {}; }
};

} // namespace

struct PlannedSellBatchState final : c10::intrusive_ptr_target {
    const at::Device device;
    const size_t count;
    pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
    PlannedWork *work = nullptr;
    size_t current = 0;
    bool yielded = false, failed = false;

    PlannedSellBatchState(at::Device target, size_t count) : device(indexed_device(target)), count(count) {}

    ~PlannedSellBatchState() override {
        delete work;
        pthread_mutex_destroy(&mutex);
    }

    void close() {
        BatchLock lock(mutex);
        delete work;
        work = nullptr;
    }

    const void *acquire(size_t packet, c10::cuda::CUDAStream reader) {
        BatchLock lock(mutex);
        TORCH_CHECK(work && yielded && packet == current,
                    "scheduled SELL packet is retired or closed; enqueue all its readers before advancing batches");
        TORCH_CHECK(!failed, "scheduled SELL staging previously failed");
        TORCH_CHECK(reader.device_index() == device.index(), "scheduled SELL reader is on the wrong CUDA device");
        auto stream = Stream::borrow(reader.stream(), reader.device_index());
        memory::cuda::ConstDeviceView view;
        const auto result = work->arena->uploads.wait_reader(packet, stream, &view);
        failed = result != status::success;
        require_success(result, "wait for packet readiness");
        lock.handoff();
        return view.data;
    }

    void release(size_t packet, c10::cuda::CUDAStream reader) noexcept {
        try {
            auto stream = Stream::borrow(reader.stream(), reader.device_index());
            failed = work->arena->uploads.note_reader(packet, stream) != status::success;
        } catch (...) {
            failed = true;
        }
        pthread_mutex_unlock(&mutex);
    }
};

namespace {

class PlannedResidency final : public SellResidency {
public:
    PlannedResidency(const c10::intrusive_ptr<PlannedSellBatchState> &state, size_t packet)
        : state_(state), packet_(packet) {}

    const void *acquire(c10::cuda::CUDAStream reader) override { return state_->acquire(packet_, reader); }
    void release(c10::cuda::CUDAStream reader) noexcept override { state_->release(packet_, reader); }

private:
    c10::intrusive_ptr<PlannedSellBatchState> state_;
    const size_t packet_;
};

} // namespace
} // namespace cellerator::tensor::detail

namespace cellerator::tensor {

SellPlannedBatches::SellPlannedBatches(at::Device device, size_t arena_bytes, size_t lookahead,
                                       const SellPacket *packets, size_t count)
    : state_(c10::make_intrusive<detail::PlannedSellBatchState>(device, count)) {
    const size_t capacity = arena_bytes / detail::alignment * detail::alignment;
    TORCH_CHECK(capacity, "scheduled SELL batches require a positive aligned arena capacity");
    TORCH_CHECK(lookahead && lookahead <= execution::planning::max_packet_lookahead,
                "scheduled SELL batch lookahead must be between 1 and ", execution::planning::max_packet_lookahead);
    if (!count) return;
    state_->work = new detail::PlannedWork;
    state_->work->prepare(state_->device.index(), capacity, lookahead, packets, count);
}

SellPlannedBatches::~SellPlannedBatches() { close(); }

SellTensor SellPlannedBatches::next() {
    auto &state = *state_;
    detail::BatchLock lock(state.mutex);
    if (!state.work) return {};
    TORCH_CHECK(!state.failed, "scheduled SELL staging previously failed");
    auto &uploads = state.work->arena->uploads;
    if (state.yielded) {
        const auto result = uploads.retire(state.current);
        state.failed = result != memory::status::success;
        detail::require_success(result, "retire packet");
        ++state.current;
        state.yielded = false;
    }
    if (state.current == state.count) return {};
    auto &packet = state.work->packets[state.current];
    auto result = sparse_sell_tensor(packet, state.device,
        c10::make_intrusive<detail::PlannedResidency>(state_, state.current));
    packet = {};
    state.yielded = true;
    return result;
}

void SellPlannedBatches::close() { state_->close(); }

} // namespace cellerator::tensor

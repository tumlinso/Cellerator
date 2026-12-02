#include <Cellerator/tensor/torch_batches.hh>

#include "batch_lock.hh"

#ifdef CELLERATOR_TORCH_SELL_TEST_HOOKS
#include "batches_test_access.hh"
#endif

#include <Cellerator/execution/streaming/cuda_staging.cuh>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <pthread.h>

namespace cellerator::tensor::detail {
namespace {

using execution::streaming::CudaStaging;
using execution::streaming::DeviceTicket;
using execution::streaming::FetchState;
using execution::streaming::StageEvents;
using memory::cuda::Event;
using memory::cuda::PinnedBuffer;
using memory::cuda::Stream;
using memory::status;

void require_success(status result, const char *operation) {
    TORCH_CHECK(result == status::success, "SELL batch ", operation, " failed with staging status ",
                static_cast<unsigned>(result));
}

at::Device indexed_device(at::Device device) {
    TORCH_CHECK(device.is_cuda(), "prepared tensor batches require a CUDA destination");
    return device.has_index() ? device : at::Device(at::kCUDA, c10::cuda::current_device());
}

struct HostUpload {
    PinnedBuffer scratch{0};
    SellPacket retained;
    bool active = false;

    static void complete(void *context) noexcept {
        auto &upload = *static_cast<HostUpload *>(context);
        upload.retained = {};
        upload.active = false;
    }

    void reserve(size_t bytes) {
        if (scratch.bytes() < bytes) {
            scratch = PinnedBuffer(0);
            scratch = PinnedBuffer(bytes);
        }
    }

    void copy_pageable(const SellPacket &packet) {
        __builtin_memcpy(scratch.data(), packet.data(), packet.bytes());
    }
};

struct StagedSlot {
    SellPacket packet;
    DeviceTicket ticket{};
};

struct BatchArena {
    memory::StripedBuffer storage;
    Stream copy;
    Event ready[2], reader[2];
    CudaStaging staging;
    StagedSlot slots[2];

    BatchArena(size_t bytes, int device)
        : storage(bytes, device), copy(device), ready{Event(device), Event(device)},
          reader{Event(device), Event(device)} {
        const StageEvents events[2]{{ready, reader}, {ready + 1, reader + 1}};
        require_success(staging.prepare(storage, copy, events, CudaStaging::packet_alignment), "prepare");
    }

    ~BatchArena() { reset(); }

    StagedSlot *find(const SellPacket &packet) noexcept {
        for (auto &slot : slots) {
            if (slot.ticket.owner && slot.packet.data() == packet.data() && slot.packet.bytes() == packet.bytes())
                return &slot;
        }
        return nullptr;
    }

    void retire_except(const StagedSlot *keep) {
        for (auto &slot : slots) {
            if (&slot != keep && slot.ticket.owner) {
                const auto result = staging.release(slot.ticket, nullptr);
                slot = {};
                require_success(result, "retire");
            }
        }
    }

    // On admission, the staging ticket takes over the reserved host slot.
    bool submit(const SellPacket &packet, const void *source, HostUpload &upload) {
        require_success(staging.progress(), "progress");
        if (!staging.can_stage()) return false;
        StagedSlot *slot = nullptr;
        for (auto &candidate : slots) if (!candidate.ticket.owner) { slot = &candidate; break; }
        TORCH_CHECK(slot, "SELL staging could not find a free packet slot");
        const auto result = staging.stage({source, packet.bytes(), &upload, HostUpload::complete}, &slot->ticket);
        if (slot->ticket.owner) slot->packet = packet;
        else HostUpload::complete(&upload);
        require_success(result, "upload");
        return true;
    }

    void reset() noexcept {
        for (auto &slot : slots) {
            if (slot.ticket.owner) {
                staging.release(slot.ticket, nullptr);
                slot = {};
            }
        }
        if (staging.drain() != status::success) {
            try {
                copy.synchronize();
                for (auto &event : reader) if (event.recorded()) event.synchronize();
            } catch (...) {
                // The CUDA context can already have failed during cleanup.
            }
        }
    }
};

} // namespace

struct SellBatchState final : c10::intrusive_ptr_target {
    const at::Device device;
    const size_t bound;
    pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t wake = PTHREAD_COND_INITIALIZER;
    pthread_t worker{};
    // Scratch outlives an arena replacement. A worker reserves one slot until
    // it submits the copy or discards the request, even with the mutex released.
    HostUpload uploads[2];
    BatchArena *arena = nullptr;
    SellPacket pending;
    const void *current = nullptr;
    bool closed = false, failed = false, worker_started = false, demanding = false;
#ifdef CELLERATOR_TORCH_SELL_TEST_HOOKS
    void (*before_host_copy)(void *) = nullptr;
    void *host_copy_context = nullptr;
#endif

    SellBatchState(at::Device target, size_t arena_bytes)
        : device(indexed_device(target)), bound(arena_bytes) {}

    ~SellBatchState() override {
        delete arena;
        pthread_cond_destroy(&wake);
        pthread_mutex_destroy(&mutex);
    }

    void check(const SellPacket &packet, bool require_open) const {
        TORCH_CHECK(!require_open || !closed, "SELL batch iterator is closed");
        TORCH_CHECK(!failed || (!require_open && closed), "SELL staging previously failed on its CUDA device");
        TORCH_CHECK(packet.defined(), "prepared tensor batches require a defined packet");
        TORCH_CHECK(packet.device().is_cpu() || packet.device() == device,
                    "prepared tensor packet belongs to ", packet.device(), " and batches target ", device);
        TORCH_CHECK(!packet.device().is_cpu() || !bound || packet.bytes() <= usable_bound(),
                    "SELL packet requires ", packet.bytes(), " bytes and arena bound is ", bound, " bytes");
    }

    void prefetch(const SellPacket &packet) {
        BatchLock lock(mutex);
        check(packet, true);
        if (!packet.device().is_cpu() || demanding) return;
        if (!arena) prepare_arena(packet.bytes());
        if (packet.bytes() > arena->storage.bytes() || arena->find(packet) || same_packet(pending, packet)) return;
        if (!packet.is_pinned() || !submit_pinned(packet)) request(packet);
    }

    void bind(const SellPacket &packet) {
        BatchLock lock(mutex);
        wait_for_demand();
        check(packet, true);
        if (arena) {
            const auto *selected = arena->find(packet);
            if (current != packet.data() || !selected) arena->retire_except(selected);
        }
        if (packet.device().is_cpu()) {
            if (!arena || packet.bytes() > arena->storage.bytes()) prepare_arena(packet.bytes());
            TORCH_CHECK(ensure_staged(packet), "SELL batch iterator closed during staging");
        }
        current = packet.data();
        pthread_cond_broadcast(&wake);
    }

    const void *acquire(const SellPacket &packet, c10::cuda::CUDAStream reader, SellPacket *replay) {
        BatchLock lock(mutex);
        check(packet, false);
        TORCH_CHECK(device.index() == reader.device_index(), "SELL batch reader is on the wrong CUDA device");
        if (closed || !acquire_staged(packet)) {
            replay_after_close(packet, reader, *replay);
            lock.handoff();
            return replay->data();
        }
        auto *slot = arena->find(packet);
        auto report = arena->staging.poll_prepared(slot->ticket);
        if (report.state == FetchState::pending) {
            arena->retire_except(slot);
            report = arena->staging.poll_prepared(slot->ticket);
        }
        pthread_cond_broadcast(&wake);
        TORCH_CHECK(report.state == FetchState::ready, "SELL batch did not produce a ready device view");
        auto borrow = Stream::borrow(reader.stream(), reader.device_index());
        require_success(arena->staging.wait_reader(slot->ticket, borrow), "wait for packet");
        lock.handoff();
        return report.batch.bytes.data;
    }

    void release(const SellPacket &packet, c10::cuda::CUDAStream reader, SellPacket *replay) noexcept {
        if (replay->defined()) {
            *replay = {};
        } else {
            const auto *slot = arena->find(packet);
            if (!slot || note(slot->ticket, reader) != status::success) {
                cudaStreamSynchronize(reader.stream());
                failed = true;
                pthread_cond_broadcast(&wake);
            }
        }
        pthread_mutex_unlock(&mutex);
    }

    void close() {
        bool join = false;
        {
            BatchLock lock(mutex);
            if (closed) return;
            closed = true;
            pending = {};
            current = nullptr;
            join = worker_started;
            pthread_cond_broadcast(&wake);
        }
        if (join) pthread_join(worker, nullptr);
        BatchLock lock(mutex);
        delete arena;
        arena = nullptr;
        for (auto &upload : uploads) {
            HostUpload::complete(&upload);
            upload.scratch = PinnedBuffer(0);
        }
    }

private:
    static bool same_packet(const SellPacket &a, const SellPacket &b) noexcept {
        return a.data() == b.data() && a.bytes() == b.bytes();
    }

    void wait_for_demand() {
        while (demanding && !closed && !failed) pthread_cond_wait(&wake, &mutex);
    }

    bool acquire_staged(const SellPacket &packet) {
        if (arena && arena->find(packet)) return true;
        wait_for_demand();
        if (closed) return false;
        check(packet, false);
        if (arena && arena->find(packet)) return true;
        if (!arena || packet.bytes() > arena->storage.bytes()) prepare_arena(packet.bytes());
        arena->retire_except(nullptr);
        return ensure_staged(packet);
    }

    static void replay_after_close(const SellPacket &packet, c10::cuda::CUDAStream reader, SellPacket &replay) {
        // The temporary is allocated, written, and consumed on the same Torch
        // stream. Its allocator can recycle it in stream order after release.
        const c10::cuda::CUDAStreamGuard guard(reader);
        replay = packet.to(reader.device(), true);
    }

    HostUpload *reserve_upload() {
        require_success(arena->staging.progress(), "progress");
        for (auto &upload : uploads) {
            if (!upload.active) {
                upload.active = true;
                return &upload;
            }
        }
        return nullptr;
    }

    bool submit_pinned(const SellPacket &packet) {
        require_success(arena->staging.progress(), "progress");
        if (!arena->staging.can_stage()) return false;
        auto *upload = reserve_upload();
        if (!upload) return false;
        upload->retained = packet;
        if (arena->submit(packet, packet.data(), *upload)) return true;
        HostUpload::complete(upload);
        return false;
    }

    void request(const SellPacket &packet) {
        if (!worker_started) {
            TORCH_CHECK(pthread_create(&worker, nullptr, run, this) == 0,
                        "SELL background staging worker could not start");
            worker_started = true;
        }
        pending = packet;
        pthread_cond_broadcast(&wake);
    }

    bool ensure_staged(const SellPacket &packet) {
        if (arena->find(packet)) return true;
        if (packet.is_pinned() && submit_pinned(packet)) return true;
        request(packet);
        demanding = true;
        while (!closed && !failed && !arena->find(packet)) pthread_cond_wait(&wake, &mutex);
        demanding = false;
        pthread_cond_broadcast(&wake);
        if (closed) return false;
        TORCH_CHECK(!failed, "SELL background staging failed");
        return true;
    }

    static void *run(void *context) noexcept {
        auto &state = *static_cast<SellBatchState *>(context);
        try {
            state.prefetch_pending();
        } catch (...) {
            pthread_mutex_lock(&state.mutex);
            state.failed = true;
            pthread_cond_broadcast(&state.wake);
            pthread_mutex_unlock(&state.mutex);
        }
        return nullptr;
    }

    void prefetch_pending() {
        Event fence(device.index());
        SellPacket prepared;
        HostUpload *scratch = nullptr;
        while (true) {
            bool copy_pageable = false;
#ifdef CELLERATOR_TORCH_SELL_TEST_HOOKS
            void (*observer)(void *) = nullptr;
            void *context = nullptr;
#endif
            {
                BatchLock lock(mutex);
                if (scratch && (closed || !same_packet(pending, prepared))) {
                    HostUpload::complete(scratch);
                    scratch = nullptr;
                    prepared = {};
                }
                while (!closed && !pending.defined()) pthread_cond_wait(&wake, &mutex);
                if (closed) return;
                if (arena->find(pending)) {
                    if (scratch) HostUpload::complete(scratch);
                    scratch = nullptr;
                    prepared = {};
                    pending = {};
                    pthread_cond_broadcast(&wake);
                    continue;
                }
                const bool pinned = !scratch && pending.is_pinned();
                if ((scratch && arena->submit(prepared, scratch->scratch.data(), *scratch)) ||
                    (pinned && submit_pinned(pending))) {
                    scratch = nullptr;
                    prepared = {};
                    pending = {};
                    pthread_cond_broadcast(&wake);
                    continue;
                }
                if (!scratch && !pinned) {
                    scratch = reserve_upload();
                    if (scratch) {
                        prepared = pending;
                        copy_pageable = true;
#ifdef CELLERATOR_TORCH_SELL_TEST_HOOKS
                        observer = before_host_copy;
                        context = host_copy_context;
#endif
                    }
                }
                if (!copy_pageable && !signal_reclaim(fence)) continue;
            }
            if (copy_pageable) {
                scratch->reserve(prepared.bytes());
#ifdef CELLERATOR_TORCH_SELL_TEST_HOOKS
                if (observer) observer(context);
#endif
                scratch->copy_pageable(prepared);
            } else {
                fence.synchronize();
            }
        }
    }

    bool signal_reclaim(Event &fence) {
        const auto result = arena->staging.signal_reclaim(fence);
        if (result == status::capacity_exceeded) {
            if (!arena->staging.can_stage()) pthread_cond_wait(&wake, &mutex);
            return false;
        }
        require_success(result, "wait for free staging slot");
        return true;
    }

    size_t usable_bound() const noexcept {
        constexpr size_t alignment = CudaStaging::packet_alignment;
        return bound / alignment * alignment;
    }

    void prepare_arena(size_t required) {
        const size_t bytes = bound ? usable_bound() : required <= SIZE_MAX / 2 ? required * 2 : required;
        delete arena;
        arena = nullptr;
        try {
            arena = new BatchArena(bytes, device.index());
        } catch (...) {
            pending = {};
            pthread_cond_broadcast(&wake);
            throw;
        }
    }

    status note(DeviceTicket ticket, c10::cuda::CUDAStream reader) noexcept {
        try {
            auto borrow = Stream::borrow(reader.stream(), reader.device_index());
            return arena->staging.note_reader(ticket, borrow);
        } catch (...) {
            return status::cuda_failure;
        }
    }
};

#ifdef CELLERATOR_TORCH_SELL_TEST_HOOKS
void SellBatchTestAccess::before_host_copy(SellBatches &batches, void (*observer)(void *), void *context) {
    auto &state = *batches.state_;
    BatchLock lock(state.mutex);
    state.before_host_copy = observer;
    state.host_copy_context = context;
}
#endif

namespace {

class BatchResidency final : public SellResidency {
public:
    BatchResidency(const c10::intrusive_ptr<SellBatchState> &state, const SellPacket &packet)
        : state_(state), packet_(packet) {}

    const void *acquire(c10::cuda::CUDAStream reader) override { return state_->acquire(packet_, reader, &replay_); }
    void release(c10::cuda::CUDAStream reader) noexcept override { state_->release(packet_, reader, &replay_); }

private:
    c10::intrusive_ptr<SellBatchState> state_;
    SellPacket packet_, replay_;
};

} // namespace
} // namespace cellerator::tensor::detail

namespace cellerator::tensor {

SellBatches::SellBatches(at::Device device, size_t arena_bytes)
    : state_(c10::make_intrusive<detail::SellBatchState>(device, arena_bytes)) {}
SellBatches::~SellBatches() { if (state_) state_->close(); }
SellBatches::SellBatches(SellBatches &&) noexcept = default;
SellBatches &SellBatches::operator=(SellBatches &&other) noexcept {
    if (this != &other) {
        if (state_) state_->close();
        state_ = static_cast<c10::intrusive_ptr<detail::SellBatchState> &&>(other.state_);
    }
    return *this;
}

void SellBatches::prefetch(const SellPacket &packet) {
    TORCH_CHECK(state_, "SELL batch iterator is empty");
    state_->prefetch(packet);
}

SellTensor SellBatches::bind(const SellPacket &packet) {
    TORCH_CHECK(state_, "SELL batch iterator is empty");
    state_->bind(packet);
    if (packet.device().is_cuda()) return sparse_sell_tensor(packet, state_->device);
    return sparse_sell_tensor(packet, state_->device, c10::make_intrusive<detail::BatchResidency>(state_, packet));
}

void SellBatches::close() {
    if (state_) state_->close();
}

} // namespace cellerator::tensor

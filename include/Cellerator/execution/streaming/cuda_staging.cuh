#pragma once

#include <Cellerator/execution/streaming/fetch.hh>
#include <Cellerator/execution/streaming/placement.hh>
#include <Cellerator/memory/striped/StripedBuffer.hh>

namespace cellerator::execution::streaming {

struct CudaStaging;
struct DeviceTicket {
    const CudaStaging *owner = nullptr;
    uint64_t generation = 0;
    unsigned slot = 0;
};

struct StageEvents {
    memory::cuda::Event *ready = nullptr, *last_reader = nullptr;
    // Optional caller-provisioned timing-enabled pairs. Each brackets only
    // its copy. Read their timings once ready and before reusing the slot.
    memory::cuda::Event *early_begin = nullptr, *early_end = nullptr;
    memory::cuda::Event *deferred_begin = nullptr, *deferred_end = nullptr;
};

struct DeviceBatch {
    tensor::base::device::SlicedEllView view{};
    SourceInfo source{};
    uint64_t batch = 0;
    const layout::SlicedEllRow *row_map = nullptr;
    const memory::cuda::Event *ready = nullptr;
    PacketPlacement placement{};
};

struct StageReport {
    FetchState state = FetchState::stale;
    memory::status status = memory::status::invalid_argument;
    DeviceBatch batch{};
};

struct PreparedHostPacket {
    const void *data = nullptr;
    size_t bytes = 0;
    void *owner = nullptr;
    void (*release)(void *) noexcept = nullptr;
};

struct PreparedDevicePacket {
    memory::cuda::DeviceView bytes{};
    const memory::cuda::Event *ready = nullptr;
    PacketPlacement placement{};
};

struct PreparedStageReport {
    FetchState state = FetchState::stale;
    memory::status status = memory::status::invalid_argument;
    PreparedDevicePacket batch{};
};

// The coordinator retains the arena, stream, and distinct events through
// drain. Calls on one stager are serialized by the caller.
struct CudaStaging {
    static constexpr size_t packet_alignment = 32;

    CudaStaging() noexcept = default;
    CudaStaging(const CudaStaging &) = delete;
    CudaStaging &operator=(const CudaStaging &) = delete;

    // Alignment is a power of two shared by the device arena and packet sizes.
    memory::status prepare(memory::StripedBuffer &arena, const memory::cuda::Stream &copy,
                           const StageEvents (&events)[2], size_t minimum_early_bytes,
                           size_t alignment = packet_alignment) noexcept;
    // Keep the queue live through drain. Once admitted, the stager releases
    // the fetch ticket. The caller still owns the row map.
    memory::status prepare(FetchQueue &queue, memory::StripedBuffer &arena,
                           const memory::cuda::Stream &copy, const StageEvents (&events)[2],
                           size_t minimum_early_bytes) noexcept;
    void set_minimum_early_bytes(size_t n) noexcept { minimum_early_ = n; }
    // A prepared packet has pinned bytes and needs no knowledge of its layout.
    // A newly published ticket transfers the host lease even if submission
    // reports a CUDA failure. The stager invokes release after copying or
    // during drain. With both owner and release null, the caller retains the
    // span through copy completion or drain.
    memory::status stage(PreparedHostPacket packet, DeviceTicket *ticket) noexcept;
    memory::status stage(FetchTicket packet, DeviceTicket *ticket) noexcept;
    memory::status progress() noexcept;
    bool can_stage() const noexcept { return arena_ && !failed_ && (!slots_[0].live || !slots_[1].live); }
    // A ready view has a recorded copy event. Order all readers after it.
    PreparedStageReport poll_prepared(DeviceTicket ticket) noexcept;
    StageReport poll(DeviceTicket ticket) noexcept;

    // Serialize wait, enqueue, and note on the host. A reader waits for the
    // upload and earlier readers without blocking the host. Note the same
    // stream after its last command, before waiting for another or retiring.
    // Keep an explicit reader stream valid through its recorded completion.
    memory::status wait_reader(DeviceTicket ticket, const memory::cuda::Stream &reader) noexcept;
    memory::status note_reader(DeviceTicket ticket, const memory::cuda::Stream &reader) noexcept;
    // A supplied stream must already follow every reader. A null stream
    // retains the last recorded reader dependency, if any.
    memory::status release(DeviceTicket ticket, const memory::cuda::Stream *last_reader) noexcept;
    // Record a distinct copy-stream fence after a retiring slot's remaining
    // work. A caller can then wait outside its coordinator lock. Check
    // can_stage() after capacity_exceeded to distinguish an already free slot.
    memory::status signal_reclaim(memory::cuda::Event &fence) noexcept;
    // Wait only on a retiring slot when both slots are occupied, then progress.
    memory::status reclaim() noexcept;
    // Explicit cleanup waits for submitted copies and recorded uses. Release
    // any published view before draining. Packet queue drain remains separate.
    memory::status drain() noexcept;

private:
    struct Slot {
        bool live = false, high = false, ready_recorded = false, delivered = false;
        bool released = false, last_reader_recorded = false;
        uint64_t generation = 0, previous_generation = 0;
        cudaStream_t reader_stream = nullptr;
        FetchTicket host{};
        StageEvents events{};
        PreparedHostPacket packet{};
        PreparedDevicePacket device{};
        DeviceBatch batch{};
    };

    Slot *lookup(DeviceTicket ticket) noexcept;
    memory::status admit(PreparedHostPacket packet, FetchTicket host,
                         const FetchedBatch *fetched, DeviceTicket *ticket) noexcept;
    memory::status release_host(Slot &slot) noexcept;
    void upload(Slot &slot, size_t offset, size_t bytes, bool deferred);

    FetchQueue *queue_ = nullptr;
    memory::StripedBuffer *arena_ = nullptr;
    const memory::cuda::Stream *copy_ = nullptr;
    Slot slots_[2]{};
    uint64_t generation_ = 0;
    size_t minimum_early_ = 0, capacity_ = 0, alignment_ = packet_alignment;
    bool high_next_ = false, failed_ = false;
};

} // namespace cellerator::execution::streaming

#pragma once

#include <Cellerator/execution/planning/packet_upload.hh>
#include <Cellerator/execution/streaming/cuda_staging.cuh>

namespace cellerator::execution::streaming {

struct UploadSlot {
    PreparedHostPacket host{};
    memory::cuda::Event *ready = nullptr, *last_reader = nullptr;

    UploadSlot() noexcept = default;
    UploadSlot(PreparedHostPacket source, memory::cuda::Event *upload,
               memory::cuda::Event *retire) noexcept : host(source), ready(upload), last_reader(retire) {}

private:
    PreparedHostPacket active_{};
    size_t submitted_ = 0, next_reclaim_ = SIZE_MAX;
    friend struct CudaUploads;
};

// Borrow a fixed-order plan, one arena, one copy stream, and one slot with
// two caller-owned events per occurrence. All event handles must be distinct.
// Keep the plan and event bindings immutable through an explicit drain. Call
// on one host thread at a time.
struct CudaUploads {
    CudaUploads() noexcept = default;
    CudaUploads(const CudaUploads &) = delete;
    CudaUploads &operator=(const CudaUploads &) = delete;

    memory::status prepare(memory::StripedBuffer &arena, const memory::cuda::Stream &copy,
                           const planning::PacketUploadPlan &plan, UploadSlot *slots,
                           size_t count, size_t alignment = 32) noexcept;
    // Queue copies for epoch zero. A source may be supplied in its slot up to
    // the first epoch that copies it. The uploader snapshots the source at its
    // first attempted upload. Keep the pinned payload immutable until ready.
    // With a release callback it takes the lease and clears the slot's host
    // descriptor, including on CUDA failure. Unsubmitted leases stay with the
    // caller. Callbacks run during progress or drain and may not reenter it.
    memory::status submit() noexcept;
    memory::status progress() noexcept;

    // Every successful wait is matched by note on the same thread and stream.
    // Additional readers wait on the previous reader where needed. Keep reader
    // streams live through their recorded completion (or drain if still open).
    // Drain an open per-thread default stream on its reader thread.
    memory::status wait_reader(size_t packet, const memory::cuda::Stream &reader,
                               memory::cuda::ConstDeviceView *out) noexcept;
    memory::status note_reader(size_t packet, const memory::cuda::Stream &reader) noexcept;
    // Announce the final reader for this occurrence and queue the next epoch.
    // The occurrence may be skipped. After retirement, its view is unavailable.
    memory::status retire(size_t packet) noexcept;
    memory::status drain() noexcept;

private:
    memory::status submit_epoch(size_t epoch) noexcept;

    memory::StripedBuffer *arena_ = nullptr;
    const memory::cuda::Stream *copy_ = nullptr;
    const planning::PacketSpan *spans_ = nullptr;
    const size_t *epochs_ = nullptr;
    const planning::PacketTransfer *segments_ = nullptr;
    UploadSlot *slots_ = nullptr;
    size_t count_ = 0, current_ = 0, last_ = SIZE_MAX, copy_wait_ = SIZE_MAX;
    size_t host_head_ = SIZE_MAX, host_tail_ = SIZE_MAX;
    cudaStream_t reader_ = nullptr, last_stream_ = nullptr;
    bool started_ = false, reading_ = false, failed_ = false;
};

} // namespace cellerator::execution::streaming

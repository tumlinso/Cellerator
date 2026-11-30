#pragma once

#include <Cellerator/execution/streaming/source.hh>
#include <Cellerator/execution/tuning/fetch_tuning.hh>
#include <Cellerator/io/source.hh>
#include <Cellerator/layout/sliced_ell_pack.hh>

namespace cellerator::execution::streaming {

enum class FetchFormat : uint8_t { native, sliced_ell };
enum class FetchState : uint8_t { stale, pending, ready, failed, not_ready, end };

struct FetchQueue;
struct FetchTicket {
    const FetchQueue *owner = nullptr;
    uint64_t generation = 0;
    unsigned slot = 0;
};

using FetchJob = void (*)(void *) noexcept;
struct FetchWorker {
    void *context = nullptr;
    // Acceptance publishes the job argument and completes exactly once,
    // even during drain. The worker owns the cross-thread dispatch ordering.
    // Rejection means the submitter did not start and will not run the job.
    bool (*submit)(void *, FetchJob, void *) noexcept = nullptr;
};

struct FetchClock {
    void *context = nullptr;
    // Optional monotonic host clock. Coordinator and worker may call concurrently.
    uint64_t (*now_ns)(void *) noexcept = nullptr;
};

struct FetchRun {
    CellRange range;
    size_t logical_row, first_entry, entries;
    size_t plan_index = 0;
};

struct FetchWorkspace {
    SparseBuffers scratch{};
    FetchRun *runs = nullptr;
    size_t run_capacity = 0;
    unsigned *lengths = nullptr, *order = nullptr;
    uint64_t *source_lengths = nullptr;
    layout::SlicedEllRow *logical_rows = nullptr;
    size_t row_capacity = 0;
    layout::SlicedEllSlice *slices = nullptr;
    size_t slice_capacity = 0;
    // Common seekable I/O uses one caller-owned plan per coalesced run.
    io::ReadPlan *plans = nullptr;
    size_t plan_capacity = 0;
};

struct FetchSlotStorage {
    SparseBuffers native{};
    void *packet_data = nullptr;
    size_t packet_bytes = 0;
};

// Ranges express logical occurrence order, including repeated cells. The
// caller keeps them live until completion and supplies disjoint row-map storage
// that remains live through its own final consumer, including after release().
struct FetchRequest {
    const CellRange *ranges = nullptr;
    size_t range_count = 0;
    uint64_t batch = 0, logical_first = 0;
    layout::SlicedEllRow *row_map = nullptr;
    size_t row_map_capacity = 0;
};

// Requests up to max_cells. The returned range can be shorter. One forward
// request must finish before the next is submitted so the coordinator can
// assign the next logical position from the actual prior range.
struct FetchNextRequest {
    uint64_t max_cells = 0, batch = 0, logical_first = 0;
    layout::SlicedEllRow *row_map = nullptr;
    size_t row_map_capacity = 0;
};

struct FetchOptions {
    FetchFormat format = FetchFormat::native;
    unsigned slots = 1;
    layout::SlicedEllPackOptions packing{};
    bool record_source_counters = false;
    uint64_t max_coalesced_cells = 0;
};

struct FetchRequirements {
    size_t rows = 0, entries = 0, runs = 0, slices = 0;
    size_t value_bytes = 0, index_bytes = 0, offset_bytes = 0, packet_bytes = 0;
};

struct FetchTimes {
    uint64_t planning_ns = 0, read_ns = 0, packing_ns = 0;
    uint64_t queue_ns = 0;
};

struct FetchSourcePhase {
    uint64_t calls = 0, elapsed_ns = 0;
    io::ReadCounters counters{};
};

struct FetchSourcePhases {
    FetchSourcePhase sizing{}, lengths{}, payload{};
};

// Optional coordinator hook for future copy placements. The caller retains
// the copy context while tuning is enabled.
struct FetchCopySchedule {
    void *context = nullptr;
    void (*apply_minimum_early_bytes)(void *, size_t) noexcept = nullptr;
};

// Native buffers are cell-major, with rebased offsets and the exact types in
// source. Only the operand of the requested format is populated. Data views
// borrow the slot until release; the row map borrows the caller's request.
struct FetchedBatch {
    SourceInfo source{};
    uint64_t batch = 0;
    FetchRequirements required{};
    SparseBuffers native{};
    const void *packet_data = nullptr;
    tensor::base::device::SlicedEllLayout packet_layout{};
    const layout::SlicedEllRow *row_map = nullptr;
    ReadStats read{};
    FetchTimes time{};
    FetchSourcePhases source_phases{};
    uint64_t source_generation = 0, schedule_revision = 0;
    CellRange forward_range{};
    io::Validation validation = io::Validation::slice_verified;
    bool validation_reported = false;
};

struct FetchReport {
    FetchState state = FetchState::stale;
    memory::status status = memory::status::invalid_argument;
    FetchedBatch batch{};
    io::Status io_status = io::Status::ok;
};

// One coordinator and at most one outstanding worker job. Capacity and all
// user memory are supplied at prepare. Keep this object, its worker, source,
// and backing spans live until drain succeeds. No implicit synchronization.
struct FetchQueue {
    FetchQueue() noexcept = default;
    FetchQueue(const FetchQueue &) = delete;
    FetchQueue &operator=(const FetchQueue &) = delete;

    memory::status prepare(FetchSource source, FetchWorker worker, FetchClock clock,
                           FetchOptions options, FetchWorkspace workspace,
                           const FetchSlotStorage *slots, unsigned slot_count) noexcept;
    // Bind a compressed source whose major axis lists cells.
    memory::status prepare_io(io::Source source, FetchWorker worker, FetchClock clock,
                              FetchOptions options, FetchWorkspace workspace,
                              const FetchSlotStorage *slots, unsigned slot_count) noexcept;
    // Apply physical scheduling choices only to future submissions. Row
    // permutation is allowed only under the consumer's logical-order contract.
    memory::status configure(unsigned lookahead, bool reorder_rows) noexcept;
    memory::status fetch(FetchRequest request, FetchTicket *ticket) noexcept;
    memory::status fetch_next(FetchNextRequest request, FetchTicket *ticket) noexcept;
    FetchReport poll(FetchTicket ticket) noexcept;
    memory::status release(FetchTicket ticket) noexcept;

    // Tune at a window boundary after the caller observes consumer completion
    // and releases every ticket in the measured revision. Copy tuning requires
    // an explicit hook. A manual configure call ends tuning.
    memory::status enable_tuning(tuning::FetchTuneOptions options,
                                 size_t minimum_early_bytes = SIZE_MAX,
                                 FetchCopySchedule copy = {}) noexcept;
    tuning::FetchTuneDecision observe(tuning::FetchWindow window) noexcept;
    uint64_t schedule_revision() const noexcept { return tuning_ ? tuner_.revision() : 0; }

    // Stop accepting work, cancel unsubmitted jobs, and poll until the worker
    // and all leased results are released. Existing ready views stay live.
    bool drain() noexcept;

private:
    enum class Phase : uint8_t { free, queued, running, finished };
    struct Slot {
        FetchQueue *queue = nullptr;
        FetchSlotStorage storage{};
        FetchRequest request{};
        FetchOptions options{};
        uint64_t generation = 0;
        uint64_t submitted_ns = 0, max_cells = 0;
        bool consumed_forward = false;
        Phase phase = Phase::free;
        unsigned complete = 0;
        FetchReport report{};
    };

    static void read_job(void *) noexcept;
    memory::status prepare_source(FetchSource legacy, io::Source source, FetchWorker worker,
                                  FetchClock clock, FetchOptions options, FetchWorkspace workspace,
                                  const FetchSlotStorage *slots, unsigned slot_count) noexcept;
    memory::status submit(FetchRequest request, uint64_t max_cells, FetchTicket *ticket) noexcept;
    memory::status read_batch(Slot &slot) noexcept;
    memory::status read_forward(Slot &slot) noexcept;
    void advance() noexcept;
    Slot *lookup(FetchTicket ticket) noexcept;

    FetchSource source_{};
    io::Source io_source_{};
    FetchWorker worker_{};
    FetchClock clock_{};
    FetchOptions options_{};
    FetchWorkspace workspace_{};
    Slot slots_[2]{};
    uint64_t generation_ = 0, next_forward_ = 0;
    unsigned slot_count_ = 0, running_ = 2;
    bool draining_ = false, forwarded_ = false, forward_failed_ = false, tuning_ = false;
    tuning::FetchTuner tuner_{};
    FetchCopySchedule tune_copy_{};
};

} // namespace cellerator::execution::streaming

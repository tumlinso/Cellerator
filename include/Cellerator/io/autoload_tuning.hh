#pragma once

#include <Cellerator/io/source.hh>
#include <Cellerator/layout/sliced_ell_pack.hh>

namespace cellerator::io::autoload {

enum class TuningLayout : uint8_t { sliced_ell, csr };
enum class TuningCache : uint8_t { source, cached_source, decoded, part };
enum class TuningDecision : uint8_t { unchanged, trial, promoted, restored, incomparable, over_budget };
enum TuningKnob : unsigned {
    tune_workers = 1u, tune_batch = 2u, tune_bundle = 4u, tune_lookahead = 8u,
    tune_coalesce = 16u, tune_layout = 32u, tune_all = 63u
};

struct TuningContext {
    uint64_t source = 0, workload = 0, hardware = 0;
    size_t host_bytes = 0, spool_bytes = 0;
    unsigned max_workers = 1, max_lookahead = 2;
};

struct TuningOptions {
    bool enabled = true, allow_csr = true;
    double minimum_gain = 0.05, maximum_latency_growth = 0.10;
    unsigned knobs = tune_all;
};

struct TuningSchedule {
    size_t batch_bytes = 1u << 20, bundle_bytes = 4u << 20;
    unsigned workers = 1, lookahead = 1, coalesce_rows = 256;
    TuningLayout layout = TuningLayout::csr;
    unsigned slice_rows = 16, sort_window = 0;
};

struct LayoutEstimate {
    TuningLayout layout = TuningLayout::sliced_ell;
    unsigned slice_rows = 0, sort_window = 0;
    size_t bytes = 0;
};

// Measures one fixed set of logical occurrences. completion_ns, when supplied,
// is elapsed from submission through caller completion, including delivery.
struct TuningWindow {
    uint64_t work = 0, cells = 0, entries = 0, elapsed_ns = 0;
    uint64_t foreground_p95_ns = 0, completion_ns = 0;
    size_t host_bytes = 0, spool_bytes = 0;
    TuningCache cache = TuningCache::source;
    // Estimated from committed part writes. Kept separate from measured time.
    uint64_t estimated_spool_ns = 0;
};

struct TuningCandidate {
    TuningSchedule schedule{};
    uint64_t base_revision = 0, revision = 0;
    unsigned knob = 0;
};

struct TuningRecord {
    TuningContext context{};
    TuningSchedule schedule{};
    uint64_t revision = 0;
    unsigned knobs = 0;
    bool allow_csr = false;
    double minimum_gain = 0., maximum_latency_growth = 0.;
};

// Scratch is shared by the nine SELL estimates. Largest slice count is
// ceil(rows/8). Output holds at most nine SELL entries and one CSR entry.
inline constexpr size_t maximum_layout_estimates = 10;
size_t estimate_layouts(const unsigned *lengths, size_t rows, size_t cols, size_t capacity,
                        unsigned *order, size_t order_capacity, layout::SlicedEllSlice *slices,
                        size_t slice_capacity, LayoutEstimate *out, size_t out_capacity,
                        bool compact_csr = false, bool compact_sell = false,
                        bool compact_maps = false, bool compact_offsets = false) noexcept;

// Serialize access with the session coordinator lock. A trial stays pending
// across three paired measurements of distinct logical windows.
class Tuner {
public:
    bool start(TuningContext context, TuningOptions options = {}) noexcept {
        TuningSchedule initial{};
        if (!options.allow_csr) initial.layout = TuningLayout::sliced_ell;
        return start(context, options, initial);
    }
    bool start(TuningContext, TuningOptions, TuningSchedule) noexcept;
    bool seed_sorted(unsigned sort_window) noexcept;
    bool next(TuningCandidate *out, const LayoutEstimate *layouts = nullptr,
              size_t layout_count = 0, unsigned knobs = tune_all) noexcept;
    TuningDecision observe(const TuningCandidate &, TuningWindow incumbent, TuningWindow trial) noexcept;
    void discard(const TuningCandidate &) noexcept;

    TuningSchedule schedule() const noexcept { return stable_; }
    uint64_t revision() const noexcept { return revision_; }
    TuningDecision decision() const noexcept { return decision_; }
    unsigned pairs() const noexcept { return samples_; }
    unsigned trial_knob() const noexcept { return candidate_.knob; }
    TuningRecord record() const noexcept;
    bool restore(TuningRecord) noexcept;

private:
    bool matches(const TuningCandidate &) const noexcept;
    TuningDecision finish(TuningDecision) noexcept;

    TuningContext context_{};
    TuningOptions options_{};
    TuningSchedule stable_{};
    TuningCandidate candidate_{};
    uint64_t revision_ = 0, sequence_ = 0;
    uint64_t work_[3]{};
    double improvements_[3]{}, latency_growth_[3]{};
    unsigned tried_ = 0, candidate_bit_ = 0, samples_ = 0, missing_latency_ = 0;
    bool completion_mode_ = false;
    TuningCache cache_mode_ = TuningCache::source;
    TuningDecision decision_ = TuningDecision::unchanged;
};

// Keep the initial SELL height. Use observed row lengths to avoid the
// unsorted seed when a sorted variant needs at most half the storage.
unsigned compact_sell_seed(TuningSchedule, const LayoutEstimate *, size_t count) noexcept;

uint64_t tuning_hardware_id() noexcept;
inline constexpr size_t tuning_record_size = 22*sizeof(uint64_t);
Status save_tuning_record(const char *path, TuningRecord) noexcept;
Status load_tuning_record(const char *path, TuningRecord *) noexcept;

bool worth_repacking(uint64_t build_ns, uint64_t old_ns, uint64_t new_ns,
                      uint64_t expected_reuses) noexcept;

} // namespace cellerator::io::autoload

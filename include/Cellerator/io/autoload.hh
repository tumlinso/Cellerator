#pragma once

#include <Cellerator/io/autoload_tuning.hh>

namespace cellerator::io::autoload {

// Each provider owns its open source. Callbacks on one Source are serial.
// advance() may run concurrently with refresh() and with Source callbacks.
// A refreshed Source borrows the same owner until it is closed.
struct Provider {
    bool (*matches)(const char *, OpenOptions) noexcept = nullptr;
    Status (*open)(const char *, OpenOptions, const char *cache_directory,
                   size_t scratch_bytes, uint64_t generation, void **owner, Source *) noexcept = nullptr;
    Status (*advance)(void *) noexcept = nullptr;
    Status (*refresh)(void *, Source *) noexcept = nullptr;
    void (*close)(void *) noexcept = nullptr;
    Status (*resolve)(const char *, char *, size_t) noexcept = nullptr;
    void (*stop)(void *) noexcept = nullptr;
    Format format = Format::automatic;
    // The persistent cache's source stamp covers refresh checks after full
    // verification and completion. Direct reads still refresh the provider.
    bool cached_stamp_covers_refresh = false;
};

struct Input {
    const char *path = nullptr;
    OpenOptions options{};
    const char *capture = nullptr;
};

enum class Packing : uint8_t { automatic, sliced_ell, csr };
enum class Stage : uint8_t { pending, opening, ready, complete, failed };

struct Options {
    const Provider *providers = nullptr;
    size_t provider_count = 0;
    unsigned workers = 4;
    size_t workspace_bytes = size_t(512) << 20;
    uint64_t cache_bytes = uint64_t(4) << 30;
    const char *cache_directory = nullptr;
    Packing packing = Packing::automatic;
    bool tune = true;
    bool allow_fp16_conversion = true;
    // An optional asynchronous executor replaces pthread creation. A true
    // return publishes a job that runs once, even during cancellation.
    void *executor = nullptr;
    bool (*submit)(void *, void (*)(void *) noexcept, void *) noexcept = nullptr;
    unsigned slice_rows = 16, sort_window = 0;
    bool adaptive_seed = true;
    bool compact_columns = true;
    bool compact_row_maps = false, compact_row_offsets = false;
};

struct OptimizationInfo {
    TuningSchedule schedule{};
    TuningDecision decision = TuningDecision::unchanged;
    uint64_t revision = 0;
    unsigned trial_knob = 0, paired_windows = 0;
    bool enabled = false;
    unsigned seed_sort_window = 0;
    double spool_write_ns_per_byte = 0.;
};

struct SourceInfo {
    MatrixInfo matrix{};
    Stage stage{};
    Status error{};
    Validation validation{};
    uint64_t published_rows = 0;
    bool catalog_complete = false;
    // Live optimization state. Pinned snapshots describe committed data only.
    OptimizationInfo optimization{};
    Format format = Format::automatic;
    Status packing_error = Status::ok;
};

struct Progress {
    uint64_t generation = 0, revision = 0, parts = 0, cache_bytes = 0;
    uint64_t trials = 0, promotions = 0, rejected_trials = 0;
    size_t sources = 0, ready_sources = 0, finished_sources = 0;
    size_t managed_bytes = 0, peak_managed_bytes = 0;
    unsigned active_workers = 0, worker_limit = 0;
    bool complete = false, cancelled = false;
    char manifest_path[4096]{};
    unsigned runtime_workers = 0, runtime_lookahead = 0;
    unsigned trial_workers = 0, trial_lookahead = 0;
    uint64_t runtime_trials = 0, runtime_pairs = 0, runtime_promotions = 0, runtime_rejected = 0;
    uint64_t matched_completion_pairs = 0;
    Status cell_ids_status = Status::not_ready;
};

struct Snapshot {
    uint64_t generation = 0, revision = 0, parts = 0;
    size_t sources = 0;
    bool complete = false;
};

struct Part {
    uint64_t sequence = 0, revision = 0, source_generation = 0;
    size_t source = 0;
    Range rows{};
    uint64_t entries = 0, bytes = 0;
    Packing packing{};
    Validation validation{};
    char path[4096]{};
    uint32_t column_base = 0;
    unsigned column_bits = 32;
    unsigned row_map_bits = 0, row_offset_bits = 64;
    uint32_t row_map_window = 0;
    ScalarType value = ScalarType::f16;
};

struct ReadOptions {
    bool require_source_verified = false;
    // False reads the configured working representation in cell-major CSR.
    bool source_precision = true;
    uint64_t wait_ms = 0;
    Snapshot snapshot{};
    // Normalize to cell-major CSR, u32 feature indices and u64 offsets.
    bool cell_csr = false;
};

// The caller owns the prepared buffers and any scratch for normalization.
struct PreparedRead {
    uint64_t generation = 0, revision = 0;
    size_t source = 0;
    Range cells{};
    ReadPlan plan{};
    MatrixInfo info{};
    size_t scratch_bytes = 0;
    ReadPlan source_plan{};
    ReadPlan normalized_plan{};
    bool normalize = false;
    uint64_t part = 0;
    bool require_source_verified = false;
    bool source_precision = true;
    uint64_t schedule_epoch = 0;
    uint8_t schedule_arm = 0;
    bool cell_csr = false;
};

struct Completion {
    uint64_t generation = 0, revision = 0;
    size_t source = 0;
    uint64_t cells = 0, entries = 0, elapsed_ns = 0;
    uint64_t first_cell = 0, schedule_epoch = 0;
    uint8_t schedule_arm = 0;
    bool source_precision = false, part = false;
    Validation validation{};
};

enum class Pairing : uint8_t { pending, unrelated, ordered, permuted, partial, conflict };

struct Alignment {
    Pairing pairing{};
    uint64_t generation = 0, revision = 0, matched = 0;
    uint64_t left_cells = 0, right_cells = 0;
    bool corroborated = false;
};

// A cell ID is the first source occurrence of the logical cell in the input
// list, expressed in original cell order. Its scope is the ordered collection.
struct CellId {
    uint64_t source = 0, row = 0;
};

class Dataset {
public:
    Dataset() noexcept = default;
    ~Dataset() noexcept;
    Dataset(const Dataset &) = delete;
    Dataset &operator=(const Dataset &) = delete;

    [[nodiscard]] Status open(const Input *, size_t, Options) noexcept;
    // For a session created with zero workers, perform one available job.
    // Calls to step are serialized by the caller.
    [[nodiscard]] Status step() noexcept;
    [[nodiscard]] Status source_info(size_t source, SourceInfo *, Snapshot = {}) const noexcept;
    Progress status() const noexcept;
    Snapshot snapshot() const noexcept;
    [[nodiscard]] Status prepare(size_t source, Range cells, ReadOptions, PreparedRead *) noexcept;
    [[nodiscard]] Status read(const PreparedRead &, Destination, void *scratch, size_t scratch_bytes,
                              MatrixView *, ReadCounters * = nullptr) noexcept;
    // Forward-only providers return whole cells using the actual output block.
    // Callers supply capacity and retain source access order between calls.
    [[nodiscard]] Status read_next(size_t source, uint64_t max_cells, Destination, MatrixView *,
                                   uint64_t wait_ms = 0, ReadCounters * = nullptr) noexcept;
    [[nodiscard]] Status axis_requirements(size_t source, Axis, Range, AxisRequirements *, Snapshot = {}) noexcept;
    [[nodiscard]] Status read_axis(size_t source, Axis, Range, AxisBuffers, AxisRequirements *, Snapshot = {}) noexcept;
    [[nodiscard]] Status annotation_schema(size_t source, Axis, AxisBuffers, AxisRequirements *,
                                          Snapshot = {}) noexcept;
    [[nodiscard]] Status annotation(size_t source, Axis, const char *, Range, AnnotationBuffers,
                                   AnnotationRequirements *, Snapshot = {}) noexcept;
    // SIZE_MAX denotes an observation with no partner.
    [[nodiscard]] Status alignment(size_t left, size_t right, bool corroborated,
                                   Alignment *, uint64_t *right_rows = nullptr,
                                   size_t capacity = 0, AxisRole = AxisRole::cells,
                                   Snapshot = {}) noexcept;
    [[nodiscard]] Status alignment_range(size_t left, size_t right, bool corroborated,
                                         Range left_rows, Alignment *, uint64_t *right_rows = nullptr,
                                         size_t capacity = 0, AxisRole = AxisRole::cells,
                                         Snapshot = {}) noexcept;
    // IDs become available together after the observation axes are resolved.
    [[nodiscard]] Status cell_ids(size_t source, Range cells, CellId *, size_t capacity,
                                  Snapshot = {}) noexcept;
    // Source positions are returned in input order. Null storage and zero
    // capacity request the required count. The input must be a canonical ID.
    [[nodiscard]] Status cell_sources(CellId, CellId *, size_t capacity, size_t *written,
                                      Snapshot = {}) noexcept;
    [[nodiscard]] Status next_part(uint64_t after, uint64_t wait_ms, Part *) noexcept;
    [[nodiscard]] Status materialize(const char *destination) noexcept;
    [[nodiscard]] Status observe(Completion) noexcept;
    // Cancel can wake concurrent calls. Drain caller operations before close
    // or destruction. Close joins native workers and releases owned storage.
    void cancel() noexcept;
    void close() noexcept;

private:
    void *state_ = nullptr;
};

} // namespace cellerator::io::autoload

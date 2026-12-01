#include <Cellerator/io/autoload_tuning.hh>
#include "../native/parts.hh"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/utsname.h>
#include <unistd.h>

namespace cellerator::io::autoload {
namespace {

bool valid(const TuningContext &context, const TuningOptions &options) noexcept {
    return context.source && context.workload && context.hardware && context.host_bytes
        && context.max_workers && context.max_lookahead && !(options.knobs & ~tune_all)
        && options.minimum_gain >= 0. && options.minimum_gain < 1.
        && options.maximum_latency_growth >= 0. && __builtin_isfinite(options.maximum_latency_growth);
}

bool valid(const TuningSchedule &s, const TuningContext &c, const TuningOptions &options) noexcept {
    return s.batch_bytes && s.batch_bytes <= c.host_bytes && s.bundle_bytes && s.bundle_bytes <= c.host_bytes
        && s.workers && s.workers <= c.max_workers && s.lookahead && s.lookahead <= c.max_lookahead
        && s.coalesce_rows && (s.layout == TuningLayout::sliced_ell
            ? s.slice_rows && (!s.sort_window || s.sort_window >= s.slice_rows)
            : s.layout == TuningLayout::csr && options.allow_csr);
}

bool same_context(const TuningContext &a, const TuningContext &b) noexcept {
    return a.source == b.source && a.workload == b.workload && a.hardware == b.hardware
        && a.host_bytes == b.host_bytes && a.spool_bytes == b.spool_bytes
        && a.max_workers == b.max_workers && a.max_lookahead == b.max_lookahead;
}

bool same_schedule(const TuningSchedule &a, const TuningSchedule &b) noexcept {
    return a.batch_bytes == b.batch_bytes && a.bundle_bytes == b.bundle_bytes
        && a.workers == b.workers && a.lookahead == b.lookahead && a.coalesce_rows == b.coalesce_rows
        && a.layout == b.layout && (a.layout == TuningLayout::csr
            || (a.slice_rows == b.slice_rows && a.sort_window == b.sort_window));
}

size_t twice_capped(size_t value, size_t limit) noexcept {
    return value > limit/2 ? limit : value*2;
}

size_t half_rounded_up(size_t value) noexcept { return value/2 + value%2; }

double median(double a, double b, double c) noexcept {
    if (b < a) { const double t = a; a = b; b = t; }
    return c < a ? a : c < b ? c : b;
}

uint64_t hash_bytes(const void *p, size_t bytes, uint64_t hash = 14695981039346656037ull) noexcept {
    const auto *v = static_cast<const unsigned char *>(p);
    for (size_t i = 0; i < bytes; ++i) hash = (hash ^ v[i])*1099511628211ull;
    return hash;
}

constexpr uint64_t tuning_magic = 0x31564f494e555443ull;
constexpr size_t record_words = tuning_record_size/sizeof(uint64_t);

void encode(TuningRecord r, unsigned char *bytes) noexcept {
    const auto &c = r.context;
    const auto &s = r.schedule;
    const uint64_t words[record_words-1] = {
        tuning_magic, c.source, c.workload, c.hardware, c.host_bytes, c.spool_bytes,
        c.max_workers, c.max_lookahead, s.batch_bytes, s.bundle_bytes, s.workers,
        s.lookahead, s.coalesce_rows, unsigned(s.layout), s.slice_rows, s.sort_window,
        r.revision, r.knobs, r.allow_csr, __builtin_bit_cast(uint64_t, r.minimum_gain),
        __builtin_bit_cast(uint64_t, r.maximum_latency_growth)
    };
    for (size_t i = 0; i < record_words-1; ++i)
        for (size_t j = 0; j < 8; ++j) bytes[8*i+j] = static_cast<unsigned char>(words[i] >> (8*j));
    const uint64_t hash = hash_bytes(bytes, 8*(record_words-1));
    for (size_t j = 0; j < 8; ++j) bytes[8*(record_words-1)+j] = static_cast<unsigned char>(hash >> (8*j));
}

bool decode(const unsigned char *bytes, TuningRecord *out) noexcept {
    uint64_t w[record_words]{};
    for (size_t i = 0; i < record_words; ++i)
        for (size_t j = 0; j < 8; ++j) w[i] |= uint64_t(bytes[8*i+j]) << (8*j);
    if (w[0] != tuning_magic || w[21] != hash_bytes(bytes, 8*(record_words-1))) return false;
    if (w[4] > SIZE_MAX || w[5] > SIZE_MAX || w[8] > SIZE_MAX || w[9] > SIZE_MAX
        || w[6] > UINT_MAX || w[7] > UINT_MAX || w[10] > UINT_MAX || w[11] > UINT_MAX
        || w[12] > UINT_MAX || w[13] > unsigned(TuningLayout::csr) || w[14] > UINT_MAX
        || w[15] > UINT_MAX || w[17] > tune_all || w[18] > 1 || !w[16]) return false;
    const TuningRecord r{
        {w[1], w[2], w[3], size_t(w[4]), size_t(w[5]), unsigned(w[6]), unsigned(w[7])},
        {size_t(w[8]), size_t(w[9]), unsigned(w[10]), unsigned(w[11]), unsigned(w[12]),
            TuningLayout(w[13]), unsigned(w[14]), unsigned(w[15])},
        w[16], unsigned(w[17]), bool(w[18]), __builtin_bit_cast(double, w[19]), __builtin_bit_cast(double, w[20])
    };
    const TuningOptions options{true, r.allow_csr, r.minimum_gain, r.maximum_latency_growth, r.knobs};
    if (!valid(r.context, options) || !valid(r.schedule, r.context, options)) return false;
    *out = r;
    return true;
}

} // namespace

size_t estimate_layouts(const unsigned *lengths, size_t rows, size_t cols, size_t capacity,
                        unsigned *order, size_t order_capacity, layout::SlicedEllSlice *slices,
                        size_t slice_capacity, LayoutEstimate *out, size_t out_capacity,
                        bool compact_csr, bool compact_sell, bool compact_maps, bool compact_offsets) noexcept {
    if (!out || !out_capacity || (rows && !lengths) || rows > UINT32_MAX || cols > UINT32_MAX) return 0;
    using tensor::base::device::SlicedEllLayout;
    constexpr size_t header = native::detail::header_bytes;
    uint64_t entries = 0, delta = 0;
    for (size_t i = 0; i < rows; ++i) {
        entries += lengths[i]; delta += lengths[i];
        if ((i+1)%native::detail::row_offset_group_size == 0) delta = 0;
        if (i+1 < rows && delta > UINT16_MAX) compact_offsets = false;
    }
    size_t offsets;
    if (!native::detail::prefix_bytes(rows,entries,compact_offsets,&offsets)) return 0;
    size_t n = 0;
    constexpr unsigned heights[] = {8, 16, 32}, windows[] = {0, 64, 256};
    for (unsigned height : heights) {
        for (unsigned window : windows) {
            layout::SlicedEllPackPlan plan;
            const layout::SlicedEllPackOptions options{height, window, window != 0, false};
            const auto status = layout::plan_sliced_ell(lengths, rows, cols, options,
                order, order_capacity, slices, slice_capacity, &plan);
            if (status != memory::status::success || plan.shape.slots > UINT32_MAX) continue;
            auto storage = plan.layout;
            if (compact_sell && SlicedEllLayout::prepare_columns<uint16_t>(plan.shape,&storage)
                != memory::status::success) continue;
            const uint32_t sort_rows = window < rows ? window : uint32_t(rows);
            const size_t map_width = native::detail::row_map_width(compact_maps,sort_rows > 1 ? sort_rows : 0);
            size_t map, bytes;
            if (__builtin_mul_overflow(rows,2*map_width,&map)
                || __builtin_add_overflow(storage.bytes(),map,&bytes)
                || __builtin_add_overflow(bytes,offsets,&bytes)
                || __builtin_add_overflow(bytes,header,&bytes) || bytes > capacity) continue;
            out[n++] = {TuningLayout::sliced_ell, height, window, bytes};
            if (n == out_capacity) return n;
        }
    }
    const size_t column_bytes = compact_csr ? sizeof(uint16_t) : sizeof(uint32_t);
    if (__builtin_add_overflow(offsets,column_bytes-1,&offsets)) return n;
    offsets &= ~(column_bytes-1);
    size_t payload, bytes;
    if ((entries && !cols) || entries > SIZE_MAX
        || __builtin_mul_overflow(size_t(entries),column_bytes+sizeof(uint16_t),&payload)
        || __builtin_add_overflow(offsets,payload,&bytes)
        || __builtin_add_overflow(bytes,header,&bytes) || bytes > capacity) return n;
    out[n++] = {TuningLayout::csr, 0, 0, bytes};
    return n;
}

bool Tuner::start(TuningContext context, TuningOptions options, TuningSchedule schedule) noexcept {
    if (!valid(context, options) || sequence_ == UINT64_MAX) return false;
    schedule.batch_bytes = schedule.batch_bytes > context.host_bytes ? context.host_bytes : schedule.batch_bytes;
    schedule.bundle_bytes = schedule.bundle_bytes > context.host_bytes ? context.host_bytes : schedule.bundle_bytes;
    schedule.workers = schedule.workers > context.max_workers ? context.max_workers : schedule.workers;
    schedule.lookahead = schedule.lookahead > context.max_lookahead ? context.max_lookahead : schedule.lookahead;
    if (!valid(schedule, context, options)) return false;
    context_ = context;
    options_ = options;
    stable_ = schedule;
    candidate_ = {};
    tried_ = candidate_bit_ = samples_ = missing_latency_ = 0;
    decision_ = TuningDecision::unchanged;
    revision_ = ++sequence_;
    return true;
}

unsigned compact_sell_seed(TuningSchedule s, const LayoutEstimate *layouts, size_t count) noexcept {
    if (!layouts || s.layout != TuningLayout::sliced_ell || s.sort_window) return 0;
    size_t base = 0, best = SIZE_MAX;
    unsigned window = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto &p = layouts[i];
        if (p.layout != TuningLayout::sliced_ell || p.slice_rows != s.slice_rows) continue;
        if (!p.sort_window) base = p.bytes;
        else if (p.bytes < best || (p.bytes == best && p.sort_window < window)) {
            best = p.bytes;
            window = p.sort_window;
        }
    }
    return base && window && best <= base/2 ? window : 0;
}

bool Tuner::seed_sorted(unsigned window) noexcept {
    if (!options_.enabled || !revision_ || sequence_ == UINT64_MAX || candidate_.revision || tried_
        || stable_.layout != TuningLayout::sliced_ell || stable_.sort_window || window < stable_.slice_rows)
        return false;
    stable_.sort_window = window;
    revision_ = ++sequence_;
    return true;
}

bool Tuner::next(TuningCandidate *out, const LayoutEstimate *layouts,
                 size_t count, unsigned knobs) noexcept {
    if (!out || !options_.enabled || !revision_ || sequence_ == UINT64_MAX || (count && !layouts)) return false;
    knobs &= options_.knobs;
    if (candidate_.revision) {
        if (!(candidate_.knob & knobs)) return false;
        *out = candidate_;
        return true;
    }

    constexpr unsigned fields[] = {tune_workers, tune_batch, tune_lookahead, tune_coalesce, tune_bundle};
    for (unsigned i = 0; i < sizeof(fields)/sizeof(fields[0]); ++i) {
        const unsigned knob = fields[i];
        if (!(knobs & knob)) continue;
        for (unsigned direction = 0; direction < 2; ++direction) {
            const unsigned bit = 1u << (2*i+direction);
            if (tried_ & bit) continue;
            auto s = stable_;
            const bool larger = direction == 0;
            switch (knob) {
            case tune_workers:
                s.workers = unsigned(larger ? twice_capped(s.workers, context_.max_workers) : half_rounded_up(s.workers));
                break;
            case tune_batch:
                s.batch_bytes = larger ? twice_capped(s.batch_bytes, context_.host_bytes) : half_rounded_up(s.batch_bytes);
                break;
            case tune_bundle:
                s.bundle_bytes = larger ? twice_capped(s.bundle_bytes, context_.host_bytes) : half_rounded_up(s.bundle_bytes);
                break;
            case tune_lookahead:
                s.lookahead = unsigned(larger ? twice_capped(s.lookahead, context_.max_lookahead) : half_rounded_up(s.lookahead));
                break;
            case tune_coalesce:
                s.coalesce_rows = unsigned(larger ? twice_capped(s.coalesce_rows, UINT_MAX) : half_rounded_up(s.coalesce_rows));
                break;
            }
            tried_ |= bit;
            if (!valid(s, context_, options_) || same_schedule(s, stable_)) continue;
            candidate_ = {s, revision_, ++sequence_, knob};
            candidate_bit_ = bit;
            decision_ = TuningDecision::trial;
            *out = candidate_;
            return true;
        }
    }
    if (!(knobs & tune_layout)) return false;

    size_t old_bytes = SIZE_MAX, best_bytes = SIZE_MAX;
    unsigned best_bit = 0;
    TuningSchedule best{};
    for (size_t i = 0; i < count; ++i) {
        const auto &candidate = layouts[i];
        auto s = stable_;
        s.layout = candidate.layout;
        s.slice_rows = candidate.slice_rows;
        s.sort_window = candidate.sort_window;
        if (!valid(s, context_, options_) || !candidate.bytes || candidate.bytes > context_.host_bytes) continue;
        if (same_schedule(s, stable_)) { old_bytes = candidate.bytes; continue; }
        const unsigned height = s.slice_rows == 8 ? 0u : s.slice_rows == 16 ? 1u : s.slice_rows == 32 ? 2u : 3u;
        const unsigned window = s.sort_window == 0 ? 0u : s.sort_window == 64 ? 1u : s.sort_window == 256 ? 2u : 3u;
        if (s.layout == TuningLayout::sliced_ell && (height == 3 || window == 3)) continue;
        const unsigned bit = 1u << (s.layout == TuningLayout::csr ? 19u : 10u + 3u*height + window);
        if (tried_ & bit) continue;
        if (candidate.bytes > best_bytes || (candidate.bytes == best_bytes
            && best_bit && best.layout == TuningLayout::sliced_ell)) continue;
        best_bytes = candidate.bytes;
        best_bit = bit;
        best = s;
    }
    if (!best_bit || double(best_bytes) > 1.10*double(old_bytes)) return false;
    tried_ |= best_bit;
    candidate_ = {best, revision_, ++sequence_, tune_layout};
    candidate_bit_ = best_bit;
    decision_ = TuningDecision::trial;
    *out = candidate_;
    return true;
}

bool Tuner::matches(const TuningCandidate &candidate) const noexcept {
    return candidate.revision && candidate.revision == candidate_.revision
        && candidate.base_revision == revision_ && candidate.knob == candidate_.knob
        && same_schedule(candidate.schedule, candidate_.schedule);
}

TuningDecision Tuner::finish(TuningDecision decision) noexcept {
    if (decision == TuningDecision::promoted) {
        stable_ = candidate_.schedule;
        revision_ = candidate_.revision;
        if (candidate_.knob != tune_layout) tried_ &= ~candidate_bit_;
    }
    candidate_ = {};
    candidate_bit_ = 0;
    decision_ = decision;
    samples_ = missing_latency_ = 0;
    return decision;
}

void Tuner::discard(const TuningCandidate &candidate) noexcept {
    if (matches(candidate)) finish(TuningDecision::incomparable);
}

TuningDecision Tuner::observe(const TuningCandidate &candidate, TuningWindow base, TuningWindow trial) noexcept {
    if (!matches(candidate)) return TuningDecision::incomparable;
    if (trial.host_bytes > context_.host_bytes || trial.spool_bytes > context_.spool_bytes)
        return finish(TuningDecision::over_budget);
    if (!base.work || !base.cells || !base.elapsed_ns || !trial.elapsed_ns || base.work != trial.work
        || base.cells != trial.cells || base.entries != trial.entries || base.cache != trial.cache
        || base.host_bytes > context_.host_bytes || base.spool_bytes > context_.spool_bytes
        || bool(base.completion_ns) != bool(trial.completion_ns)
        || bool(base.foreground_p95_ns) != bool(trial.foreground_p95_ns)) return TuningDecision::incomparable;
    for (unsigned i = 0; i < samples_; ++i)
        if (work_[i] == base.work) return TuningDecision::incomparable;

    const bool completion = base.completion_ns != 0;
    if (samples_ && (completion != completion_mode_ || base.cache != cache_mode_)) return TuningDecision::incomparable;
    completion_mode_ = completion;
    cache_mode_ = base.cache;
    const double a = double(completion ? base.completion_ns : base.elapsed_ns)+double(base.estimated_spool_ns);
    const double b = double(completion ? trial.completion_ns : trial.elapsed_ns)+double(trial.estimated_spool_ns);
    work_[samples_] = base.work;
    improvements_[samples_] = 1. - b/a;
    latency_growth_[samples_] = base.foreground_p95_ns
        ? double(trial.foreground_p95_ns)/double(base.foreground_p95_ns) : 1.;
    missing_latency_ += !base.foreground_p95_ns;
    if (++samples_ != 3) return TuningDecision::trial;

    const auto gain = median(improvements_[0], improvements_[1], improvements_[2]);
    const auto latency = median(latency_growth_[0], latency_growth_[1], latency_growth_[2]);
    const bool guarded = !missing_latency_ || (missing_latency_ == 3 && candidate.knob == tune_layout);
    const bool accepted = guarded && gain >= options_.minimum_gain
        && latency <= 1.+options_.maximum_latency_growth;
    return finish(accepted ? TuningDecision::promoted : TuningDecision::restored);
}

TuningRecord Tuner::record() const noexcept {
    return {context_, stable_, revision_, options_.knobs, options_.allow_csr,
            options_.minimum_gain, options_.maximum_latency_growth};
}

bool Tuner::restore(TuningRecord r) noexcept {
    if (!revision_ || !r.revision || r.revision == UINT64_MAX || sequence_ == UINT64_MAX
        || !same_context(context_, r.context) || !valid(r.schedule, context_, options_)
        || r.knobs != options_.knobs || r.allow_csr != options_.allow_csr
        || r.minimum_gain != options_.minimum_gain || r.maximum_latency_growth != options_.maximum_latency_growth) return false;
    stable_ = r.schedule;
    if (sequence_ < r.revision) sequence_ = r.revision;
    revision_ = ++sequence_;
    candidate_ = {};
    tried_ = candidate_bit_ = samples_ = missing_latency_ = 0;
    decision_ = TuningDecision::unchanged;
    return true;
}

uint64_t tuning_hardware_id() noexcept {
    utsname host{};
    uint64_t hash = 14695981039346656037ull;
    if (!uname(&host)) hash = hash_bytes(host.machine, __builtin_strlen(host.machine), hash);
    const long capabilities[] = {sysconf(_SC_NPROCESSORS_ONLN), sysconf(_SC_PAGESIZE)
#ifdef _SC_LEVEL1_DCACHE_SIZE
        , sysconf(_SC_LEVEL1_DCACHE_SIZE), sysconf(_SC_LEVEL2_CACHE_SIZE), sysconf(_SC_LEVEL3_CACHE_SIZE)
#endif
    };
    hash = hash_bytes(capabilities, sizeof(capabilities), hash);
    return hash ? hash : 1;
}

Status save_tuning_record(const char *path, TuningRecord r) noexcept {
    if (!path || !*path) return Status::invalid_argument;
    unsigned char bytes[8*record_words];
    encode(r, bytes);
    if (!decode(bytes, &r)) return Status::invalid_argument;
    const size_t n = __builtin_strlen(path);
    constexpr char suffix[] = ".tmp.XXXXXX";
    char tmp[PATH_MAX];
    if (n >= sizeof(tmp)-sizeof(suffix)) return Status::capacity;
    __builtin_memcpy(tmp, path, n);
    __builtin_memcpy(tmp+n, suffix, sizeof(suffix));
    const int fd = mkstemp(tmp);
    if (fd < 0) return Status::io_error;
    size_t written = 0;
    while (written < sizeof(bytes)) {
        const auto size = write(fd, bytes+written, sizeof(bytes)-written);
        if (size < 0 && errno == EINTR) continue;
        if (size <= 0) break;
        written += size_t(size);
    }
    const bool synced = written == sizeof(bytes) && !fsync(fd);
    const bool closed = !close(fd);
    if (!synced || !closed || rename(tmp, path)) {
        unlink(tmp);
        return Status::io_error;
    }
    size_t dir = n;
    while (dir && path[dir-1] != '/') --dir;
    if (!dir) { tmp[0] = '.'; tmp[1] = '\0'; }
    else tmp[dir == 1 ? 1 : dir-1] = '\0';
    const int dfd = open(tmp, O_RDONLY | O_CLOEXEC | O_DIRECTORY);
    if (dfd < 0) return Status::io_error;
    const bool durable = !fsync(dfd);
    return !close(dfd) && durable ? Status::ok : Status::io_error;
}

Status load_tuning_record(const char *path, TuningRecord *out) noexcept {
    if (!path || !*path || !out) return Status::invalid_argument;
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return errno == ENOENT ? Status::not_ready : Status::io_error;
    unsigned char bytes[8*record_words+1];
    size_t read_bytes = 0;
    Status status = Status::ok;
    while (read_bytes < sizeof(bytes)) {
        const auto size = read(fd, bytes+read_bytes, sizeof(bytes)-read_bytes);
        if (size < 0 && errno == EINTR) continue;
        if (size < 0) { status = Status::io_error; break; }
        if (!size) break;
        read_bytes += size_t(size);
    }
    if (close(fd) || status != Status::ok) return Status::io_error;
    return read_bytes == sizeof(bytes)-1 && decode(bytes, out) ? Status::ok : Status::invalid_data;
}

bool worth_repacking(uint64_t build_ns, uint64_t old_ns, uint64_t new_ns,
                      uint64_t expected_reuses) noexcept {
    if (!expected_reuses || !new_ns || old_ns <= new_ns) return false;
    // The quotient comparison also handles a reuse horizon whose savings
    // would exceed uint64_t.
    return expected_reuses > build_ns/(old_ns-new_ns);
}

} // namespace cellerator::io::autoload

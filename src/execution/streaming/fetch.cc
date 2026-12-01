#include <Cellerator/execution/streaming/fetch.hh>
#include <Cellerator/io/buffers.hh>

namespace cellerator::execution::streaming {
namespace {

using memory::status;

bool integral(ScalarType type) noexcept {
    return type >= ScalarType::i8 && type <= ScalarType::u64;
}

uint64_t offset_max(ScalarType type) noexcept {
    switch (type) {
    case ScalarType::i8: return INT8_MAX;
    case ScalarType::u8: return UINT8_MAX;
    case ScalarType::i16: return INT16_MAX;
    case ScalarType::u16: return UINT16_MAX;
    case ScalarType::i32: return INT32_MAX;
    case ScalarType::u32: return UINT32_MAX;
    case ScalarType::i64: return INT64_MAX;
    default: return UINT64_MAX;
    }
}

struct Span { const void *data; size_t bytes; };

bool supported_span(Span span, size_t alignment) noexcept {
    return !span.bytes || (span.data && uintptr_t(span.data)%alignment == 0 &&
                           span.bytes <= UINTPTR_MAX - uintptr_t(span.data));
}

bool overlaps(Span a, Span b) noexcept {
    return a.bytes && b.bytes && uintptr_t(a.data) < uintptr_t(b.data) + b.bytes &&
           uintptr_t(b.data) < uintptr_t(a.data) + a.bytes;
}

bool disjoint(const Span *spans, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < i; ++j)
            if (overlaps(spans[i], spans[j])) return false;
    return true;
}

uint64_t now(FetchClock clock) noexcept {
    return clock.now_ns ? clock.now_ns(clock.context) : 0;
}

uint64_t elapsed(uint64_t begin, uint64_t end) noexcept {
    return end >= begin ? end-begin : 0;
}

uint64_t add_count(uint64_t a, uint64_t b) noexcept {
    return b <= UINT64_MAX-a ? a+b : UINT64_MAX;
}

void record_phase(FetchSourcePhase &phase, uint64_t ns, const io::ReadCounters *read = nullptr) noexcept {
    auto &total = phase.counters;
    phase.elapsed_ns = add_count(phase.elapsed_ns, ns);
    const bool first = phase.calls++ == 0;
    if (!read) return;
    total.valid = first ? read->valid : total.valid & read->valid;
    auto add = [&](uint32_t bit, uint64_t &counter, uint64_t n) noexcept {
        if ((total.valid & bit) && n <= UINT64_MAX-counter) {
            counter += n;
        } else {
            total.valid &= ~bit;
            counter = 0;
        }
    };
    add(io::backend_reads_valid, total.backend_reads, read->backend_reads);
    add(io::backend_bytes_valid, total.backend_bytes, read->backend_bytes);
    add(io::encoded_bytes_valid, total.encoded_bytes, read->encoded_bytes);
    add(io::decoded_bytes_valid, total.decoded_bytes, read->decoded_bytes);
    add(io::wire_bytes_valid, total.wire_bytes, read->wire_bytes);
    add(io::provider_ns_valid, total.provider_ns, read->provider_ns);
}

status source_status(io::Status s) noexcept {
    switch (s) {
    case io::Status::ok: return status::success;
    case io::Status::capacity: return status::capacity_exceeded;
    case io::Status::unsupported: return status::unsupported_domain;
    case io::Status::stale: return status::generation_clear_required;
    case io::Status::invalid_argument:
    case io::Status::invalid_data: return status::invalid_argument;
    default: return status::invalid_state;
    }
}

io::Block source_block(const io::MatrixInfo &m, CellRange cells) noexcept {
    const io::Range range{cells.first, cells.count};
    if (m.layout == io::Layout::csr) return {range, {0, m.columns}};
    return {{0, m.rows}, range};
}

bool equal_block(io::Block a, io::Block b) noexcept {
    return a.rows.first == b.rows.first && a.rows.count == b.rows.count &&
           a.columns.first == b.columns.first && a.columns.count == b.columns.count;
}

io::Destination destination(SparseBuffers s) noexcept {
    return {{s.values, s.indices, s.offsets, s.value_bytes, s.index_bytes, s.offset_bytes}};
}

bool matches_view(const io::MatrixInfo &m, const io::MatrixView &view, io::Block block,
                  uint64_t entries, SparseBuffers data) noexcept {
    return equal_block(view.block, block) && view.layout == m.layout && view.value == m.value &&
           view.index == m.index && view.offset == m.offset && view.entries == entries &&
           view.offsets == data.offsets &&
           (!entries || (view.values == data.values && view.indices == data.indices)) &&
           (view.validation == io::Validation::source_verified ||
            view.validation == io::Validation::slice_verified);
}

status size_sparse(SourceInfo info, FetchRequirements &need) noexcept {
    size_t offsets;
    if (__builtin_add_overflow(need.rows, size_t(1), &offsets) ||
        __builtin_mul_overflow(need.entries, scalar_bytes(info.value), &need.value_bytes) ||
        __builtin_mul_overflow(need.entries, scalar_bytes(info.index), &need.index_bytes) ||
        __builtin_mul_overflow(offsets, scalar_bytes(info.offset), &need.offset_bytes) ||
        need.entries > offset_max(info.offset)) return status::arithmetic_overflow;
    return status::success;
}

bool before(const FetchRun &a, const FetchRun &b) noexcept {
    return a.range.first < b.range.first || (a.range.first == b.range.first && a.logical_row < b.logical_row);
}

void sift_runs(FetchRun *runs, size_t root, size_t n) noexcept {
    const FetchRun saved = runs[root];
    while (root < n/2) {
        size_t child = 2*root+1;
        if (child+1 < n && before(runs[child], runs[child+1])) ++child;
        if (!before(saved, runs[child])) break;
        runs[root] = runs[child];
        root = child;
    }
    runs[root] = saved;
}

void sort_runs(FetchRun *runs, size_t n) noexcept {
    for (size_t root = n/2; root != 0; --root) sift_runs(runs, root-1, n);
    for (size_t end = n; end > 1;) {
        --end;
        const auto run = runs[end];
        runs[end] = runs[0]; runs[0] = run;
        sift_runs(runs, 0, end);
    }
}

void *at(void *data, size_t offset) noexcept {
    return data ? static_cast<unsigned char *>(data)+offset : nullptr;
}

template<class O>
status rebase(void *data, const FetchRun &run, unsigned *lengths, bool compare) noexcept {
    auto *offsets = static_cast<O *>(data);
    if (offsets[0] != 0 || uint64_t(offsets[run.range.count]) != run.entries)
        return status::invalid_argument;
    uint64_t prior = 0;
    for (size_t row = 0; row < run.range.count; ++row) {
        const uint64_t next = uint64_t(offsets[row+1]);
        if (next < prior || next > run.entries) return status::invalid_argument;
        if (lengths) {
            if (next-prior > UINT32_MAX) return status::arithmetic_overflow;
            if (compare && lengths[row] != next-prior) return status::invalid_argument;
            lengths[row] = unsigned(next-prior);
        }
        offsets[row] = O(prior + run.first_entry);
        prior = next;
    }
    offsets[run.range.count] = O(prior + run.first_entry);
    return status::success;
}

template<class F>
status with_unsigned_width(size_t bytes, F call) noexcept {
    switch (bytes) {
    case 1: return call.template operator()<uint8_t>();
    case 2: return call.template operator()<uint16_t>();
    case 4: return call.template operator()<uint32_t>();
    case 8: return call.template operator()<uint64_t>();
    default: return status::invalid_argument;
    }
}

template<class F>
status with_index(ScalarType type, F call) noexcept {
    switch (type) {
    case ScalarType::i8: return call.template operator()<int8_t>();
    case ScalarType::i16: return call.template operator()<int16_t>();
    case ScalarType::i32: return call.template operator()<int32_t>();
    case ScalarType::i64: return call.template operator()<int64_t>();
    default: return with_unsigned_width(scalar_bytes(type), call);
    }
}

template<class F>
status with_value(ScalarType type, F call) noexcept {
    switch (type) {
    case ScalarType::boolean:
    case ScalarType::u8: return call.template operator()<uint8_t>();
    case ScalarType::i8: return call.template operator()<int8_t>();
    case ScalarType::i16: return call.template operator()<int16_t>();
    case ScalarType::u16: return call.template operator()<uint16_t>();
    case ScalarType::i32: return call.template operator()<int32_t>();
    case ScalarType::u32: return call.template operator()<uint32_t>();
    case ScalarType::i64: return call.template operator()<int64_t>();
    case ScalarType::u64: return call.template operator()<uint64_t>();
    case ScalarType::f16: return call.template operator()<real::f16_t>();
    case ScalarType::f32: return call.template operator()<float>();
    case ScalarType::f64: return call.template operator()<double>();
    case ScalarType::invalid: return status::invalid_argument;
    }
    return status::invalid_argument;
}

status pack(SourceInfo info, const layout::SlicedEllPackPlan &plan, SparseBuffers sparse,
            const layout::SlicedEllRow *rows, const FetchSlotStorage &storage,
            const FetchRequest &request) noexcept {
    return with_unsigned_width(scalar_bytes(info.offset), [&]<class O>() noexcept {
        return with_index(info.index, [&]<class I>() noexcept {
            return with_value(info.value, [&]<class V>() noexcept {
                using tensor::base::CompressedAxis;
                using tensor::base::CompressedView;
                const CompressedView<I, const V, O> source{
                    {plan.shape.rows, info.features, plan.shape.nnz, CompressedAxis::row,
                     static_cast<const O *>(sparse.offsets), static_cast<const I *>(sparse.indices)},
                    static_cast<const V *>(sparse.values)};
                return layout::pack_sliced_ell(plan, source, rows, storage.packet_data, storage.packet_bytes,
                                               request.row_map, request.row_map_capacity);
            });
        });
    });
}

status plan_packet(const FetchWorkspace &work, layout::SlicedEllPackOptions options,
                   uint64_t features, size_t capacity, FetchRequirements &need,
                   layout::SlicedEllPackPlan &plan) noexcept {
    const auto planned = layout::plan_sliced_ell(work.lengths, need.rows, features, options,
        work.order, work.row_capacity, work.slices, work.slice_capacity, &plan);
    if (planned != status::success) return planned;
    need.packet_bytes = plan.layout.bytes();
    if (plan.shape.nnz != need.entries) return status::invalid_argument;
    return need.packet_bytes <= capacity ? status::success : status::capacity_exceeded;
}

// Before consuming a forward source, fit even the most uneven legal row
// lengths. A capacity retry must never skip a group already read from it.
bool fits_forward_packet(unsigned rows, unsigned features, unsigned slice_rows,
                         uint64_t entries, size_t packet_bytes) noexcept {
    using namespace tensor::base::device;
    const unsigned slices = rows/slice_rows + (rows%slice_rows != 0);
    const uint64_t slots = entries * (rows < slice_rows ? rows : slice_rows);
    if (slots > UINT32_MAX) return false;
    SlicedEllLayout packet;
    return SlicedEllLayout::prepare({rows, features, unsigned(entries), slices, slice_rows,
                                      size_t(slots)}, &packet) == status::success &&
           packet.bytes() <= packet_bytes;
}

uint64_t forward_entry_limit(unsigned rows, unsigned features, unsigned slice_rows,
                             uint64_t entries, size_t packet_bytes) noexcept {
    uint64_t lo = 0, hi = entries < UINT32_MAX ? entries : UINT32_MAX;
    if (!features) return 0;
    while (lo < hi) {
        const uint64_t n = lo + (hi-lo+1)/2;
        if (fits_forward_packet(rows, features, slice_rows, n, packet_bytes)) lo = n;
        else hi = n-1;
    }
    return lo;
}

} // namespace

status FetchQueue::prepare(FetchSource source, FetchWorker worker, FetchClock clock, FetchOptions options,
                           FetchWorkspace workspace, const FetchSlotStorage *storage, unsigned count) noexcept {
    if (!source.requirements || !source.read_into) return status::invalid_argument;
    return prepare_source(source, {}, worker, clock, options, workspace, storage, count);
}

status FetchQueue::prepare_io(io::Source source, FetchWorker worker, FetchClock clock, FetchOptions options,
                              FetchWorkspace workspace, const FetchSlotStorage *storage, unsigned count) noexcept {
    if ((bool(source.prepare) != bool(source.read_into)) || (!source.prepare && !source.read_next_into))
        return status::invalid_argument;
    const auto &m = source.info;
    if (m.layout != io::Layout::csr && m.layout != io::Layout::csc) return status::unsupported_domain;
    const bool row = m.layout == io::Layout::csr;
    const auto major = row ? m.row_axis : m.column_axis;
    const auto minor = row ? m.column_axis : m.row_axis;
    if (major.role == io::AxisRole::features || minor.role == io::AxisRole::cells)
        return status::unsupported_domain;
    FetchSource metadata{};
    metadata.info = {row ? m.rows : m.columns, row ? m.columns : m.rows, minor.id,
                     m.value, m.index, m.offset};
    return prepare_source(metadata, source, worker, clock, options, workspace, storage, count);
}

status FetchQueue::prepare_source(FetchSource source, io::Source common, FetchWorker worker, FetchClock clock,
                                  FetchOptions options, FetchWorkspace workspace,
                                  const FetchSlotStorage *storage, unsigned count) noexcept {
    for (const auto &slot : slots_) if (slot.phase != Phase::free) return status::invalid_state;
    if (!storage || !count || count > 2 || !options.slots || options.slots > count || !worker.submit ||
        !scalar_bytes(source.info.value) ||
        !integral(source.info.index) || !integral(source.info.offset) ||
        (options.format != FetchFormat::native && options.format != FetchFormat::sliced_ell))
        return status::invalid_argument;
    const bool sell = options.format == FetchFormat::sliced_ell;
    if (sell && (!options.packing.slice_rows || (options.packing.reorder_rows && !options.packing.sort_window) ||
                 (source.info.value != ScalarType::f16 && !options.packing.allow_fp16_conversion)))
        return status::invalid_argument;
    if (workspace.run_capacity > SIZE_MAX/sizeof(FetchRun) ||
        workspace.row_capacity > SIZE_MAX/sizeof(layout::SlicedEllRow) ||
        workspace.slice_capacity > SIZE_MAX/sizeof(layout::SlicedEllSlice) ||
        workspace.plan_capacity > SIZE_MAX/sizeof(io::ReadPlan))
        return status::arithmetic_overflow;

    Span spans[12]{};
    size_t n = 0;
    auto add = [&](const void *data, size_t bytes, size_t alignment) noexcept {
        const Span span{data, bytes};
        if (!supported_span(span, alignment)) return false;
        spans[n++] = span;
        return true;
    };
    auto add_sparse = [&](SparseBuffers raw) noexcept {
        return add(raw.offsets, raw.offset_bytes, scalar_bytes(source.info.offset)) &&
               add(raw.indices, raw.index_bytes, scalar_bytes(source.info.index)) &&
               add(raw.values, raw.value_bytes, scalar_bytes(source.info.value));
    };
    auto add_array = [&]<class T>(T *p, size_t capacity) noexcept {
        return add(p, capacity*sizeof(T), alignof(T));
    };
    if (!add_array(workspace.runs, workspace.run_capacity)) return status::invalid_alignment;
    if (common.prepare && !add_array(workspace.plans, workspace.plan_capacity)) return status::invalid_alignment;
    const bool lengths = source.cell_lengths || (common.prepare && common.major_lengths && workspace.source_lengths);
    if (sell && (!add_sparse(workspace.scratch) || !add_array(workspace.lengths, workspace.row_capacity) ||
                 !add_array(workspace.order, workspace.row_capacity) ||
                 !add_array(workspace.logical_rows, workspace.row_capacity) ||
                 !add_array(workspace.slices, workspace.slice_capacity) ||
                 (lengths && !add_array(workspace.source_lengths, workspace.row_capacity))))
        return status::invalid_alignment;
    for (unsigned i = 0; i < count; ++i) {
        const bool valid = sell ? add(storage[i].packet_data, storage[i].packet_bytes,
                                      tensor::base::device::SlicedEllLayout::alignment) : add_sparse(storage[i].native);
        if (!valid) return status::invalid_alignment;
    }
    if (!disjoint(spans, n)) return status::invalid_argument;

    source_ = source; io_source_ = common; worker_ = worker; clock_ = clock;
    options_ = options; workspace_ = workspace;
    for (unsigned i = 0; i < count; ++i) {
        slots_[i].queue = this;
        slots_[i].storage = storage[i];
    }
    slot_count_ = count; running_ = 2; draining_ = false;
    forwarded_ = false; forward_failed_ = false; tuning_ = false;
    tune_copy_ = {};
    return status::success;
}

status FetchQueue::configure(unsigned lookahead, bool reorder_rows) noexcept {
    if (!slot_count_ || draining_) return status::invalid_state;
    if (!lookahead || lookahead > slot_count_ ||
        (reorder_rows && (options_.format != FetchFormat::sliced_ell || !options_.packing.sort_window)))
        return status::invalid_argument;
    options_.slots = lookahead;
    options_.packing.reorder_rows = reorder_rows;
    tuning_ = false;
    tune_copy_ = {};
    return status::success;
}

status FetchQueue::fetch(FetchRequest request, FetchTicket *ticket) noexcept {
    if (!ticket || (request.range_count && !request.ranges)) return status::invalid_argument;
    if (!source_.requirements && !io_source_.prepare && slot_count_ && !draining_)
        return status::unsupported_domain;
    return submit(request, 0, ticket);
}

status FetchQueue::fetch_next(FetchNextRequest request, FetchTicket *ticket) noexcept {
    if (!ticket || !request.max_cells) return status::invalid_argument;
    if (!slot_count_ || draining_ || forward_failed_) return status::invalid_state;
    if (!io_source_.read_next_into) return status::unsupported_domain;
    advance();
    for (const auto &slot : slots_)
        if (slot.max_cells && (slot.phase == Phase::queued || slot.phase == Phase::running))
            return status::capacity_exceeded;
    return submit({nullptr, 0, request.batch, request.logical_first, request.row_map,
                   request.row_map_capacity}, request.max_cells, ticket);
}

status FetchQueue::submit(FetchRequest request, uint64_t max_cells, FetchTicket *ticket) noexcept {
    if (!slot_count_ || draining_) return status::invalid_state;
    if (generation_ == UINT64_MAX) return status::arithmetic_overflow;
    advance();
    if (max_cells && forward_failed_) return status::invalid_state;
    unsigned free = 2, active = 0;
    for (unsigned i = 0; i < slot_count_; ++i) {
        if (slots_[i].phase == Phase::free) free = i;
        else ++active;
    }
    if (active >= options_.slots || free == 2) return status::capacity_exceeded;

    if (request.range_count > SIZE_MAX/sizeof(CellRange) ||
        request.row_map_capacity > SIZE_MAX/sizeof(layout::SlicedEllRow))
        return status::arithmetic_overflow;
    const Span ranges{request.ranges, request.range_count*sizeof(CellRange)};
    const Span map{request.row_map, request.row_map_capacity*sizeof(layout::SlicedEllRow)};
    if (!supported_span(ranges, alignof(CellRange)) || !supported_span(map, alignof(layout::SlicedEllRow)))
        return status::invalid_alignment;
    auto conflict = [&](Span bytes) noexcept {
        return overlaps(map, bytes) || overlaps(ranges, bytes);
    };
    auto sparse_conflict = [&](SparseBuffers b) noexcept {
        return conflict({b.values, b.value_bytes}) || conflict({b.indices, b.index_bytes}) ||
               conflict({b.offsets, b.offset_bytes});
    };
    const auto &w = workspace_;
    const bool sell = options_.format == FetchFormat::sliced_ell;
    if (overlaps(map, ranges) || conflict({w.runs, w.run_capacity*sizeof(FetchRun)}) ||
        (io_source_.prepare && conflict({w.plans, w.plan_capacity*sizeof(io::ReadPlan)})))
        return status::invalid_argument;
    if (sell && (sparse_conflict(w.scratch) ||
                 conflict({w.lengths, w.row_capacity*sizeof(unsigned)}) ||
                 conflict({w.order, w.row_capacity*sizeof(unsigned)}) ||
                 conflict({w.logical_rows, w.row_capacity*sizeof(layout::SlicedEllRow)}) ||
                 conflict({w.slices, w.slice_capacity*sizeof(layout::SlicedEllSlice)}) ||
                 ((source_.cell_lengths || (io_source_.prepare && io_source_.major_lengths && w.source_lengths)) &&
                  conflict({w.source_lengths, w.row_capacity*sizeof(uint64_t)}))))
        return status::invalid_argument;
    for (unsigned i = 0; i < slot_count_; ++i) {
        const auto &bound = slots_[i];
        const auto &saved = bound.request;
        if (sell ? conflict({bound.storage.packet_data, bound.storage.packet_bytes})
                 : sparse_conflict(bound.storage.native)) return status::invalid_argument;
        if (bound.phase == Phase::free) continue;
        if (conflict({saved.row_map, saved.row_map_capacity*sizeof(layout::SlicedEllRow)}) ||
            overlaps(map, {saved.ranges, saved.range_count*sizeof(CellRange)}))
            return status::invalid_argument;
    }

    auto &slot = slots_[free];
    slot.generation = ++generation_; slot.request = request; slot.options = options_; slot.complete = 0;
    slot.max_cells = max_cells; slot.submitted_ns = now(clock_); slot.consumed_forward = false;
    slot.report = {}; slot.phase = Phase::queued;
    slot.report.batch.schedule_revision = schedule_revision();
    *ticket = {this, slot.generation, free};
    advance();
    return status::success;
}

void FetchQueue::advance() noexcept {
    if (running_ != 2) {
        auto &slot = slots_[running_];
        if (!__atomic_load_n(&slot.complete, __ATOMIC_ACQUIRE)) return;
        if (slot.max_cells && slot.report.state == FetchState::failed &&
            (slot.consumed_forward ||
             (slot.report.io_status != io::Status::ok && slot.report.io_status != io::Status::capacity)))
            forward_failed_ = true;
        slot.phase = Phase::finished;
        running_ = 2;
    }
    if (draining_) return;
    for (unsigned i = 0; i < slot_count_; ++i) {
        const auto &slot = slots_[i];
        if (slot.phase == Phase::queued && (running_ == 2 || slot.generation < slots_[running_].generation))
            running_ = i;
    }
    if (running_ == 2) return;
    auto &slot = slots_[running_];
    slot.phase = Phase::running;
    if (!worker_.submit(worker_.context, read_job, &slot)) {
        slot.phase = Phase::queued;
        running_ = 2;
    }
}

void FetchQueue::read_job(void *context) noexcept {
    auto &slot = *static_cast<Slot *>(context);
    auto &queue = *slot.queue;
    auto &report = slot.report;
    report.batch.time.queue_ns = elapsed(slot.submitted_ns, now(queue.clock_));
    report.status = slot.max_cells ? queue.read_forward(slot) : queue.read_batch(slot);
    if (report.io_status == io::Status::not_ready) report.state = FetchState::not_ready;
    else if (report.io_status == io::Status::end && slot.max_cells) report.state = FetchState::end;
    else report.state = report.status == status::success ? FetchState::ready : FetchState::failed;
    __atomic_store_n(&slot.complete, 1, __ATOMIC_RELEASE);
}

FetchQueue::Slot *FetchQueue::lookup(FetchTicket ticket) noexcept {
    if (ticket.owner != this || ticket.slot >= slot_count_ || !ticket.generation) return nullptr;
    auto &slot = slots_[ticket.slot];
    return slot.phase != Phase::free && slot.generation == ticket.generation ? &slot : nullptr;
}

FetchReport FetchQueue::poll(FetchTicket ticket) noexcept {
    advance();
    const auto *slot = lookup(ticket);
    if (!slot) return {};
    if (slot->phase != Phase::finished) return {FetchState::pending, status::success, {}};
    return slot->report;
}

status FetchQueue::release(FetchTicket ticket) noexcept {
    advance();
    auto *slot = lookup(ticket);
    if (!slot) return status::invalid_argument;
    if (slot->phase != Phase::finished) return status::invalid_state;
    slot->phase = Phase::free;
    return status::success;
}

status FetchQueue::enable_tuning(tuning::FetchTuneOptions options, size_t minimum_early_bytes,
                                FetchCopySchedule copy) noexcept {
    if (!slot_count_ || draining_) return status::invalid_state;
    for (const auto &slot : slots_) if (slot.phase != Phase::free) return status::invalid_state;
    if (!options.maximum_lookahead || options.maximum_lookahead > 2) return status::invalid_argument;
    if (options.maximum_lookahead > slot_count_) options.maximum_lookahead = slot_count_;
    options.may_reorder = (options.may_reorder || options_.packing.reorder_rows) &&
        options_.format == FetchFormat::sliced_ell && options_.packing.sort_window;
    if (!copy.apply_minimum_early_bytes) options.split_threshold = minimum_early_bytes;
    const tuning::FetchSchedule schedule{options_.slots, options_.packing.reorder_rows, minimum_early_bytes};
    if (!tuner_.prepare(schedule, options)) return status::invalid_argument;
    tune_copy_ = copy;
    if (copy.apply_minimum_early_bytes) copy.apply_minimum_early_bytes(copy.context, minimum_early_bytes);
    tuning_ = true;
    return status::success;
}

tuning::FetchTuneDecision FetchQueue::observe(tuning::FetchWindow window) noexcept {
    using tuning::FetchTuneDecision;
    if (!tuning_ || draining_) return FetchTuneDecision::unchanged;
    for (const auto &slot : slots_) if (slot.phase != Phase::free) return FetchTuneDecision::unchanged;
    const auto prior = tuner_.schedule();
    const auto decision = tuner_.observe(window);
    const auto next = tuner_.schedule();
    options_.slots = next.lookahead;
    options_.packing.reorder_rows = next.reorder_rows;
    if (tune_copy_.apply_minimum_early_bytes && prior.minimum_early_bytes != next.minimum_early_bytes)
        tune_copy_.apply_minimum_early_bytes(tune_copy_.context, next.minimum_early_bytes);
    return decision;
}

bool FetchQueue::drain() noexcept {
    draining_ = true;
    for (auto &slot : slots_) if (slot.phase == Phase::queued) slot.phase = Phase::free;
    advance();
    for (const auto &slot : slots_) if (slot.phase != Phase::free) return false;
    return true;
}

status FetchQueue::read_batch(Slot &slot) noexcept {
    const auto &request = slot.request;
    const auto &options = slot.options;
    auto &batch = slot.report.batch;
    auto &need = batch.required;
    const auto info = source_.info;
    const bool sell = options.format == FetchFormat::sliced_ell;
    const bool common = io_source_.prepare;
    const bool early_plan = sell && (source_.cell_lengths || (io_source_.major_lengths && workspace_.source_lengths));
    batch.source = info; batch.batch = request.batch;
    batch.source_generation = io_source_.info.generation;
    const uint64_t planning_start = now(clock_);
    auto *runs = workspace_.runs;
    uint64_t merge_limit = options.max_coalesced_cells;
    const auto preferred = io_source_.capabilities.preferred_major_count;
    if (preferred && (!merge_limit || preferred < merge_limit)) merge_limit = preferred;
    size_t active_runs = 0;
    bool ordered = true, merged = false;
    auto prepare_runs = [&](bool merge) noexcept {
        need = {};
        active_runs = 0; ordered = true; merged = false;
        slot.report.io_status = io::Status::ok;
        if (!common) {
            need.runs = request.range_count;
            if (need.runs > workspace_.run_capacity) return status::capacity_exceeded;
        }
        for (size_t i = 0; i < request.range_count; ++i) {
            const auto range = request.ranges[i];
            if (range.first > info.cells || range.count > info.cells-range.first) return status::invalid_argument;
            if (!range.count) continue;
            if (range.count > SIZE_MAX-need.rows) return status::arithmetic_overflow;
            auto *previous = merge && active_runs ? runs+active_runs-1 : nullptr;
            if (previous && previous->range.first+previous->range.count == range.first &&
                (!merge_limit || (previous->range.count <= merge_limit &&
                                  range.count <= merge_limit-previous->range.count))) {
                previous->range.count += range.count;
                merged = true;
            } else {
                if (common) {
                    need.runs = active_runs+1;
                    if (need.runs > workspace_.run_capacity || need.runs > workspace_.plan_capacity)
                        return status::capacity_exceeded;
                }
                runs[active_runs] = {range, need.rows, 0, 0, active_runs};
                ++active_runs;
            }
            need.rows += size_t(range.count);
        }

        for (size_t i = 0; i < active_runs; ++i) {
            auto &run = runs[i];
            uint64_t entries = 0;
            const auto start = now(clock_);
            if (common) {
                auto &plan = workspace_.plans[run.plan_index];
                const auto block = source_block(io_source_.info, run.range);
                io::ReadCounters counts{};
                auto *counters = options.record_source_counters ? &counts : nullptr;
                auto sized = io_source_.prepare(io_source_.context, block, &plan, counters);
                record_phase(batch.source_phases.sizing, elapsed(start, now(clock_)), counters);
                if (sized == io::Status::ok) {
                    if (plan.generation != io_source_.info.generation) sized = io::Status::stale;
                    else if (!equal_block(plan.block, block)) sized = io::Status::invalid_data;
                }
                slot.report.io_status = sized;
                if (sized != io::Status::ok) return source_status(sized);
                io::ReadPlan exact{};
                const auto valid = io::plan_block(io_source_.info, block, plan.entries, &exact);
                if (valid != io::Status::ok) return source_status(valid);
                if (plan.value_bytes != exact.value_bytes || plan.index_bytes != exact.index_bytes ||
                    plan.offset_bytes != exact.offset_bytes) return status::invalid_argument;
                entries = plan.entries;
            } else {
                const auto sized = source_.requirements(source_.context, run.range, &entries);
                record_phase(batch.source_phases.sizing, elapsed(start, now(clock_)));
                if (sized != status::success) return sized;
            }
            if (entries > SIZE_MAX-need.entries) return status::arithmetic_overflow;
            run.first_entry = need.entries;
            run.entries = size_t(entries);
            need.entries += run.entries;
            if (i && before(run, runs[i-1])) ordered = false;
        }
        return size_sparse(info, need);
    };
    auto result = prepare_runs(common);
    // A source can bound individual replies more tightly than the slot does.
    // Retry original runs before any payload writes when coalescing hits that bound.
    if (merged && slot.report.io_status == io::Status::capacity) result = prepare_runs(false);
    if (result != status::success) return result;
    const size_t m = need.rows;
    if ((m && m-1 > UINT64_MAX-request.logical_first) || m > SIZE_MAX/sizeof(layout::SlicedEllRow))
        return status::arithmetic_overflow;
    if (sell && (m > UINT32_MAX || info.features > UINT32_MAX || need.entries > UINT32_MAX))
        return status::arithmetic_overflow;
    if (sell) need.slices = m/options.packing.slice_rows + (m%options.packing.slice_rows != 0);
    if (m > request.row_map_capacity ||
        (sell && (m > workspace_.row_capacity || need.slices > workspace_.slice_capacity)))
        return status::capacity_exceeded;
    if (!supported_span({request.row_map, m*sizeof(layout::SlicedEllRow)}, alignof(layout::SlicedEllRow)))
        return status::invalid_alignment;
    auto raw = sell ? workspace_.scratch : slot.storage.native;
    if (need.value_bytes > raw.value_bytes || need.index_bytes > raw.index_bytes ||
        need.offset_bytes > raw.offset_bytes) return status::capacity_exceeded;
    raw.value_bytes = need.value_bytes; raw.index_bytes = need.index_bytes; raw.offset_bytes = need.offset_bytes;

    if (!ordered) sort_runs(runs, active_runs);
    auto *logical = sell ? workspace_.logical_rows : request.row_map;
    for (size_t i = 0; i < active_runs; ++i) {
        const auto &run = runs[i];
        for (size_t row = 0; row < run.range.count; ++row)
            logical[run.logical_row+row] = {request.logical_first+run.logical_row+row, run.range.first+row};
    }
    layout::SlicedEllPackPlan plan{};
    auto prepare_packet = [&]() noexcept {
        return plan_packet(workspace_, options.packing, info.features, slot.storage.packet_bytes, need, plan);
    };
    if (early_plan) {
        for (size_t i = 0; i < active_runs; ++i) {
            const auto &run = runs[i];
            auto *lengths = workspace_.source_lengths+run.logical_row;
            const auto start = now(clock_);
            io::ReadCounters counts{};
            auto *counters = common && options.record_source_counters ? &counts : nullptr;
            if (common) {
                const io::Range range{run.range.first, run.range.count};
                slot.report.io_status = io_source_.major_lengths(io_source_.context, range, lengths,
                    size_t(run.range.count), counters);
                result = source_status(slot.report.io_status);
            } else {
                result = source_.cell_lengths(source_.context, run.range, lengths, size_t(run.range.count));
            }
            record_phase(batch.source_phases.lengths, elapsed(start, now(clock_)), counters);
            if (result != status::success) return result;
            for (size_t row = 0; row < run.range.count; ++row) {
                if (lengths[row] > UINT32_MAX) return status::arithmetic_overflow;
                workspace_.lengths[run.logical_row+row] = unsigned(lengths[row]);
            }
        }
        result = prepare_packet();
        if (result != status::success) return result;
    }

    const uint64_t read_start = now(clock_);
    batch.time.planning_ns = elapsed(planning_start, read_start);
    const size_t vb = scalar_bytes(info.value), ib = scalar_bytes(info.index), ob = scalar_bytes(info.offset);
    if (!active_runs) __builtin_memset(raw.offsets, 0, ob);
    for (size_t i = 0; i < active_runs; ++i) {
        const auto &run = runs[i];
        SparseBuffers dst{at(raw.values, run.first_entry*vb), at(raw.indices, run.first_entry*ib),
                          at(raw.offsets, run.logical_row*ob), run.entries*vb, run.entries*ib,
                          (size_t(run.range.count)+1)*ob};
        const auto start = now(clock_);
        if (common) {
            const auto &plan = workspace_.plans[run.plan_index];
            io::MatrixView view{};
            io::ReadCounters counts{};
            auto *counters = options.record_source_counters ? &counts : nullptr;
            slot.report.io_status = io_source_.read_into(io_source_.context, plan, destination(dst), &view, counters);
            record_phase(batch.source_phases.payload, elapsed(start, now(clock_)), counters);
            if (slot.report.io_status != io::Status::ok) return source_status(slot.report.io_status);
            if (!matches_view(io_source_.info, view, plan.block, run.entries, dst))
                return status::invalid_argument;
            if (!batch.validation_reported || view.validation == io::Validation::slice_verified)
                batch.validation = view.validation;
            batch.validation_reported = true;
            batch.read = {batch.source_phases.payload.counters.encoded_bytes,
                          batch.source_phases.payload.counters.decoded_bytes};
        } else {
            ReadStats stats{};
            result = source_.read_into(source_.context, run.range, dst, &stats);
            record_phase(batch.source_phases.payload, elapsed(start, now(clock_)));
            if (result != status::success) return result;
            batch.read.compressed_bytes = add_count(batch.read.compressed_bytes, stats.compressed_bytes);
            batch.read.decoded_bytes = add_count(batch.read.decoded_bytes, stats.decoded_bytes);
        }
        result = with_unsigned_width(ob, [&]<class O>() noexcept {
            return rebase<O>(dst.offsets, run, sell ? workspace_.lengths+run.logical_row : nullptr, early_plan);
        });
        if (result != status::success) return result;
    }
    const uint64_t read_stop = now(clock_);
    batch.time.read_ns = elapsed(read_start, read_stop);

    if (sell) {
        if (!early_plan) {
            result = prepare_packet();
            if (result != status::success) return result;
        }
        const uint64_t packing_start = now(clock_);
        batch.time.planning_ns += elapsed(read_stop, packing_start);
        result = pack(info, plan, raw, logical, slot.storage, request);
        if (result != status::success) return result;
        batch.time.packing_ns = elapsed(packing_start, now(clock_));
        batch.packet_data = slot.storage.packet_data; batch.packet_layout = plan.layout;
    } else batch.native = raw;
    batch.row_map = request.row_map;
    return status::success;
}

status FetchQueue::read_forward(Slot &slot) noexcept {
    const auto &request = slot.request;
    const auto &options = slot.options;
    const auto info = source_.info;
    const auto &m = io_source_.info;
    const bool sell = options.format == FetchFormat::sliced_ell;
    auto &batch = slot.report.batch;
    auto &need = batch.required;
    batch.source = info;
    batch.batch = request.batch;
    batch.source_generation = m.generation;

    const auto planning_start = now(clock_);
    const size_t vb = scalar_bytes(info.value), ib = scalar_bytes(info.index), ob = scalar_bytes(info.offset);
    auto raw = sell ? workspace_.scratch : slot.storage.native;
    if (raw.offset_bytes/ob < 2) return status::capacity_exceeded;
    uint64_t max_rows = raw.offset_bytes/ob-1;
    if (max_rows > slot.max_cells) max_rows = slot.max_cells;
    if (max_rows > request.row_map_capacity) max_rows = request.row_map_capacity;
    if (sell) {
        if (max_rows > workspace_.row_capacity) max_rows = workspace_.row_capacity;
        if (max_rows > UINT32_MAX) max_rows = UINT32_MAX;
        const uint64_t slices = max_rows/options.packing.slice_rows + (max_rows%options.packing.slice_rows != 0);
        if (slices > workspace_.slice_capacity)
            max_rows = uint64_t(workspace_.slice_capacity)*options.packing.slice_rows;
    }
    if (!max_rows) return status::capacity_exceeded;
    if (max_rows-1 > UINT64_MAX-request.logical_first || (sell && info.features > UINT32_MAX))
        return status::arithmetic_overflow;

    uint64_t max_entries = raw.value_bytes/vb;
    if (max_entries > raw.index_bytes/ib) max_entries = raw.index_bytes/ib;
    if (max_entries > offset_max(info.offset)) max_entries = offset_max(info.offset);
    if (sell) {
        const unsigned rows = unsigned(max_rows), cols = unsigned(info.features);
        const auto slice_rows = options.packing.slice_rows;
        if (!fits_forward_packet(rows, cols, slice_rows, 0, slot.storage.packet_bytes))
            return status::capacity_exceeded;
        max_entries = forward_entry_limit(rows, cols, slice_rows, max_entries, slot.storage.packet_bytes);
    }
    raw.value_bytes = size_t(max_entries)*vb;
    raw.index_bytes = size_t(max_entries)*ib;
    raw.offset_bytes = (size_t(max_rows)+1)*ob;

    const auto read_start = now(clock_);
    batch.time.planning_ns = elapsed(planning_start, read_start);
    io::MatrixView view{};
    io::ReadCounters counts{};
    auto *counters = options.record_source_counters ? &counts : nullptr;
    const auto read = io_source_.read_next_into(io_source_.context, max_rows, destination(raw), &view, counters);
    const auto read_end = now(clock_);
    batch.time.read_ns = elapsed(read_start, read_end);
    record_phase(batch.source_phases.payload, batch.time.read_ns, counters);
    batch.read = {batch.source_phases.payload.counters.encoded_bytes,
                  batch.source_phases.payload.counters.decoded_bytes};
    slot.report.io_status = read;
    if (read == io::Status::end) {
        if (forwarded_ && next_forward_ != info.cells) {
            slot.report.io_status = io::Status::invalid_data;
            return status::invalid_argument;
        }
        batch.validation = io::Validation::source_verified;
        batch.validation_reported = true;
        return status::success;
    }
    if (read != io::Status::ok) return source_status(read);
    slot.consumed_forward = true;

    const auto major = m.layout == io::Layout::csr ? view.block.rows : view.block.columns;
    const CellRange range{major.first, major.count};
    if (!io::range_fits(major, info.cells) || !range.count || range.count > max_rows ||
        (forwarded_ && range.first != next_forward_) || view.entries > max_entries ||
        !matches_view(m, view, source_block(m, range), view.entries, raw))
        return status::invalid_argument;
    need.rows = size_t(range.count); need.entries = size_t(view.entries); need.runs = 1;
    auto result = size_sparse(info, need);
    if (result != status::success) return result;
    raw.value_bytes = need.value_bytes; raw.index_bytes = need.index_bytes; raw.offset_bytes = need.offset_bytes;

    const FetchRun run{range, 0, 0, need.entries};
    result = with_unsigned_width(ob, [&]<class O>() noexcept {
        return rebase<O>(raw.offsets, run, sell ? workspace_.lengths : nullptr, false);
    });
    if (result != status::success) return result;
    auto *logical = sell ? workspace_.logical_rows : request.row_map;
    for (size_t row = 0; row < need.rows; ++row)
        logical[row] = {request.logical_first+row, range.first+row};

    if (sell) {
        layout::SlicedEllPackPlan plan{};
        need.slices = need.rows/options.packing.slice_rows + (need.rows%options.packing.slice_rows != 0);
        result = plan_packet(workspace_, options.packing, info.features, slot.storage.packet_bytes, need, plan);
        if (result != status::success) return result;
        const auto packing_start = now(clock_);
        batch.time.planning_ns += elapsed(read_end, packing_start);
        result = pack(info, plan, raw, logical, slot.storage, request);
        if (result != status::success) return result;
        batch.time.packing_ns = elapsed(packing_start, now(clock_));
        batch.packet_data = slot.storage.packet_data;
        batch.packet_layout = plan.layout;
    } else {
        batch.native = raw;
    }
    batch.row_map = request.row_map;
    batch.forward_range = range;
    batch.validation = view.validation;
    batch.validation_reported = true;
    next_forward_ = range.first+range.count;
    forwarded_ = true;
    return status::success;
}

} // namespace cellerator::execution::streaming

#include <Cellerator/execution/planning/packet_cut.hh>
#include <Cellerator/execution/streaming/fetch.hh>
#include <Cellerator/execution/streaming/placement.hh>
#include <Cellerator/execution/tuning/fetch_tuning.hh>

#include <cstdlib>
#include <cstdio>

using namespace cellerator::execution::streaming;
using cellerator::memory::status;
using cellerator::layout::SlicedEllRow;
using cellerator::layout::SlicedEllSlice;
namespace io = cellerator::io;

namespace {

void require(bool ok, const char *label) {
    if (ok) return;
    std::fprintf(stderr, "fetch test: %s\n", label);
    std::exit(1);
}

constexpr uint32_t offsets[]{0,1,4,6,6};
constexpr int32_t indices[]{0, 0,1,2, 2,2};
constexpr double values[]{7, 1,2,3, 0,2};

struct Source {
    unsigned order[16]{};
    unsigned reads = 0, probes = 0;
    bool fail = false, overflow = false, negative_index = false;

    static status requirements(void *, CellRange r, uint64_t *n) noexcept {
        *n = offsets[r.first+r.count]-offsets[r.first];
        return status::success;
    }
    static status lengths(void *context, CellRange r, uint64_t *length, size_t cap) noexcept {
        if (cap < r.count) return status::capacity_exceeded;
        auto &s = *static_cast<Source *>(context);
        ++s.probes;
        for (size_t i = 0; i < r.count; ++i) length[i] = offsets[r.first+i+1]-offsets[r.first+i];
        return status::success;
    }
    static status read(void *context, CellRange r, SparseBuffers buf, ReadStats *stats) noexcept {
        auto &s = *static_cast<Source *>(context);
        s.order[s.reads++] = unsigned(r.first);
        const size_t start = offsets[r.first], count = offsets[r.first+r.count]-start;
        auto *off = static_cast<uint32_t *>(buf.offsets);
        for (size_t i = 0; i <= r.count; ++i) off[i] = offsets[r.first+i]-uint32_t(start);
        if (count) {
            __builtin_memcpy(buf.indices, indices+start, count*sizeof(int32_t));
            __builtin_memcpy(buf.values, values+start, count*sizeof(double));
            if (s.overflow) static_cast<double *>(buf.values)[0] = 1e9;
            if (s.negative_index) static_cast<int32_t *>(buf.indices)[0] = -2;
        }
        *stats = {1, buf.offset_bytes+buf.index_bytes+buf.value_bytes};
        return s.fail ? status::invalid_state : status::success;
    }
    FetchSource adapter(bool early) noexcept {
        return {this, {4,3,9,ScalarType::f64,ScalarType::i32,ScalarType::u32},
                requirements, read, early ? lengths : nullptr};
    }
};

struct Worker {
    FetchJob job = nullptr;
    void *arg = nullptr;
    bool blocked = false;

    static bool submit(void *context, FetchJob job, void *arg) noexcept {
        auto &self = *static_cast<Worker *>(context);
        if (self.job || self.blocked) return false;
        self.job = job; self.arg = arg;
        return true;
    }
    void finish() {
        require(job, "worker has pending work");
        job(arg); job = nullptr;
    }
    FetchWorker worker() noexcept { return {this, submit}; }
};

struct Scratch {
    double data[16]{};
    int32_t index[16]{};
    uint32_t offset[8]{};
    SparseBuffers buffers() noexcept { return {data,index,offset,sizeof(data),sizeof(index),sizeof(offset)}; }
};

struct CommonSource {
    Source payload{};
    unsigned preparations = 0, length_queries = 0, max_seek_cells = 0;
    uint64_t next = 0;
    bool column = false, stale = false, pause = false, bad = false;

    static io::MatrixInfo info(bool column) noexcept {
        const io::AxisInfo cells{10, io::AxisRole::cells}, features{9, io::AxisRole::features};
        return {column ? 3u : 4u, column ? 4u : 3u, 27, column ? features : cells,
                column ? cells : features, column ? io::Layout::csc : io::Layout::csr,
                io::ScalarType::f64, io::ScalarType::i32, io::ScalarType::u32};
    }

    io::Range major(io::Block b) const noexcept { return column ? b.columns : b.rows; }

    static io::Status prepare(void *context, io::Block b, io::ReadPlan *plan,
                              io::ReadCounters *stats) noexcept {
        auto &s = *static_cast<CommonSource *>(context);
        ++s.preparations;
        const auto r = s.major(b);
        if (s.max_seek_cells && r.count > s.max_seek_cells) return io::Status::capacity;
        const size_t entries = offsets[r.first+r.count]-offsets[r.first];
        *plan = {b, s.stale ? 26u : 27u, entries, entries*sizeof(double), entries*sizeof(int32_t),
                 size_t(r.count+1)*sizeof(uint32_t), {r.first+17}};
        if (stats) *stats = {1, 13, 0, 0, 0, 0, io::backend_reads_valid | io::backend_bytes_valid};
        return io::Status::ok;
    }

    static io::Status lengths(void *context, io::Range r, uint64_t *length, size_t cap,
                              io::ReadCounters *stats) noexcept {
        auto &s = *static_cast<CommonSource *>(context);
        ++s.length_queries;
        if (stats) *stats = {1, 7, 0, 0, 0, 0, io::backend_reads_valid | io::backend_bytes_valid};
        return Source::lengths(&s.payload, {r.first, r.count}, length, cap) == status::success
            ? io::Status::ok : io::Status::capacity;
    }

    static io::Status read(void *context, const io::ReadPlan &plan, io::Destination dst,
                           io::MatrixView *view, io::ReadCounters *stats) noexcept {
        auto &s = *static_cast<CommonSource *>(context);
        const auto b = dst.buffers;
        if (b.value_bytes < plan.value_bytes || b.index_bytes < plan.index_bytes ||
            b.offset_bytes < plan.offset_bytes) return io::Status::capacity;
        const auto r = s.major(plan.block);
        if (plan.provider[0] != r.first+17) return io::Status::stale;
        const auto m = info(s.column);
        const SparseBuffers buffers{b.values, b.indices, b.offsets,
                                    plan.value_bytes, plan.index_bytes, plan.offset_bytes};
        ReadStats unused{};
        if (Source::read(&s.payload, {r.first, r.count}, buffers, &unused) != status::success)
            return io::Status::invalid_data;
        const auto verification = r.first+r.count == 4
            ? io::Validation::source_verified : io::Validation::slice_verified;
        *view = {plan.block, m.layout, m.value, m.index, m.offset, verification,
                 b.values, b.indices, b.offsets, 0, 0, plan.entries};
        if (stats) {
            *stats = {1, 0, 23, 0, 0, 0, io::backend_reads_valid | io::encoded_bytes_valid};
            if (!r.first) {
                stats->decoded_bytes = 31;
                stats->valid |= io::decoded_bytes_valid;
            }
        }
        return io::Status::ok;
    }

    static io::Status next_block(void *context, uint64_t max_rows, io::Destination b,
                                 io::MatrixView *view, io::ReadCounters *stats) noexcept {
        auto &s = *static_cast<CommonSource *>(context);
        if (s.bad) return io::Status::invalid_data;
        if (s.pause) {
            s.pause = false;
            return io::Status::not_ready;
        }
        if (s.next == 4) return io::Status::end;
        uint64_t count = max_rows < 2 ? max_rows : 2;
        if (count > 4-s.next) count = 4-s.next;
        io::ReadPlan plan{};
        const io::Range r{s.next, count};
        const auto block = s.column ? io::Block{{0,3},r} : io::Block{r,{0,3}};
        prepare(context, block, &plan, nullptr);
        const auto result = read(context, plan, b, view, stats);
        if (result == io::Status::ok) s.next += count;
        return result;
    }

    io::Source adapter(bool seek, bool forward, bool early = false) noexcept {
        return {this, info(column), {}, seek ? prepare : nullptr, seek ? read : nullptr,
                forward ? next_block : nullptr, early ? lengths : nullptr};
    }
};

void native_and_drain() {
    FetchQueue queue;
    Worker worker;
    Source source;
    Scratch scratch[2];
    FetchRun runs[4];
    const FetchSlotStorage storage[2]{{scratch[0].buffers()}, {scratch[1].buffers()}};
    require(queue.prepare(source.adapter(false), worker.worker(), {}, {FetchFormat::native,2}, {{},runs,4}, storage, 2)
        == status::success, "native preparation");
    const CellRange shuffled[]{{2,1},{0,1},{2,1},{3,1}}, second{1,1};
    SlicedEllRow map[4], next_map[1];
    FetchTicket first{}, next{}, rejected{};
    require(queue.fetch({shuffled,4,7,12,map,4}, &first) == status::success, "enqueue first");
    require(queue.fetch({&second,1,8,16,next_map,1}, &next) == status::success, "enqueue second");
    require(queue.fetch({&second,1,9,17,next_map,1}, &rejected) == status::capacity_exceeded, "backpressure");
    require(queue.poll(first).state == FetchState::pending, "not ready without worker");
    require(queue.release(first) == status::invalid_state, "cannot release in-flight");
    worker.finish();
    const auto report = queue.poll(first);
    require(report.state == FetchState::ready && report.batch.batch == 7, "publication");
    require(report.batch.source.feature_axis == 9 && report.batch.source.value == ScalarType::f64,
            "source metadata");
    require(source.reads == 4 && source.order[0] == 0 && source.order[1] == 2 &&
            source.order[2] == 2 && source.order[3] == 3, "reads follow source order");
    const auto *off = static_cast<const uint32_t *>(report.batch.native.offsets);
    const auto *pv = static_cast<const double *>(report.batch.native.values);
    require(off[0] == 0 && off[1] == 2 && off[2] == 3 && off[3] == 5 && off[4] == 5 &&
            pv[0] == 0 && pv[1] == 2 && pv[2] == 7 && pv[3] == 0 && pv[4] == 2,
            "offsets and payload follow requested order");
    require(map[0].logical_position == 12 && map[2].logical_position == 14 &&
            map[0].source_cell == 2 && map[2].source_cell == 2, "duplicate cell occurrences stay distinct");
    require(queue.release(first) == status::success && queue.poll(first).state == FetchState::stale, "stale token");
    require(!queue.drain(), "drain waits for accepted worker");
    worker.finish();
    require(queue.poll(next).state == FetchState::ready && !queue.drain(), "drain keeps borrowed input");
    require(queue.release(next) == status::success && queue.drain(), "release and drain");
    require(queue.fetch({&second,1,9,17,next_map,1}, &next) == status::invalid_state, "drain closes submissions");
}

void sell_plan_and_failure() {
    FetchQueue queue;
    Worker worker;
    Source source;
    Scratch raw;
    FetchRun runs[4];
    unsigned lengths[4]{}, order[4]{};
    uint64_t early_lengths[4]{};
    SlicedEllSlice slices[2]{};
    SlicedEllRow map[4]{}, logical[4]{};
    alignas(32) unsigned char packet[160]{};
    const CellRange ranges[]{{3,1},{1,1},{2,1}};
    const FetchRequest req{ranges,3,0,0,map,4};
    FetchTicket ticket{};
    FetchSlotStorage slot{{},packet,32};
    FetchOptions policy{FetchFormat::sliced_ell,1,{2,4,true,true}};
    const FetchWorkspace work{raw.buffers(),runs,4,lengths,order,early_lengths,logical,4,slices,2};
    uint64_t time = 0;
    const FetchClock clock{&time, [](void *value) noexcept { return ++*static_cast<uint64_t *>(value); }};
    require(queue.prepare(source.adapter(true), worker.worker(), clock, policy, work, &slot, 1) ==
            status::success, "SELL preparation");
    worker.blocked = true;
    require(queue.fetch(req,&ticket) == status::success && queue.poll(ticket).state == FetchState::pending,
            "executor rejection can retry");
    worker.blocked = false;
    queue.poll(ticket);
    worker.finish();
    auto result = queue.poll(ticket);
    require(result.state == FetchState::failed && result.status == status::capacity_exceeded &&
            result.batch.required.packet_bytes == 96 && !result.batch.packet_data &&
            source.reads == 0 && source.probes == 3, "early exact packet size before decoding");
    require(queue.release(ticket) == status::success && queue.drain(), "release sizing failure");

    slot.packet_bytes = sizeof(packet);
    require(queue.prepare(source.adapter(false), worker.worker(), clock, policy, work, &slot, 1) ==
            status::success, "reprepare using decoded offsets");
    require(queue.fetch(req,&ticket) == status::success, "SELL submission");
    require(queue.configure(1,false) == status::success, "change only future submissions");
    worker.finish();
    result = queue.poll(ticket);
    require(result.state == FetchState::ready && result.batch.packet_layout.bytes() == 96 && result.batch.time.packing_ns &&
            result.batch.time.read_ns && result.batch.time.planning_ns, "packed and timed packet");
    cellerator::tensor::base::device::SlicedEllView view{};
    require(result.batch.packet_layout.bind(packet,sizeof(packet),&view) == status::success, "packet binding");
    require(view.rows == 3 && view.nnz == 5 && view.slice_widths[0] == 3 && view.slice_widths[1] == 0 &&
            view.col_idx[3] == 2 && view.col_idx[4] == 2 && __builtin_bit_cast(uint16_t,view.val[3]) == 0 &&
            view.col_idx[5] == UINT32_MAX && __builtin_bit_cast(uint16_t,view.val[5]) == 0 &&
            map[0].source_cell == 1 && map[1].source_cell == 2 && map[2].source_cell == 3, "row order, zeros and padding");
    require(queue.release(ticket) == status::success, "release packed slot");
    source.fail = true;
    require(queue.fetch(req,&ticket) == status::success, "failing read admitted");
    worker.finish();
    result = queue.poll(ticket);
    require(result.state == FetchState::failed && !result.batch.packet_data && !result.batch.row_map,
            "partial read unpublished");
    require(queue.release(ticket) == status::success, "release partial read");
    source.fail = false; source.overflow = true;
    require(queue.fetch(req,&ticket) == status::success, "overflow read admitted");
    worker.finish();
    result = queue.poll(ticket);
    require(result.state == FetchState::failed && result.status == status::arithmetic_overflow &&
            !result.batch.packet_data && !result.batch.row_map, "rounding overflow unpublished");
    require(queue.release(ticket) == status::success && queue.drain(), "clean final drain");

    source.overflow = false; source.negative_index = true;
    auto wide = source.adapter(false);
    wide.info.features = UINT32_MAX;
    require(queue.prepare(wide, worker.worker(), clock, policy, work, &slot, 1) == status::success,
            "wide extent preparation");
    require(queue.fetch(req,&ticket) == status::success, "negative index read admitted");
    worker.finish();
    result = queue.poll(ticket);
    require(result.state == FetchState::failed && result.status == status::invalid_argument &&
            !result.batch.packet_data, "signed negative index cannot become a valid unsigned column");
    require(queue.release(ticket) == status::success && queue.drain(), "release invalid column");
}

void common_seek() {
    FetchQueue queue;
    Worker worker;
    CommonSource source;
    source.column = true;
    Scratch raw;
    FetchRun runs[4]{};
    io::ReadPlan plans[4]{};
    FetchWorkspace workspace{{}, runs, 2};
    workspace.plans = plans; workspace.plan_capacity = 2;
    const FetchSlotStorage slot{raw.buffers()};
    FetchOptions options;
    options.record_source_counters = true;
    uint64_t clock = 0;
    const FetchClock timer{&clock, [](void *p) noexcept { return ++*static_cast<uint64_t *>(p); }};
    require(queue.prepare_io(source.adapter(true, false), worker.worker(), timer, options, workspace, &slot, 1)
                == status::success,
            "prepare common CSC with the cell axis as columns");
    const CellRange requested[]{{2,1},{0,1},{1,1},{2,1}};
    SlicedEllRow map[4]{};
    FetchTicket ticket{};
    auto *alias = reinterpret_cast<SlicedEllRow *>(raw.data);
    require(queue.fetch({requested,4,11,22,alias,4}, &ticket) == status::invalid_argument &&
            source.preparations == 0, "reject row map overlapping a slot before reading");
    const FetchRequest request{requested,4,11,22,map,4};
    require(queue.fetch(request, &ticket) == status::success, "submit common ranges");
    worker.finish();
    const auto report = queue.poll(ticket);
    const auto &batch = report.batch;
    require(report.state == FetchState::ready && batch.source_generation == 27 && batch.time.queue_ns &&
            batch.source.feature_axis == 9 && batch.required.runs == 2 && batch.required.entries == 8 &&
            source.preparations == 2 && source.payload.reads == 2 &&
            source.payload.order[0] == 0 && source.payload.order[1] == 2,
            "coalesce adjacent logical runs, size separately, then read in source order");
    require(raw.offset[0] == 0 && raw.offset[1] == 2 && raw.offset[2] == 3 && raw.offset[3] == 6 &&
            raw.offset[4] == 8 && raw.data[0] == 0 && raw.data[2] == 7 && raw.data[6] == 0 &&
            map[0].source_cell == 2 && map[3].source_cell == 2 &&
            map[0].logical_position == 22 && map[3].logical_position == 25,
            "repeat occurrences and their native values survive coalescing");
    const auto &stats = batch.source_phases;
    require(stats.sizing.calls == 2 && stats.sizing.elapsed_ns &&
            stats.sizing.counters.backend_bytes == 26 &&
            stats.sizing.counters.valid == (io::backend_reads_valid | io::backend_bytes_valid) &&
            stats.payload.calls == 2 && stats.payload.counters.encoded_bytes == 46 &&
            stats.payload.counters.valid == (io::backend_reads_valid | io::encoded_bytes_valid) &&
            stats.payload.counters.decoded_bytes == 0,
            "phase counters aggregate only when available for every call");

    require(queue.release(ticket) == status::success, "release common ranges");
    source.stale = true;
    require(queue.fetch(request, &ticket) == status::success, "submit stale plan");
    worker.finish();
    const auto stale = queue.poll(ticket);
    require(stale.state == FetchState::failed && stale.status == status::generation_clear_required &&
            stale.io_status == io::Status::stale && !stale.batch.native.values && source.payload.reads == 2,
            "stale plan rejected before payload");
    require(queue.release(ticket) == status::success && queue.drain(), "release stale plan");
    source.stale = false;
    source.max_seek_cells = 2;
    workspace.run_capacity = 4; workspace.plan_capacity = 4;
    require(queue.prepare_io(source.adapter(true,false), worker.worker(), timer, options, workspace, &slot, 1)
                == status::success && queue.fetch(request, &ticket) == status::success,
            "admit seekable request with a provider reply limit");
    worker.finish();
    const auto limited = queue.poll(ticket);
    require(limited.state == FetchState::ready && limited.batch.required.runs == 4 &&
            limited.batch.source_phases.sizing.calls == 6 && limited.batch.source_phases.payload.calls == 4 &&
            raw.offset[4] == 8 && raw.data[6] == 0 &&
            queue.release(ticket) == status::success && queue.drain(),
            "provider capacity rejection retries original runs before payload");
}

void common_forward() {
    FetchQueue queue;
    Worker worker;
    CommonSource source;
    Scratch raw[2];
    const FetchSlotStorage slots[2]{{raw[0].buffers()}, {raw[1].buffers()}};
    require(queue.prepare_io(source.adapter(false, true), worker.worker(), {}, {FetchFormat::native,2}, {},
                          slots, 2) == status::success, "prepare forward-only source");
    FetchTicket first{}, next{};
    SlicedEllRow map[4]{}, next_map[4]{};
    require(queue.fetch({}, &first) == status::unsupported_domain, "forward source rejects seeks");
    require(queue.fetch_next({4,0,14,map,4}, &first) == status::success &&
            queue.fetch_next({4,1,16,next_map,4}, &next) == status::capacity_exceeded,
            "forward submission waits for actual prior range");
    worker.finish();
    const auto a = queue.poll(first);
    require(a.state == FetchState::ready && a.batch.forward_range.first == 0 &&
            a.batch.forward_range.count == 2 && a.batch.required.entries == 4 &&
            a.batch.validation == io::Validation::slice_verified && a.batch.row_map[1].logical_position == 15,
            "publish short provisional range and actual logical positions");
    require(a.batch.source_phases.payload.counters.valid == 0,
            "backend counters are opt-in");
    require(queue.fetch_next({4,1,16,map,4}, &next) == status::invalid_argument,
            "live row-map lease cannot be shared by another fetch");
    source.pause = true;
    require(queue.fetch_next({4,1,16,next_map,4}, &next) == status::success, "admit pending forward read");
    worker.finish();
    const auto pending = queue.poll(next);
    require(pending.state == FetchState::not_ready && pending.io_status == io::Status::not_ready &&
            !pending.batch.native.values && queue.release(next) == status::success,
            "provider pending is a releasable result without a view");
    require(queue.fetch_next({4,1,16,next_map,4}, &next) == status::success, "retry pending forward read");
    worker.finish();
    const auto b = queue.poll(next);
    require(b.state == FetchState::ready && b.batch.forward_range.first == 2 &&
            b.batch.forward_range.count == 2 && b.batch.validation == io::Validation::source_verified &&
            b.batch.row_map[1].source_cell == 3 && b.batch.row_map[1].logical_position == 17 &&
            static_cast<const uint32_t *>(b.batch.native.offsets)[2] == 2 &&
            a.batch.native.values != b.batch.native.values &&
            static_cast<const double *>(a.batch.native.values)[0] == 7,
            "ready slot stays borrowed while next range including an empty cell loads");
    require(queue.release(first) == status::success && queue.release(next) == status::success,
            "release forward ranges");
    require(queue.fetch_next({1,2,18,map,4}, &next) == status::success, "admit end-of-file fetch");
    worker.finish();
    const auto end = queue.poll(next);
    require(end.state == FetchState::end && end.io_status == io::Status::end &&
            !end.batch.native.values && queue.release(next) == status::success, "end reports no view");
    source.bad = true;
    require(queue.fetch_next({1,2,18,map,4}, &next) == status::success, "admit failed verification");
    worker.finish();
    require(queue.poll(next).io_status == io::Status::invalid_data &&
            queue.fetch_next({1,2,18,map,4}, &first) == status::invalid_state &&
            queue.release(next) == status::success && queue.drain(),
            "fatal source failure stops the forward queue");
}

void common_sell() {
    FetchQueue queue;
    Worker worker;
    CommonSource source;
    Scratch raw;
    FetchRun run[1]{};
    io::ReadPlan plan[1]{};
    unsigned lengths[4]{}, order[4]{};
    uint64_t source_lengths[4]{};
    SlicedEllRow logical[4]{}, map[4]{};
    SlicedEllSlice slices[2]{};
    alignas(32) unsigned char packet[96]{};
    FetchSlotStorage slot{{}, packet, sizeof(packet)};
    FetchOptions options{FetchFormat::sliced_ell,1,{2,4,false,true},true};
    const FetchWorkspace work{raw.buffers(),run,1,lengths,order,source_lengths,logical,4,slices,2,plan,1};
    const CellRange r{0,2};
    FetchTicket ticket{};
    require(queue.prepare_io(source.adapter(true,false,true), worker.worker(), {}, options, work, &slot, 1)
                == status::success && queue.fetch({&r,1,0,0,map,4}, &ticket) == status::success,
            "admit common seekable SELL");
    worker.finish();
    const auto seek = queue.poll(ticket);
    require(seek.state == FetchState::ready && seek.batch.source_phases.lengths.calls == 1 &&
            seek.batch.source_phases.lengths.counters.backend_bytes == 7 &&
            seek.batch.source_phases.sizing.counters.backend_bytes == 13 &&
            seek.batch.packet_layout.bytes() == 96 && queue.release(ticket) == status::success &&
            queue.drain(), "common SELL keeps length, probe and payload counters distinct");

    slot.packet_bytes = 32;
    require(queue.prepare_io(source.adapter(false,true), worker.worker(), {}, options, work, &slot, 1)
                == status::success && queue.fetch_next({4,0,0,map,4}, &ticket) == status::success,
            "admit a forward SELL slot without room for payload");
    worker.finish();
    const auto short_slot = queue.poll(ticket);
    require(short_slot.state == FetchState::failed && short_slot.status == status::capacity_exceeded &&
            !short_slot.batch.packet_data && source.next == 0 && queue.release(ticket) == status::success &&
            queue.drain(), "capacity failure leaves the forward cursor available for retry");
    slot.packet_bytes = sizeof(packet);
    require(queue.prepare_io(source.adapter(false,true), worker.worker(), {}, options, work, &slot, 1)
                == status::success && queue.fetch_next({4,0,0,map,4}, &ticket) == status::success,
            "admit the sufficient forward SELL slot");
    worker.finish();
    const auto forward = queue.poll(ticket);
    require(forward.state == FetchState::ready && forward.batch.packet_layout.bytes() == 96 &&
            forward.batch.forward_range.count == 2 && map[0].source_cell == 0 &&
            map[1].source_cell == 1 && queue.release(ticket) == status::success,
            "forward SELL uses decoded offsets without seeking");
}

void placement() {
    PacketPlacement p{};
    require(place_packet(100,60,40,true,10,&p) == status::success &&
            p.offset == 60 && p.early_offset == 0 && p.early_bytes == 40 && p.deferred_bytes == 0,
            "complementary high placement");
    require(place_packet(100,60,60,true,10,&p) == status::success &&
            p.offset == 40 && p.early_offset == 20 && p.early_bytes == 40 && p.deferred_bytes == 20,
            "high copy suffix");
    require(place_packet(100,60,60,false,10,&p) == status::success &&
            p.offset == 0 && p.early_offset == 0 && p.early_bytes == 40 && p.deferred_bytes == 20,
            "low copy prefix");
    require(place_packet(100,60,60,true,41,&p) == status::success &&
            p.early_bytes == 0 && p.deferred_bytes == 60, "defer for small gains");
}

void packet_cuts() {
    using namespace cellerator::execution::planning;
    PacketCutChoice choice{};
    const PacketCut cuts[]{{1,30,70},{2,40,60},{3,50,50},{4,105,25}};
    require(choose_packet_cut(5,100,50,60,40,cuts,4,&choice) == status::success &&
            choice.cut.left_slices == 2 && !choice.wait_before && !choice.wait_between && !choice.wait_after,
            "complementary whole-slice cut");
    require(choose_packet_cut(5,100,50,75,75,cuts,4,&choice) == status::success &&
            choice.cut.left_slices == 3 && choice.wait_before == 25 && choice.wait_after == 25,
            "equal deferred bytes prefer byte target");
    const PacketCut ties[]{{3,50,50},{2,50,50},{1,60,60}};
    require(choose_packet_cut(5,100,50,0,0,ties,3,&choice) == status::success &&
            choice.cut.left_slices == 2, "internal handoff and deterministic tie");
    require(choose_packet_cut(5,100,50,0,0,cuts+3,1,&choice) == status::capacity_exceeded &&
            choice.cut.left_slices == 2, "no legal cut does not publish a replacement");
}

void tune_useful_windows() {
    using namespace cellerator::execution::tuning;
    FetchTuner tuner;
    require(tuner.prepare({}, {}) && tuner.observe({tuner.revision(),1000,16,4096,32768}) == FetchTuneDecision::unchanged,
            "fixed default");
    FetchTuneOptions opt;
    opt.adaptive = true; opt.may_reorder = true; opt.split_threshold = 128;
    require(tuner.prepare({},opt), "enable trials");
    auto observe = [&](uint64_t ns, uint64_t entries = 32768) {
        return tuner.observe({tuner.revision(),ns,16,4096,entries});
    };
    auto original = tuner.revision();
    require(observe(1000) == FetchTuneDecision::trial && tuner.schedule().lookahead == 2 &&
            !tuner.schedule().reorder_rows && tuner.schedule().minimum_early_bytes == SIZE_MAX, "lookahead only");
    require(tuner.observe({original,500,16,4096,32768}) == FetchTuneDecision::unchanged, "ignore stale window");
    require(observe(850) == FetchTuneDecision::accepted && tuner.schedule().lookahead == 2, "retain full-window gain");
    require(observe(855) == FetchTuneDecision::trial && tuner.schedule().reorder_rows, "try permitted row ordering");
    require(observe(600,15000) == FetchTuneDecision::incomparable && !tuner.schedule().reorder_rows,
            "reject faster but lighter window");
    require(observe(855) == FetchTuneDecision::trial && tuner.schedule().minimum_early_bytes == 128,
            "try split threshold");
    require(observe(850) == FetchTuneDecision::restored && tuner.schedule().minimum_early_bytes == SIZE_MAX &&
            tuner.schedule().lookahead == 2, "restore small or noisy change");
    require(observe(1000) == FetchTuneDecision::unchanged, "bounded trials");
}

void tune_queue() {
    using namespace cellerator::execution::tuning;
    FetchQueue queue;
    Worker worker;
    Source source;
    Scratch raw[2];
    FetchRun runs[1]{};
    const FetchSlotStorage slots[2]{{raw[0].buffers()}, {raw[1].buffers()}};
    require(queue.prepare(source.adapter(false), worker.worker(), {}, {}, {{},runs,1}, slots, 2)
                == status::success,
            "prepare tunable queue");
    FetchTuneOptions opts;
    opts.adaptive = true;
    opts.minimum_batches = 1;
    opts.may_reorder = true;
    opts.split_threshold = 64;
    size_t copy_minimum = 0;
    const FetchCopySchedule copy{&copy_minimum, [](void *p, size_t n) noexcept {
        *static_cast<size_t *>(p) = n;
    }};
    require(queue.enable_tuning(opts, SIZE_MAX, copy) == status::success && copy_minimum == SIZE_MAX,
            "bind the initial copy policy");
    const auto initial = queue.schedule_revision();
    const CellRange r{0,1};
    SlicedEllRow row0{}, row1{};
    const FetchRequest a{&r,1,0,0,&row0,1}, b{&r,1,1,1,&row1,1};
    FetchTicket first{}, second{};
    const auto window = [&](uint64_t ns) {
        return FetchWindow{queue.schedule_revision(),ns,1,1,1,0,0,128,0,0};
    };
    require(queue.fetch(a, &first) == status::success && queue.fetch(b, &second) == status::capacity_exceeded &&
            queue.observe(window(1000)) == FetchTuneDecision::unchanged, "one baseline slot, no mid-window change");
    worker.finish();
    require(queue.poll(first).batch.schedule_revision == initial &&
            queue.observe(window(1000)) == FetchTuneDecision::unchanged &&
            queue.release(first) == status::success &&
            queue.observe(window(1000)) == FetchTuneDecision::trial && queue.schedule_revision() != initial,
            "release leased tickets before applying the trial");
    const auto trial = queue.schedule_revision();
    require(queue.fetch(a, &first) == status::success && queue.fetch(b, &second) == status::success,
            "apply lookahead to subsequent requests");
    worker.finish();
    require(queue.poll(first).batch.schedule_revision == trial &&
            queue.release(first) == status::success, "first trial ticket records its policy");
    worker.finish();
    require(queue.poll(second).batch.schedule_revision == trial &&
            queue.release(second) == status::success, "second trial ticket records its policy");
    require(queue.observe(window(850)) == FetchTuneDecision::accepted &&
            queue.observe(window(850)) == FetchTuneDecision::trial && copy_minimum == 64,
            "copy hook applies the next eligible trial");
    require(queue.observe(window(1000)) == FetchTuneDecision::restored && copy_minimum == SIZE_MAX,
            "copy hook restores the stable policy when the trial is slower");
    require(queue.configure(1,false) == status::success && !queue.schedule_revision() &&
            queue.observe(window(850)) == FetchTuneDecision::unchanged && queue.drain(),
            "manual policy ends tuning");
}

} // namespace

int main() {
    native_and_drain();
    sell_plan_and_failure();
    common_seek();
    common_forward();
    common_sell();
    placement();
    packet_cuts();
    tune_useful_windows();
    tune_queue();
}

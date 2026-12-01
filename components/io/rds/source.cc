#include "../provider.hh"

#include <Cellerator/io/buffers.hh>
#include <Cellerator/memory/view.hh>

import cellerator.io.rds;

namespace cellerator::io::detail {
namespace {

struct RdsSelection {
    rds::RdsFile file;
    MatrixInfo info{};
};

struct RdsWorker {
    const RdsSelection *selection = nullptr;
    rds::ReadContext reader;
};

// Numeric RDS retains three 256 KiB buffers and two zlib states with
// 32 KiB history windows. Charge a conservative worker reservation.
constexpr size_t worker_reservation = 1024u * 1024u;

Status map_status(rds::Status status) noexcept {
    switch (status) {
    case rds::Status::ok: return Status::ok;
    case rds::Status::invalid_argument: return Status::invalid_argument;
    case rds::Status::unsupported: return Status::unsupported;
    case rds::Status::stale_index: return Status::stale;
    case rds::Status::insufficient_capacity: return Status::capacity;
    case rds::Status::not_ready: return Status::not_ready;
    case rds::Status::invalid_format:
    case rds::Status::invalid_index: return Status::invalid_data;
    default: return Status::io_error;
    }
}

Status prepare(void *state, Block block, ReadPlan *out, ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    const auto &selection = *static_cast<RdsWorker *>(state)->selection;
    ReadPlan shape;
    auto status = plan_block(selection.info, block, 0, &shape);
    if (!out) return Status::invalid_argument;
    if (status != Status::ok) return status;
    const rds::ColumnRange range{uint32_t(block.columns.first), uint32_t(block.columns.count)};
    rds::PreparedRead read;
    status = map_status(selection.file.prepare_read(&range, 1, read));
    return status == Status::ok ? plan_block(selection.info, block, read.requirements().entries, out) : status;
}

Status read_into(void *state, const ReadPlan &plan, Destination destination, MatrixView *out,
                 ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    if (!out) return Status::invalid_argument;
    *out = {};
    auto &worker = *static_cast<RdsWorker *>(state);
    const auto &selection = *worker.selection;
    auto status = check_destination(selection.info, plan, destination);
    if (status != Status::ok) return status;
    const rds::ColumnRange range{uint32_t(plan.block.columns.first), uint32_t(plan.block.columns.count)};
    rds::PreparedRead read;
    status = map_status(selection.file.prepare_read(&range, 1, read));
    if (status != Status::ok) return status;
    const auto shape = read.requirements();
    if (shape.entries != plan.entries) return Status::stale;
    const auto &b = destination.buffers;
    constexpr memory::placement host_memory{memory::domain::host};
    const auto before = counters ? worker.reader.stats() : rds::IoStats{};
    rds::CscView view;
    status = map_status(worker.reader.read_into(read,
        {static_cast<double *>(b.values), shape.entries, host_memory},
        {static_cast<int32_t *>(b.indices), shape.entries, host_memory},
        {static_cast<int32_t *>(b.offsets), shape.offsets, host_memory}, view));
    if (counters) {
        const auto after = worker.reader.stats();
        counters->encoded_bytes = after.compressed_bytes - before.compressed_bytes;
        counters->decoded_bytes = after.decoded_bytes - before.decoded_bytes;
        counters->valid = encoded_bytes_valid | decoded_bytes_valid;
    }
    if (status == Status::ok) *out = make_view(selection.info, plan, destination);
    return status;
}

Status major_lengths(void *state, Range range, uint64_t *out, size_t capacity,
                     ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    const auto &selection = *static_cast<RdsWorker *>(state)->selection;
    if (!range_fits(range, selection.info.columns)) return Status::invalid_argument;
    return map_status(selection.file.cell_lengths({uint32_t(range.first), uint32_t(range.count)},
        {out, capacity, {memory::domain::host}}));
}

Status open_worker(void *state, WorkerOptions options, void **worker, Source *source) noexcept {
    if (options.scratch_bytes < worker_reservation) return Status::capacity;
    RdsWorker *next;
    try { next = new RdsWorker; }
    catch (...) { return Status::capacity; }
    next->selection = static_cast<RdsSelection *>(state);
    const auto status = map_status(next->reader.prepare_transfer(next->selection->file, rds::TransferMode::numeric));
    if (status != Status::ok) {
        delete next;
        return status;
    }
    *source = {next, next->selection->info, {true, 0, worker_reservation},
        prepare, read_into, nullptr, major_lengths};
    *worker = next;
    return Status::ok;
}

const Provider rds_provider{
    +[](void *state) noexcept { delete static_cast<RdsSelection *>(state); },
    open_worker,
    +[](void *state) noexcept { delete static_cast<RdsWorker *>(state); }
};

} // namespace

Status open_rds(const char *path, OpenOptions options, uint64_t generation, File *out) noexcept {
    if (!options.index_path || !*options.index_path || options.array ||
        (options.grouped_axis != Axis::unspecified && options.grouped_axis != Axis::column))
        return Status::invalid_argument;
    RdsSelection *selection;
    try { selection = new RdsSelection; }
    catch (...) { return Status::capacity; }
    const auto status = map_status(selection->file.open(path, options.index_path));
    if (status != Status::ok) {
        delete selection;
        return status;
    }
    const auto info = selection->file.info();
    if (options.row_axis.role == AxisRole::unspecified) options.row_axis.role = AxisRole::features;
    if (options.column_axis.role == AxisRole::unspecified) options.column_axis.role = AxisRole::cells;
    selection->info = {info.rows, info.columns, generation, options.row_axis, options.column_axis,
        Layout::csc, ScalarType::f64, ScalarType::i32, ScalarType::i32, info.entries, true};
    *out = {selection, &rds_provider, selection->info};
    return Status::ok;
}

} // namespace cellerator::io::detail

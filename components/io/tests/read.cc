#include <Cellerator/io/buffers.hh>
#if CELLERATOR_IO_TEST_RDS
#include <Cellerator/execution/streaming/fetch.hh>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

import cellerator.io;
#if CELLERATOR_IO_TEST_RDS
import cellerator.io.rds;
#endif

namespace io = cellerator::io;

namespace {

bool buffers() {
    io::MatrixInfo dense{2, 3, 7, {}, {}, io::Layout::dense, io::ScalarType::f32};
    io::ReadPlan plan;
    if (io::plan_block(dense, {{0, 2}, {0, 3}}, 0, &plan) != io::Status::ok ||
        plan.entries != 6 || plan.value_bytes != 6 * sizeof(float)) return false;

    float values[8]{};
    const io::Destination reversed{{values + 4}, -ptrdiff_t(4 * sizeof(float)), sizeof(float),
        {values, sizeof(values), alignof(float), {cellerator::memory::domain::host}}};
    if (io::check_destination(dense, plan, reversed) != io::Status::ok) return false;
    cellerator::memory::const_matrix_view<float, ptrdiff_t> view;
    if (!io::bind_dense(io::make_view(dense, plan, reversed), &view) ||
        view.data != values + 4 || view.row_stride != -4 || view.column_stride != 1) return false;

    auto short_span = reversed;
    short_span.backing.bytes = 5 * sizeof(float);
    if (io::check_destination(dense, plan, short_span) != io::Status::capacity) return false;
    auto aliasing = reversed;
    aliasing.row_stride_bytes = sizeof(float);
    if (io::check_destination(dense, plan, aliasing) != io::Status::invalid_argument) return false;

    io::MatrixInfo sparse{3, 500, 8, {}, {}, io::Layout::csr,
        io::ScalarType::i64, io::ScalarType::u8, io::ScalarType::i16};
    if (io::plan_block(sparse, {{1, 2}, {0, 500}}, 1, &plan) != io::Status::ok ||
        plan.entries != 1 || plan.index_bytes != 1 || plan.offset_bytes != 6) return false;
    int64_t counts[1]{};
    uint8_t indices[1]{};
    int16_t offsets[3]{};
    const io::Destination destination{{counts, indices, offsets, sizeof(counts), sizeof(indices), sizeof(offsets)}};
    if (io::check_destination(sparse, plan, destination) != io::Status::ok) return false;
    const io::Destination overlap{{counts, counts, offsets, sizeof(counts), sizeof(counts), sizeof(offsets)}};
    if (io::check_destination(sparse, plan, overlap) != io::Status::invalid_argument) return false;
    if (io::plan_block(sparse, {{1, 2}, {0, 499}}, 1, &plan) != io::Status::unsupported) return false;
    return true;
}

#if CELLERATOR_IO_TEST_RDS
bool fetch(io::Source source) {
    namespace streaming = cellerator::execution::streaming;
    using cellerator::memory::status;
    streaming::FetchQueue queue;
    const streaming::FetchWorker worker{nullptr, +[](void *, streaming::FetchJob job, void *data) noexcept {
        job(data);
        return true;
    }};
    streaming::FetchRun runs[3];
    io::ReadPlan plans[3];
    streaming::FetchWorkspace work{.runs = runs, .run_capacity = 3, .plans = plans, .plan_capacity = 3};
    double values[5];
    int32_t indices[5], offsets[4];
    const streaming::FetchSlotStorage storage{{values, indices, offsets,
        sizeof(values), sizeof(indices), sizeof(offsets)}};
    if (queue.prepare_io(source, worker, {}, {.record_source_counters = true}, work, &storage, 1) != status::success)
        return false;
    const streaming::CellRange ranges[]{{0, 1}, {2, 1}, {0, 1}};
    cellerator::layout::SlicedEllRow row_map[3];
    streaming::FetchTicket ticket;
    if (queue.fetch({ranges, 3, 31, 10, row_map, 3}, &ticket) != status::success) return false;
    const auto report = queue.poll(ticket);
    const auto &batch = report.batch;
    return report.state == streaming::FetchState::ready && batch.required.entries == 5 &&
        batch.source_phases.sizing.calls == 3 && batch.source_phases.payload.calls == 3 &&
        batch.source_phases.payload.counters.decoded_bytes &&
        values[0] == 1.25 && values[1] == 0 && values[2] == 2.5 && values[3] == 1.25 && values[4] == 0 &&
        offsets[0] == 0 && offsets[1] == 2 && offsets[2] == 3 && offsets[3] == 5 &&
        row_map[0].source_cell == 0 && row_map[1].source_cell == 2 && row_map[2].source_cell == 0 &&
        row_map[0].logical_position == 10 && row_map[2].logical_position == 12 &&
        queue.release(ticket) == status::success && queue.drain();
}

bool rds_read(const char *path, const char *index) {
    cellerator::io::rds::IoStats build;
    if (cellerator::io::rds::build_index(path, index, build) != cellerator::io::rds::Status::ok) return false;
    io::Matrix matrix;
    const io::OpenOptions options{.index_path = index, .row_axis = {42, io::AxisRole::features}};
    if (io::open_matrix(path, options, &matrix) != io::Status::ok) return false;
    io::ReadContext transfer;
    if (transfer.prepare(matrix) != io::Status::ok) return false;
    auto source = transfer.source();
    if (source.info.rows != 4 || source.info.columns != 5 || source.info.row_axis.id != 42 ||
        source.info.column_axis.role != io::AxisRole::cells || source.info.stored_entries != 4 ||
        !source.info.stored_entries_known || !source.major_lengths) return false;

    uint64_t lengths[3];
    io::ReadPlan plan;
    io::ReadCounters counters;
    if (source.major_lengths(source.context, {0, 3}, lengths, 3, &counters) != io::Status::ok ||
        lengths[0] != 2 || lengths[1] || lengths[2] != 1 ||
        source.prepare(source.context, {{0, 4}, {0, 3}}, &plan, &counters) != io::Status::ok ||
        plan.entries != 3) return false;
    double values[3];
    int32_t indices[3], offsets[4];
    const io::Destination destination{{values, indices, offsets, sizeof(values), sizeof(indices), sizeof(offsets)}};
    io::MatrixView loaded;
    if (source.read_into(source.context, plan, destination, &loaded, &counters) != io::Status::ok ||
        values[0] != 1.25 || values[1] != 0 || values[2] != 2.5 ||
        indices[0] != 0 || indices[1] != 3 || indices[2] != 1 ||
        offsets[0] != 0 || offsets[1] != 2 || offsets[2] != 2 || offsets[3] != 3 ||
        !(counters.valid & io::decoded_bytes_valid) || !counters.decoded_bytes) return false;
    cellerator::tensor::base::CompressedView<int32_t, const double> view;
    if (!io::bind_compressed(loaded, &view) || view.values != values || view.structure.cols != 3) return false;
    if (!fetch(source)) return false;
    if (transfer.prepare(matrix, {.scratch_bytes = 2u * 1024u * 1024u, .group_entries = 1}) != io::Status::ok ||
        transfer.source().context != source.context) return false;
    if (transfer.prepare(matrix, {.scratch_bytes = 4096, .group_entries = 1}) != io::Status::capacity ||
        transfer.source().context != source.context) return false;

    transfer.close();
    if (io::open_matrix(path, options, &matrix) != io::Status::ok || transfer.prepare(matrix) != io::Status::ok)
        return false;
    source = transfer.source();
    return source.read_into(source.context, plan, destination, &loaded, nullptr) == io::Status::stale && !loaded.values;
}
#endif

} // namespace

int main(int argc, char **argv) {
    if (!buffers()) return 1;
#if CELLERATOR_IO_TEST_RDS
    char directory[] = "/tmp/cellerator-io-rds-XXXXXX";
    if (argc != 2 || !mkdtemp(directory)) return 1;
    char index[128];
    snprintf(index, sizeof(index), "%s/fixture.index", directory);
    const bool passed = rds_read(argv[1], index);
    unlink(index);
    rmdir(directory);
    return passed ? 0 : 1;
#else
    (void)argc;
    (void)argv;
    return 0;
#endif
}

#include <Cellerator/io/buffers.hh>
#include <Cellerator/io/collection_read.hh>

namespace cellerator::io::autoload {

Status prepare_cells(Dataset &dataset, Snapshot snapshot, size_t features, bool verified,
                     const CellRun *input, size_t count, CollectionRun *runs, size_t capacity,
                     CollectionRead *result) noexcept {
    if (!result || (count && (!input || !runs))) return Status::invalid_argument;
    if (count > capacity) return Status::capacity;
    if (!snapshot.generation) snapshot = dataset.snapshot();
    SourceInfo anchor;
    auto status = dataset.source_info(features, &anchor, snapshot);
    if (status != Status::ok) return status;
    if (anchor.stage == Stage::failed) return anchor.error;
    if (!anchor.matrix.generation) return Status::not_ready;
    const auto &m = anchor.matrix;
    const bool feature_rows = m.row_axis.role == AxisRole::features;
    if (!feature_rows && m.column_axis.role != AxisRole::features) return Status::unsupported;
    const uint64_t columns = feature_rows ? m.rows : m.columns;
    if (columns > UINT32_MAX) return Status::capacity;

    CollectionRead plan{snapshot, features, count, runs};
    plan.info = {0, columns, snapshot.generation, {0, AxisRole::cells},
                 feature_rows ? m.row_axis : m.column_axis, Layout::csr,
                 ScalarType::f16, ScalarType::u32, ScalarType::u64};
    ReadOptions options{};
    options.require_source_verified = verified;
    options.source_precision = false;
    options.snapshot = snapshot;
    for (size_t i = 0; i < count; ++i) {
        auto &run = runs[i];
        run = {};
        if (input[i].source != features) {
            Alignment match;
            status = dataset.alignment(input[i].source, features, false, &match, nullptr, 0,
                                       AxisRole::features, snapshot);
            if (status != Status::ok) return status;
            if (match.pairing == Pairing::pending) return Status::not_ready;
            if ((match.pairing != Pairing::ordered && match.pairing != Pairing::permuted) ||
                match.matched != columns || match.left_cells != columns || match.right_cells != columns)
                return Status::unsupported;
            run.remap_features = match.pairing == Pairing::permuted;
            if (run.remap_features) plan.map_entries = size_t(columns);
        }
        status = dataset.prepare(input[i].source, input[i].cells, options, &run.read);
        if (status != Status::ok) return status;
        const auto &r = run.read;
        if (r.info.layout != Layout::csr || r.info.value != ScalarType::f16 ||
            r.info.index != ScalarType::u32 || r.info.offset != ScalarType::u64 ||
            r.plan.block.columns.count != columns || r.plan.block.rows.count != input[i].cells.count)
            return Status::unsupported;
        if (__builtin_add_overflow(plan.info.rows, input[i].cells.count, &plan.info.rows) ||
            __builtin_add_overflow(plan.info.stored_entries, r.plan.entries, &plan.info.stored_entries))
            return Status::capacity;
        if (plan.scratch_bytes < r.scratch_bytes) plan.scratch_bytes = r.scratch_bytes;
    }
    plan.info.stored_entries_known = true;
    status = plan_block(plan.info, {{0,plan.info.rows},{0,columns}}, plan.info.stored_entries, &plan.plan);
    if (status == Status::ok) *result = plan;
    return status;
}

Status read_cells(Dataset &dataset, const CollectionRead &plan, Destination dst,
                  void *scratch, size_t scratch_bytes, uint64_t *map, size_t map_entries,
                  MatrixView *result) noexcept {
    if (!result || (plan.count && !plan.runs)) return Status::invalid_argument;
    if (!plan.snapshot.generation || dataset.snapshot().generation != plan.snapshot.generation)
        return Status::stale;
    if (scratch_bytes < plan.scratch_bytes || map_entries < plan.map_entries) return Status::capacity;
    auto status = check_destination(plan.info, plan.plan, dst);
    if (status != Status::ok) return status;
    size_t map_bytes;
    if (__builtin_mul_overflow(plan.map_entries, sizeof(uint64_t), &map_bytes)) return Status::capacity;
    io::detail::Span spans[5];
    if (!io::detail::span(scratch, plan.scratch_bytes, 32, spans) ||
        !io::detail::span(map, map_bytes, alignof(uint64_t), spans+1) ||
        !io::detail::span(dst.buffers.values, plan.plan.value_bytes, sizeof(uint16_t), spans+2) ||
        !io::detail::span(dst.buffers.indices, plan.plan.index_bytes, sizeof(uint32_t), spans+3) ||
        !io::detail::span(dst.buffers.offsets, plan.plan.offset_bytes, sizeof(uint64_t), spans+4))
        return Status::invalid_argument;
    for (unsigned i = 0; i < 2; ++i)
        for (unsigned j = i+1; j < 5; ++j)
            if (io::detail::overlap(spans[i], spans[j])) return Status::invalid_argument;

    auto *values = static_cast<uint16_t *>(dst.buffers.values);
    auto *indices = static_cast<uint32_t *>(dst.buffers.indices);
    auto *offsets = static_cast<uint64_t *>(dst.buffers.offsets);
    uint64_t row = 0, entry = 0;
    Validation validation = Validation::source_verified;
    size_t mapped_source = SIZE_MAX;
    offsets[0] = 0;
    for (size_t i = 0; i < plan.count; ++i) {
        const auto &run = plan.runs[i];
        const auto &r = run.read;
        if (r.cells.count > plan.info.rows-row || r.plan.entries > plan.plan.entries-entry)
            return Status::invalid_argument;
        if (run.remap_features && mapped_source != r.source) {
            Alignment match;
            status = dataset.alignment(r.source, plan.feature_source, false, &match,
                                       map, plan.map_entries, AxisRole::features, plan.snapshot);
            if (status != Status::ok) return status;
            if (match.pairing != Pairing::permuted || match.matched != plan.info.columns) return Status::stale;
            mapped_source = r.source;
        }
        Destination dest{{values ? values+entry : nullptr, indices ? indices+entry : nullptr,
                          offsets+row, r.plan.value_bytes, r.plan.index_bytes, r.plan.offset_bytes}};
        MatrixView block;
        status = dataset.read(r, dest, scratch, plan.scratch_bytes, &block);
        if (status != Status::ok) return status;
        if (block.entries != r.plan.entries || block.block.rows.count != r.cells.count ||
            offsets[row] || offsets[row+r.cells.count] != block.entries) return Status::invalid_data;
        if (run.remap_features) {
            for (uint64_t k = entry; k < entry+block.entries; ++k) {
                if (indices[k] >= plan.map_entries || map[indices[k]] >= plan.info.columns) return Status::invalid_data;
                indices[k] = uint32_t(map[indices[k]]);
            }
        }
        for (uint64_t j = 0; j <= r.cells.count; ++j) offsets[row+j] += entry;
        row += r.cells.count;
        entry += block.entries;
        if (block.validation == Validation::slice_verified) validation = Validation::slice_verified;
    }
    if (row != plan.info.rows || entry != plan.plan.entries) return Status::invalid_argument;
    *result = make_view(plan.info, plan.plan, dst, validation);
    return Status::ok;
}

} // namespace cellerator::io::autoload

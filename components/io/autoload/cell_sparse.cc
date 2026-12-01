#include "cell_sparse.hh"
#include <Cellerator/io/buffers.hh>

namespace cellerator::io::autoload {
namespace {

template<class T>
uint64_t unsigned_index(const void *p, uint64_t i) noexcept {
    return uint64_t(static_cast<const T *>(p)[i]);
}

using ReadIndex = uint64_t (*)(const void *, uint64_t) noexcept;

ReadIndex index_reader(ScalarType type) noexcept {
    switch (type) {
    case ScalarType::i8: return unsigned_index<int8_t>;
    case ScalarType::u8: return unsigned_index<uint8_t>;
    case ScalarType::i16: return unsigned_index<int16_t>;
    case ScalarType::u16: return unsigned_index<uint16_t>;
    case ScalarType::i32: return unsigned_index<int32_t>;
    case ScalarType::u32: return unsigned_index<uint32_t>;
    case ScalarType::i64: return unsigned_index<int64_t>;
    case ScalarType::u64: return unsigned_index<uint64_t>;
    default: return nullptr;
    }
}

Status transpose(const MatrixView &from, const CellSparsePlan &plan, Buffers into) noexcept {
    const uint64_t cells = plan.output.block.rows.count, features = plan.output.block.columns.count;
    const auto index = index_reader(from.index), offset = index_reader(from.offset);
    if (!index || !offset || !from.offsets || (from.entries && (!from.indices || !from.values)) ||
        offset(from.offsets, 0) || offset(from.offsets, features) != from.entries) return Status::invalid_data;
    auto *prefix = static_cast<uint64_t *>(into.offsets);
    auto *columns = static_cast<uint32_t *>(into.indices);
    const auto *values = static_cast<const unsigned char *>(from.values);
    auto *destination = static_cast<unsigned char *>(into.values);
    const size_t width = scalar_bytes(from.value);
    __builtin_memset(prefix, 0, plan.output.offset_bytes);
    for (uint64_t k = 0; k < from.entries; ++k) {
        const uint64_t row = index(from.indices, k);
        if (row >= cells) return Status::invalid_data;
        ++prefix[row + 1];
    }
    for (uint64_t r = 0; r < cells; ++r) prefix[r + 1] += prefix[r];
    uint64_t begin = 0;
    for (uint64_t f = 0; f < features; ++f) {
        const uint64_t end = offset(from.offsets, f + 1);
        if (end < begin || end > from.entries) return Status::invalid_data;
        for (uint64_t k = begin; k < end; ++k) {
            const uint64_t row = index(from.indices, k);
            const uint64_t at = prefix[row]++;
            columns[at] = uint32_t(f);
            __builtin_memcpy(destination + at * width, values + k * width, width);
        }
        begin = end;
    }
    for (uint64_t r = cells; r; --r) prefix[r] = prefix[r - 1];
    prefix[0] = 0;
    return Status::ok;
}

void dense_rows(const MatrixView &from, bool cells_are_rows, const CellSparsePlan &plan,
                Buffers into) noexcept {
    const uint64_t cells = plan.output.block.rows.count, features = plan.output.block.columns.count;
    auto *prefix = static_cast<uint64_t *>(into.offsets);
    auto *columns = static_cast<uint32_t *>(into.indices);
    const auto *values = static_cast<const unsigned char *>(from.values);
    auto *destination = static_cast<unsigned char *>(into.values);
    const size_t width = scalar_bytes(from.value);
    const ptrdiff_t row_stride = cells_are_rows ? from.row_stride_bytes : from.column_stride_bytes;
    const ptrdiff_t column_stride = cells_are_rows ? from.column_stride_bytes : from.row_stride_bytes;
    uint64_t at = 0;
    for (uint64_t r = 0; r < cells; ++r) {
        prefix[r] = at;
        for (uint64_t f = 0; f < features; ++f) {
            columns[at] = uint32_t(f);
            __builtin_memcpy(destination + at * width, values + ptrdiff_t(r) * row_stride +
                             ptrdiff_t(f) * column_stride, width);
            ++at;
        }
    }
    prefix[cells] = at;
}

} // namespace

Status prepare_cell_sparse(Source source, Range cells, CellSparsePlan *out,
                           ReadCounters *counters) noexcept {
    if (!out || !source.prepare) return Status::unsupported;
    auto info = source.info;
    const bool cells_are_rows = info.row_axis.role == AxisRole::cells;
    if (!cells_are_rows && info.column_axis.role != AxisRole::cells) return Status::invalid_argument;
    const Range features{0, cells_are_rows ? info.columns : info.rows};
    const Block block = cells_are_rows ? Block{cells, features} : Block{features, cells};
    CellSparsePlan plan;
    auto st = source.prepare(source.context, block, &plan.input, counters);
    if (st != Status::ok) return st;
    plan.copy = major_axis(info.layout) != (cells_are_rows ? Axis::row : Axis::column);
    if (!cells_are_rows) {
        const auto axis = info.row_axis;
        const uint64_t n = info.rows;
        info.rows = info.columns;
        info.columns = n;
        info.row_axis = info.column_axis;
        info.column_axis = axis;
    }
    info.layout = Layout::csr;
    if (plan.copy) {
        if (features.count > UINT32_MAX) return Status::capacity;
        info.index = ScalarType::u32;
        info.offset = ScalarType::u64;
    }
    plan.info = info;
    st = plan_block(info, {cells, features}, plan.input.entries, &plan.output);
    if (st == Status::ok) *out = plan;
    return st;
}

Status read_cell_sparse(Source source, const CellSparsePlan &plan, Destination input,
                        Buffers normalized, MatrixView *out, ReadCounters *counters) noexcept {
    if (!out || !source.read_into) return Status::unsupported;
    *out = {};
    if (source.info.generation != plan.input.generation) return Status::stale;
    const Destination dst{plan.copy ? normalized : input.buffers};
    auto st = check_destination(plan.info, plan.output, dst);
    if (st != Status::ok) return st;
    if (plan.copy) {
        const auto &b = input.buffers;
        if (input.row_stride_bytes || input.column_stride_bytes || input.backing.base)
            return Status::unsupported;
        detail::Span in[3], output[3];
        if (!detail::span(b.values, plan.input.value_bytes, 1, &in[0]) ||
            !detail::span(b.indices, plan.input.index_bytes, 1, &in[1]) ||
            !detail::span(b.offsets, plan.input.offset_bytes, 1, &in[2]) ||
            !detail::span(normalized.values, plan.output.value_bytes, 1, &output[0]) ||
            !detail::span(normalized.indices, plan.output.index_bytes, 1, &output[1]) ||
            !detail::span(normalized.offsets, plan.output.offset_bytes, 1, &output[2]))
            return Status::invalid_argument;
        for (const auto &a : in)
            for (const auto &b : output)
                if (detail::overlap(a, b)) return Status::invalid_argument;
    }
    MatrixView view;
    st = source.read_into(source.context, plan.input, input, &view, counters);
    if (st != Status::ok) return st;
    if (view.entries != plan.output.entries || view.value != plan.info.value) return Status::invalid_data;
    if (plan.copy) {
        if (view.layout == Layout::dense)
            dense_rows(view, source.info.row_axis.role == AxisRole::cells, plan, normalized);
        else
            st = transpose(view, plan, normalized);
    }
    if (st == Status::ok) *out = make_view(plan.info, plan.output, dst, view.validation);
    return st;
}

} // namespace cellerator::io::autoload

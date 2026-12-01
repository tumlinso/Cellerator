#include "parts.hh"

#include <Cellerator/io/buffers.hh>

namespace cellerator::io::native {
namespace {

using tensor::base::device::SlicedEllLayout;
using tensor::base::device::SlicedEllShape;
using tensor::base::device::SlicedEllView;

uint64_t row_count(const MatrixView &view) noexcept {
    return view.layout == Layout::csc ? view.block.columns.count : view.block.rows.count;
}

uint64_t column_count(const MatrixView &view) noexcept {
    return view.layout == Layout::csc ? view.block.rows.count : view.block.columns.count;
}

uint64_t integer(const void *p, ScalarType type, uint64_t i) noexcept {
    switch (type) {
    case ScalarType::boolean:
    case ScalarType::u8: return static_cast<const uint8_t *>(p)[i];
    case ScalarType::i8: return uint64_t(static_cast<const int8_t *>(p)[i]);
    case ScalarType::u16: return static_cast<const uint16_t *>(p)[i];
    case ScalarType::i16: return uint64_t(static_cast<const int16_t *>(p)[i]);
    case ScalarType::u32: return static_cast<const uint32_t *>(p)[i];
    case ScalarType::i32: return uint64_t(static_cast<const int32_t *>(p)[i]);
    case ScalarType::u64: return static_cast<const uint64_t *>(p)[i];
    case ScalarType::i64: return uint64_t(static_cast<const int64_t *>(p)[i]);
    default: return UINT64_MAX;
    }
}

template<class T>
T load_value(const void *p) noexcept {
    T value;
    __builtin_memcpy(&value, p, sizeof(value));
    return value;
}

double number(const void *p, ScalarType type) noexcept {
    switch (type) {
    case ScalarType::boolean:
    case ScalarType::u8: return load_value<uint8_t>(p);
    case ScalarType::i8: return load_value<int8_t>(p);
    case ScalarType::u16: return load_value<uint16_t>(p);
    case ScalarType::i16: return load_value<int16_t>(p);
    case ScalarType::u32: return load_value<uint32_t>(p);
    case ScalarType::i32: return load_value<int32_t>(p);
    case ScalarType::u64: return double(load_value<uint64_t>(p));
    case ScalarType::i64: return double(load_value<int64_t>(p));
    case ScalarType::f16: return real::load_f16(load_value<uint16_t>(p));
    case ScalarType::f32: return load_value<float>(p);
    case ScalarType::f64: return load_value<double>(p);
    default: return 0;
    }
}

bool fp16(const void *p, ScalarType type, real::f16_t *value) noexcept {
    if (type == ScalarType::f16) {
        __builtin_memcpy(value, p, sizeof(*value));
        return true;
    }
    const double x = number(p, type);
    const auto bits = real::round_f16(x);
    if ((bits & 0x7fffu) == 0x7c00u &&
        (__builtin_bit_cast(uint64_t, x) & 0x7fffffffffffffffull) < 0x7ff0000000000000ull)
        return false;
    *value = __builtin_bit_cast(real::f16_t, bits);
    return true;
}

const unsigned char *dense_address(const MatrixView &view, uint64_t row, uint64_t col) noexcept {
    return static_cast<const unsigned char *>(view.values)
        + ptrdiff_t(row)*view.row_stride_bytes + ptrdiff_t(col)*view.column_stride_bytes;
}

bool store_dense_value(const void *p, ScalarType type) noexcept {
    if (type == ScalarType::f16) return load_value<uint16_t>(p) != 0;
    return __builtin_bit_cast(uint64_t, number(p, type)) != 0;
}

bool add_array(size_t *bytes, uint64_t count, size_t width) noexcept {
    size_t n;
    return count <= SIZE_MAX && !__builtin_mul_overflow(size_t(count), width, &n)
        && !__builtin_add_overflow(*bytes, n, bytes);
}

bool csr_bytes(uint64_t rows, uint64_t entries, size_t *bytes) noexcept {
    *bytes = 0;
    return rows != UINT64_MAX && add_array(bytes, rows+1, 8) &&
        add_array(bytes, entries, 4) && add_array(bytes, entries, 2);
}

bool sell_shape(const PartInfo &info, SlicedEllShape *shape) noexcept {
    if (info.rows.count > UINT32_MAX || info.columns > UINT32_MAX || info.entries > UINT32_MAX
        || !info.slice_rows || info.slice_count != info.rows.count/info.slice_rows +
            (info.rows.count%info.slice_rows != 0)) return false;
    *shape = {unsigned(info.rows.count), unsigned(info.columns), unsigned(info.entries),
        info.slice_count, info.slice_rows, info.slots};
    return true;
}

bool sell_layout(const PartInfo &info, SlicedEllLayout *layout) noexcept {
    SlicedEllShape shape;
    if (!sell_shape(info, &shape) || SlicedEllLayout::prepare(shape, layout) != memory::status::success)
        return false;
    size_t bytes = detail::header_bytes;
    return add_array(&bytes, layout->bytes(), 1) && add_array(&bytes, info.rows.count, 8)
        && add_array(&bytes, info.rows.count+1, 8)
        && bytes == info.bytes;
}

bool expected_size(const PartInfo &info) noexcept {
    if (info.layout == PartLayout::csr) {
        size_t bytes;
        return !info.slice_rows && !info.slice_count && !info.slots &&
            csr_bytes(info.rows.count, info.entries, &bytes) &&
            info.bytes >= detail::header_bytes && bytes == info.bytes-detail::header_bytes;
    }
    SlicedEllLayout layout;
    return info.layout == PartLayout::sliced_ell && sell_layout(info, &layout);
}

bool direct_sell(const MatrixView &view) noexcept {
    return view.layout != Layout::dense && view.value == ScalarType::f16 &&
        view.index == ScalarType::u32 && view.offset == ScalarType::u64;
}

uint64_t row_length(const MatrixView &view, uint64_t row, uint64_t previous, uint64_t *end) noexcept {
    if (view.layout == Layout::dense) {
        uint64_t count = 0;
        for (uint64_t col = 0; col < column_count(view); ++col)
            count += store_dense_value(dense_address(view, row, col), view.value);
        *end = previous+count;
        return count;
    }
    *end = integer(view.offsets, view.offset, row+1);
    return *end < previous || *end > view.entries ? UINT64_MAX : *end-previous;
}

Status dimensions(const MatrixView &view) noexcept {
    if ((view.layout != Layout::dense && view.layout != Layout::csr && view.layout != Layout::csc)
        || !scalar_bytes(view.value)) return Status::unsupported;
    if (row_count(view) > UINT32_MAX || column_count(view) > UINT32_MAX) return Status::capacity;
    if (view.layout == Layout::dense) {
        if (row_count(view) && column_count(view) && !view.values) return Status::invalid_argument;
        ptrdiff_t r, c, combined;
        if ((row_count(view) && __builtin_mul_overflow(ptrdiff_t(row_count(view)-1), view.row_stride_bytes, &r)) ||
            (column_count(view) && __builtin_mul_overflow(ptrdiff_t(column_count(view)-1), view.column_stride_bytes, &c)) ||
            (row_count(view) && column_count(view) && __builtin_add_overflow(r, c, &combined))) return Status::capacity;
        return Status::ok;
    }
    if (!io::detail::index_limit(view.index) || !io::detail::index_limit(view.offset))
        return Status::invalid_argument;
    io::detail::Span offsets, indices, values;
    size_t offsets_size, indices_size, values_size;
    const auto offset_width = scalar_bytes(view.offset), index_width = scalar_bytes(view.index),
        value_width = scalar_bytes(view.value);
    if (!io::detail::bytes_for(row_count(view)+1, offset_width, &offsets_size) ||
        !io::detail::bytes_for(view.entries, index_width, &indices_size) ||
        !io::detail::bytes_for(view.entries, value_width, &values_size)) return Status::capacity;
    if (!io::detail::span(view.offsets, offsets_size, offset_width, &offsets) ||
        !io::detail::span(view.indices, indices_size, index_width, &indices) ||
        !io::detail::span(view.values, values_size, value_width, &values) ||
        integer(view.offsets, view.offset, 0) != 0) return Status::invalid_argument;
    return Status::ok;
}

struct CsrArrays {
    uint64_t *offsets;
    uint32_t *indices;
    real::f16_t *values;
};

CsrArrays bind_csr(void *data, uint64_t rows, uint64_t entries) noexcept {
    auto *offsets = static_cast<uint64_t *>(data);
    auto *indices = reinterpret_cast<uint32_t *>(offsets+rows+1);
    return {offsets, indices, reinterpret_cast<real::f16_t *>(indices+entries)};
}

struct Row {
    const uint32_t *indices = nullptr;
    const real::f16_t *values = nullptr;
    size_t entries = 0;
};

struct PartRows {
    CsrArrays csr{};
    SlicedEllView sell{};
    const uint32_t *inverse = nullptr;
    const uint64_t *prefix = nullptr;
};

bool open_rows(const PartInfo &info, const void *payload, size_t bytes, PartRows *out) noexcept {
    if (!payload || uintptr_t(payload)%part_alignment || bytes < info.bytes || !expected_size(info))
        return false;
    PartInfo on_disk;
    if (!detail::decode_header(payload, &on_disk) || !detail::same_part(info, on_disk)) return false;
    auto *data = const_cast<unsigned char *>(static_cast<const unsigned char *>(payload))+detail::header_bytes;
    if (info.layout == PartLayout::csr) {
        out->csr = bind_csr(data, info.rows.count, info.entries);
        out->prefix = out->csr.offsets;
        return true;
    }
    SlicedEllLayout layout;
    if (!sell_layout(info, &layout) ||
        layout.bind(data, layout.bytes(), &out->sell) != memory::status::success) return false;
    out->inverse = reinterpret_cast<const uint32_t *>(data+layout.bytes())+info.rows.count;
    out->prefix = reinterpret_cast<const uint64_t *>(out->inverse+info.rows.count);
    return true;
}

bool get_row(const PartInfo &info, const PartRows &part, uint64_t logical, Row *out) noexcept {
    if (logical >= info.rows.count) return false;
    if (info.layout == PartLayout::csr) {
        const auto first = part.csr.offsets[logical], end = part.csr.offsets[logical+1];
        if (end < first || end > info.entries) return false;
        *out = {part.csr.indices+first, part.csr.values+first, size_t(end-first)};
        return true;
    }
    const size_t physical = part.inverse[logical];
    if (physical >= info.rows.count) return false;
    const auto slice = physical/info.slice_rows;
    const auto width = part.sell.slice_widths[slice];
    const uint64_t first = uint64_t(part.sell.slice_slot_offsets[slice]) + (physical%info.slice_rows)*uint64_t(width);
    if (first > info.slots || width > info.slots-first) return false;
    const auto start = part.prefix[logical], end = part.prefix[logical+1];
    if (end < start || end > info.entries || end-start > width) return false;
    if (!width) { *out = {}; return true; }
    const auto *indices = part.sell.col_idx+first;
    const size_t entries = size_t(end-start);
    *out = {indices, part.sell.val+first, entries};
    return true;
}

MatrixInfo input_info(const PartInfo &info) noexcept {
    return {info.rows.count, info.columns, info.source_generation,
        {info.row_axis, AxisRole::cells}, {info.column_axis, AxisRole::features},
        Layout::csr, ScalarType::f16, ScalarType::u32, ScalarType::u64};
}

} // namespace

Status pack_requirements(const MatrixView &view, PartLayout kind, layout::SlicedEllPackOptions options,
                         PackRequirements *out) noexcept {
    if (!out || (kind != PartLayout::csr && kind != PartLayout::sliced_ell)) return Status::invalid_argument;
    auto status = dimensions(view);
    if (status != Status::ok) return status;
    const uint64_t rows = row_count(view), cols = column_count(view);
    const unsigned height = options.slice_rows;
    if (kind == PartLayout::sliced_ell && (!height || (options.reorder_rows && !options.sort_window)))
        return Status::invalid_argument;

    uint64_t entries = 0, slots = 0, longest = 0, slice_max = 0;
    for (uint64_t row = 0; row < rows; ++row) {
        uint64_t end;
        const uint64_t n = row_length(view, row, entries, &end);
        if (n == UINT64_MAX || n > UINT32_MAX) return Status::invalid_data;
        entries = end;
        if (kind != PartLayout::sliced_ell) continue;
        if (n > slice_max) slice_max = n;
        if (n > longest) longest = n;
        if ((row+1)%height == 0 || row+1 == rows) {
            const uint64_t tail = (row+1)%height;
            // Pad the final slice's row count for a safe sorting bound.
            slots += (tail && !options.reorder_rows ? tail : height)*slice_max;
            slice_max = 0;
        }
    }
    if (view.layout != Layout::dense && entries != view.entries) return Status::invalid_data;
    size_t compact_bytes;
    if (!csr_bytes(rows, entries, &compact_bytes)) return Status::capacity;
    PackRequirements result{0, detail::header_bytes};
    if (kind == PartLayout::csr) {
        if (!add_array(&result.payload_bytes, compact_bytes, 1)) return Status::capacity;
    } else {
        if (entries > UINT32_MAX || (!cols && entries)) return Status::capacity;
        if (options.reorder_rows && options.sort_window%height) {
            // A sort window may cross slice boundaries. Bound every slice by
            // the maximum row length for uncommon non-aligned windows.
            slots = rows*longest;
        }
        // Both slot offsets and the pinned part's slot count are bounded.
        if (slots > UINT32_MAX) return Status::capacity;
        const unsigned slices = unsigned(rows/height+(rows%height != 0));
        SlicedEllLayout layout;
        if (SlicedEllLayout::prepare({unsigned(rows), unsigned(cols), unsigned(entries), slices,
                height, size_t(slots)}, &layout) != memory::status::success ||
            !add_array(&result.payload_bytes, layout.bytes(), 1) ||
            !add_array(&result.payload_bytes, rows, 8) ||
            !add_array(&result.payload_bytes, rows+1, 8)) return Status::capacity;
        if (!add_array(&result.workspace_bytes, rows, 8+2*sizeof(layout::SlicedEllRow)) ||
            !add_array(&result.workspace_bytes, slices, sizeof(layout::SlicedEllSlice)) ||
            (!direct_sell(view) && (!add_array(&result.workspace_bytes, 1, 7) ||
                !add_array(&result.workspace_bytes, compact_bytes, 1)))) return Status::capacity;
    }
    *out = result;
    return Status::ok;
}

Status pack(const MatrixView &view, PartInfo *out, layout::SlicedEllPackOptions options,
            void *workspace, size_t temporary, void *payload, size_t capacity) noexcept {
    if (!out || !out->source_generation || out->rows.count != row_count(view)
        || out->rows.first > UINT64_MAX-out->rows.count || out->columns != column_count(view) ||
        (view.value != ScalarType::f16 && !options.allow_fp16_conversion)) return Status::invalid_argument;
    PackRequirements needed;
    auto status = pack_requirements(view, out->layout, options, &needed);
    if (status != Status::ok) return status;
    if (capacity < needed.payload_bytes || temporary < needed.workspace_bytes) return Status::capacity;
    if (!payload || uintptr_t(payload)%part_alignment ||
        (needed.workspace_bytes && (!workspace || uintptr_t(workspace)%part_alignment)))
        return Status::invalid_argument;
    io::detail::Span data, scratch;
    if (!io::detail::span(payload, needed.payload_bytes, part_alignment, &data) ||
        !io::detail::span(workspace, needed.workspace_bytes, part_alignment, &scratch) ||
        io::detail::overlap(data, scratch)) return Status::invalid_argument;

    auto info = *out;
    info.validation = view.validation;
    info.slice_count = info.slice_rows = 0;
    info.slots = 0;
    const uint64_t rows = info.rows.count, cols = info.columns;
    const bool sell = info.layout == PartLayout::sliced_ell;
    const bool direct = sell && direct_sell(view);
    const unsigned slices = sell ? unsigned(rows/options.slice_rows+(rows%options.slice_rows != 0)) : 0;
    const auto value_width = scalar_bytes(view.value);
    const bool dense = view.layout == Layout::dense;
    const auto *values = static_cast<const unsigned char *>(view.values);
    auto *data_bytes = static_cast<unsigned char *>(payload)+detail::header_bytes;
    auto *lengths = static_cast<unsigned *>(workspace);
    auto *order = sell && lengths ? lengths+rows : nullptr;
    auto *logical = order ? reinterpret_cast<layout::SlicedEllRow *>(order+rows) : nullptr;
    auto *physical = logical ? logical+rows : nullptr;
    auto *slice_storage = physical ? reinterpret_cast<layout::SlicedEllSlice *>(physical+rows) : nullptr;
    const auto csr_addr = sell && !direct ? (uintptr_t(slice_storage+slices)+7u)&~uintptr_t(7) : uintptr_t(data_bytes);
    auto *csr_data = reinterpret_cast<void *>(csr_addr);

    uint64_t entries = 0;
    for (uint64_t row = 0; row < rows; ++row) {
        uint64_t end;
        const auto length = row_length(view, row, entries, &end);
        if (length == UINT64_MAX) return Status::invalid_data;
        if (!direct) static_cast<uint64_t *>(csr_data)[row] = entries;
        if (sell) {
            lengths[row] = unsigned(length);
            logical[row] = {row, info.rows.first+row};
        }
        entries = end;
    }
    CsrArrays csr{};
    if (!direct) {
        csr = bind_csr(csr_data, rows, entries);
        csr.offsets[rows] = entries;
    }
    info.entries = entries;
    for (uint64_t row = 0; !direct && row < rows; ++row) {
        if (dense) {
            size_t at = size_t(csr.offsets[row]);
            for (uint64_t col = 0; col < cols; ++col) {
                const auto *p = dense_address(view, row, col);
                if (!store_dense_value(p, view.value)) continue;
                csr.indices[at] = unsigned(col);
                if (!fp16(p, view.value, csr.values+at)) return Status::capacity;
                ++at;
            }
        } else {
            for (uint64_t at = csr.offsets[row]; at < csr.offsets[row+1]; ++at) {
                const auto col = integer(view.indices, view.index, at);
                if (col >= cols) return Status::invalid_data;
                csr.indices[at] = unsigned(col);
                if (!fp16(values+at*value_width, view.value, csr.values+at)) return Status::capacity;
            }
        }
    }
    if (sell) {
        layout::SlicedEllPackPlan plan;
        if (layout::plan_sliced_ell(lengths, size_t(rows), size_t(cols), options, order, size_t(rows),
                slice_storage, slices, &plan) != memory::status::success) return Status::capacity;
        const auto *offsets = direct ? static_cast<const uint64_t *>(view.offsets) : csr.offsets;
        const auto *indices = direct ? static_cast<const uint32_t *>(view.indices) : csr.indices;
        const auto *values = direct ? static_cast<const real::f16_t *>(view.values) : csr.values;
        tensor::base::CompressedView<uint32_t, const real::f16_t, uint64_t> input{
            {rows, cols, entries, tensor::base::CompressedAxis::row, offsets, indices}, values};
        if (layout::pack_sliced_ell(plan, input, logical, data_bytes, plan.layout.bytes(), physical, size_t(rows))
                != memory::status::success) return Status::invalid_data;
        auto *map = reinterpret_cast<uint32_t *>(data_bytes+plan.layout.bytes());
        for (uint64_t p = 0; p < rows; ++p) {
            map[p] = unsigned(physical[p].logical_position);
            map[rows+map[p]] = unsigned(p);
        }
        auto *prefix = reinterpret_cast<uint64_t *>(map+2*rows);
        __builtin_memcpy(prefix, offsets, size_t(rows+1)*8);
        info.slice_rows = options.slice_rows;
        info.slice_count = slices;
        info.slots = plan.shape.slots;
        info.bytes = detail::header_bytes+plan.layout.bytes()+size_t(2*rows+1)*8;
    } else {
        size_t bytes;
        if (!csr_bytes(rows, entries, &bytes)) return Status::capacity;
        info.bytes = detail::header_bytes+bytes;
    }
    if (!detail::encode_header(info, payload)) return Status::invalid_data;
    *out = info;
    return Status::ok;
}

Status bind_sell(const PartInfo &info, void *payload, size_t bytes,
                 SlicedEllView *out, const uint32_t **map) noexcept {
    if (!out || info.layout != PartLayout::sliced_ell) return Status::invalid_argument;
    PartRows part;
    if (!open_rows(info, payload, bytes, &part)) return Status::invalid_data;
    *out = part.sell;
    if (map) *map = part.inverse-info.rows.count;
    return Status::ok;
}

Status read_rows_requirements(const PartInfo &info, const void *payload, size_t bytes,
                              Range range, ReadPlan *out) noexcept {
    if (!out || range.first < info.rows.first ||
        !range_fits({range.first-info.rows.first, range.count}, info.rows.count))
        return Status::invalid_argument;
    PartRows part;
    if (!open_rows(info, payload, bytes, &part)) return Status::invalid_data;
    const auto first = range.first-info.rows.first;
    const auto begin = part.prefix[first], end = part.prefix[first+range.count];
    if (end < begin || end > info.entries) return Status::invalid_data;
    auto status = plan_block(input_info(info), {{first, range.count}, {0,info.columns}}, end-begin, out);
    if (status == Status::ok) out->block.rows = range;
    return status;
}

Status read_rows(const PartInfo &info, const void *payload, size_t bytes, Range range,
                 Buffers buffers, MatrixView *out) noexcept {
    if (!out) return Status::invalid_argument;
    ReadPlan plan;
    auto status = read_rows_requirements(info, payload, bytes, range, &plan);
    if (status != Status::ok) return status;
    const auto first = range.first-info.rows.first;
    plan.block.rows.first = first;
    const auto layout = input_info(info);
    status = check_destination(layout, plan, {buffers});
    if (status != Status::ok) return status;
    io::detail::Span packed, values, indices, offsets;
    if (!io::detail::span(payload, info.bytes, part_alignment, &packed) ||
        !io::detail::span(buffers.values, plan.value_bytes, 2, &values) ||
        !io::detail::span(buffers.indices, plan.index_bytes, 4, &indices) ||
        !io::detail::span(buffers.offsets, plan.offset_bytes, 8, &offsets) ||
        io::detail::overlap(packed, values) || io::detail::overlap(packed, indices) ||
        io::detail::overlap(packed, offsets)) return Status::invalid_argument;
    PartRows part;
    if (!open_rows(info, payload, bytes, &part)) return Status::invalid_data;
    auto *pp = static_cast<uint64_t *>(buffers.offsets);
    auto *jj = static_cast<uint32_t *>(buffers.indices);
    auto *xx = static_cast<real::f16_t *>(buffers.values);
    size_t entries = 0;
    pp[0] = 0;
    for (uint64_t i = 0; i < range.count; ++i) {
        Row row;
        if (!get_row(info, part, first+i, &row)) return Status::invalid_data;
        if (row.entries) {
            __builtin_memcpy(jj+entries, row.indices, row.entries*sizeof(*jj));
            __builtin_memcpy(xx+entries, row.values, row.entries*sizeof(*xx));
        }
        entries += row.entries;
        pp[i+1] = entries;
    }
    plan.block.rows = range;
    *out = make_view(layout, plan, {buffers}, info.validation);
    return Status::ok;
}

bool detail::payload_valid(const PartInfo &info, const void *data, size_t bytes) noexcept {
    PartRows part;
    if (!open_rows(info, data, bytes, &part)) return false;
    if (part.prefix[0] || part.prefix[info.rows.count] != info.entries) return false;
    if (info.layout == PartLayout::sliced_ell) {
        const auto *map = part.inverse-info.rows.count;
        uint64_t slots = 0;
        for (unsigned s = 0; s < info.slice_count; ++s) {
            const uint64_t first = uint64_t(s)*info.slice_rows;
            const auto remain = info.rows.count-first;
            if (part.sell.slice_slot_offsets[s] != slots || part.sell.slice_row_offsets[s] != first) return false;
            slots += (remain < info.slice_rows ? remain : info.slice_rows)*part.sell.slice_widths[s];
            if (slots > info.slots) return false;
        }
        if (slots != info.slots || part.sell.slice_row_offsets[info.slice_count] != info.rows.count)
            return false;
        for (uint64_t i = 0; i < info.rows.count; ++i)
            if (map[i] >= info.rows.count || part.inverse[map[i]] != i) return false;
    }
    uint64_t entries = 0;
    for (uint64_t i = 0; i < info.rows.count; ++i) {
        Row row;
        if (!get_row(info, part, i, &row)) return false;
        for (size_t j = 0; j < row.entries; ++j)
            if (row.indices[j] >= info.columns) return false;
        if (info.layout == PartLayout::sliced_ell) {
            const auto width = part.sell.slice_widths[part.inverse[i]/info.slice_rows];
            for (size_t j = row.entries; j < width; ++j)
                if (row.indices[j] != tensor::base::sliced_ell_invalid_col ||
                    __builtin_bit_cast(uint16_t, row.values[j]) != 0) return false;
        }
        if (__builtin_add_overflow(entries, row.entries, &entries)) return false;
    }
    return entries == info.entries;
}

bool detail::prefix_offset(const PartInfo &info, size_t *out) noexcept {
    if (!expected_size(info)) return false;
    *out = info.layout == PartLayout::csr ? header_bytes : info.bytes-size_t(info.rows.count+1)*8;
    return true;
}

} // namespace cellerator::io::native

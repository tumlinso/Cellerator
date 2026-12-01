#include "parts.hh"

#include <Cellerator/io/buffers.hh>

namespace cellerator::io::native {
namespace {

using tensor::base::device::SlicedEllLayout;
using tensor::base::device::SlicedEllShape;
using tensor::base::device::SlicedEllView;
using tensor::base::device::SlicedEllArrays;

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

bool fp16(const void *p, ScalarType type, void *value) noexcept {
    const double x = number(p, type);
    const auto bits = real::round_f16(x);
    if ((bits & 0x7fffu) == 0x7c00u &&
        (__builtin_bit_cast(uint64_t, x) & 0x7fffffffffffffffull) < 0x7ff0000000000000ull)
        return false;
    __builtin_memcpy(value, &bits, sizeof(bits));
    return true;
}

const unsigned char *dense_address(const MatrixView &view, uint64_t row, uint64_t col) noexcept {
    return static_cast<const unsigned char *>(view.values)
        + ptrdiff_t(row)*view.row_stride_bytes + ptrdiff_t(col)*view.column_stride_bytes;
}

bool store_dense_value(const void *p, ScalarType type) noexcept {
    const size_t width = scalar_bytes(type);
    return width == 1 ? load_value<uint8_t>(p) != 0 : width == 2 ? load_value<uint16_t>(p) != 0 :
        width == 4 ? load_value<uint32_t>(p) != 0 : load_value<uint64_t>(p) != 0;
}

bool add_array(size_t *bytes, uint64_t count, size_t width) noexcept {
    size_t n;
    return count <= SIZE_MAX && !__builtin_mul_overflow(size_t(count), width, &n)
        && !__builtin_add_overflow(*bytes, n, bytes);
}

using detail::row_prefix;

bool csr_bytes(uint64_t rows, uint64_t entries, size_t *bytes, size_t value_width, bool columns = false,
               bool offsets = false) noexcept {
    detail::CsrSections layout;
    if (!detail::csr_sections(rows,entries,value_width,columns,offsets,&layout)) return false;
    *bytes = layout.end;
    return true;
}

bool prepare_sell(SlicedEllShape shape, bool compact, SlicedEllLayout *layout) noexcept {
    return (compact ? SlicedEllLayout::prepare_columns<uint16_t>(shape, layout)
                    : SlicedEllLayout::prepare(shape, layout)) == memory::status::success;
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
    if (info.value != ScalarType::f16 || !sell_shape(info, &shape) || !prepare_sell(shape, info.compact_columns, layout))
        return false;
    size_t bytes = detail::header_bytes, prefix;
    return detail::prefix_bytes(info.rows.count, info.entries, info.compact_row_offsets, &prefix)
        && add_array(&bytes, layout->bytes(), 1)
        && add_array(&bytes, info.rows.count, 2*detail::row_map_width(info.compact_row_maps, info.row_window))
        && add_array(&bytes, prefix, 1)
        && bytes == info.bytes;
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

template<class T>
void sparse_column_bounds(const void *p, uint64_t n, uint64_t *first, uint64_t *last) noexcept {
    const auto *indices = static_cast<const T *>(p);
    uint64_t lo = UINT64_MAX, hi = 0;
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t j = uint64_t(indices[i]);
        lo = j < lo ? j : lo; hi = j > hi ? j : hi;
    }
    *first = lo; *last = hi;
}

Status column_bounds(const MatrixView &view, uint32_t *base, uint32_t *span) noexcept {
    const auto cols = column_count(view);
    uint64_t lo = UINT64_MAX, hi = 0;
    if (view.layout == Layout::dense) {
        for (uint64_t row = 0; row < row_count(view); ++row) {
            for (uint64_t col = 0; col < cols; ++col) {
                if (!store_dense_value(dense_address(view, row, col), view.value)) continue;
                lo = col < lo ? col : lo; hi = col > hi ? col : hi;
            }
        }
    } else {
        const auto *p = view.indices;
        const auto n = view.entries;
        switch (view.index) {
        case ScalarType::boolean:
        case ScalarType::u8: sparse_column_bounds<uint8_t>(p,n,&lo,&hi); break;
        case ScalarType::i8: sparse_column_bounds<int8_t>(p,n,&lo,&hi); break;
        case ScalarType::u16: sparse_column_bounds<uint16_t>(p,n,&lo,&hi); break;
        case ScalarType::i16: sparse_column_bounds<int16_t>(p,n,&lo,&hi); break;
        case ScalarType::u32: sparse_column_bounds<uint32_t>(p,n,&lo,&hi); break;
        case ScalarType::i32: sparse_column_bounds<int32_t>(p,n,&lo,&hi); break;
        case ScalarType::u64: sparse_column_bounds<uint64_t>(p,n,&lo,&hi); break;
        case ScalarType::i64: sparse_column_bounds<int64_t>(p,n,&lo,&hi); break;
        default: return Status::invalid_argument;
        }
    }
    // A nonempty sparse view can carry UINT64_MAX, which also leaves lo at its
    // initial value. Reject out-of-range indices before treating it as empty.
    if ((view.layout != Layout::dense && view.entries && hi >= cols) ||
        (lo != UINT64_MAX && hi >= cols)) return Status::invalid_data;
    *base = lo == UINT64_MAX ? 0 : uint32_t(lo);
    *span = lo == UINT64_MAX ? 0 : uint32_t(hi-lo);
    return Status::ok;
}

struct CsrArrays {
    void *indices;
    unsigned char *values;
};

CsrArrays bind_csr(unsigned char *data, const detail::CsrSections &layout) noexcept {
    return {data+layout.columns,data+layout.values};
}

void store_prefix(const PartInfo &info, unsigned char *p, uint64_t row, uint64_t value) noexcept {
    if (!info.compact_row_offsets) { __builtin_memcpy(p+row*8, &value, 8); return; }
    if (!row || row == info.rows.count) return;
    const uint64_t g = row/detail::row_offset_group_size, i = row%detail::row_offset_group_size;
    const size_t width = detail::anchor_width(info.entries);
    p += detail::prefix_group(g, width);
    if (!i) { __builtin_memcpy(p, &value, width); return; }
    const uint64_t base = !g ? 0 : width == 4 ? load_value<uint32_t>(p) : load_value<uint64_t>(p);
    const uint16_t delta = uint16_t(value-base);
    __builtin_memcpy(p+(g ? width : 0)+(i-1)*2, &delta, 2);
}

uint64_t mapped_row(const PartInfo &info, const unsigned char *map, uint64_t row) noexcept {
    if (!info.compact_row_maps) return load_value<uint32_t>(map+row*4);
    const uint64_t window = info.row_window;
    if (!window) return row;
    const uint64_t local = window <= 256 ? map[row] : load_value<uint16_t>(map+row*2);
    return local >= window ? UINT64_MAX : row < window ? local : row-row%window+local;
}

void store_map(const PartInfo &info, unsigned char *map, uint64_t from, uint64_t to) noexcept {
    const size_t width = detail::row_map_width(info.compact_row_maps, info.row_window);
    if (!width) return;
    const uint32_t value = uint32_t(info.compact_row_maps && to >= info.row_window ? to%info.row_window : to);
    __builtin_memcpy(map+from*width, &value, width);
}

struct Row {
    const void *indices = nullptr;
    const unsigned char *values = nullptr;
    size_t entries = 0;
};

struct PartRows {
    CsrArrays csr{};
    const unsigned *slice_row_offsets = nullptr, *slice_widths = nullptr, *slice_slot_offsets = nullptr;
    const void *sell_indices = nullptr;
    const real::f16_t *sell_values = nullptr;
    const unsigned char *map = nullptr, *inverse = nullptr, *prefix = nullptr;
};

template<class Column>
bool open_sell(const SlicedEllLayout &layout, void *data, PartRows *out) noexcept {
    SlicedEllArrays<Column> arrays;
    if (layout.bind_columns(data, layout.bytes(), &arrays) != memory::status::success) return false;
    out->slice_row_offsets = arrays.slice_row_offsets;
    out->slice_widths = arrays.slice_widths;
    out->slice_slot_offsets = arrays.slice_slot_offsets;
    out->sell_indices = arrays.col_idx;
    out->sell_values = arrays.val;
    return true;
}

template<bool verified = false>
bool open_rows(const PartInfo &info, const void *payload, size_t bytes, PartRows *out) noexcept {
    if (!payload || uintptr_t(payload)%part_alignment || bytes < info.bytes || info.bytes < detail::header_bytes)
        return false;
    if constexpr (!verified) {
        PartInfo on_disk;
        if (!detail::decode_header(payload, &on_disk) || !detail::same_part(info, on_disk)) return false;
    }
    auto *data = const_cast<unsigned char *>(static_cast<const unsigned char *>(payload))+detail::header_bytes;
    if (info.layout == PartLayout::csr) {
        detail::CsrSections layout;
        if (!detail::csr_sections(info,&layout)) return false;
        out->csr = bind_csr(data,layout);
        out->prefix = data;
        return true;
    }
    SlicedEllLayout layout;
    if (!sell_layout(info, &layout) || !(info.compact_columns ? open_sell<uint16_t>(layout, data, out)
                                                           : open_sell<uint32_t>(layout, data, out))) return false;
    const auto map_bytes = info.rows.count*detail::row_map_width(info.compact_row_maps, info.row_window);
    out->map = data+layout.bytes();
    out->inverse = out->map+map_bytes;
    out->prefix = out->inverse+map_bytes;
    return true;
}

bool get_row(const PartInfo &info, const PartRows &part, uint64_t logical, Row *out) noexcept {
    if (logical >= info.rows.count) return false;
    const size_t index_width = info.compact_columns ? 2 : 4;
    if (info.layout == PartLayout::csr) {
        const auto first = row_prefix(info, part.prefix, logical), end = row_prefix(info, part.prefix, logical+1);
        if (end < first || end > info.entries) return false;
        const auto *indices = static_cast<const unsigned char *>(part.csr.indices)+first*index_width;
        *out = {indices, part.csr.values+first*scalar_bytes(info.value), size_t(end-first)};
        return true;
    }
    const auto physical = mapped_row(info, part.inverse, logical);
    if (physical >= info.rows.count) return false;
    const auto slice = physical/info.slice_rows;
    const auto width = part.slice_widths[slice];
    const uint64_t first = uint64_t(part.slice_slot_offsets[slice]) + (physical%info.slice_rows)*uint64_t(width);
    if (first > info.slots || width > info.slots-first) return false;
    const auto start = row_prefix(info, part.prefix, logical), end = row_prefix(info, part.prefix, logical+1);
    if (end < start || end > info.entries || end-start > width) return false;
    if (!width) { *out = {}; return true; }
    const auto *indices = static_cast<const unsigned char *>(part.sell_indices)+first*index_width;
    const size_t entries = size_t(end-start);
    *out = {indices, reinterpret_cast<const unsigned char *>(part.sell_values+first), entries};
    return true;
}

MatrixInfo input_info(const PartInfo &info) noexcept {
    return {info.rows.count, info.columns, info.source_generation,
        {info.row_axis, AxisRole::cells}, {info.column_axis, AxisRole::features},
        Layout::csr, info.value, ScalarType::u32, ScalarType::u64};
}

} // namespace

Status measure_columns(const MatrixView &view, uint32_t *base, uint32_t *span) noexcept {
    if (!base || !span) return Status::invalid_argument;
    const auto status = dimensions(view);
    return status == Status::ok ? column_bounds(view, base, span) : status;
}

Status pack_requirements(const MatrixView &view, PartLayout kind, layout::SlicedEllPackOptions options,
                         PackRequirements *out, IndexPacking encoding, RowPacking row_packing) noexcept {
    if (!out || (kind != PartLayout::csr && kind != PartLayout::sliced_ell) ||
        (encoding != IndexPacking::u32 && encoding != IndexPacking::automatic)) return Status::invalid_argument;
    auto status = dimensions(view);
    if (status != Status::ok) return status;
    const auto value = options.allow_fp16_conversion ? ScalarType::f16 : view.value;
    if (kind == PartLayout::sliced_ell && value != ScalarType::f16) return Status::unsupported;
    const uint64_t rows = row_count(view), cols = column_count(view);
    const unsigned height = options.slice_rows;
    if (kind == PartLayout::sliced_ell && (!height || (options.reorder_rows && !options.sort_window)))
        return Status::invalid_argument;

    bool compact_offsets = row_packing.compact_row_offsets;
    uint64_t entries = 0, slots = 0, longest = 0, slice_max = 0, anchor = 0;
    for (uint64_t row = 0; row < rows; ++row) {
        if (compact_offsets) {
            if (row%detail::row_offset_group_size == 0) anchor = entries;
            else compact_offsets = entries-anchor <= UINT16_MAX;
        }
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
    PackRequirements result{0, detail::header_bytes};
    result.entries = entries;
    result.compact_row_offsets = compact_offsets;
    if (kind == PartLayout::sliced_ell && row_packing.compact_row_maps) {
        const uint64_t window = !options.reorder_rows ? 0 : options.sort_window < rows ? options.sort_window : rows;
        result.compact_row_maps = window <= 65536;
        result.row_window = result.compact_row_maps && window > 1 ? uint32_t(window) : 0;
    }
    if (encoding == IndexPacking::automatic) {
        uint32_t span;
        status = column_bounds(view, &result.column_base, &span);
        if (status != Status::ok) return status;
        result.compact_columns = span <= UINT16_MAX-unsigned(kind == PartLayout::sliced_ell);
        if (!result.compact_columns) result.column_base = 0;
    }
    size_t compact_bytes;
    if (!csr_bytes(rows, entries, &compact_bytes, scalar_bytes(value), kind == PartLayout::csr && result.compact_columns,
                   kind == PartLayout::csr && result.compact_row_offsets))
        return Status::capacity;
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
        size_t prefix;
        if (!prepare_sell({unsigned(rows), unsigned(cols), unsigned(entries), slices,
                height, size_t(slots)}, result.compact_columns, &layout) ||
            !detail::prefix_bytes(rows, entries, result.compact_row_offsets, &prefix) ||
            !add_array(&result.payload_bytes, layout.bytes(), 1) ||
            !add_array(&result.payload_bytes, rows, 2*detail::row_map_width(result.compact_row_maps, result.row_window)) ||
            !add_array(&result.payload_bytes, prefix, 1)) return Status::capacity;
        if (!add_array(&result.workspace_bytes, rows, 8+2*sizeof(layout::SlicedEllRow)) ||
            !add_array(&result.workspace_bytes, slices, sizeof(layout::SlicedEllSlice)) ||
            (!direct_sell(view) && (!add_array(&result.workspace_bytes, 1, 7) ||
                !add_array(&result.workspace_bytes, compact_bytes, 1)))) return Status::capacity;
    }
    *out = result;
    return Status::ok;
}

Status pack(const MatrixView &view, PartInfo *out, layout::SlicedEllPackOptions options,
            void *workspace, size_t temporary, void *payload, size_t capacity, IndexPacking encoding,
            RowPacking row_packing) noexcept {
    if (!out || !out->source_generation || out->rows.count != row_count(view)
        || out->rows.first > UINT64_MAX-out->rows.count || out->columns != column_count(view))
        return Status::invalid_argument;
    PackRequirements needed;
    auto status = pack_requirements(view, out->layout, options, &needed, encoding, row_packing);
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
    info.column_base = needed.column_base;
    info.compact_columns = needed.compact_columns;
    info.row_window = needed.row_window;
    info.compact_row_maps = needed.compact_row_maps;
    info.compact_row_offsets = needed.compact_row_offsets;
    info.entries = needed.entries;
    info.value = options.allow_fp16_conversion ? ScalarType::f16 : view.value;
    const uint64_t rows = info.rows.count, cols = info.columns;
    const bool sell = info.layout == PartLayout::sliced_ell;
    const bool direct = sell && direct_sell(view);
    const unsigned slices = sell ? unsigned(rows/options.slice_rows+(rows%options.slice_rows != 0)) : 0;
    const size_t input_width = scalar_bytes(view.value), value_width = scalar_bytes(info.value);
    const bool dense = view.layout == Layout::dense;
    const auto *values = static_cast<const unsigned char *>(view.values);
    auto *data_bytes = static_cast<unsigned char *>(payload)+detail::header_bytes;
    auto *lengths = static_cast<unsigned *>(workspace);
    auto *order = sell && lengths ? lengths+rows : nullptr;
    auto *logical = order ? reinterpret_cast<layout::SlicedEllRow *>(order+rows) : nullptr;
    auto *physical = logical ? logical+rows : nullptr;
    auto *slice_storage = physical ? reinterpret_cast<layout::SlicedEllSlice *>(physical+rows) : nullptr;
    const auto csr_addr = sell && !direct ? (uintptr_t(slice_storage+slices)+7u)&~uintptr_t(7) : uintptr_t(data_bytes);
    auto *csr_data = reinterpret_cast<unsigned char *>(csr_addr);
    auto csr_info = info;
    csr_info.compact_columns &= !sell;
    csr_info.compact_row_offsets &= !sell;

    uint64_t entries = 0;
    for (uint64_t row = 0; row < rows; ++row) {
        uint64_t end;
        const auto length = row_length(view, row, entries, &end);
        if (length == UINT64_MAX) return Status::invalid_data;
        if (!direct) store_prefix(csr_info, csr_data, row, entries);
        if (sell) {
            lengths[row] = unsigned(length);
            logical[row] = {row, info.rows.first+row};
        }
        entries = end;
    }
    if (entries != info.entries) return Status::invalid_data;
    CsrArrays csr{};
    if (!direct) {
        detail::CsrSections layout;
        if (!detail::csr_sections(rows,entries,value_width,csr_info.compact_columns,
             csr_info.compact_row_offsets,&layout)) return Status::capacity;
        csr = bind_csr(csr_data,layout);
        store_prefix(csr_info, csr_data, rows, entries);
        __builtin_memset(csr_data+layout.prefix_bytes,0,layout.columns-layout.prefix_bytes);
    }
    if (!direct) {
        const bool same_value = info.value == view.value;
        const auto fill_csr = [&]<class Column>(Column *indices, uint32_t base) noexcept {
            for (uint64_t row = 0; row < rows; ++row) {
                if (dense) {
                    size_t at = size_t(row_prefix(csr_info, csr_data, row));
                    for (uint64_t col = 0; col < cols; ++col) {
                        const auto *p = dense_address(view, row, col);
                        if (!store_dense_value(p, view.value)) continue;
                        indices[at] = Column(col-base);
                        if (same_value) __builtin_memcpy(csr.values+at*value_width, p, value_width);
                        else if (!fp16(p, view.value, csr.values+at*value_width))
                            return Status::value_out_of_range;
                        ++at;
                    }
                } else {
                    const auto end = row_prefix(csr_info, csr_data, row+1);
                    for (uint64_t at = row_prefix(csr_info, csr_data, row); at < end; ++at) {
                        const auto col = integer(view.indices, view.index, at);
                        if (col >= cols) return Status::invalid_data;
                        indices[at] = Column(col-base);
                        if (!same_value && !fp16(values+at*input_width, view.value, csr.values+at*value_width))
                            return Status::value_out_of_range;
                    }
                }
            }
            return Status::ok;
        };
        status = !sell && info.compact_columns ? fill_csr(static_cast<uint16_t *>(csr.indices), info.column_base)
                                              : fill_csr(static_cast<uint32_t *>(csr.indices), 0);
        if (status != Status::ok) return status;
        if (!dense && same_value && entries) __builtin_memcpy(csr.values, values, entries*value_width);
    }
    if (sell) {
        layout::SlicedEllPackPlan plan;
        if (layout::plan_sliced_ell(lengths, size_t(rows), size_t(cols), options, order, size_t(rows),
                slice_storage, slices, &plan) != memory::status::success) return Status::capacity;
        const auto *offsets = direct ? static_cast<const uint64_t *>(view.offsets)
                                     : reinterpret_cast<const uint64_t *>(csr_data);
        const auto *indices = static_cast<const uint32_t *>(direct ? view.indices : csr.indices);
        const auto *values = direct ? static_cast<const real::f16_t *>(view.values)
                                    : reinterpret_cast<const real::f16_t *>(csr.values);
        tensor::base::CompressedView<uint32_t, const real::f16_t, uint64_t> input{
            {rows, cols, entries, tensor::base::CompressedAxis::row, offsets, indices}, values};
        auto storage = plan.layout;
        if (info.compact_columns && !prepare_sell(plan.shape, true, &storage)) return Status::capacity;
        const auto packed = info.compact_columns
            ? layout::detail::pack_sliced_ell_columns<uint16_t>(plan, storage, info.column_base,
                input, logical, data_bytes, storage.bytes(), physical, size_t(rows))
            : layout::pack_sliced_ell(plan, input, logical, data_bytes, storage.bytes(), physical, size_t(rows));
        if (packed != memory::status::success) return Status::invalid_data;
        auto *map = data_bytes+storage.bytes();
        const size_t map_bytes = size_t(rows)*detail::row_map_width(info.compact_row_maps, info.row_window);
        auto *inverse = map+map_bytes;
        for (uint64_t p = 0; p < rows; ++p) {
            const auto logical = physical[p].logical_position;
            store_map(info, map, p, logical);
            store_map(info, inverse, logical, p);
        }
        auto *prefix = inverse+map_bytes;
        size_t prefix_size;
        if (!detail::prefix_bytes(rows, entries, info.compact_row_offsets, &prefix_size)) return Status::capacity;
        if (info.compact_row_offsets) {
            for (uint64_t row = 1; row < rows; ++row) store_prefix(info, prefix, row, offsets[row]);
        } else __builtin_memcpy(prefix, offsets, prefix_size);
        info.slice_rows = options.slice_rows;
        info.slice_count = slices;
        info.slots = plan.shape.slots;
        info.bytes = detail::header_bytes+storage.bytes()+2*map_bytes+prefix_size;
    } else {
        size_t bytes;
        if (!csr_bytes(rows, entries, &bytes, value_width, info.compact_columns, info.compact_row_offsets))
            return Status::capacity;
        info.bytes = detail::header_bytes+bytes;
    }
    if (!detail::encode_header(info, payload)) return Status::invalid_data;
    *out = info;
    return Status::ok;
}

Status bind_sell(const PartInfo &info, void *payload, size_t bytes,
                 SlicedEllView *out, const uint32_t **map, uint32_t *wide_columns, size_t wide_capacity,
                 uint32_t *wide_rows, size_t wide_rows_capacity) noexcept {
    if (!out || info.layout != PartLayout::sliced_ell) return Status::invalid_argument;
    PartRows part;
    if (!open_rows(info, payload, bytes, &part)) return Status::invalid_data;
    auto *columns = static_cast<uint32_t *>(const_cast<void *>(part.sell_indices));
    io::detail::Span packed, wide_cols{}, wide_map{};
    if (!io::detail::span(payload, info.bytes, part_alignment, &packed)) return Status::invalid_argument;
    if (map && info.compact_row_maps && info.rows.count) {
        if (!wide_rows || wide_rows_capacity < info.rows.count) return Status::capacity;
        size_t width = 0;
        if (!add_array(&width, info.rows.count, sizeof(uint32_t)) ||
            !io::detail::span(wide_rows, width, alignof(uint32_t), &wide_map) ||
            io::detail::overlap(wide_map, packed)) return Status::invalid_argument;
    }
    if (info.compact_columns && info.slots) {
        if (!wide_columns || wide_capacity < info.slots) return Status::capacity;
        size_t width = 0;
        if (!add_array(&width, info.slots, sizeof(uint32_t)) ||
            !io::detail::span(wide_columns, width, alignof(uint32_t), &wide_cols) ||
            io::detail::overlap(wide_cols, packed) ||
            io::detail::overlap(wide_cols, wide_map)) return Status::invalid_argument;
        const auto *indices = static_cast<const uint16_t *>(part.sell_indices);
        const auto max_delta = info.columns-1-info.column_base;
        bool invalid = false;
        for (size_t j = 0; j < info.slots; ++j) {
            const auto idx = indices[j];
            invalid |= idx != UINT16_MAX && idx > max_delta;
            wide_columns[j] = idx == UINT16_MAX ? tensor::base::sliced_ell_invalid_col : info.column_base+idx;
        }
        if (invalid) return Status::invalid_data;
        columns = wide_columns;
    }
    if (map && info.compact_row_maps) {
        for (uint64_t row = 0; row < info.rows.count; ++row) {
            const auto mapped = mapped_row(info, part.map, row);
            if (mapped >= info.rows.count) return Status::invalid_data;
            wide_rows[row] = uint32_t(mapped);
        }
    }
    *out = {unsigned(info.rows.count), unsigned(info.columns), unsigned(info.entries), info.slice_count,
        info.slice_rows, const_cast<unsigned *>(part.slice_row_offsets), const_cast<unsigned *>(part.slice_widths),
        const_cast<unsigned *>(part.slice_slot_offsets), columns, const_cast<real::f16_t *>(part.sell_values)};
    if (map) *map = info.compact_row_maps ? wide_rows : reinterpret_cast<const uint32_t *>(part.map);
    return Status::ok;
}

namespace {

template<bool verified>
Status rows_requirements(const PartInfo &info, const void *payload, size_t bytes,
                         Range range, ReadPlan *out) noexcept {
    if (!out || range.first < info.rows.first ||
        !range_fits({range.first-info.rows.first, range.count}, info.rows.count))
        return Status::invalid_argument;
    PartRows part;
    if (!open_rows<verified>(info, payload, bytes, &part)) return Status::invalid_data;
    const auto first = range.first-info.rows.first;
    const auto begin = row_prefix(info, part.prefix, first), end = row_prefix(info, part.prefix, first+range.count);
    if (end < begin || end > info.entries) return Status::invalid_data;
    auto status = plan_block(input_info(info), {{first, range.count}, {0,info.columns}}, end-begin, out);
    if (status == Status::ok) out->block.rows = range;
    return status;
}

template<bool verified>
Status gather_rows(const PartInfo &info, const void *payload, size_t bytes, Range range,
                   Buffers buffers, MatrixView *out) noexcept {
    if (!out || range.first < info.rows.first ||
        !range_fits({range.first-info.rows.first,range.count},info.rows.count)) return Status::invalid_argument;
    PartRows part;
    if (!open_rows<verified>(info,payload,bytes,&part)) return Status::invalid_data;
    const auto first = range.first-info.rows.first;
    const uint64_t begin = row_prefix(info,part.prefix,first);
    const uint64_t end = row_prefix(info,part.prefix,first+range.count);
    if (end < begin || end > info.entries) return Status::invalid_data;
    const size_t value_width = scalar_bytes(info.value);
    const auto layout = input_info(info);
    ReadPlan plan;
    auto status = plan_block(layout,{{first,range.count},{0,info.columns}},end-begin,&plan);
    if (status != Status::ok) return status;
    status = check_destination(layout, plan, {buffers});
    if (status != Status::ok) return status;
    io::detail::Span packed, values, indices, offsets;
    if (!io::detail::span(payload, info.bytes, part_alignment, &packed) ||
        !io::detail::span(buffers.values, plan.value_bytes, value_width, &values) ||
        !io::detail::span(buffers.indices, plan.index_bytes, 4, &indices) ||
        !io::detail::span(buffers.offsets, plan.offset_bytes, 8, &offsets) ||
        io::detail::overlap(packed, values) || io::detail::overlap(packed, indices) ||
        io::detail::overlap(packed, offsets)) return Status::invalid_argument;
    auto *pp = static_cast<uint64_t *>(buffers.offsets);
    auto *jj = static_cast<uint32_t *>(buffers.indices);
    auto *xx = static_cast<unsigned char *>(buffers.values);
    if (info.layout == PartLayout::csr) {
        pp[0] = 0;
        uint64_t previous = begin;
        for (uint64_t i = 1; i <= range.count; ++i) {
            const uint64_t pos = row_prefix(info,part.prefix,first+i);
            if (pos < previous || pos > end) return Status::invalid_data;
            pp[i] = pos-begin;
            previous = pos;
        }
        if (plan.entries) {
            if (info.compact_columns) {
                const auto *indices = static_cast<const uint16_t *>(part.csr.indices)+begin;
                const uint32_t limit = uint32_t(info.columns-1-info.column_base);
                bool invalid = false;
                for (uint64_t i = 0; i < plan.entries; ++i) {
                    if constexpr (!verified) invalid |= indices[i] > limit;
                    jj[i] = info.column_base+indices[i];
                }
                if (invalid) return Status::invalid_data;
            } else {
                const auto *indices = static_cast<const uint32_t *>(part.csr.indices)+begin;
                if constexpr (!verified) {
                    const uint32_t limit = uint32_t(info.columns-1);
                    bool invalid = false;
                    for (uint64_t i = 0; i < plan.entries; ++i) invalid |= indices[i] > limit;
                    if (invalid) return Status::invalid_data;
                }
                __builtin_memcpy(jj,indices,plan.index_bytes);
            }
            __builtin_memcpy(xx,part.csr.values+begin*value_width,plan.value_bytes);
        }
        plan.block.rows = range;
        *out = make_view(layout,plan,{buffers},info.validation);
        return Status::ok;
    }
    const auto copy_rows = [&]<bool Compact>() noexcept {
        constexpr uint32_t padding = Compact ? UINT16_MAX : UINT32_MAX;
        const auto max_delta = uint32_t(info.columns ? info.columns-1-info.column_base : 0);
        const auto limit = max_delta >= padding ? padding-1 : max_delta;
        size_t entries = 0;
        pp[0] = 0;
        for (uint64_t i = 0; i < range.count; ++i) {
            Row row;
            if (!get_row(info, part, first+i, &row) || row.entries > plan.entries-entries)
                return Status::invalid_data;
            if (row.entries) {
                if constexpr (Compact) {
                    const auto *indices = static_cast<const uint16_t *>(row.indices);
                    auto *dst = jj+entries;
                    bool invalid = false;
                    for (size_t j = 0; j < row.entries; ++j) {
                        const auto idx = indices[j];
                        if constexpr (!verified) invalid |= idx > limit;
                        dst[j] = info.column_base+idx;
                    }
                    if (invalid) return Status::invalid_data;
                } else {
                    const auto *indices = static_cast<const uint32_t *>(row.indices);
                    if constexpr (!verified) {
                        bool invalid = false;
                        for (size_t j = 0; j < row.entries; ++j) invalid |= indices[j] > limit;
                        if (invalid) return Status::invalid_data;
                    }
                    __builtin_memcpy(jj+entries,indices,row.entries*sizeof(*jj));
                }
                __builtin_memcpy(xx+entries*value_width, row.values, row.entries*value_width);
            }
            entries += row.entries;
            pp[i+1] = entries;
        }
        return entries == plan.entries ? Status::ok : Status::invalid_data;
    };
    status = info.compact_columns ? copy_rows.template operator()<true>() : copy_rows.template operator()<false>();
    if (status != Status::ok) return status;
    plan.block.rows = range;
    *out = make_view(layout, plan, {buffers}, info.validation);
    return Status::ok;
}

} // namespace

Status read_rows_requirements(const PartInfo &info, const void *payload, size_t bytes,
                              Range range, ReadPlan *out) noexcept {
    return rows_requirements<false>(info, payload, bytes, range, out);
}

Status read_rows(const PartInfo &info, const void *payload, size_t bytes, Range range,
                 Buffers buffers, MatrixView *out) noexcept {
    return gather_rows<false>(info, payload, bytes, range, buffers, out);
}

Status detail::read_verified_rows_requirements(const PartInfo &info, const void *payload, size_t bytes,
                                               Range range, ReadPlan *out) noexcept {
    return rows_requirements<true>(info, payload, bytes, range, out);
}

Status detail::read_verified_rows(const PartInfo &info, const void *payload, size_t bytes, Range range,
                                  Buffers buffers, MatrixView *out) noexcept {
    return gather_rows<true>(info, payload, bytes, range, buffers, out);
}

bool detail::payload_valid(const PartInfo &info, const void *data, size_t bytes) noexcept {
    PartRows part;
    if (!open_rows(info, data, bytes, &part)) return false;
    if (row_prefix(info, part.prefix, 0) || row_prefix(info, part.prefix, info.rows.count) != info.entries)
        return false;
    if (info.layout == PartLayout::csr) {
        uint64_t previous = 0;
        for (uint64_t i = 1; i <= info.rows.count; ++i) {
            const auto pos = row_prefix(info,part.prefix,i);
            if (pos < previous || pos > info.entries) return false;
            previous = pos;
        }
        const uint32_t limit = uint32_t(info.columns ? info.columns-1-info.column_base : 0);
        const auto valid_columns = [&]<class Column>() noexcept {
            const auto *indices = static_cast<const Column *>(part.csr.indices);
            bool invalid = false;
            for (uint64_t i = 0; i < info.entries; ++i) invalid |= indices[i] > limit;
            return !invalid;
        };
        return info.compact_columns ? valid_columns.template operator()<uint16_t>() :
            valid_columns.template operator()<uint32_t>();
    }

    {
        uint64_t slots = 0;
        for (unsigned s = 0; s < info.slice_count; ++s) {
            const uint64_t first = uint64_t(s)*info.slice_rows;
            const auto remain = info.rows.count-first;
            if (part.slice_slot_offsets[s] != slots || part.slice_row_offsets[s] != first) return false;
            slots += (remain < info.slice_rows ? remain : info.slice_rows)*part.slice_widths[s];
            if (slots > info.slots) return false;
        }
        if (slots != info.slots || part.slice_row_offsets[info.slice_count] != info.rows.count)
            return false;
        for (uint64_t i = 0; i < info.rows.count; ++i) {
            const auto logical = mapped_row(info, part.map, i);
            if (logical >= info.rows.count || mapped_row(info, part.inverse, logical) != i) return false;
        }
    }
    const auto validate_rows = [&]<class Column>() noexcept {
        constexpr Column padding = Column(~Column(0));
        const auto max_delta = uint32_t(info.columns ? info.columns-1-info.column_base : 0);
        const auto limit = max_delta >= padding ? uint32_t(padding)-1u : max_delta;
        uint64_t entries = 0;
        for (uint64_t i = 0; i < info.rows.count; ++i) {
            Row row;
            if (!get_row(info, part, i, &row)) return false;
            const auto *indices = static_cast<const Column *>(row.indices);
            bool invalid = false;
            for (size_t j = 0; j < row.entries; ++j) invalid |= indices[j] > limit;
            if (invalid) return false;
            const auto width = part.slice_widths[mapped_row(info, part.inverse, i)/info.slice_rows];
            for (size_t j = row.entries; j < width; ++j)
                if (indices[j] != padding || load_value<uint16_t>(row.values+j*2) != 0) return false;
            if (__builtin_add_overflow(entries, row.entries, &entries)) return false;
        }
        return entries == info.entries;
    };
    return info.compact_columns ? validate_rows.template operator()<uint16_t>()
                                : validate_rows.template operator()<uint32_t>();
}

bool detail::prefix_offset(const PartInfo &info, size_t *out) noexcept {
    if (info.layout == PartLayout::csr) {
        CsrSections layout;
        if (!csr_sections(info,&layout)) return false;
        *out = header_bytes;
    } else {
        SlicedEllLayout layout;
        size_t bytes;
        if (info.layout != PartLayout::sliced_ell || !sell_layout(info,&layout) ||
            !prefix_bytes(info.rows.count,info.entries,info.compact_row_offsets,&bytes)) return false;
        *out = info.bytes-bytes;
    }
    return true;
}

} // namespace cellerator::io::native

#pragma once

#include <Cellerator/memory/status.hh>
#include <Cellerator/tensor/base/device_views.cuh>

#include <stddef.h>
#include <stdint.h>

namespace cellerator::tensor::base::device {

struct SlicedEllShape {
    unsigned rows = 0, cols = 0, nnz = 0, slice_count = 0, slice_rows = 0;
    size_t slots = 0; // Includes padding.
};

template<class Column, class Value = real::f16_t> struct SlicedEllArrays {
    unsigned *slice_row_offsets, *slice_widths, *slice_slot_offsets;
    Column *col_idx;
    Value *val;
};

// Borrowed computation view over a prepared packet. An optional permutation
// maps each physical row to a distinct zero-based logical position. Column
// codes other than the all-ones padding code are relative to column_base.
struct SlicedEllComputeView {
    SlicedEllShape shape{};
    const unsigned *slice_row_offsets = nullptr, *slice_widths = nullptr, *slice_slot_offsets = nullptr;
    const void *col_idx = nullptr, *val = nullptr;
    unsigned column_bytes = 0, value_bytes = 0;
    uint32_t column_base = 0;
    const uint32_t *physical_to_logical = nullptr;
};

// One byte span for row-packed SELL. Row offsets include the terminal entry.
// The other two metadata arrays have slice_count entries. The caller supplies
// the packed contents and retains the span. FP16 section offsets are unchanged.
class SlicedEllLayout {
public:
    static constexpr size_t alignment = 32;

    static memory::status prepare(SlicedEllShape shape, SlicedEllLayout *out) noexcept {
        return prepare_columns<unsigned>(shape, out);
    }

    template<class Column>
    static memory::status prepare_columns(SlicedEllShape shape, SlicedEllLayout *out) noexcept {
        return prepare_typed<Column, real::f16_t>(shape, out);
    }

    template<class Column, class Value>
    static memory::status prepare_typed(SlicedEllShape shape, SlicedEllLayout *out) noexcept {
        static_assert(__is_same(Column, unsigned) || __is_same(Column, uint16_t));
        static_assert(__is_same(Value, real::f16_t) || __is_same(Value, float));
        using memory::status;
        if (!out || shape.nnz > shape.slots || (!shape.slice_count && shape.slots) ||
            (shape.nnz && (!shape.rows || !shape.cols))) return status::invalid_argument;

        SlicedEllLayout layout;
        layout.shape_ = shape;
        layout.column_bytes_ = sizeof(Column);
        layout.value_bytes_ = sizeof(Value);
        size_t row_offset_count, cursor;
        if (__builtin_add_overflow(size_t(shape.slice_count), size_t(1), &row_offset_count) ||
            __builtin_mul_overflow(row_offset_count, sizeof(unsigned), &cursor) ||
            !append<unsigned>(shape.slice_count, alignof(unsigned), &cursor, &layout.widths_) ||
            !append<unsigned>(shape.slice_count, alignof(unsigned), &cursor, &layout.slot_offsets_) ||
            !append<Column>(shape.slots, alignment, &cursor, &layout.columns_) ||
            !append<Value>(shape.slots, alignment, &cursor, &layout.values_) ||
            !align_up(cursor, alignment, &layout.bytes_)) return status::arithmetic_overflow;
        *out = layout;
        return status::success;
    }

    constexpr size_t bytes() const noexcept { return bytes_; }
    constexpr SlicedEllShape shape() const noexcept { return shape_; }
    constexpr unsigned column_bytes() const noexcept { return column_bytes_; }
    constexpr unsigned value_bytes() const noexcept { return value_bytes_; }

    // A compute packet may append one uint32 logical position per row and
    // pad the entire span for aligned placement beside another packet.
    memory::status packet_bytes(bool row_map, size_t *out) const noexcept {
        using memory::status;
        if (!out) return status::invalid_argument;
        if (!bytes_) return status::invalid_state;
        size_t rows = 0, bytes = bytes_;
        if (row_map && (__builtin_mul_overflow(size_t(shape_.rows), sizeof(uint32_t), &rows) ||
                        __builtin_add_overflow(bytes_, rows, &bytes) ||
                        !align_up(bytes, alignment, &bytes))) return status::arithmetic_overflow;
        *out = bytes;
        return status::success;
    }

    // Binding checks the span without reading or initializing device data.
    memory::status bind(void *base, size_t capacity, SlicedEllView *out) const noexcept {
        if (!out) return memory::status::invalid_argument;
        SlicedEllArrays<unsigned> arrays;
        const auto result = bind_columns(base, capacity, &arrays);
        if (result != memory::status::success) return result;
        *out = {shape_.rows, shape_.cols, shape_.nnz, shape_.slice_count, shape_.slice_rows,
                arrays.slice_row_offsets, arrays.slice_widths, arrays.slice_slot_offsets,
                arrays.col_idx, arrays.val};
        return result;
    }

    template<class Column>
    memory::status bind_columns(void *base, size_t capacity, SlicedEllArrays<Column> *out) const noexcept {
        return bind_arrays(base, capacity, out);
    }

    template<class Column, class Value>
    memory::status bind_arrays(void *base, size_t capacity, SlicedEllArrays<Column, Value> *out) const noexcept {
        static_assert(__is_same(Column, unsigned) || __is_same(Column, uint16_t));
        static_assert(__is_same(Value, real::f16_t) || __is_same(Value, float));
        using memory::status;
        if (!out) return status::invalid_argument;
        if (column_bytes_ != sizeof(Column) || value_bytes_ != sizeof(Value)) return status::invalid_state;
        const auto result = check_span(base, capacity);
        if (result != status::success) return result;
        auto *p = static_cast<unsigned char *>(base);
        *out = {reinterpret_cast<unsigned *>(p),
                shape_.slice_count ? reinterpret_cast<unsigned *>(p + widths_) : nullptr,
                shape_.slice_count ? reinterpret_cast<unsigned *>(p + slot_offsets_) : nullptr,
                shape_.slots ? reinterpret_cast<Column *>(p + columns_) : nullptr,
                shape_.slots ? reinterpret_cast<Value *>(p + values_) : nullptr};
        return status::success;
    }

    memory::status bind_compute(const void *base, size_t capacity, SlicedEllComputeView *out) const noexcept {
        using memory::status;
        if (!out) return status::invalid_argument;
        const auto result = check_span(base, capacity);
        if (result != status::success) return result;
        const auto *p = static_cast<const unsigned char *>(base);
        *out = {shape_, reinterpret_cast<const unsigned *>(p),
                shape_.slice_count ? reinterpret_cast<const unsigned *>(p + widths_) : nullptr,
                shape_.slice_count ? reinterpret_cast<const unsigned *>(p + slot_offsets_) : nullptr,
                shape_.slots ? p + columns_ : nullptr, shape_.slots ? p + values_ : nullptr,
                column_bytes_, value_bytes_};
        return status::success;
    }

private:
    memory::status check_span(const void *base, size_t capacity) const noexcept {
        using memory::status;
        if (!bytes_) return status::invalid_state;
        if (bytes_ > capacity) return status::capacity_exceeded;
        if (!base) return status::invalid_argument;
        if (reinterpret_cast<uintptr_t>(base) % alignment) return status::invalid_alignment;
        return status::success;
    }

    static bool align_up(size_t value, size_t alignment, size_t *out) noexcept {
        size_t padded;
        if (__builtin_add_overflow(value, alignment - 1u, &padded)) return false;
        *out = padded & ~(alignment - 1u);
        return true;
    }

    template<class T>
    static bool append(size_t count, size_t alignment, size_t *cursor, size_t *offset) noexcept {
        size_t bytes;
        return align_up(*cursor, alignment, offset) &&
            !__builtin_mul_overflow(count, sizeof(T), &bytes) &&
            !__builtin_add_overflow(*offset, bytes, cursor);
    }

    SlicedEllShape shape_{};
    size_t widths_ = 0, slot_offsets_ = 0, columns_ = 0, values_ = 0, bytes_ = 0;
    unsigned column_bytes_ = 0, value_bytes_ = 0;
};

} // namespace cellerator::tensor::base::device

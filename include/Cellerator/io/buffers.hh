#pragma once

#include <Cellerator/io/source.hh>
#include <Cellerator/memory/view.hh>
#include <Cellerator/tensor/base/compressed.hh>

namespace cellerator::io {
namespace detail {

constexpr uint64_t index_limit(ScalarType type) noexcept {
    switch (type) {
    case ScalarType::i8: return INT8_MAX;
    case ScalarType::u8: return UINT8_MAX;
    case ScalarType::i16: return INT16_MAX;
    case ScalarType::u16: return UINT16_MAX;
    case ScalarType::i32: return INT32_MAX;
    case ScalarType::u32: return UINT32_MAX;
    case ScalarType::i64: return INT64_MAX;
    case ScalarType::u64: return UINT64_MAX;
    default: return 0;
    }
}

inline bool bytes_for(uint64_t count, size_t width, size_t *bytes) noexcept {
    return width && !__builtin_mul_overflow(count, width, bytes) && *bytes <= PTRDIFF_MAX;
}

struct Span {
    uintptr_t first, end;
};

inline bool span(const void *data, size_t bytes, size_t alignment, Span *out) noexcept {
    const auto first = reinterpret_cast<uintptr_t>(data);
    *out = {first, first};
    return !bytes || (first && first % alignment == 0 &&
        !__builtin_add_overflow(first, bytes, &out->end));
}

constexpr bool overlap(Span a, Span b) noexcept {
    return a.first < a.end && b.first < b.end && a.first < b.end && b.first < a.end;
}

inline size_t magnitude(ptrdiff_t n) noexcept {
    return n < 0 ? size_t(-(n + 1)) + 1 : size_t(n);
}

inline bool dense_overlap(uint64_t rows, uint64_t cols, ptrdiff_t rs, ptrdiff_t cs) noexcept {
    if ((rows > 1 && !rs) || (cols > 1 && !cs)) return true;
    if (rows < 2 || cols < 2) return false;
    const size_t r = magnitude(rs), c = magnitude(cs);
    size_t a = r, b = c;
    while (b) {
        const size_t remainder = a % b;
        a = b;
        b = remainder;
    }
    return rows > c / a && cols > r / a;
}

inline bool host(memory::domain domain) noexcept {
    return domain == memory::domain::host || domain == memory::domain::host_numa ||
           domain == memory::domain::host_pinned || domain == memory::domain::host_pinned_write_combined;
}

} // namespace detail

inline Status plan_block(const MatrixInfo &info, Block block, uint64_t entries, ReadPlan *out,
                         bool allow_sparse_minor = false) noexcept {
    if (!out || !block_fits(info, block) || !scalar_bytes(info.value)) return Status::invalid_argument;
    ReadPlan plan{};
    plan.block = block;
    plan.generation = info.generation;
    if (info.layout == Layout::dense) {
        size_t row_bytes;
        if (!detail::bytes_for(block.columns.count, scalar_bytes(info.value), &row_bytes) ||
            __builtin_mul_overflow(block.rows.count, block.columns.count, &entries) ||
            !detail::bytes_for(entries, scalar_bytes(info.value), &plan.value_bytes))
            return Status::capacity;
    } else {
        const Axis major = major_axis(info.layout);
        if (major == Axis::unspecified) return Status::unsupported;
        const Range minor = major == Axis::row ? block.columns : block.rows;
        const uint64_t extent = major == Axis::row ? info.columns : info.rows;
        const uint64_t groups = major == Axis::row ? block.rows.count : block.columns.count;
        if (!allow_sparse_minor && (minor.first || minor.count != extent)) return Status::unsupported;
        const uint64_t index_limit = detail::index_limit(info.index), offset_limit = detail::index_limit(info.offset);
        if (!index_limit || !offset_limit) return Status::invalid_argument;
        if ((!groups || !extent) && entries) return Status::invalid_data;
        if (groups == UINT64_MAX || entries > offset_limit ||
            !detail::bytes_for(entries, scalar_bytes(info.value), &plan.value_bytes) ||
            !detail::bytes_for(entries, scalar_bytes(info.index), &plan.index_bytes) ||
            !detail::bytes_for(groups + 1, scalar_bytes(info.offset), &plan.offset_bytes))
            return Status::capacity;
    }
    plan.entries = entries;
    *out = plan;
    return Status::ok;
}

inline Status check_destination(const MatrixInfo &info, const ReadPlan &plan,
                                const Destination &destination, bool allow_sparse_minor = false) noexcept {
    if (plan.generation != info.generation) return Status::stale;
    ReadPlan exact;
    auto result = plan_block(info, plan.block, plan.entries, &exact, allow_sparse_minor);
    if (result != Status::ok) return result;
    if (exact.entries != plan.entries || exact.value_bytes != plan.value_bytes ||
        exact.index_bytes != plan.index_bytes || exact.offset_bytes != plan.offset_bytes)
        return Status::invalid_argument;

    const auto &b = destination.buffers;
    const size_t vw = scalar_bytes(info.value);
    const bool strides = destination.row_stride_bytes || destination.column_stride_bytes;
    if (info.layout == Layout::dense && (strides || destination.backing.base)) {
        if (!plan.entries) return Status::ok;
        const auto &storage = destination.backing;
        detail::Span actual;
        if (!detail::host(storage.where.kind) ||
            !detail::span(storage.base, storage.bytes, 1, &actual) || !actual.first)
            return Status::invalid_argument;
        const ptrdiff_t rs = strides ? destination.row_stride_bytes : ptrdiff_t(plan.block.columns.count * vw);
        const ptrdiff_t cs = strides ? destination.column_stride_bytes : ptrdiff_t(vw);
        const uintptr_t first = reinterpret_cast<uintptr_t>(b.values);
        const uint64_t rows = plan.block.rows.count, cols = plan.block.columns.count;
        ptrdiff_t r, c, low, high;
        if (!first || first % vw || rs % ptrdiff_t(vw) || cs % ptrdiff_t(vw) ||
            first < actual.first || first > actual.end ||
            __builtin_mul_overflow(rows - 1, rs, &r) || __builtin_mul_overflow(cols - 1, cs, &c) ||
            __builtin_add_overflow(r < 0 ? r : 0, c < 0 ? c : 0, &low) ||
            __builtin_add_overflow(r > 0 ? r : 0, c > 0 ? c : 0, &high) ||
            detail::dense_overlap(rows, cols, rs, cs))
            return Status::invalid_argument;
        return detail::magnitude(low) <= first - actual.first && size_t(high) <= actual.end - first &&
            vw <= actual.end - first - size_t(high) ? Status::ok : Status::capacity;
    }
    if (strides) return Status::invalid_argument;
    if (b.value_bytes < plan.value_bytes || b.index_bytes < plan.index_bytes || b.offset_bytes < plan.offset_bytes)
        return Status::capacity;
    detail::Span values, indices, offsets;
    if (!detail::span(b.values, plan.value_bytes, vw, &values) ||
        !detail::span(b.indices, plan.index_bytes, scalar_bytes(info.index), &indices) ||
        !detail::span(b.offsets, plan.offset_bytes, scalar_bytes(info.offset), &offsets) ||
        detail::overlap(values, indices) || detail::overlap(values, offsets) || detail::overlap(indices, offsets))
        return Status::invalid_argument;
    return Status::ok;
}

inline MatrixView make_view(const MatrixInfo &info, const ReadPlan &plan, Destination destination,
                            Validation validation = Validation::source_verified) noexcept {
    const auto &b = destination.buffers;
    const bool dense = info.layout == Layout::dense;
    const bool strides = destination.row_stride_bytes || destination.column_stride_bytes;
    const auto width = scalar_bytes(info.value);
    return {plan.block, info.layout, info.value, info.index, info.offset, validation,
        b.values, dense ? nullptr : b.indices, dense ? nullptr : b.offsets,
        dense ? (strides ? destination.row_stride_bytes : ptrdiff_t(plan.block.columns.count * width)) : 0,
        dense ? (strides ? destination.column_stride_bytes : ptrdiff_t(width)) : 0, plan.entries};
}

inline Status check_axis_buffers(AxisRequirements required, const AxisBuffers &out) noexcept {
    size_t row_bytes, field_bytes;
    if (required.rows == SIZE_MAX || required.fields == SIZE_MAX ||
        !detail::bytes_for(required.rows + 1, sizeof(uint64_t), &row_bytes) ||
        !detail::bytes_for(required.fields + 1, sizeof(uint64_t), &field_bytes))
        return Status::capacity;
    if (out.row_capacity < required.rows + 1 || out.field_capacity < required.fields + 1 ||
        out.text_capacity < required.text_bytes) return Status::capacity;
    detail::Span rows, fields, text;
    if (!detail::span(out.row_offsets, row_bytes, alignof(uint64_t), &rows) ||
        !detail::span(out.field_offsets, field_bytes, alignof(uint64_t), &fields) ||
        !detail::span(out.text, required.text_bytes, 1, &text) ||
        detail::overlap(rows, fields) || detail::overlap(rows, text) || detail::overlap(fields, text))
        return Status::invalid_argument;
    return Status::ok;
}

inline Status check_annotation_buffers(AnnotationRequirements req, const AnnotationBuffers &out) noexcept {
    size_t offsets = 0;
    const bool text = req.kind == AnnotationKind::text;
    if (text && (req.rows == SIZE_MAX || !detail::bytes_for(req.rows+1, sizeof(uint64_t), &offsets)))
        return Status::capacity;
    if (out.value_capacity < req.value_bytes || out.validity_capacity < req.rows ||
        (text && out.offset_capacity <= req.rows)) return Status::capacity;
    detail::Span values, validity, positions;
    if (!detail::span(out.values, req.value_bytes, 1, &values) ||
        !detail::span(out.validity, req.rows, 1, &validity) ||
        !detail::span(out.offsets, offsets, alignof(uint64_t), &positions) ||
        detail::overlap(values, validity) || detail::overlap(values, positions) ||
        detail::overlap(validity, positions)) return Status::invalid_argument;
    return Status::ok;
}

template<class T>
constexpr ScalarType scalar_type() noexcept {
    if constexpr (__is_same(T, bool)) return ScalarType::boolean;
    if constexpr (__is_same(T, int8_t)) return ScalarType::i8;
    if constexpr (__is_same(T, uint8_t)) return ScalarType::u8;
    if constexpr (__is_same(T, int16_t)) return ScalarType::i16;
    if constexpr (__is_same(T, uint16_t)) return ScalarType::u16;
    if constexpr (__is_same(T, int32_t)) return ScalarType::i32;
    if constexpr (__is_same(T, uint32_t)) return ScalarType::u32;
    if constexpr (__is_same(T, int64_t)) return ScalarType::i64;
    if constexpr (__is_same(T, uint64_t)) return ScalarType::u64;
#if defined(__FLT16_MANT_DIG__)
    if constexpr (__is_same(T, _Float16)) return ScalarType::f16;
#endif
    if constexpr (__is_same(T, float)) return ScalarType::f32;
    if constexpr (__is_same(T, double)) return ScalarType::f64;
    return ScalarType::invalid;
}

template<class V>
inline bool bind_dense(const MatrixView &view, memory::const_matrix_view<V, ptrdiff_t> *out) noexcept {
    constexpr ptrdiff_t width = sizeof(V);
    if (!out || view.layout != Layout::dense || view.value == ScalarType::invalid ||
        view.value != scalar_type<V>() || view.row_stride_bytes % width || view.column_stride_bytes % width)
        return false;
    *out = {static_cast<const V *>(view.values), size_t(view.block.rows.count), size_t(view.block.columns.count),
        view.row_stride_bytes / width, {memory::domain::host}, view.column_stride_bytes / width};
    return true;
}

template<class I, class V, class O = I>
inline bool bind_compressed(const MatrixView &view, tensor::base::CompressedView<I, const V, O> *out) noexcept {
    using tensor::base::CompressedAxis;
    const Axis major = major_axis(view.layout);
    if (!out || major == Axis::unspecified || view.value == ScalarType::invalid ||
        view.value != scalar_type<V>() || !detail::index_limit(view.index) || !detail::index_limit(view.offset) ||
        view.index != scalar_type<I>() || view.offset != scalar_type<O>()) return false;
    *out = {{view.block.rows.count, view.block.columns.count, view.entries,
        major == Axis::row ? CompressedAxis::row : CompressedAxis::column,
        static_cast<const O *>(view.offsets), static_cast<const I *>(view.indices)}, static_cast<const V *>(view.values)};
    return true;
}

} // namespace cellerator::io

#include <Cellerator/common/real/fp16.hh>
#include <Cellerator/io/buffers.hh>
#include <Cellerator/io/collection_read.hh>

namespace cellerator::io::autoload {
namespace {

using enum ScalarType;

bool signed_integer(ScalarType type) noexcept {
    return type == i8 || type == i16 || type == i32 || type == i64;
}

struct ScalarRange {
    size_t signed_bytes = 0, unsigned_bytes = 0;
    ScalarType float_type = invalid;

    void include(ScalarType type) noexcept {
        switch (type) {
        case i8: case i16: case i32: case i64:
            if (signed_bytes < scalar_bytes(type)) signed_bytes = scalar_bytes(type);
            break;
        case u8: case u16: case u32: case u64:
            if (unsigned_bytes < scalar_bytes(type)) unsigned_bytes = scalar_bytes(type);
            break;
        case f16: case f32: case f64:
            if (float_type < type) float_type = type;
            break;
        default: break;
        }
    }

    ScalarType type() const noexcept {
        const size_t integer_bytes = signed_bytes > unsigned_bytes ? signed_bytes : unsigned_bytes;
        if (float_type != invalid) {
            if (float_type == f64 || integer_bytes >= 4) return f64;
            return float_type == f32 || integer_bytes >= 2 ? f32 : f16;
        }
        if (!signed_bytes) return unsigned_bytes == 8 ? u64 : unsigned_bytes == 4 ? u32 :
                                  unsigned_bytes == 2 ? u16 : unsigned_bytes ? u8 : boolean;
        if (unsigned_bytes == 8) return u64;
        const size_t width = signed_bytes > unsigned_bytes ? signed_bytes : 2*unsigned_bytes;
        return width == 8 ? i64 : width == 4 ? i32 : width == 2 ? i16 : i8;
    }
};

// Binary64 has 53 significant bits. Use integer arithmetic to test
// representability without rounding a wide integer and casting it back.
bool exact_double(uint64_t magnitude) noexcept {
    const unsigned bits = 64-__builtin_clzll(magnitude | 1);
    return bits <= 53 || !(magnitude & ((uint64_t{1} << (bits-53))-1));
}

template<class S>
Status widen_wide_integer(double *dst, const void *input, uint64_t count) noexcept {
    const auto *src = static_cast<const S *>(input);
    for (uint64_t k = 0; k < count; ++k) {
        const S value = src[k];
        const uint64_t magnitude = value < 0 ? uint64_t{0}-uint64_t(value) : uint64_t(value);
        if (!exact_double(magnitude)) return Status::unsupported;
        dst[k] = double(value);
    }
    return Status::ok;
}

template<class D, class S>
void widen(D *dst, const void *input, uint64_t count) noexcept {
    const auto *src = static_cast<const S *>(input);
    for (uint64_t k = 0; k < count; ++k) dst[k] = D(src[k]);
}

template<class D>
void widen_small(D *dst, const void *input, ScalarType source_type, uint64_t count) noexcept {
    switch (source_type) {
    case boolean: case u8: widen<D,uint8_t>(dst,input,count); break;
    case i8: widen<D,int8_t>(dst,input,count); break;
    case i16: widen<D,int16_t>(dst,input,count); break;
    case u16: widen<D,uint16_t>(dst,input,count); break;
    case i32: widen<D,int32_t>(dst,input,count); break;
    case u32: widen<D,uint32_t>(dst,input,count); break;
    default: break;
    }
}

template<class D>
void widen_half(D *dst, const void *input, uint64_t count) noexcept {
    const auto *src = static_cast<const uint16_t *>(input);
    for (uint64_t k = 0; k < count; ++k) dst[k] = D(real::load_f16(src[k]));
}

Status widen_values(void *output, ScalarType target, const void *input, ScalarType source,
                    uint64_t count) noexcept {
    if (target == f16) {
        auto *dst = static_cast<uint16_t *>(output);
        if (source == i8) {
            const auto *src = static_cast<const int8_t *>(input);
            for (uint64_t k = 0; k < count; ++k) dst[k] = real::round_f16(float(src[k]));
        } else {
            const auto *src = static_cast<const uint8_t *>(input);
            for (uint64_t k = 0; k < count; ++k) dst[k] = real::round_f16(float(src[k]));
        }
    } else if (target == f32 && source == f16) {
        widen_half(static_cast<float *>(output),input,count);
    } else if (target == f64) {
        auto *dst = static_cast<double *>(output);
        if (source == i64) return widen_wide_integer<int64_t>(dst,input,count);
        if (source == u64) return widen_wide_integer<uint64_t>(dst,input,count);
        if (source == f16) widen_half(dst,input,count);
        else if (source == f32) widen<double,float>(dst,input,count);
        else widen_small(dst,input,source,count);
    } else {
        switch (target) {
        case i8: widen_small(static_cast<int8_t *>(output),input,source,count); break;
        case u8: widen_small(static_cast<uint8_t *>(output),input,source,count); break;
        case i16: widen_small(static_cast<int16_t *>(output),input,source,count); break;
        case u16: widen_small(static_cast<uint16_t *>(output),input,source,count); break;
        case i32: widen_small(static_cast<int32_t *>(output),input,source,count); break;
        case u32: widen_small(static_cast<uint32_t *>(output),input,source,count); break;
        case i64: widen_small(static_cast<int64_t *>(output),input,source,count); break;
        case u64:
            if (source == i64) widen<uint64_t,int64_t>(static_cast<uint64_t *>(output),input,count);
            else widen_small(static_cast<uint64_t *>(output),input,source,count);
            break;
        case f32: widen_small(static_cast<float *>(output),input,source,count); break;
        default: return Status::invalid_argument;
        }
    }
    return Status::ok;
}

struct RemapRun {
    size_t source;
    uint64_t first, end;
};

struct RemapWork {
    size_t runs = 0;
    bool grouped = true;
};

RemapWork remap_work(const CollectionRun *runs, size_t count) noexcept {
    size_t n = 0, last = 0;
    bool ascending = true, descending = true;
    for (size_t i = 0; i < count; ++i) {
        const auto &r = runs[i];
        if (!r.remap_features || !r.read.plan.entries) continue;
        const auto source = r.read.source;
        ascending &= !n || last <= source;
        descending &= !n || last >= source;
        last = source;
        ++n;
    }
    return {n, ascending || descending};
}

void sort_remaps(RemapRun *runs, size_t count) noexcept {
    const auto before = [](RemapRun a, RemapRun b) noexcept {
        return a.source < b.source || (a.source == b.source && a.first < b.first);
    };
    const auto sift = [runs, before](size_t root, size_t n) noexcept {
        const auto run = runs[root];
        while (root < n/2) {
            size_t child = 2*root+1;
            if (child+1 < n && before(runs[child], runs[child+1])) ++child;
            if (!before(run, runs[child])) break;
            runs[root] = runs[child];
            root = child;
        }
        runs[root] = run;
    };
    for (size_t root = count/2; root;) sift(--root, count);
    for (size_t end = count; end > 1;) {
        const auto last = runs[--end];
        runs[end] = runs[0];
        runs[0] = last;
        sift(0, end);
    }
}

Status remap_run(Dataset &dataset, const CollectionRead &plan, RemapRun run, size_t &mapped_source,
                 uint64_t *map, uint32_t *indices) noexcept {
    if (mapped_source != run.source) {
        Alignment match;
        const auto status = dataset.alignment(run.source, plan.feature_source, false, &match,
                                             map, plan.map_entries, AxisRole::features, plan.snapshot);
        if (status != Status::ok) return status;
        if (match.pairing != Pairing::permuted || match.matched != plan.info.columns) return Status::stale;
        mapped_source = run.source;
    }
    for (uint64_t k = run.first; k < run.end; ++k) {
        const auto column = indices[k];
        if (column >= plan.map_entries || map[column] >= plan.info.columns) return Status::invalid_data;
        indices[k] = uint32_t(map[column]);
    }
    return Status::ok;
}

} // namespace

Status prepare_cells(Dataset &dataset, Snapshot snapshot, size_t features, bool verified,
                     const CellRun *input, size_t count, CollectionRun *runs, size_t capacity,
                     CollectionRead *result, bool source_precision) noexcept {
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
                 m.value, u32, u64};
    ReadOptions options{};
    options.require_source_verified = verified;
    options.source_precision = source_precision;
    options.snapshot = snapshot;
    options.cell_csr = true;
    ScalarRange types;
    for (size_t i = 0; i < count; ++i) {
        auto &run = runs[i];
        run = {};
        if (!input[i].cells.count) {
            SourceInfo empty;
            status = dataset.source_info(input[i].source, &empty, snapshot);
            if (status != Status::ok) return status;
            const auto &matrix = empty.matrix;
            if (!matrix.generation) return Status::not_ready;
            const uint64_t cells = matrix.column_axis.role == AxisRole::cells ? matrix.columns : matrix.rows;
            if (!range_fits(input[i].cells, cells)) return Status::invalid_argument;
            continue;
        }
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
        }
        status = dataset.prepare(input[i].source, input[i].cells, options, &run.read);
        if (status != Status::ok) return status;
        const auto &r = run.read;
        if (r.info.layout != Layout::csr || !scalar_bytes(r.info.value) ||
            r.info.index != u32 || r.info.offset != u64 ||
            r.plan.block.columns.count != columns || r.plan.block.rows.count != input[i].cells.count)
            return Status::unsupported;
        if (run.remap_features && r.plan.entries) plan.map_entries = size_t(columns);
        types.include(r.info.value);
        if (__builtin_add_overflow(plan.info.rows, input[i].cells.count, &plan.info.rows) ||
            __builtin_add_overflow(plan.info.stored_entries, r.plan.entries, &plan.info.stored_entries))
            return Status::capacity;
    }
    if (plan.info.rows) plan.info.value = types.type();
    if (plan.info.value == invalid) return Status::unsupported;
    plan.mixed_integer_sign = plan.info.value == u64 && types.signed_bytes;
    for (size_t i = 0; i < count; ++i) {
        const auto &r = runs[i].read;
        size_t bytes = r.scratch_bytes;
        if (r.info.value != plan.info.value && r.plan.value_bytes) {
            if (__builtin_add_overflow(bytes, 7, &bytes) ||
                __builtin_add_overflow(bytes & ~size_t{7}, r.plan.value_bytes, &bytes))
                return Status::capacity;
        }
        if (plan.scratch_bytes < bytes) plan.scratch_bytes = bytes;
    }
    if (plan.map_entries) {
        const auto remaps = remap_work(runs, count);
        if (!remaps.grouped) {
            size_t bytes;
            if (__builtin_mul_overflow(remaps.runs, sizeof(RemapRun), &bytes)) return Status::capacity;
            if (plan.scratch_bytes < bytes) plan.scratch_bytes = bytes;
        }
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
        !io::detail::span(dst.buffers.values, plan.plan.value_bytes, scalar_bytes(plan.info.value), spans+2) ||
        !io::detail::span(dst.buffers.indices, plan.plan.index_bytes, sizeof(uint32_t), spans+3) ||
        !io::detail::span(dst.buffers.offsets, plan.plan.offset_bytes, sizeof(uint64_t), spans+4))
        return Status::invalid_argument;
    for (unsigned i = 0; i < 2; ++i)
        for (unsigned j = i+1; j < 5; ++j)
            if (io::detail::overlap(spans[i], spans[j])) return Status::invalid_argument;

    auto *values = static_cast<unsigned char *>(dst.buffers.values);
    const size_t width = scalar_bytes(plan.info.value);
    auto *indices = static_cast<uint32_t *>(dst.buffers.indices);
    auto *offsets = static_cast<uint64_t *>(dst.buffers.offsets);
    const auto remaps = plan.map_entries ? remap_work(plan.runs, plan.count) : RemapWork{};
    if (!remaps.grouped && remaps.runs > plan.scratch_bytes/sizeof(RemapRun)) return Status::capacity;
    uint64_t row = 0, entry = 0;
    bool negative = false, above_signed = false;
    Validation validation = Validation::source_verified;
    size_t mapped_source = SIZE_MAX;
    offsets[0] = 0;
    for (size_t i = 0; i < plan.count; ++i) {
        const auto &run = plan.runs[i];
        const auto &r = run.read;
        if (!r.cells.count) continue;
        if (r.cells.count > plan.info.rows-row || r.plan.entries > plan.plan.entries-entry)
            return Status::invalid_argument;
        auto *target = values ? values+entry*width : nullptr;
        const bool widening = r.plan.value_bytes && r.info.value != plan.info.value;
        auto *source = target;
        if (widening) {
            if (r.scratch_bytes > SIZE_MAX-7) return Status::capacity;
            const size_t start = (r.scratch_bytes+7) & ~size_t{7};
            if (start > plan.scratch_bytes || r.plan.value_bytes > plan.scratch_bytes-start)
                return Status::capacity;
            source = static_cast<unsigned char *>(scratch)+start;
        }
        Destination dest{{source, indices ? indices+entry : nullptr,
                          offsets+row, r.plan.value_bytes, r.plan.index_bytes, r.plan.offset_bytes}};
        MatrixView block;
        status = dataset.read(r, dest, scratch, r.scratch_bytes, &block);
        if (status != Status::ok) return status;
        if (block.entries != r.plan.entries || block.block.rows.count != r.cells.count ||
            offsets[row] || offsets[row+r.cells.count] != block.entries) return Status::invalid_data;
        if (widening) {
            status = widen_values(target,plan.info.value,source,r.info.value,block.entries);
            if (status != Status::ok) return status;
        }
        if (plan.mixed_integer_sign && (r.info.value == u64 || signed_integer(r.info.value))) {
            bool &out_of_range = r.info.value == u64 ? above_signed : negative;
            const auto *words = reinterpret_cast<const uint64_t *>(target);
            for (uint64_t k = 0; k < block.entries && !out_of_range; ++k)
                out_of_range = words[k] > INT64_MAX;
            if (negative && above_signed) return Status::unsupported;
        }
        if (remaps.grouped && run.remap_features && block.entries) {
            if (!plan.map_entries) return Status::invalid_argument;
            status = remap_run(dataset, plan, {r.source, entry, entry+block.entries}, mapped_source, map, indices);
            if (status != Status::ok) return status;
        }
        for (uint64_t j = 0; j <= r.cells.count; ++j) offsets[row+j] += entry;
        row += r.cells.count;
        entry += block.entries;
        if (block.validation == Validation::slice_verified) validation = Validation::slice_verified;
    }
    if (row != plan.info.rows || entry != plan.plan.entries) return Status::invalid_argument;
    if (!remaps.grouped) {
        // Transfer finished. Sort disjoint output spans without moving the rows.
        auto *order = static_cast<RemapRun *>(scratch);
        size_t n = 0;
        entry = 0;
        for (size_t i = 0; i < plan.count; ++i) {
            const auto &r = plan.runs[i];
            const uint64_t end = entry+r.read.plan.entries;
            if (r.remap_features && end != entry) order[n++] = {r.read.source, entry, end};
            entry = end;
        }
        sort_remaps(order, n);
        for (size_t i = 0; i < n; ++i) {
            status = remap_run(dataset, plan, order[i], mapped_source, map, indices);
            if (status != Status::ok) return status;
        }
    }
    auto info = plan.info;
    if (plan.mixed_integer_sign && !above_signed) info.value = i64;
    *result = make_view(info, plan.plan, dst, validation);
    return Status::ok;
}

} // namespace cellerator::io::autoload

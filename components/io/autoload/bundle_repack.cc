#include "bundle_repack.hh"
#include "../native/parts.hh"
#include <Cellerator/io/buffers.hh>
#include <stdio.h>

namespace cellerator::io::autoload::detail {

Status plan_bundle_repack(const native::ManifestEntry *entries, size_t count,
                                 uint64_t revision, BundleRepackPlan *out) noexcept {
    if (!entries || count < 2 || !out || !revision) return Status::invalid_argument;
    const auto &first = entries[0].part;
    if (!first.source_generation || first.columns > UINT32_MAX) return Status::invalid_argument;
    BundleRepackPlan plan;
    auto &part = plan.part;
    part = {first.source, first.source_generation, revision, {first.rows.first, 0}, first.columns,
            first.row_axis, first.column_axis, 0, Validation::source_verified, native::PartLayout::sliced_ell};

    size_t largest = 0;
    uint64_t next_row = first.rows.first;
    for (size_t i = 0; i < count; ++i) {
        const auto &p = entries[i].part;
        if (p.value != ScalarType::f16 || p.source != part.source || p.source_generation != part.source_generation ||
            p.row_axis != part.row_axis || p.column_axis != part.column_axis || p.columns != part.columns ||
            p.rows.first != next_row || !p.rows.count || !p.revision || p.revision >= revision ||
            p.bytes < native::detail::header_bytes || !native::detail::valid_name(entries[i].path) ||
            (p.validation != Validation::source_verified && p.validation != Validation::slice_verified) ||
            (p.layout != native::PartLayout::csr && p.layout != native::PartLayout::sliced_ell))
            return Status::invalid_argument;
        if (__builtin_add_overflow(next_row, p.rows.count, &next_row) ||
            next_row-first.rows.first > UINT32_MAX || p.entries > UINT32_MAX-part.entries ||
            __builtin_add_overflow(plan.input_payload_bytes, p.bytes, &plan.input_payload_bytes))
            return Status::capacity;
        part.entries += p.entries;
        if (largest < p.bytes) largest = p.bytes;
        if (p.validation == Validation::slice_verified) part.validation = p.validation;
    }
    part.rows.count = next_row-first.rows.first;
    constexpr size_t alignment = native::part_alignment;
    const uint64_t csr_bytes = (part.rows.count+1)*sizeof(uint64_t)
        + part.entries*(sizeof(uint32_t)+sizeof(uint16_t));
    if (csr_bytes > SIZE_MAX-alignment) return Status::capacity;
    plan.staging_offset = (size_t(csr_bytes)+alignment-1)&~size_t(alignment-1);
    if (__builtin_add_overflow(plan.staging_offset, largest, &plan.workspace_bytes) ||
        plan.workspace_bytes > PTRDIFF_MAX)
        return Status::capacity;
    *out = plan;
    return Status::ok;
}

// Keep the source files pinned through this call. Each is verified into the
// same aligned staging area. Only the CSR prefix is borrowed by the result,
// so the staging area may be reused to plan and pack a replacement.
Status read_bundle_repack(const char *directory, const native::ManifestEntry *entries, size_t count,
                                 const BundleRepackPlan &plan, void *workspace, size_t bytes,
                                 MatrixView *out) noexcept {
    if (!directory || !*directory || !out) return Status::invalid_argument;
    BundleRepackPlan exact;
    auto status = plan_bundle_repack(entries, count, plan.part.revision, &exact);
    if (status != Status::ok) return status;
    if (!native::detail::same_part(exact.part, plan.part) || exact.staging_offset != plan.staging_offset
        || exact.workspace_bytes != plan.workspace_bytes || exact.input_payload_bytes != plan.input_payload_bytes)
        return Status::invalid_argument;
    if (bytes < exact.workspace_bytes) return Status::capacity;
    io::detail::Span span;
    if (!io::detail::span(workspace, exact.workspace_bytes, native::part_alignment, &span))
        return Status::invalid_argument;

    const auto &part = exact.part;
    auto *offsets = static_cast<uint64_t *>(workspace);
    auto *indices = reinterpret_cast<uint32_t *>(offsets+part.rows.count+1);
    auto *values = reinterpret_cast<uint16_t *>(indices+part.entries);
    auto *staging = static_cast<unsigned char *>(workspace)+exact.staging_offset;
    size_t row = 0, entry = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto &p = entries[i].part;
        char path[4096];
        const int length = snprintf(path, sizeof(path), "%s/%s", directory, entries[i].path);
        if (length < 0 || size_t(length) >= sizeof(path)) return Status::invalid_argument;
        native::PartInfo actual;
        status = native::read_part(path, &actual, staging, exact.workspace_bytes-exact.staging_offset);
        if (status != Status::ok) return status;
        if (!native::detail::same_part(p, actual)) return Status::stale;

        const Buffers dest{values+entry, indices+entry, offsets+row, size_t(p.entries)*sizeof(*values),
                           size_t(p.entries)*sizeof(*indices), (size_t(p.rows.count)+1)*sizeof(*offsets)};
        MatrixView view;
        status = native::read_rows(p, staging, p.bytes, p.rows, dest, &view);
        if (status != Status::ok) return status;
        if (view.entries != p.entries) return Status::invalid_data;
        for (size_t j = 0; j < p.rows.count; ++j) offsets[row+j] += entry;
        row += size_t(p.rows.count);
        entry += size_t(p.entries);
    }
    offsets[row] = entry;
    *out = {{part.rows,{0,part.columns}}, Layout::csr, ScalarType::f16, ScalarType::u32, ScalarType::u64,
            part.validation, values, indices, offsets, 0, 0, part.entries};
    return Status::ok;
}

} // namespace cellerator::io::autoload::detail

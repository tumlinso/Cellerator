#pragma once

#include <Cellerator/io/autoload_tuning.hh>
#include <Cellerator/io/native.hh>

namespace cellerator::io::autoload::detail {

// Sort selected indices. Logical order finds adjacent original ranges
// independently of the persisted physical scheduling order.
inline void sort_manifest_indices(const native::ManifestEntry *entries, size_t *order,
                                  size_t count, bool logical, const uint64_t *demand = nullptr) noexcept {
    const auto before = [entries, demand, logical](size_t i, size_t j) noexcept {
        const auto &a = entries[i].part, &b = entries[j].part;
        if (!logical) {
            if (demand && demand[i] != demand[j]) return demand[i] > demand[j];
            if (a.layout != b.layout) return a.layout == native::PartLayout::sliced_ell;
            if (a.slice_rows != b.slice_rows) return a.slice_rows < b.slice_rows;
            const auto aw = a.rows.count ? a.slots/a.rows.count : 0;
            const auto bw = b.rows.count ? b.slots/b.rows.count : 0;
            if (aw != bw) return aw < bw;
        }
        if (a.source != b.source) return a.source < b.source;
        if (a.source_generation != b.source_generation) return a.source_generation < b.source_generation;
        if (a.rows.first != b.rows.first) return a.rows.first < b.rows.first;
        return i < j;
    };
    const auto sift = [order, &before](size_t root, size_t n) noexcept {
        const auto index = order[root];
        while (root < n/2) {
            size_t child = 2*root+1;
            if (child+1 < n && before(order[child], order[child+1])) ++child;
            if (!before(index, order[child])) break;
            order[root] = order[child];
            root = child;
        }
        order[root] = index;
    };
    for (size_t i = count/2; i; --i) sift(i-1, count);
    for (size_t i = count; i > 1;) {
        --i;
        const auto last = order[i];
        order[i] = order[0];
        order[0] = last;
        sift(0, i);
    }
}

// The output directory encodes physical order. Snapshot ownership and
// publication are the caller's responsibility. The two directories and
// index scratch are disjoint.
inline bool order_manifest_entries(const native::ManifestEntry *entries, size_t count,
                                   const uint64_t *demand, size_t *order,
                                   native::ManifestEntry *out) noexcept {
    if ((!entries || !order || !out || entries == out) && count) return false;
    for (size_t i = 0; i < count; ++i) order[i] = i;
    sort_manifest_indices(entries,order,count,false,demand);
    bool changed = false;
    for (size_t i = 0; i < count; ++i) {
        out[i] = entries[order[i]];
        changed |= order[i] != i;
    }
    return changed;
}

// Scratch and replacement storage borrow disjoint regions. Repack from the
// old bundle's persisted FP16 values and retain its logical coordinates.
inline Status repack_part(const native::PartInfo &old, const void *old_payload, size_t old_bytes,
                          uint64_t revision, TuningSchedule s, Buffers csr_scratch,
                          void *pack_workspace, size_t pack_bytes, void *new_payload,
                          size_t new_bytes, native::PartInfo *out) noexcept {
    if (!out || !revision || revision <= old.revision || old_payload == new_payload
        || (s.layout != TuningLayout::csr && s.layout != TuningLayout::sliced_ell))
        return Status::invalid_argument;
    MatrixView view;
    const auto status = native::read_rows(old, old_payload, old_bytes, old.rows, csr_scratch, &view);
    if (status != Status::ok) return status;
    auto info = old;
    info.revision = revision;
    info.layout = s.layout == TuningLayout::csr ? native::PartLayout::csr : native::PartLayout::sliced_ell;
    const layout::SlicedEllPackOptions options{s.slice_rows, s.sort_window, s.sort_window != 0, false};
    const auto result = native::pack(view, &info, options, pack_workspace, pack_bytes, new_payload, new_bytes);
    if (result == Status::ok) *out = info;
    return result;
}

} // namespace cellerator::io::autoload::detail

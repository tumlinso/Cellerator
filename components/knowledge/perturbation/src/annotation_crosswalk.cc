#include <Cellerator/knowledge/perturbation/annotation_crosswalk.hh>

namespace cellerator::knowledge::perturbation {
namespace {

using annotation::AnnotationText;

bool valid_id(AnnotationText key) noexcept {
    return key.data && key.size && !__builtin_memchr(key.data, 0, key.size);
}

int compare(AnnotationText a, AnnotationText b) noexcept {
    const size_t n = a.size < b.size ? a.size : b.size;
    const int prefix = n ? __builtin_memcmp(a.data, b.data, n) : 0;
    return prefix ? prefix : a.size < b.size ? -1 : a.size > b.size;
}

const char* mapped_id(AnnotationCrosswalk map, AnnotationText id) noexcept {
    size_t lo = 0, hi = map.count;
    while (lo < hi) {
        const size_t mid = lo + (hi-lo)/2;
        if (compare(map.entries[mid].canonical_id, id) < 0) lo = mid + 1;
        else hi = mid;
    }
    return lo < map.count && !compare(map.entries[lo].canonical_id, id)
        ? map.entries[lo].catalog_id : nullptr;
}

} // namespace

BindStatus bind_annotation_crosswalk(
    const KnowledgeCatalogView& catalog, annotation::AnnotationAxis axis,
    AnnotationCrosswalk map, AnnotationCrosswalkStorage storage,
    BoundAnnotationAxis* out, structure::LogicalAxis model) noexcept {
    if (!out) return BindStatus::invalid_argument;
    *out = {};
    if (!map.catalog_revision || !*map.catalog_revision || !map.revision || !*map.revision
        || (map.count && !map.entries)) return BindStatus::invalid_argument;
    if (!catalog.revision || !*catalog.revision) return BindStatus::invalid_catalog;
    if (__builtin_strcmp(map.catalog_revision, catalog.revision)) return BindStatus::catalog_mismatch;
    if (!annotation::same_reference(axis.reference.identity, map.reference))
        return BindStatus::invalid_axis;

    const bool bound_model = model.extent || structure::valid_identity(model.domain)
        || structure::valid_identity(model.logical_order);
    const auto [rows, count] = axis.reference.catalog;
    if (axis.count > UINT32_MAX || (axis.count && !axis.matches) || (count && !rows))
        return BindStatus::invalid_axis;
    if (bound_model && (!structure::valid_logical_axis(model) || model.extent != axis.count))
        return BindStatus::invalid_axis;
    const uint32_t n = uint32_t(axis.count);
    if (n && (storage.capacity < n || !storage.keys || !storage.order
              || !storage.entities || !storage.matches)) return BindStatus::insufficient_storage;
    for (size_t i = 0; i < map.count; ++i) {
        const auto& entry = map.entries[i];
        if (!valid_id(entry.canonical_id) || !entry.catalog_id || !*entry.catalog_id
            || (i && compare(map.entries[i-1].canonical_id, entry.canonical_id) >= 0))
            return BindStatus::invalid_argument;
    }
    using annotation::AnnotationMatch;
    for (uint32_t i = 0; i < n; ++i) {
        const auto match = axis.matches[i];
        if (match.status > AnnotationMatch::ambiguous
            || (match.status == AnnotationMatch::mapped
                && (match.record >= count || !valid_id(rows[match.record].id))))
            return BindStatus::invalid_axis;
        const char* id = match.status == AnnotationMatch::mapped
            ? mapped_id(map, rows[match.record].id) : nullptr;
        storage.keys[i] = {EntityKind::gene, map.reference.taxon, id};
    }
    const auto status = resolve_features(catalog, storage.keys, n, storage.entities,
                                         storage.matches, storage.order, storage.capacity);
    if (status != BindStatus::success) return status;
    for (uint32_t i = 0; i < n; ++i)
        if (axis.matches[i].status == AnnotationMatch::ambiguous)
            storage.matches[i] = MatchStatus::ambiguous;
    *out = {axis, map, {catalog, storage.entities, n, storage.matches, model, map.revision}};
    return BindStatus::success;
}

} // namespace cellerator::knowledge::perturbation

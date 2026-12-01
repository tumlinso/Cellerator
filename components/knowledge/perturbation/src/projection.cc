#include <Cellerator/knowledge/perturbation/projection.hh>
#include <Cellerator/geometry/discovery/gene_candidate_hash.cuh>
#include <Cellerator/layout/projection/family/forward_relation_apply_v1.hh>

namespace cellerator::knowledge::perturbation {
namespace {

using geometry::discovery::gene_candidates::detail::splitmix64_v1;

bool same_revision(const char* a, const char* b) noexcept {
    return a == b || (a && b && !__builtin_strcmp(a, b));
}

bool same_features(FeatureAxis bound, FeatureAxis model) noexcept {
    const auto& a = bound.model_axis;
    const auto& b = model.model_axis;
    if (!structure::valid_logical_axis(b) || a.extent != bound.count || b.extent != model.count
        || !structure::same_identity(a.domain, b.domain)
        || !structure::same_identity(a.logical_order, b.logical_order)
        || bound.count != model.count || (bound.count && (!bound.entities || !model.entities)))
        return false;
    for (uint32_t i = 0; i < bound.count; ++i) {
        if (bound.entities[i] != model.entities[i]) return false;
        if (model.resolved_matches) {
            const auto match = bound.resolved_matches ? bound.resolved_matches[i]
                : bound.entities[i] == invalid_index ? MatchStatus::missing : MatchStatus::mapped;
            if (model.resolved_matches[i] != match) return false;
        }
    }
    return true;
}

bool matches_realization(const execution::persistent_axis_identity& realization,
                         structure::LogicalAxis axis) noexcept {
    return execution::validate_persistent_axis_identity(realization) == execution::biological_validation_code::ok
        && structure::same_identity(realization.domain, axis.domain)
        && structure::same_identity(realization.order, axis.logical_order);
}

uint64_t hash_text(const char* text, uint64_t seed) noexcept {
    if (!text) return splitmix64_v1(seed);
    for (const char* ch = text; *ch; ++ch) seed = splitmix64_v1(seed ^ uint8_t(*ch));
    return splitmix64_v1(seed + 1);
}

uint64_t hash_axis(FeatureAxis axis, uint64_t seed) noexcept {
    const auto& model = axis.model_axis;
    seed = splitmix64_v1(seed ^ model.domain.low);
    seed = splitmix64_v1(seed ^ model.domain.high);
    seed = splitmix64_v1(seed ^ model.logical_order.low);
    seed = splitmix64_v1(seed ^ model.logical_order.high);
    for (uint32_t i = 0; i < axis.count; ++i) {
        seed = splitmix64_v1(seed ^ axis.entities[i]);
    }
    return hash_text(axis.mapping_revision, seed);
}

uint64_t hash_realization(const execution::persistent_axis_identity& axis, uint64_t seed) noexcept {
    seed = splitmix64_v1(seed ^ axis.geometry.low);
    seed = splitmix64_v1(seed ^ axis.geometry.high);
    seed = splitmix64_v1(seed ^ axis.partition.low);
    return splitmix64_v1(seed ^ axis.partition.high);
}

} // namespace

ProjectionStatus project_regulatory(const RegulatoryView& bound, const ProjectionAxes& axes,
                                    ProjectionScope scope,
                                    layout::projection::family::forward_relation_apply_view_v1& out) noexcept {
    out = {};
    if (!structure::valid_identity(scope.identity) || !structure::valid_epoch(scope.epoch))
        return ProjectionStatus::invalid_scope;

    const auto& catalog = bound.catalog;
    if (!catalog.revision || !*catalog.revision
        || !same_revision(catalog.revision, bound.source_axis.catalog_revision)
        || !same_revision(catalog.revision, bound.target_axis.catalog_revision)
        || !same_revision(catalog.revision, axes.source.catalog_revision)
        || !same_revision(catalog.revision, axes.target.catalog_revision)
        || !same_revision(bound.source_axis.mapping_revision, axes.source.mapping_revision)
        || !same_revision(bound.target_axis.mapping_revision, axes.target.mapping_revision))
        return ProjectionStatus::catalog_mismatch;
    if (!same_features(bound.source_axis, axes.source) || !same_features(bound.target_axis, axes.target)
        || !matches_realization(axes.source_realization, axes.source.model_axis)
        || !matches_realization(axes.target_realization, axes.target.model_axis))
        return ProjectionStatus::axis_mismatch;

    const uint32_t f = axes.source.count, t = axes.target.count, e = bound.edge_count;
    const auto *offsets = bound.target_offsets;
    const auto *sources = bound.source_indices;
    const auto *ids = bound.logical_edge_ids;
    const auto *assertion_offsets = bound.edge_assertion_offsets;
    if (!offsets || !assertion_offsets || offsets[0] || offsets[t] != e
        || assertion_offsets[0] || assertion_offsets[e] != bound.assertion_count
        || (e && (!f || !t || !sources || !ids || !bound.assertion_indices || !catalog.assertions
                  || !bound.source_matches || !bound.target_matches)))
        return ProjectionStatus::invalid_relation;

    uint64_t low = hash_axis(axes.source, hash_text(catalog.revision, scope.identity.low));
    uint64_t high = hash_axis(axes.target, hash_text(catalog.revision, scope.identity.high));
    for (uint32_t j = 0; j < t; ++j) {
        const uint64_t begin = offsets[j], end = offsets[j + 1];
        if (begin > end || end > e) return ProjectionStatus::invalid_relation;
        low = splitmix64_v1(low ^ end);
        for (uint64_t k = begin; k < end; ++k) {
            const uint64_t i = sources[k];
            const uint32_t first = assertion_offsets[k], last = assertion_offsets[k + 1];
            if (i >= f || ids[k] != k || (k != begin && sources[k - 1] >= i)
                || bound.source_matches[i] != MatchStatus::mapped || bound.target_matches[j] != MatchStatus::mapped
                || first >= last || last > bound.assertion_count)
                return ProjectionStatus::invalid_relation;
            low = splitmix64_v1(low ^ i);
            for (uint32_t a = first; a < last; ++a) {
                const uint32_t index = bound.assertion_indices[a];
                if (index >= catalog.assertion_count) return ProjectionStatus::invalid_relation;
                const auto& assertion = catalog.assertions[index];
                if (assertion.regulator != axes.source.entities[i] || assertion.target != axes.target.entities[j])
                    return ProjectionStatus::invalid_relation;
                high = splitmix64_v1(high + index);
            }
        }
    }
    if (!e) return ProjectionStatus::empty;
    if (!low && !high) high = 1u;

    out.family.family_identity = {scope.identity.low, scope.identity.high};
    out.family.exact_support_identity = {low, high};
    out.family.structure_identity = scope.identity;
    out.family.structure_epoch = scope.epoch;
    out.family.source_axis = axes.source_realization;
    out.family.destination_axis = axes.target_realization;
    out.family.logical_edge_order = {low, high};
    out.family.logical_edge_count = e;
    const uint64_t physical_low = hash_realization(axes.source_realization, low);
    const uint64_t physical_high = hash_realization(axes.target_realization, high);
    out.projection_identity = {physical_low, physical_high + (!physical_low && !physical_high)};
    out.physical_edge_order = out.family.logical_edge_order;
    out.destination_offsets = offsets;
    out.source_indices = sources;
    out.logical_edge_ids = ids;
    out.source_count = f;
    out.destination_count = t;
    out.logical_edge_count = e;
    return ProjectionStatus::success;
}

} // namespace cellerator::knowledge::perturbation

#include <Cellerator/knowledge/perturbation/binding.hh>

#include "sort.hh"

namespace cellerator::knowledge::perturbation {
namespace {

constexpr uint32_t pending = invalid_index - 1;

bool valid_catalog(const KnowledgeCatalogView& c) noexcept {
    return c.revision && *c.revision && (!c.source_count || c.sources) && (!c.entity_count || c.entities)
        && (!c.membership_count || c.memberships) && (!c.assertion_count || c.assertions)
        && (!c.citation_count || c.citations) && (!c.summation_count || c.summations);
}

bool same_revision(const KnowledgeCatalogView& c, FeatureAxis axis) noexcept {
    return axis.catalog_revision && (axis.catalog_revision == c.revision
                                  || !__builtin_strcmp(axis.catalog_revision, c.revision));
}

bool within(Range r, uint32_t count) noexcept {
    return r.begin <= count && r.count <= count - r.begin;
}

bool group(EntityKind kind) noexcept {
    return kind == EntityKind::complex || kind == EntityKind::defined_set
        || kind == EntityKind::candidate_set || kind == EntityKind::open_set;
}

int compare(FeatureKey a, FeatureKey b) noexcept {
    if (a.kind != b.kind) return a.kind < b.kind ? -1 : 1;
    if (a.taxon != b.taxon) return a.taxon < b.taxon ? -1 : 1;
    if (!a.id || !b.id) return a.id ? 1 : b.id ? -1 : 0;
    return __builtin_strcmp(a.id, b.id);
}

using detail::sort;

BindStatus map_axis(const KnowledgeCatalogView& c, FeatureAxis axis, uint32_t taxon,
                    AxisPosition* map, MatchStatus* matches) noexcept {
    if (axis.count && !axis.entities) return BindStatus::invalid_axis;
    const auto& model = axis.model_axis;
    if ((structure::valid_identity(model.domain) || structure::valid_identity(model.logical_order) || model.extent)
        && (!structure::valid_logical_axis(model) || model.extent != axis.count))
        return BindStatus::invalid_axis;
    for (uint32_t e = 0; e < c.entity_count; ++e) map[e] = {};
    for (uint32_t i = 0; i < axis.count; ++i) {
        const uint32_t e = axis.entities[i];
        if (e == invalid_index) {
            if (axis.resolved_matches && axis.resolved_matches[i] == MatchStatus::ambiguous)
                return BindStatus::ambiguous_axis;
            continue;
        }
        if (e >= c.entity_count) return BindStatus::invalid_axis;
        const auto& entity = c.entities[e];
        if (taxon && (entity.kind != EntityKind::gene || entity.taxon != taxon))
            return BindStatus::invalid_axis;
        auto& p = map[e];
        p = p.match == MatchStatus::missing ? AxisPosition{i, MatchStatus::mapped}
                                           : AxisPosition{invalid_index, MatchStatus::ambiguous};
    }
    for (uint32_t i = 0; i < axis.count; ++i) {
        const uint32_t e = axis.entities[i];
        matches[i] = e == invalid_index ? MatchStatus::missing : map[e].match;
    }
    return BindStatus::success;
}

} // namespace

BindStatus resolve_features(const KnowledgeCatalogView& catalog, const FeatureKey* keys,
                            uint32_t count, uint32_t* entities, MatchStatus* matches,
                            uint32_t* order, uint32_t capacity) noexcept {
    if (!valid_catalog(catalog)) return BindStatus::invalid_catalog;
    if (!count) return BindStatus::success;
    if (!keys) return BindStatus::invalid_axis;
    if (!entities || !matches || !order || capacity < count)
        return BindStatus::insufficient_storage;
    for (uint32_t i = 0; i < count; ++i) {
        order[i] = i;
        entities[i] = invalid_index;
        matches[i] = MatchStatus::missing;
    }
    sort(order, count, [keys](uint32_t a, uint32_t b) noexcept {
        return compare(keys[a], keys[b]) < 0;
    });

    for (uint32_t e = 0; e < catalog.entity_count; ++e) {
        const auto& entity = catalog.entities[e];
        if (!entity.id || !*entity.id) return BindStatus::invalid_catalog;
        const FeatureKey key{entity.kind, entity.taxon, entity.id};
        uint32_t lo = 0, hi = count;
        while (lo < hi) {
            const uint32_t mid = lo + (hi - lo) / 2;
            if (compare(keys[order[mid]], key) < 0) lo = mid + 1;
            else hi = mid;
        }
        if (lo == count || compare(keys[order[lo]], key)) continue;
        const uint32_t i = order[lo];
        const bool unique = matches[i] == MatchStatus::missing;
        matches[i] = unique ? MatchStatus::mapped : MatchStatus::ambiguous;
        entities[i] = unique ? e : invalid_index;
    }
    for (uint32_t j = 0; j < count;) {
        const uint32_t i = order[j++];
        while (j < count && !compare(keys[i], keys[order[j]])) {
            entities[order[j]] = entities[i];
            matches[order[j++]] = matches[i];
        }
    }
    return BindStatus::success;
}

RegulatoryRequirements regulatory_requirements(const KnowledgeCatalogView& catalog,
                                               FeatureAxis sources, FeatureAxis targets,
                                               const RegulatorySelection* selection) noexcept {
    const uint32_t n = selection && selection->count < catalog.assertion_count
                     ? selection->count : catalog.assertion_count;
    return {uint64_t(targets.count) + 1, n, uint64_t(n) + 1, n, sources.count,
            targets.count, catalog.entity_count, n};
}

BindStatus bind_regulatory(const KnowledgeCatalogView& catalog, uint32_t taxon,
                            FeatureAxis sources, FeatureAxis targets,
                            RegulatoryStorage s, RegulatoryView* out,
                            const RegulatorySelection* selection) noexcept {
    if (!out) return BindStatus::invalid_argument;
    *out = {};
    if (!valid_catalog(catalog)) return BindStatus::invalid_catalog;
    if (!same_revision(catalog, sources) || !same_revision(catalog, targets))
        return BindStatus::catalog_mismatch;
    if (!taxon) return BindStatus::invalid_axis;
    const uint32_t selected = selection ? selection->count : catalog.assertion_count;
    if (selection) {
        if (!selection->catalog_revision || __builtin_strcmp(selection->catalog_revision, catalog.revision))
            return BindStatus::catalog_mismatch;
        if (selected > catalog.assertion_count || (selected && !selection->assertions))
            return BindStatus::invalid_argument;
        for (uint32_t i = 0; i < selected; ++i) {
            const auto ordinal = selection->assertions[i];
            if (ordinal >= catalog.assertion_count || (i && ordinal <= selection->assertions[i - 1]))
                return BindStatus::invalid_argument;
        }
    }
    if (!s.target_offsets || s.target_offset_capacity < uint64_t(targets.count) + 1
        || !s.edge_assertion_offsets || !s.edge_assertion_offset_capacity
        || (sources.count && (!s.source_matches || s.source_match_capacity < sources.count))
        || (targets.count && (!s.target_matches || s.target_match_capacity < targets.count))
        || (catalog.entity_count && (!s.source_map || !s.target_map
                                    || s.entity_map_capacity < catalog.entity_count)))
        return BindStatus::insufficient_storage;

    auto status = map_axis(catalog, sources, taxon, s.source_map, s.source_matches);
    if (status != BindStatus::success) return status;
    status = map_axis(catalog, targets, taxon, s.target_map, s.target_matches);
    if (status != BindStatus::success) return status;

    RegulatoryDiagnostics diagnostics{};
    uint32_t n = 0;
    for (uint32_t i = 0; i < selected; ++i) {
        const uint32_t a = selection ? selection->assertions[i] : i;
        const auto& assertion = catalog.assertions[a];
        if (assertion.regulator >= catalog.entity_count || assertion.target >= catalog.entity_count
            || assertion.source >= catalog.source_count || !assertion.source_row
            || assertion.mode > RegulatoryMode::repression
            || !within(assertion.citations, catalog.citation_count))
            return BindStatus::invalid_catalog;
        const auto& regulator = catalog.entities[assertion.regulator];
        const auto& target = catalog.entities[assertion.target];
        if (regulator.kind != EntityKind::gene || target.kind != EntityKind::gene
            || regulator.taxon != target.taxon || !regulator.taxon)
            return BindStatus::invalid_catalog;
        if (regulator.taxon != taxon) continue;
        const auto a_src = s.source_map[assertion.regulator];
        const auto a_dst = s.target_map[assertion.target];
        if (a_src.match == MatchStatus::ambiguous || a_dst.match == MatchStatus::ambiguous) {
            ++diagnostics.ambiguous_assertions;
        } else if (a_src.match == MatchStatus::missing || a_dst.match == MatchStatus::missing) {
            ++diagnostics.missing_assertions;
        } else {
            if (!s.candidates || n == s.candidate_capacity) return BindStatus::insufficient_storage;
            s.candidates[n++] = {a_src.feature, a_dst.feature, a};
        }
    }
    if (n && (!s.assertion_indices || n > s.assertion_capacity))
        return BindStatus::insufficient_storage;
    sort(s.candidates, n, [](RegulatoryCandidate a, RegulatoryCandidate b) noexcept {
        if (a.target != b.target) return a.target < b.target;
        if (a.source != b.source) return a.source < b.source;
        return a.assertion < b.assertion;
    });

    uint32_t edges = 0, row = 0;
    s.target_offsets[0] = 0;
    for (uint32_t k = 0; k < n; ++k) {
        const auto& entry = s.candidates[k];
        s.assertion_indices[k] = entry.assertion;
        if (k && entry.source == s.candidates[k - 1].source
              && entry.target == s.candidates[k - 1].target) continue;
        if (!s.source_indices || !s.logical_edge_ids || edges == s.edge_capacity
            || uint64_t(edges) + 1 >= s.edge_assertion_offset_capacity)
            return BindStatus::insufficient_storage;
        while (row < entry.target) s.target_offsets[++row] = edges;
        s.source_indices[edges] = entry.source;
        s.logical_edge_ids[edges] = edges;
        s.edge_assertion_offsets[edges++] = k;
    }
    while (row < targets.count) s.target_offsets[++row] = edges;
    s.edge_assertion_offsets[edges] = n;
    *out = {catalog, taxon, sources, targets, s.target_offsets, s.source_indices,
            s.logical_edge_ids, s.edge_assertion_offsets, s.assertion_indices,
            s.source_matches, s.target_matches, edges, n, diagnostics};
    return BindStatus::success;
}

ComplexRequirements complex_requirements(const KnowledgeCatalogView& catalog,
                                         FeatureAxis axis) noexcept {
    return {catalog.entity_count, catalog.membership_count, axis.count, catalog.entity_count};
}

BindStatus bind_complex(const KnowledgeCatalogView& catalog, uint32_t root_entity,
                       FeatureAxis axis, ComplexStorage s, ComplexView* out) noexcept {
    if (!out) return BindStatus::invalid_argument;
    *out = {};
    const uint32_t entities = catalog.entity_count;
    if (!valid_catalog(catalog) || entities > pending) return BindStatus::invalid_catalog;
    if (!same_revision(catalog, axis)) return BindStatus::catalog_mismatch;
    if (root_entity >= entities || !group(catalog.entities[root_entity].kind))
        return BindStatus::invalid_complex;
    if (!s.feature_map || !s.entity_nodes || !s.stack || s.entity_capacity < entities
        || (axis.count && (!s.feature_matches || s.feature_match_capacity < axis.count)))
        return BindStatus::insufficient_storage;
    const auto status = map_axis(catalog, axis, 0, s.feature_map, s.feature_matches);
    if (status != BindStatus::success) return status;

    for (uint32_t e = 0; e < entities; ++e) s.entity_nodes[e] = invalid_index;
    uint32_t depth = 1, nodes = 0, links = 0;
    s.stack[0] = {root_entity, 0};
    s.entity_nodes[root_entity] = pending;
    while (depth) {
        auto& top = s.stack[depth - 1];
        const uint32_t e = top.entity;
        const auto& entity = catalog.entities[e];
        const Range children = entity.membership;
        if (!top.next && (!within(children, catalog.membership_count)
            || !within(entity.citations, catalog.citation_count)
            || !within(entity.summations, catalog.summation_count)
            || entity.source >= catalog.source_count))
            return BindStatus::invalid_catalog;
        if (top.next < children.count) {
            const auto& link = catalog.memberships[children.begin + top.next++];
            if (link.child >= entities || link.role > MembershipRole::candidate)
                return BindStatus::invalid_catalog;
            const uint32_t state = s.entity_nodes[link.child];
            if (state == pending) return BindStatus::cycle;
            if (state == invalid_index) {
                s.entity_nodes[link.child] = pending;
                s.stack[depth++] = {link.child, 0};
            }
            continue;
        }

        if (!s.nodes || nodes == s.node_capacity
            || (children.count && (!s.memberships || children.count > s.membership_capacity - links)))
            return BindStatus::insufficient_storage;
        auto match = s.feature_map[e];
        if (match.match == MatchStatus::missing && (group(entity.kind) || children.count))
            match.match = MatchStatus::structural;
        s.entity_nodes[e] = nodes;
        s.nodes[nodes++] = {e, match.feature, match.match, {links, children.count}};
        for (uint32_t j = 0; j < children.count; ++j) {
            const auto& link = catalog.memberships[children.begin + j];
            s.memberships[links++] = {s.entity_nodes[link.child], link.role, link.count};
        }
        --depth;
    }
    *out = {catalog, axis, s.nodes, s.memberships, s.feature_matches, nodes, links,
            s.entity_nodes[root_entity]};
    return BindStatus::success;
}

} // namespace cellerator::knowledge::perturbation

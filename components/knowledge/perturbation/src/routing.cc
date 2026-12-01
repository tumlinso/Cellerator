#include <Cellerator/knowledge/perturbation/routing.hh>

#include "sort.hh"

namespace cellerator::knowledge::perturbation {
namespace {

namespace dependency = geometry::dependency;
using structure::same_identity;
using structure::valid_identity;

bool same_text(const char* a, const char* b) noexcept {
    return a == b || (a && b && !__builtin_strcmp(a, b));
}

bool within(Range range, uint32_t count) noexcept {
    return range.begin <= count && range.count <= count - range.begin;
}

template<class Tag>
bool identity_less(structure::persistent_identity<Tag> a,
                   structure::persistent_identity<Tag> b) noexcept {
    return a.high == b.high ? a.low < b.low : a.high < b.high;
}

bool position_less(RoutePosition a, RoutePosition b) noexcept {
    return a.axis == b.axis ? a.coordinate < b.coordinate : a.axis < b.axis;
}

RouteCode resolve_coordinate(RouteCoordinate key, const RouteAxis* axes, uint32_t axis_count,
                             const RouteAxisEntry* index, uint32_t count,
                             RoutePosition& out) noexcept {
    uint32_t axis = 0;
    while (axis < axis_count && !same_identity(axes[axis].identity, key.axis)) ++axis;
    if (axis == axis_count || key.entity == invalid_index) return RouteCode::missing_coordinate;

    uint32_t lo = 0, hi = count;
    while (lo < hi) {
        const uint32_t m = lo + (hi - lo) / 2;
        const auto& entry = index[m];
        if (entry.axis < axis || (entry.axis == axis && entry.entity < key.entity))
            lo = m + 1;
        else hi = m;
    }
    if (lo == count || index[lo].axis != axis || index[lo].entity != key.entity)
        return RouteCode::missing_coordinate;
    if (lo + 1 < count && index[lo + 1].axis == axis && index[lo + 1].entity == key.entity)
        return RouteCode::ambiguous_coordinate;
    out = {axis, index[lo].coordinate};
    return RouteCode::success;
}

bool valid_condition(RouteCondition condition, uint32_t read_count) noexcept {
    switch (condition.kind) {
    case RouteConditionKind::unspecified:
    case RouteConditionKind::unconditional:
        return !valid_identity(condition.identity) && !condition.reads.begin && !condition.reads.count;
    case RouteConditionKind::declared:
        return valid_identity(condition.identity) && within(condition.reads, read_count);
    }
    return false;
}

bool same_reads(Range a, Range b, const RoutePosition* reads) noexcept {
    if (a.count != b.count) return false;
    for (uint32_t i = 0; i < a.count; ++i) {
        const auto p = reads[a.begin + i], q = reads[b.begin + i];
        if (p.axis != q.axis || p.coordinate != q.coordinate) return false;
    }
    return true;
}

} // namespace

RouteStatus route_requirements(const RouteDeclarations& d, const RouteAxis* axes,
                               uint32_t axis_count, RouteRequirements& out) noexcept {
    out = {};
    if (axis_count && !axes) return {RouteCode::invalid_argument, 0};
    uint32_t entries = 0;
    for (uint32_t a = 0; a < axis_count; ++a) {
        if (axes[a].features.count > UINT32_MAX - entries)
            return {RouteCode::insufficient_capacity, a};
        entries += axes[a].features.count;
    }
    out = {d.mechanism_count, d.participant_count, d.condition_read_count, entries, d.mechanism_count};
    return {};
}

RouteStatus bind_routes(const KnowledgeCatalogView& catalog, const RouteDeclarations& d,
                        const RouteAxis* axes, uint32_t axis_count,
                        const dependency::Applicability& requested, RouteStorage s,
                        RouteView& out) noexcept {
    out = {};
    if (!catalog.revision || !*catalog.revision || (catalog.entity_count && !catalog.entities))
        return {RouteCode::invalid_catalog, 0};
    if (!same_text(catalog.revision, d.catalog_revision))
        return {RouteCode::catalog_mismatch, 0};
    if (!valid_identity(d.identity) || !dependency::valid(d.applicability)
        || !dependency::same_applicability(d.applicability, requested)
        || d.coverage > dependency::Coverage::partial_knowledge
        || d.authority > dependency::Knowledge::optimization_hint)
        return {RouteCode::invalid_scope, 0};
    if ((d.mechanism_count && !d.mechanisms) || (d.participant_count && !d.participants)
        || (d.condition_read_count && !d.condition_reads) || (d.evidence_count && !d.evidence)
        || (d.source_count && !d.sources))
        return {RouteCode::invalid_argument, 0};

    RouteRequirements n;
    if (const auto status = route_requirements(d, axes, axis_count, n); !status) return status;
    if ((n.mechanisms && (!s.mechanisms || s.mechanism_capacity < n.mechanisms))
        || (n.participants && (!s.participants || s.participant_capacity < n.participants))
        || (n.condition_reads && (!s.condition_reads || s.condition_capacity < n.condition_reads))
        || (n.axis_entries && (!s.axis_entries || s.axis_entry_capacity < n.axis_entries))
        || (n.condition_order && (!s.condition_order || s.condition_order_capacity < n.condition_order)))
        return {RouteCode::insufficient_capacity, 0};

    uint32_t entries = 0;
    bool resolved_axes = true;
    for (uint32_t a = 0; a < axis_count; ++a) {
        const auto& axis = axes[a];
        const auto& f = axis.features;
        if (!same_text(f.catalog_revision, catalog.revision)) return {RouteCode::catalog_mismatch, a};
        if (!valid_identity(axis.identity) || !structure::valid_logical_axis(f.model_axis)
            || f.model_axis.extent != f.count || (f.count && !f.entities))
            return {RouteCode::invalid_axis, a};
        for (uint32_t b = 0; b < a; ++b)
            if (same_identity(axes[b].identity, axis.identity)) return {RouteCode::invalid_axis, a};

        for (uint32_t i = 0; i < f.count; ++i) {
            const uint32_t entity = f.entities[i];
            const auto match = f.resolved_matches ? f.resolved_matches[i]
                             : entity == invalid_index ? MatchStatus::missing : MatchStatus::mapped;
            if (match == MatchStatus::ambiguous) return {RouteCode::ambiguous_coordinate, a};
            if (match == MatchStatus::missing && entity == invalid_index) {
                resolved_axes = false;
                continue;
            }
            if (match != MatchStatus::mapped || entity >= catalog.entity_count)
                return {RouteCode::invalid_axis, a};
            s.axis_entries[entries++] = {a, entity, i};
        }
    }
    detail::sort(s.axis_entries, entries, [](RouteAxisEntry a, RouteAxisEntry b) noexcept {
        return a.axis == b.axis ? a.entity < b.entity : a.axis < b.axis;
    });
    for (uint32_t i = 1; resolved_axes && i < entries; ++i) {
        const auto a = s.axis_entries[i - 1], b = s.axis_entries[i];
        resolved_axes = a.axis != b.axis || a.entity != b.entity;
    }
    const auto resolve = [&](RouteCoordinate coord, RoutePosition& position) noexcept {
        return resolve_coordinate(coord, axes, axis_count, s.axis_entries, entries, position);
    };

    uint32_t conditions = 0;
    for (uint32_t i = 0; i < d.mechanism_count; ++i) {
        const auto& m = d.mechanisms[i];
        if (!valid_identity(m.identity) || !within(m.participants, d.participant_count))
            return {RouteCode::invalid_mechanism, i};
        if (!m.evidence.count || !within(m.evidence, d.evidence_count))
            return {RouteCode::invalid_evidence, i};
        if (!valid_condition(m.condition, d.condition_read_count))
            return {RouteCode::invalid_condition, i};

        for (uint32_t j = m.evidence.begin; j < m.evidence.begin + m.evidence.count; ++j) {
            const auto& record = d.evidence[j];
            if (record.source >= d.source_count || !record.record || !*record.record)
                return {RouteCode::invalid_evidence, i};
            const auto& source = d.sources[record.source];
            if (!source.url || !*source.url || !source.release || !*source.release
                || !source.sha256 || !*source.sha256)
                return {RouteCode::invalid_evidence, i};
        }
        for (uint32_t j = m.participants.begin; j < m.participants.begin + m.participants.count; ++j) {
            const auto& participant = d.participants[j];
            if (!valid_identity(participant.role)) return {RouteCode::invalid_mechanism, i};
            auto& bound = s.participants[j];
            bound.role = participant.role;
            if (const auto code = resolve(participant.read, bound.read); code != RouteCode::success)
                return {code, i};
        }
        const auto reads = m.condition.reads;
        for (uint32_t j = reads.begin; j < reads.begin + reads.count; ++j)
            if (const auto code = resolve(d.condition_reads[j], s.condition_reads[j]); code != RouteCode::success)
                return {code, i};

        RoutePosition output;
        if (const auto code = resolve(m.output, output); code != RouteCode::success)
            return {code, i};
        s.mechanisms[i] = {m.identity, output, m.participants, m.condition, m.evidence, i};
        if (m.condition.kind == RouteConditionKind::declared) s.condition_order[conditions++] = i;
    }

    detail::sort(s.condition_order, conditions, [m = d.mechanisms](uint32_t a, uint32_t b) noexcept {
        return identity_less(m[a].condition.identity, m[b].condition.identity);
    });
    for (uint32_t i = 1; i < conditions; ++i) {
        const auto a = d.mechanisms[s.condition_order[i - 1]].condition;
        const auto b = d.mechanisms[s.condition_order[i]].condition;
        if (same_identity(a.identity, b.identity) && !same_reads(a.reads, b.reads, s.condition_reads))
            return {RouteCode::invalid_condition, s.condition_order[i]};
    }

    detail::sort(s.mechanisms, n.mechanisms, [](const MechanismRoute& a, const MechanismRoute& b) noexcept {
        return identity_less(a.identity, b.identity);
    });
    for (uint32_t i = 1; i < n.mechanisms; ++i)
        if (same_identity(s.mechanisms[i - 1].identity, s.mechanisms[i].identity))
            return {RouteCode::invalid_mechanism, s.mechanisms[i].declaration};

    detail::sort(s.mechanisms, n.mechanisms, [](const MechanismRoute& a, const MechanismRoute& b) noexcept {
        return a.output.axis == b.output.axis && a.output.coordinate == b.output.coordinate
             ? a.declaration < b.declaration : position_less(a.output, b.output);
    });
    out = {catalog, d, axes, axis_count, s.mechanisms, s.participants, s.condition_reads, resolved_axes};
    return {};
}

Range routes_for_output(const RouteView& view, RoutePosition output) noexcept {
    if (output.axis >= view.axis_count || output.coordinate >= view.axes[output.axis].features.model_axis.extent)
        return {};
    uint32_t lo = 0, hi = view.declarations.mechanism_count;
    while (lo < hi) {
        const uint32_t m = lo + (hi - lo) / 2;
        if (position_less(view.mechanisms[m].output, output)) lo = m + 1;
        else hi = m;
    }
    const uint32_t begin = lo;
    hi = view.declarations.mechanism_count;
    while (lo < hi) {
        const uint32_t m = lo + (hi - lo) / 2;
        if (position_less(output, view.mechanisms[m].output)) hi = m;
        else lo = m + 1;
    }
    return {begin, lo - begin};
}

bool routes_match(const RouteView& view, const RouteDeclarations& d,
                  const RouteAxis* axes, uint32_t axis_count) noexcept {
    const auto& v = view.declarations;
    if (!valid_identity(v.identity) || !same_identity(v.identity, d.identity)
        || !dependency::same_applicability(v.applicability, d.applicability)
        || v.coverage != d.coverage || v.authority != d.authority
        || !same_text(v.catalog_revision, d.catalog_revision)
        || v.mechanisms != d.mechanisms || v.mechanism_count != d.mechanism_count
        || v.participants != d.participants || v.participant_count != d.participant_count
        || v.condition_reads != d.condition_reads || v.condition_read_count != d.condition_read_count
        || v.evidence != d.evidence || v.evidence_count != d.evidence_count
        || v.sources != d.sources || v.source_count != d.source_count
        || axis_count != view.axis_count || (axis_count && !axes)) return false;

    for (uint32_t i = 0; i < axis_count; ++i) {
        if (!same_identity(view.axes[i].identity, axes[i].identity)) return false;
        const auto& a = view.axes[i].features;
        const auto& b = axes[i].features;
        if (!same_identity(a.model_axis.domain, b.model_axis.domain)
            || !same_identity(a.model_axis.logical_order, b.model_axis.logical_order)
            || a.model_axis.extent != b.model_axis.extent || a.count != b.count
            || !same_text(a.catalog_revision, b.catalog_revision)
            || !same_text(a.mapping_revision, b.mapping_revision)
            || (b.count && !b.entities)) return false;
        for (uint32_t j = 0; j < a.count; ++j) {
            const uint32_t entity = a.entities[j];
            if (entity != b.entities[j]) return false;
            const auto inferred = entity == invalid_index ? MatchStatus::missing : MatchStatus::mapped;
            const auto ma = a.resolved_matches ? a.resolved_matches[j] : inferred;
            const auto mb = b.resolved_matches ? b.resolved_matches[j] : inferred;
            if (ma != mb) return false;
        }
    }
    return true;
}

bool routes_allow_absence_exclusion(const RouteView& view,
                                    const dependency::Applicability& requested) noexcept {
    const auto& d = view.declarations;
    return view.resolved_axes && valid_identity(d.identity) && dependency::same_applicability(d.applicability, requested)
        && dependency::permits_absence_exclusion(d.authority, d.coverage);
}

} // namespace cellerator::knowledge::perturbation

#include <Cellerator/knowledge/perturbation/routing.hh>

#include <stdio.h>

namespace {

using namespace cellerator::knowledge::perturbation;
namespace dep = cellerator::geometry::dependency;

#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); return false; } } while (0)

enum Gene : uint32_t { a, b, c, z, d, unused };
constexpr uint32_t human = 9606;
constexpr Entity entities[] = {
    {.kind = EntityKind::gene, .taxon = human, .id = "A"},
    {.kind = EntityKind::gene, .taxon = human, .id = "B"},
    {.kind = EntityKind::gene, .taxon = human, .id = "C"},
    {.kind = EntityKind::gene, .taxon = human, .id = "Z"},
    {.kind = EntityKind::gene, .taxon = human, .id = "D"},
    {.kind = EntityKind::gene, .taxon = human, .id = "Unused"},
};
constexpr KnowledgeCatalogView catalog{
    .revision = "entities-v1", .entities = entities, .entity_count = 6,
};
constexpr dep::source_id expression{1, 1}, prediction{2, 1}, context{3, 1};
constexpr uint32_t inputs[]{b, a}, outputs[]{d, c, unused}, context_genes[]{z};
constexpr RouteAxis axes[]{
    {expression, {catalog, inputs, 2, nullptr, {{1, 1}, {1, 2}, 2}, "annotation-v1"}},
    {prediction, {catalog, outputs, 3, nullptr, {{2, 1}, {2, 2}, 3}, "annotation-v1"}},
    {context, {catalog, context_genes, 1, nullptr, {{3, 1}, {3, 2}, 1}, "annotation-v1"}},
};
constexpr SourceArtifact sources[]{
    {"fixture://joint", "fixture-v1", "fixture-identity", "CC0", "synthetic fixture"},
};
constexpr RouteEvidence evidence[]{{0, "joint-example:1"}, {0, "conditions:1"}};
constexpr ParticipantDeclaration participants[]{
    {{11, 0}, {expression, a}},
    {{12, 0}, {expression, b}},
    {{13, 0}, {expression, a}},
};
constexpr RouteCoordinate condition_reads[]{{context, z}, {expression, b}};
constexpr dep::condition_id gate{20, 1};
constexpr MechanismDeclaration mechanisms[]{
    {{7, 0}, {prediction, c}, {0, 2},
        {RouteConditionKind::declared, gate, {0, 1}}, {0, 2}},
    {{2, 0}, {prediction, d}, {2, 1}, {RouteConditionKind::unconditional}, {0, 1}},
    {{1, 0}, {prediction, c}, {2, 1}, {}, {0, 1}},
};
constexpr dep::Applicability scope{{1, 1}, {2, 1}, {3, 1}, {4, 1}, {1}};
constexpr RouteDeclarations declarations{
    catalog.revision, {17, 1}, scope, dep::Coverage::partial_knowledge,
    dep::Knowledge::prior, mechanisms, 3, participants, 3, condition_reads, 1,
    evidence, 2, sources, 1
};

struct Buffers {
    MechanismRoute mechanisms[3];
    BoundParticipant participants[3];
    RoutePosition condition_reads[2];
    RouteAxisEntry entries[6];
    uint32_t condition_order[3];
    RouteStorage storage() {
        return {mechanisms, 3, participants, 3, condition_reads, 2, entries, 6, condition_order, 3};
    }
};

float evaluate_joint(const RouteView& routes, const MechanismRoute& route,
                     const float* const* values, uint32_t& participant_reads) {
    // This consumer chooses the positive-part squared gate and joint product.
    // The test holds the model's other output branches outside this operation.
    const auto condition = routes.condition_reads[route.condition.reads.begin];
    const float gate_input = values[condition.axis][condition.coordinate];
    if (gate_input <= 0.0F) return 0.0F;
    float product = gate_input * gate_input;
    for (uint32_t i = 0; i < route.participants.count; ++i) {
        const auto read = routes.participants[route.participants.begin + i].read;
        product *= values[read.axis][read.coordinate];
        ++participant_reads;
    }
    return product;
}

bool structure_and_reuse() {
    Buffers buffers;
    RouteRequirements n;
    REQUIRE(route_requirements(declarations, axes, 3, n));
    REQUIRE(n.mechanisms == 3 && n.participants == 3 && n.condition_reads == 1
            && n.axis_entries == 6 && n.condition_order == 3);

    RouteView view;
    REQUIRE(bind_routes(catalog, declarations, axes, 3, scope, buffers.storage(), view));
    REQUIRE(view.catalog.entities[c].id[0] == 'C');
    REQUIRE(view.resolved_axes && routes_match(view, declarations, axes, 3));
    const auto at_c = routes_for_output(view, {1, 1});
    REQUIRE(at_c.begin == 1 && at_c.count == 2);
    const auto& joint = view.mechanisms[at_c.begin];
    REQUIRE(joint.identity.low == 7 && joint.participants.count == 2);
    REQUIRE(joint.condition.kind == RouteConditionKind::declared && joint.condition.identity.low == gate.low);
    REQUIRE(view.participants[0].role.low == 11 && view.participants[0].read.coordinate == 1);
    REQUIRE(view.participants[1].role.low == 12 && view.participants[1].read.coordinate == 0);
    REQUIRE(view.mechanisms[at_c.begin + 1].condition.kind == RouteConditionKind::unspecified);
    REQUIRE(view.mechanisms[routes_for_output(view, {1, 0}).begin].condition.kind
            == RouteConditionKind::unconditional);
    REQUIRE(routes_for_output(view, {1, 2}).count == 0);
    REQUIRE(routes_for_output(view, {3, 0}).count == 0);
    REQUIRE(view.declarations.evidence[joint.evidence.begin].record == evidence[0].record);
    REQUIRE(view.declarations.sources[view.declarations.evidence[joint.evidence.begin + 1].source].release
            == sources[0].release);
    REQUIRE(!routes_allow_absence_exclusion(view, scope));

    const float expression_values[]{5, 3}, closed[]{-1}, open[]{2};
    const float* closed_cell[]{nullptr, nullptr, closed};
    const float* open_cell[]{expression_values, nullptr, open};
    uint32_t reads = 0;
    REQUIRE(evaluate_joint(view, joint, closed_cell, reads) == 0.0F && reads == 0);
    REQUIRE(evaluate_joint(view, joint, open_cell, reads) == 60.0F && reads == 2);

    // Repeated occurrences are retained as separate roles.
    auto repeated = declarations;
    auto first = mechanisms[0];
    first.participants = {0, 3};
    repeated.identity = {18, 1};
    repeated.mechanisms = &first;
    repeated.mechanism_count = 1;
    REQUIRE(!routes_match(view, repeated, axes, 3));
    REQUIRE(bind_routes(catalog, repeated, axes, 3, scope, buffers.storage(), view));
    REQUIRE(view.mechanisms[0].participants.count == 3);
    REQUIRE(view.participants[2].role.low == 13 && view.participants[2].read.coordinate == 1);
    REQUIRE(evaluate_joint(view, view.mechanisms[0], open_cell, reads) == 180.0F && reads == 5);
    return true;
}

bool revisions_and_exclusions() {
    Buffers buffers;
    RouteView view;
    auto declared = declarations;
    REQUIRE(bind_routes(catalog, declared, axes, 3, scope, buffers.storage(), view));

    constexpr uint32_t reordered[]{a, b}, ambiguous[]{a, a};
    RouteAxis moved[]{axes[0], axes[1], axes[2]};
    moved[0].features.entities = reordered;
    REQUIRE(!routes_match(view, declared, moved, 3));
    moved[0].features.model_axis.logical_order = {4, 2};
    REQUIRE(bind_routes(catalog, declared, moved, 3, scope, buffers.storage(), view));
    REQUIRE(view.participants[0].read.coordinate == 0);
    REQUIRE(!routes_match(view, declared, axes, 3));

    moved[0].features.entities = ambiguous;
    REQUIRE(bind_routes(catalog, declared, moved, 3, scope, buffers.storage(), view).code
            == RouteCode::ambiguous_coordinate);
    REQUIRE(!view.mechanisms);

    declared.catalog_revision = "stale";
    REQUIRE(bind_routes(catalog, declared, axes, 3, scope, buffers.storage(), view).code
            == RouteCode::catalog_mismatch);
    declared = declarations;
    auto another_scope = scope;
    another_scope.regime.low = 99;
    REQUIRE(bind_routes(catalog, declared, axes, 3, another_scope, buffers.storage(), view).code
            == RouteCode::invalid_scope);

    declared.coverage = dep::Coverage::complete_envelope;
    REQUIRE(bind_routes(catalog, declared, axes, 3, scope, buffers.storage(), view));
    REQUIRE(!routes_allow_absence_exclusion(view, scope));
    declared.authority = dep::Knowledge::model_restriction;
    REQUIRE(!routes_match(view, declared, axes, 3));
    REQUIRE(bind_routes(catalog, declared, axes, 3, scope, buffers.storage(), view));
    REQUIRE(routes_allow_absence_exclusion(view, scope));
    REQUIRE(!routes_allow_absence_exclusion(view, another_scope));

    constexpr uint32_t unknown_output[]{d, c, invalid_index};
    moved[0] = axes[0];
    moved[1].features.entities = unknown_output;
    REQUIRE(bind_routes(catalog, declared, moved, 3, scope, buffers.storage(), view));
    REQUIRE(!view.resolved_axes && !routes_allow_absence_exclusion(view, scope));
    RouteAxis new_reference[]{axes[0], moved[1], axes[2]};
    new_reference[1].features.mapping_revision = "annotation-v2";
    REQUIRE(!routes_match(view, declared, new_reference, 3));
    return true;
}

bool invalid_bindings() {
    Buffers buffers;
    RouteView view;
    auto short_storage = buffers.storage();
    short_storage.axis_entry_capacity = 5;
    REQUIRE(bind_routes(catalog, declarations, axes, 3, scope, short_storage, view).code
            == RouteCode::insufficient_capacity);

    auto data = declarations;
    MechanismDeclaration modified[]{mechanisms[0], mechanisms[1], mechanisms[2]};
    data.mechanisms = modified;
    modified[0].condition = {RouteConditionKind::unspecified, gate, {0, 1}};
    REQUIRE(bind_routes(catalog, data, axes, 3, scope, buffers.storage(), view).code
            == RouteCode::invalid_condition);
    modified[0] = mechanisms[0];
    modified[2].condition = {RouteConditionKind::declared, gate, {1, 1}};
    data.condition_read_count = 2;
    REQUIRE(bind_routes(catalog, data, axes, 3, scope, buffers.storage(), view).code
            == RouteCode::invalid_condition);
    modified[2].condition.reads = {0, 1};
    REQUIRE(bind_routes(catalog, data, axes, 3, scope, buffers.storage(), view));
    modified[2] = mechanisms[2];
    modified[2].evidence = {99, 1};
    REQUIRE(bind_routes(catalog, data, axes, 3, scope, buffers.storage(), view).code
            == RouteCode::invalid_evidence);
    modified[2] = mechanisms[2];
    modified[2].identity = mechanisms[0].identity;
    REQUIRE(bind_routes(catalog, data, axes, 3, scope, buffers.storage(), view).code
            == RouteCode::invalid_mechanism);
    modified[2] = mechanisms[2];
    modified[0].output.entity = z;
    REQUIRE(bind_routes(catalog, data, axes, 3, scope, buffers.storage(), view).code
            == RouteCode::missing_coordinate);
    REQUIRE(!view.mechanisms);

    // A selected mechanism can still reference the original sparse ranges.
    data = declarations;
    data.mechanisms = mechanisms + 1;
    data.mechanism_count = 1;
    auto unresolved = data;
    ParticipantDeclaration wider[]{participants[0], participants[1], participants[2]};
    wider[0].read.entity = z;
    wider[1].role = {};
    unresolved.participants = wider;
    const RouteCoordinate unused_read{expression, z};
    unresolved.condition_reads = &unused_read;
    REQUIRE(bind_routes(catalog, unresolved, axes, 3, scope, buffers.storage(), view));
    REQUIRE(view.mechanisms[0].participants.begin == 2 && view.participants[2].role.low == 13);

    constexpr RouteDeclarations empty{.catalog_revision = catalog.revision, .identity = {17, 2},
                                       .applicability = scope};
    REQUIRE(bind_routes(catalog, empty, nullptr, 0, scope, {}, view));
    REQUIRE(routes_for_output(view, {}).count == 0);
    return true;
}

} // namespace

int main() {
    return structure_and_reuse() && revisions_and_exclusions() && invalid_bindings() ? 0 : 1;
}

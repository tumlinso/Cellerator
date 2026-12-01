#include <Cellerator/knowledge/perturbation/binding.hh>

#include <stdio.h>

namespace {

using namespace cellerator::knowledge::perturbation;

#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); return false; } } while (0)

constexpr uint32_t human = 9606, mouse = 10090;
constexpr SourceArtifact artifacts[] = {
    {"https://example.com/human.tsv", "test", "human-bytes", "test", "human"},
    {"https://example.com/mouse.tsv", "test", "mouse-bytes", "test", "mouse"},
    {"https://example.com/groups.json", "test", "complex-bytes", "test", "complex"},
};
constexpr Citation citations[] = {{CitationKind::pubmed, "99"}, {CitationKind::unclassified, "1724219e"}};
constexpr Entity entities[] = {
    {.kind = EntityKind::gene, .taxon = human, .source = 0, .id = "B"},
    {.kind = EntityKind::gene, .taxon = human, .source = 0, .id = "A"},
    {.kind = EntityKind::gene, .taxon = human, .source = 0, .id = "D"},
    {.kind = EntityKind::gene, .taxon = human, .source = 0, .id = "C"},
    {.kind = EntityKind::gene, .taxon = mouse, .source = 1, .id = "A"},
    {.kind = EntityKind::gene, .taxon = mouse, .source = 1, .id = "C"},
    {.kind = EntityKind::protein, .taxon = human, .source = 2, .id = "A"},
    {.kind = EntityKind::protein, .taxon = human, .source = 2, .id = "PB"},
    {.kind = EntityKind::protein, .taxon = human, .source = 2, .id = "PC"},
    {.kind = EntityKind::defined_set, .taxon = human, .source = 2, .id = "inner", .membership = {0, 2}},
    {.kind = EntityKind::candidate_set, .taxon = human, .source = 2, .id = "outer", .membership = {2, 2}},
    {.kind = EntityKind::complex, .taxon = human, .source = 2, .id = "root", .membership = {4, 3}},
    {.kind = EntityKind::open_set, .taxon = human, .source = 2, .id = "open"},
    {.kind = EntityKind::gene, .taxon = human, .source = 0, .id = "B"},
};
constexpr Membership links[] = {
    {7, MembershipRole::member, 0}, {8, MembershipRole::member, 0},
    {9, MembershipRole::member, 0}, {7, MembershipRole::candidate, 0},
    {6, MembershipRole::component, 2}, {10, MembershipRole::component, 0},
    {6, MembershipRole::component, 1},
};
constexpr RegulatoryAssertion assertions[] = {
    {1, 3, 0, 1, RegulatoryMode::activation, {0, 1}},
    {0, 3, 0, 2, RegulatoryMode::unknown, {1, 1}},
    {4, 5, 1, 1, RegulatoryMode::repression, {}},
    {1, 2, 0, 3, RegulatoryMode::activation, {}},
    {1, 3, 0, 4, RegulatoryMode::repression, {1, 1}},
    {2, 3, 0, 5, RegulatoryMode::activation, {}},
};
constexpr auto source = KnowledgeCatalogView{"fixture-v1", artifacts, 3, entities, 14,
                                             links, 7, assertions, 6, citations, 2};

bool matching() {
    constexpr FeatureKey keys[] = {
        {EntityKind::gene, human, "B"}, {EntityKind::gene, mouse, "A"},
        {EntityKind::gene, human, "A"}, {EntityKind::gene, mouse, "B"},
        {EntityKind::protein, human, "A"}, {EntityKind::gene, human, "a"},
        {EntityKind::gene, human, "A"}, {EntityKind::gene, human, nullptr},
    };
    uint32_t indices[8]{}, order[8]{};
    MatchStatus matches[8]{};
    REQUIRE(resolve_features(source, keys, 8, indices, matches, order, 7)
            == BindStatus::insufficient_storage);
    REQUIRE(resolve_features(source, keys, 8, indices, matches, order, 8) == BindStatus::success);
    constexpr uint32_t expected[] = {invalid_index, 4, 1, invalid_index, 6, invalid_index, 1, invalid_index};
    for (uint32_t i = 0; i < 8; ++i) REQUIRE(indices[i] == expected[i]);
    REQUIRE(matches[0] == MatchStatus::ambiguous);
    REQUIRE(matches[1] == MatchStatus::mapped && matches[2] == MatchStatus::mapped);
    REQUIRE(matches[3] == MatchStatus::missing && matches[4] == MatchStatus::mapped);
    REQUIRE(matches[5] == MatchStatus::missing && matches[6] == MatchStatus::mapped);
    REQUIRE(matches[7] == MatchStatus::missing);
    return true;
}

bool regulatory() {
    constexpr uint32_t source_axis[] = {0, 1, invalid_index};
    constexpr uint32_t target_axis[] = {2, 3, invalid_index};
    constexpr MatchStatus resolved[] = {MatchStatus::mapped, MatchStatus::mapped, MatchStatus::missing};
    const FeatureAxis src{source, source_axis, 3, resolved}, dst{source, target_axis, 3};
    const auto r = regulatory_requirements(source, src, dst);
    REQUIRE(r.target_offsets == 4 && r.edges == 6 && r.edge_assertion_offsets == 7
            && r.assertions == 6 && r.source_matches == 3 && r.target_matches == 3
            && r.entity_maps == 14 && r.candidates == 6);

    uint64_t offsets[4]{}, indices[3]{}, logical[3]{};
    uint32_t assertion_offsets[4]{}, assertion_indices[4]{};
    MatchStatus regulator_matches[3]{}, target_matches[3]{};
    AxisPosition regulator_map[14]{}, target_map[14]{};
    RegulatoryCandidate candidates[4]{};
    RegulatoryStorage storage{offsets, 4, indices, logical, 3, assertion_offsets, 4,
                               assertion_indices, 4, regulator_matches, 3, target_matches, 3,
                               regulator_map, target_map, 14, candidates, 4};
    RegulatoryView view{};
    REQUIRE(bind_regulatory(source, human, src, dst, storage, &view) == BindStatus::success);
    REQUIRE(view.catalog.revision == source.revision && view.source_axis.entities == source_axis
            && view.target_axis.entities == target_axis && view.taxon == human);
    REQUIRE(view.edge_count == 3 && view.assertion_count == 4 && view.diagnostics.missing_assertions == 1
            && view.diagnostics.ambiguous_assertions == 0);
    REQUIRE(view.source_matches[2] == MatchStatus::missing && view.target_matches[2] == MatchStatus::missing);
    REQUIRE(offsets[0] == 0 && offsets[1] == 1 && offsets[2] == 3 && offsets[3] == 3);
    REQUIRE(indices[0] == 1 && indices[1] == 0 && indices[2] == 1);
    REQUIRE(logical[0] == 0 && logical[1] == 1 && logical[2] == 2);
    REQUIRE(assertion_offsets[0] == 0 && assertion_offsets[1] == 1
            && assertion_offsets[2] == 2 && assertion_offsets[3] == 4);
    REQUIRE(assertion_indices[0] == 3 && assertion_indices[1] == 1
            && assertion_indices[2] == 0 && assertion_indices[3] == 4);
    REQUIRE(view.catalog.assertions[assertion_indices[1]].mode == RegulatoryMode::unknown);
    REQUIRE(view.catalog.assertions[assertion_indices[2]].mode == RegulatoryMode::activation);
    REQUIRE(view.catalog.assertions[assertion_indices[3]].mode == RegulatoryMode::repression);
    const Range evidence = view.catalog.assertions[assertion_indices[3]].citations;
    REQUIRE(view.catalog.citations[evidence.begin].kind == CitationKind::unclassified);

    constexpr uint32_t chosen[]{0, 4};
    const RegulatorySelection pair{source.revision, chosen, 2};
    const auto selected_requirements = regulatory_requirements(source, src, dst, &pair);
    REQUIRE(selected_requirements.edges == 2 && selected_requirements.assertions == 2
            && selected_requirements.candidates == 2 && selected_requirements.edge_assertion_offsets == 3);
    REQUIRE(bind_regulatory(source, human, src, dst, storage, &view, &pair) == BindStatus::success);
    REQUIRE(view.edge_count == 1 && view.assertion_count == 2 && view.diagnostics.missing_assertions == 0);
    REQUIRE(offsets[0] == 0 && offsets[1] == 0 && offsets[2] == 1 && offsets[3] == 1
            && assertion_indices[0] == 0 && assertion_indices[1] == 4);

    const RegulatorySelection empty{source.revision};
    REQUIRE(bind_regulatory(source, human, src, dst, storage, &view, &empty) == BindStatus::success);
    REQUIRE(view.edge_count == 0 && view.assertion_count == 0 && view.diagnostics.missing_assertions == 0);
    constexpr uint32_t duplicates[]{4, 4}, unordered[]{4, 0}, out_of_range[]{6};
    const RegulatorySelection invalid[]{{source.revision, duplicates, 2},
                                        {source.revision, unordered, 2},
                                        {source.revision, out_of_range, 1}};
    for (const auto& selection : invalid) {
        REQUIRE(bind_regulatory(source, human, src, dst, storage, &view, &selection) == BindStatus::invalid_argument);
        REQUIRE(!view.target_offsets);
    }
    const RegulatorySelection stale{"earlier-revision", chosen, 2};
    REQUIRE(bind_regulatory(source, human, src, dst, storage, &view, &stale) == BindStatus::catalog_mismatch);

    constexpr uint32_t new_source_axis[] = {1, 0}, new_target_axis[] = {3, 2};
    REQUIRE(bind_regulatory(source, human, {source, new_source_axis, 2},
                            {source, new_target_axis, 2}, storage, &view) == BindStatus::success);
    REQUIRE(view.edge_count == 3 && offsets[0] == 0 && offsets[1] == 2 && offsets[2] == 3);
    REQUIRE(indices[0] == 0 && indices[1] == 1 && indices[2] == 0);
    REQUIRE(assertion_indices[0] == 0 && assertion_indices[1] == 4
            && assertion_indices[2] == 1 && assertion_indices[3] == 3);

    constexpr uint32_t duplicate_source_axis[] = {1, 1, 0};
    REQUIRE(bind_regulatory(source, human, {source, duplicate_source_axis, 3}, dst, storage, &view)
            == BindStatus::success);
    REQUIRE(view.edge_count == 1 && view.assertion_count == 1);
    REQUIRE(view.diagnostics.ambiguous_assertions == 3 && view.diagnostics.missing_assertions == 1);
    REQUIRE(view.source_matches[0] == MatchStatus::ambiguous && view.source_matches[1] == MatchStatus::ambiguous
            && view.source_matches[2] == MatchStatus::mapped && indices[0] == 2);

    constexpr uint32_t mouse_source[] = {4}, mouse_target[] = {5};
    REQUIRE(bind_regulatory(source, mouse, {source, mouse_source, 1},
                            {source, mouse_target, 1}, storage, &view) == BindStatus::success);
    REQUIRE(view.edge_count == 1 && view.assertion_count == 1 && assertion_indices[0] == 2);
    REQUIRE(bind_regulatory(source, human, {source, mouse_source, 1}, dst, storage, &view)
            == BindStatus::invalid_axis);
    REQUIRE(view.edge_count == 0 && !view.target_offsets);

    constexpr FeatureKey ambiguous{EntityKind::gene, human, "B"};
    uint32_t ambiguous_id = 0, order = 0;
    MatchStatus ambiguous_match{};
    REQUIRE(resolve_features(source, &ambiguous, 1, &ambiguous_id, &ambiguous_match, &order, 1)
            == BindStatus::success);
    REQUIRE(ambiguous_id == invalid_index && ambiguous_match == MatchStatus::ambiguous);
    REQUIRE(bind_regulatory(source, human, {source, &ambiguous_id, 1, &ambiguous_match}, dst, storage, &view)
            == BindStatus::ambiguous_axis && !view.target_offsets);

    char equivalent_revision[] = "fixture-v1";
    Entity equivalent_entities[14];
    for (uint32_t i = 0; i < 14; ++i) equivalent_entities[i] = entities[i];
    auto equivalent = source;
    equivalent.revision = equivalent_revision;
    equivalent.entities = equivalent_entities;
    const uint32_t equivalent_source[] = {0, 1, invalid_index};
    const uint32_t equivalent_target[] = {2, 3, invalid_index};
    REQUIRE(bind_regulatory(equivalent, human, {source, equivalent_source, 3, resolved},
                            {source, equivalent_target, 3}, storage, &view) == BindStatus::success);
    REQUIRE(view.edge_count == 3 && view.catalog.entities == equivalent_entities
            && view.source_axis.entities == equivalent_source && view.target_axis.entities == equivalent_target);

    auto refreshed = equivalent;
    refreshed.revision = "fixture-v2";
    equivalent_entities[1].id = "A2";
    REQUIRE(__builtin_strcmp(source.entities[1].id, refreshed.entities[1].id));
    auto fresh_src = FeatureAxis{refreshed, source_axis, 3, resolved};
    auto fresh_dst = FeatureAxis{refreshed, target_axis, 3};
    regulator_map[0].feature = 17;
    target_map[0].feature = 18;
    REQUIRE(bind_regulatory(refreshed, human, src, fresh_dst, storage, &view) == BindStatus::catalog_mismatch);
    REQUIRE(bind_regulatory(refreshed, human, fresh_src, dst, storage, &view) == BindStatus::catalog_mismatch);
    REQUIRE(!view.target_offsets && regulator_map[0].feature == 17 && target_map[0].feature == 18);
    REQUIRE(bind_regulatory(refreshed, human, fresh_src, fresh_dst, storage, &view) == BindStatus::success);
    REQUIRE(view.edge_count == 3 && view.catalog.entities[source_axis[1]].id == equivalent_entities[1].id);

    storage.edge_assertion_offset_capacity = 3;
    REQUIRE(bind_regulatory(source, human, src, dst, storage, &view) == BindStatus::insufficient_storage);
    REQUIRE(!view.target_offsets);
    storage.candidate_capacity = 3;
    REQUIRE(bind_regulatory(source, human, src, dst, storage, &view) == BindStatus::insufficient_storage);
    REQUIRE(!view.target_offsets);
    REQUIRE(bind_regulatory(source, human, {}, dst, storage, &view) == BindStatus::catalog_mismatch);
    REQUIRE(bind_regulatory(source, human, {source, nullptr, 0}, dst, storage, &view) == BindStatus::success);
    REQUIRE(view.edge_count == 0 && view.assertion_count == 0 && view.diagnostics.missing_assertions == 5);
    REQUIRE(view.target_offsets[0] == 0 && view.target_offsets[3] == 0 && view.edge_assertion_offsets[0] == 0);
    return true;
}

bool complexes() {
    constexpr uint32_t axis_ids[] = {7, 6, 7};
    const FeatureAxis axis{source, axis_ids, 3};
    const auto r = complex_requirements(source, axis);
    REQUIRE(r.nodes == 14 && r.memberships == 7 && r.feature_matches == 3 && r.entities == 14);

    ComplexNode nodes[6]{};
    Membership memberships[7]{};
    MatchStatus matches[3]{};
    AxisPosition map[14]{};
    uint32_t entity_nodes[14]{};
    ComplexStackEntry stack[14]{};
    ComplexStorage storage{nodes, 6, memberships, 7, matches, 3, map, entity_nodes, stack, 14};
    ComplexView view{};
    REQUIRE(bind_complex(source, 11, axis, storage, &view) == BindStatus::success);
    REQUIRE(view.node_count == 6 && view.membership_count == 7 && view.root_node == 5
            && view.catalog.revision == source.revision && view.axis.entities == axis_ids);
    REQUIRE(view.nodes[0].entity == 6 && view.nodes[0].feature == 1 && view.nodes[0].match == MatchStatus::mapped);
    REQUIRE(view.nodes[1].entity == 7 && view.nodes[1].match == MatchStatus::ambiguous);
    REQUIRE(view.nodes[2].entity == 8 && view.nodes[2].match == MatchStatus::missing);
    REQUIRE(view.nodes[1].feature == invalid_index && view.nodes[2].feature == invalid_index);
    REQUIRE(view.nodes[3].entity == 9 && view.nodes[3].membership.begin == 0
            && view.nodes[3].membership.count == 2 && view.nodes[3].match == MatchStatus::structural);
    REQUIRE(view.nodes[4].entity == 10 && view.nodes[4].membership.begin == 2
            && view.nodes[4].membership.count == 2);
    REQUIRE(view.nodes[5].entity == 11 && view.nodes[5].membership.begin == 4
            && view.nodes[5].membership.count == 3);
    REQUIRE(view.memberships[0].child == 1 && view.memberships[0].role == MembershipRole::member);
    REQUIRE(view.memberships[1].child == 2 && view.memberships[1].role == MembershipRole::member);
    REQUIRE(view.memberships[2].child == 3 && view.memberships[2].role == MembershipRole::member);
    REQUIRE(view.memberships[3].child == 1 && view.memberships[3].role == MembershipRole::candidate);
    REQUIRE(view.memberships[4].child == 0 && view.memberships[4].count == 2);
    REQUIRE(view.memberships[5].child == 4 && view.memberships[5].role == MembershipRole::component);
    REQUIRE(view.memberships[6].child == 0 && view.memberships[6].count == 1);

    Entity ambiguous_entities[14];
    for (uint32_t i = 0; i < 14; ++i) ambiguous_entities[i] = entities[i];
    ambiguous_entities[13] = ambiguous_entities[7];
    auto ambiguous_catalog = source;
    ambiguous_catalog.revision = "ambiguous-leaf-v1";
    ambiguous_catalog.entities = ambiguous_entities;
    constexpr FeatureKey pb{EntityKind::protein, human, "PB"};
    uint32_t unresolved = 0, order = 0;
    MatchStatus ambiguous_match{};
    REQUIRE(resolve_features(ambiguous_catalog, &pb, 1, &unresolved, &ambiguous_match, &order, 1)
            == BindStatus::success);
    REQUIRE(unresolved == invalid_index && ambiguous_match == MatchStatus::ambiguous);
    REQUIRE(bind_complex(ambiguous_catalog, 11, {ambiguous_catalog, &unresolved, 1, &ambiguous_match},
                         storage, &view) == BindStatus::ambiguous_axis && !view.nodes);
    REQUIRE(bind_complex(ambiguous_catalog, 11, axis, storage, &view) == BindStatus::catalog_mismatch);

    storage.membership_capacity = 6;
    REQUIRE(bind_complex(source, 11, axis, storage, &view) == BindStatus::insufficient_storage);
    REQUIRE(view.root_node == invalid_index && !view.memberships);
    REQUIRE(bind_complex(source, 12, axis, storage, &view) == BindStatus::success);
    REQUIRE(view.node_count == 1 && view.membership_count == 0 && view.nodes[0].match == MatchStatus::structural);
    Membership altered[7];
    for (uint32_t i = 0; i < 7; ++i) altered[i] = links[i];
    altered[0].child = 11;
    auto malformed = source;
    malformed.memberships = altered;
    malformed.revision = "cycle-test-v1";
    REQUIRE(bind_complex(malformed, 11, {malformed, axis_ids, 3}, storage, &view)
            == BindStatus::cycle && !view.nodes);
    altered[0].child = invalid_index;
    malformed.revision = "invalid-child-test-v1";
    REQUIRE(bind_complex(malformed, 11, {malformed, axis_ids, 3}, storage, &view)
            == BindStatus::invalid_catalog && !view.nodes);
    REQUIRE(bind_complex(source, 1, axis, storage, &view) == BindStatus::invalid_complex);
    return true;
}

} // namespace

int main() {
    return matching() && regulatory() && complexes() ? 0 : 1;
}

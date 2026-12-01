#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef CELLERATOR_KNOWLEDGE_TEST_MODULE
import cellerator.knowledge.annotation;
import cellerator.knowledge.perturbation;
#else
#include <Cellerator/knowledge/perturbation/annotation_crosswalk.hh>
#endif

namespace {

namespace a = cellerator::knowledge::annotation;
namespace p = cellerator::knowledge::perturbation;

#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); return false; } } while (0)

template<size_t N> constexpr a::AnnotationText text(const char (&value)[N]) {
    return {value, N-1};
}

bool resolve(const char* fixture) {
    a::GeneAnnotation owner;
    REQUIRE(!a::read_gene_annotation(fixture, a::GeneAnnotationFormat::gff3, owner).message);
    constexpr a::ReferenceIdentity identity{9606, text("fixture-assembly"), text("fixture-v1"),
        text("fixture-gene-id"), text("fixture-revision")};
    const a::ReferenceView ref{identity, owner.catalog()};
    constexpr a::AnnotationKey keys[]{
        {a::IdentifierKind::canonical_id, text("gene:B.2")},
        {a::IdentifierKind::canonical_id, text("gene:A.1")},
        {a::IdentifierKind::alias, text("shared")},
        {a::IdentifierKind::canonical_id, text("gene:B.3")},
    };
    a::AxisMatch annotation_matches[4]{};
    size_t order[4]{}, row_order[3]{};
    a::AnnotationAxis axis{};
    REQUIRE(a::bind_axis(ref, identity, keys, 4, annotation_matches, 4, order, 4, row_order, 3, &axis)
        == a::AnnotationBindStatus::success);

    constexpr p::SourceArtifact source[]{{"https://example.test/fixture.tsv", "fixture", "digest", "fixture", "fixture"}};
    constexpr p::Entity entities[]{
        {.kind = p::EntityKind::gene, .taxon = 10090, .id = "A"},
        {.kind = p::EntityKind::gene, .taxon = 9606, .id = "A"},
        {.kind = p::EntityKind::protein, .taxon = 9606, .id = "B"},
        {.kind = p::EntityKind::gene, .taxon = 9606, .id = "B"},
    };
    constexpr p::RegulatoryAssertion assertions[]{{1, 3, 0, 1, p::RegulatoryMode::unknown, {}}};
    const p::KnowledgeCatalogView catalog{
        .revision = "catalog-revision", .sources = source, .source_count = 1,
        .entities = entities, .entity_count = 4, .assertions = assertions, .assertion_count = 1};
    constexpr p::AnnotationCrosswalkEntry entries[]{
        {text("gene:A.1"), "A"}, {text("gene:B.2"), "B"},
    };
    const p::AnnotationCrosswalk mapping{identity, catalog.revision, "crosswalk-revision", entries, 2};
    p::FeatureKey scratch[4]{};
    uint32_t scratch_order[4]{}, features[4]{};
    p::MatchStatus matches[4]{};
    const p::AnnotationCrosswalkStorage storage{scratch, scratch_order, features, matches, 4};
    p::BoundAnnotationAxis bound{};
    REQUIRE(p::bind_annotation_crosswalk(catalog, axis, mapping, storage, &bound, {{1, 0}, {2, 0}, 3})
        == p::BindStatus::invalid_axis);
    REQUIRE(p::bind_annotation_crosswalk(catalog, axis, mapping, storage, &bound, {{1, 0}, {2, 0}, 4})
        == p::BindStatus::success);
    REQUIRE(bound.features.count == 4 && bound.features.entities == features);
    REQUIRE(bound.features.catalog_revision == catalog.revision && bound.annotation.matches == annotation_matches);
    REQUIRE(bound.features.model_axis.logical_order.low == 2 && bound.features.model_axis.extent == 4);
    REQUIRE(bound.features.mapping_revision == mapping.revision);
    REQUIRE(bound.mapping.entries == entries);
    REQUIRE(features[0] == 3 && features[1] == 1);
    REQUIRE(matches[0] == p::MatchStatus::mapped && matches[1] == p::MatchStatus::mapped);
    REQUIRE(features[2] == p::invalid_index && matches[2] == p::MatchStatus::ambiguous);
    REQUIRE(features[3] == p::invalid_index && matches[3] == p::MatchStatus::missing);

    auto other = mapping;
    other.reference.taxon = 10090;
    REQUIRE(p::bind_annotation_crosswalk(catalog, axis, other, storage, &bound) == p::BindStatus::invalid_axis);
    REQUIRE(bound.features.count == 0);
    other = mapping; other.catalog_revision = "other";
    REQUIRE(p::bind_annotation_crosswalk(catalog, axis, other, storage, &bound) == p::BindStatus::catalog_mismatch);
    other = mapping; other.count = 1;
    REQUIRE(p::bind_annotation_crosswalk(catalog, axis, other, storage, &bound) == p::BindStatus::success);
    REQUIRE(features[0] == p::invalid_index && matches[0] == p::MatchStatus::missing && features[1] == 1);

    // Bind only the distinctly matched model features for regulatory routing.
    REQUIRE(a::bind_axis(ref, identity, keys, 2, annotation_matches, 4, order, 4, row_order, 3, &axis)
        == a::AnnotationBindStatus::success);
    REQUIRE(p::bind_annotation_crosswalk(catalog, axis, mapping, storage, &bound) == p::BindStatus::success);
    uint64_t offsets[3]{}, sources[1]{}, edges[1]{};
    uint32_t evidence_offsets[2]{}, evidence[1]{};
    p::MatchStatus from_matches[2]{}, to_matches[2]{};
    p::AxisPosition from_map[4]{}, to_map[4]{};
    p::RegulatoryCandidate candidate[1]{};
    p::RegulatoryView relation{};
    REQUIRE(p::bind_regulatory(catalog, 9606, bound.features, bound.features,
        {offsets, 3, sources, edges, 1, evidence_offsets, 2, evidence, 1,
         from_matches, 2, to_matches, 2, from_map, to_map, 4, candidate, 1},
        &relation) == p::BindStatus::success);
    REQUIRE(relation.edge_count == 1 && sources[0] == 1);
    REQUIRE(offsets[0] == 0 && offsets[1] == 1 && offsets[2] == 1);
    REQUIRE(evidence[0] == 0 && evidence_offsets[0] == 0 && evidence_offsets[1] == 1);
    return true;
}

} // namespace

int main(int argc, char** argv) { return argc == 2 && resolve(argv[1]) ? 0 : 1; }

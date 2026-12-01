#include <Cellerator/knowledge/generated.hh>

#include <stdio.h>
#include <string.h>

namespace {

using namespace cellerator::knowledge::perturbation;

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "Failed at %d: %s\n", __LINE__, #expr); return 1; } } while (false)

bool matches(const char* actual, const char* want) { return actual && !strcmp(actual, want); }

uint32_t find(const KnowledgeCatalogView& catalog, const char* id, uint32_t taxon) {
    for (uint32_t i = 0; i < catalog.entity_count; ++i)
        if (catalog.entities[i].taxon == taxon && matches(catalog.entities[i].id, id)) return i;
    return invalid_index;
}

} // namespace

int main() {
    const KnowledgeCatalogView& catalog = generated::catalog();
    CHECK(catalog.revision && strlen(catalog.revision) == 64);
    CHECK(catalog.source_count == 9 && catalog.assertion_count == 4);
    CHECK(catalog.entity_count == 11 && catalog.membership_count == 8 && catalog.citation_count == 7);
    CHECK(catalog.summation_count == 2);
    CHECK(matches(catalog.sources[0].license, "CC0-1.0"));
    CHECK(matches(catalog.sources[0].release, "synthetic-1"));
    CHECK(matches(catalog.sources[2].url, "https://example.invalid/cellerator/fixture/R-HSA-9000001"));

    const uint32_t tal1_human = find(catalog, "TAL1", 9606);
    const uint32_t tal1_mouse = find(catalog, "TAL1", 10090);
    const uint32_t gene_human = find(catalog, "GENE_A", 9606);
    CHECK(tal1_human != invalid_index && tal1_mouse != invalid_index && gene_human != invalid_index);
    CHECK(tal1_human != tal1_mouse && catalog.entities[tal1_human].kind == EntityKind::gene);
    const auto* a = catalog.assertions;
    CHECK(a[0].regulator == tal1_human && a[0].target == gene_human && a[0].mode == RegulatoryMode::activation);
    CHECK(a[0].source == 0 && a[0].source_row == 1 && a[0].citations.count == 2);
    CHECK(catalog.citations[a[0].citations.begin].kind == CitationKind::pubmed);
    CHECK(matches(catalog.citations[a[0].citations.begin+1].token, "1724219e"));
    CHECK(catalog.citations[a[0].citations.begin+1].kind == CitationKind::unclassified);
    CHECK(a[1].regulator == tal1_human && a[1].target == gene_human && a[1].mode == RegulatoryMode::repression);
    CHECK(a[1].source_row == 2 && a[2].source_row == 3 && a[2].mode == RegulatoryMode::unknown);
    CHECK(a[3].regulator == tal1_mouse && a[3].source == 1 && a[3].source_row == 1);

    const uint32_t complex = find(catalog, "R-HSA-9000001", 9606);
    const uint32_t protein = find(catalog, "R-HSA-9000002", 9606);
    const uint32_t alternatives = find(catalog, "R-HSA-9000003", 9606);
    const uint32_t candidates = find(catalog, "R-HSA-9000004", 9606);
    const uint32_t open = find(catalog, "R-HSA-9000005", 9606);
    const uint32_t other = find(catalog, "R-HSA-9000006", 9606);
    CHECK(complex != invalid_index && protein != invalid_index && alternatives != invalid_index);
    CHECK(candidates != invalid_index && open != invalid_index && other != invalid_index);
    const Entity& root = catalog.entities[complex];
    CHECK(root.kind == EntityKind::complex && root.source == 2 && root.membership.count == 3 && root.citations.count == 2);
    CHECK(matches(root.versioned_id, "R-HSA-9000001.1"));
    CHECK(matches(root.compartment, "GO:0005654;GO:0005634"));
    CHECK(root.summations.count == 2);
    CHECK(matches(catalog.summations[root.summations.begin],
        "This synthetic record is computationally inferred.\nThe line break is from the source."));
    CHECK(matches(catalog.summations[root.summations.begin+1], "This second entry has its own boundary."));
    CHECK(matches(catalog.citations[root.citations.begin].token, "14749362"));
    CHECK(matches(catalog.citations[root.citations.begin+1].token, "https://example.invalid/not-a-PMID"));
    const auto* m = catalog.memberships + root.membership.begin;
    CHECK(m[0].child == protein && m[0].count == 2 && m[0].role == MembershipRole::component);
    CHECK(m[1].child == alternatives && m[1].count == 0);
    CHECK(m[2].child == protein && m[2].count == 0);
    CHECK(catalog.entities[protein].kind == EntityKind::protein);
    CHECK(matches(catalog.entities[protein].reference, "UniProt:P17542"));
    CHECK(catalog.entities[alternatives].kind == EntityKind::defined_set);
    CHECK(catalog.entities[candidates].kind == EntityKind::candidate_set);
    CHECK(catalog.entities[open].kind == EntityKind::open_set);
    CHECK(catalog.entities[other].kind == EntityKind::other);
    m = catalog.memberships + catalog.entities[candidates].membership.begin;
    CHECK(m[0].child == protein && m[0].role == MembershipRole::member);
    CHECK(m[1].child == other && m[1].role == MembershipRole::candidate);
    return 0;
}

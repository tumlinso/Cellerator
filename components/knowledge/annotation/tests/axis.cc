#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef CELLERATOR_ANNOTATION_TEST_MODULE
import cellerator.knowledge.annotation;
#else
#include <Cellerator/knowledge/annotation/axis.hh>
#endif

namespace {

namespace a = cellerator::knowledge::annotation;
using a::AnnotationBindStatus;
using a::AnnotationMatch;
using a::IdentifierKind;

#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); return false; } } while (0)

template<size_t N> constexpr a::AnnotationText text(const char (&value)[N]) {
    return {value, N-1};
}

bool resolution(const char* fixture) {
    a::GeneAnnotation owner;
    REQUIRE(!a::read_gene_annotation(fixture, a::GeneAnnotationFormat::gff3, owner).message);
    constexpr a::ReferenceIdentity identity{9606, text("fixture-assembly"), text("fixture-v1"),
        text("fixture-gene-id"), text("fixture-revision")};
    const a::ReferenceView ref{identity, owner.catalog()};
    REQUIRE(ref.catalog.count == 3);

    constexpr a::AnnotationKey keys[]{
        {IdentifierKind::canonical_id, text("gene:A.1")},
        {IdentifierKind::alias, text("alt,B")},
        {IdentifierKind::alias, text("shared")},
        {IdentifierKind::canonical_id, text("gene:A")},
        {IdentifierKind::symbol, text("bee")},
        {IdentifierKind::symbol, text("Bee")},
        {IdentifierKind::symbol, text("shared")},
        {IdentifierKind::alias, text("shared")},
    };
    a::AxisMatch matches[8]{};
    size_t order[8]{}, rows[3]{};
    a::AnnotationAxis axis{};
    REQUIRE(a::bind_axis(ref, identity, keys, 8, matches, 8, order, 8, rows, 2, &axis)
        == AnnotationBindStatus::insufficient_storage);
    REQUIRE(axis.count == 0 && !axis.matches);
    REQUIRE(a::bind_axis(ref, identity, keys, 8, matches, 8, order, 8, rows, 3, &axis)
        == AnnotationBindStatus::success);
    REQUIRE(axis.count == 8 && axis.matches == matches);
    REQUIRE(matches[0].status == AnnotationMatch::mapped && matches[0].record == 1);
    REQUIRE(matches[1].status == AnnotationMatch::mapped && matches[1].record == 0);
    REQUIRE(matches[2].status == AnnotationMatch::ambiguous && matches[2].record == a::missing_position);
    REQUIRE(matches[3].status == AnnotationMatch::missing && matches[3].record == a::missing_position);
    REQUIRE(matches[4].status == AnnotationMatch::missing);
    REQUIRE(matches[5].status == AnnotationMatch::mapped && matches[5].record == 0);
    REQUIRE(matches[6].status == AnnotationMatch::missing);
    REQUIRE(matches[7].status == AnnotationMatch::ambiguous);

    // The subset can address any raw row of a compatible canonical gene.
    constexpr uint32_t ids[]{2, 1};
    const a::GeneSubset subset{"reversed", ids, 2};
    a::SubsetMatch positions[2]{};
    REQUIRE(a::bind_subset(ref, axis, subset, positions, 2, order, 8) == AnnotationBindStatus::success);
    REQUIRE(positions[0].status == AnnotationMatch::ambiguous && positions[0].position == a::missing_position);
    REQUIRE(positions[1].status == AnnotationMatch::mapped && positions[1].position == 0);

    REQUIRE(a::bind_axis(ref, identity, keys, 2, matches, 8, order, 8, rows, 3, &axis)
        == AnnotationBindStatus::success);
    REQUIRE(a::bind_subset(ref, axis, subset, positions, 2, order, 8) == AnnotationBindStatus::success);
    REQUIRE(positions[0].status == AnnotationMatch::mapped && positions[0].position == 1);
    REQUIRE(positions[1].status == AnnotationMatch::mapped && positions[1].position == 0);
    REQUIRE(a::bind_subset(ref, axis, subset, positions, 1, order, 8)
        == AnnotationBindStatus::insufficient_storage);

    auto other = ref;
    other.identity.revision = text("updated");
    REQUIRE(a::bind_subset(other, axis, subset, positions, 2, order, 8)
        == AnnotationBindStatus::reference_mismatch);
    other.identity = identity;
    other.identity.taxon = 10090;
    REQUIRE(a::bind_axis(ref, other.identity, keys, 2, matches, 8, order, 8, rows, 3, &axis)
        == AnnotationBindStatus::reference_mismatch);
    REQUIRE(axis.count == 0);
    return true;
}

bool conflicting_rows() {
    constexpr a::ReferenceIdentity identity{9606, text("assembly"), text("release"), text("id"), text("revision")};
    constexpr a::GeneAnnotationRecord rows[]{
        {text("A.1"), text("one"), nullptr, 0},
        {text("A.1"), text("two"), nullptr, 0},
        {text("B.1"), {}, nullptr, 0},
        {text("B.1"), text("three"), nullptr, 0},
    };
    const a::ReferenceView ref{identity, {rows, 4}};
    constexpr a::AnnotationKey keys[]{
        {IdentifierKind::canonical_id, text("A.1")},
        {IdentifierKind::symbol, text("two")},
        {IdentifierKind::canonical_id, text("B.1")},
    };
    a::AxisMatch matches[3]{};
    size_t order[3]{}, row_order[4]{};
    a::AnnotationAxis axis{};
    REQUIRE(a::bind_axis(ref, identity, keys, 3, matches, 3, order, 3, row_order, 4, &axis)
        == AnnotationBindStatus::success);
    REQUIRE(matches[0].status == AnnotationMatch::ambiguous && matches[1].status == AnnotationMatch::ambiguous);
    REQUIRE(matches[2].status == AnnotationMatch::mapped && matches[2].record == 3);
    return true;
}

} // namespace

int main(int argc, char** argv) {
    return argc == 2 && resolution(argv[1]) && conflicting_rows() ? 0 : 1;
}

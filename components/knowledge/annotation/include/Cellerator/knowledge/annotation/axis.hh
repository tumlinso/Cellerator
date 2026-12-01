#pragma once

#include <Cellerator/knowledge/annotation/gene_catalog.hh>

namespace cellerator::knowledge::annotation {

inline constexpr size_t missing_position = SIZE_MAX;

enum class IdentifierKind : uint8_t { canonical_id, symbol, alias };
enum class AnnotationMatch : uint8_t { missing, mapped, ambiguous };
enum class AnnotationBindStatus : uint8_t {
    success, invalid_reference, reference_mismatch, invalid_axis,
    invalid_subset, insufficient_storage
};

struct ReferenceIdentity {
    uint32_t taxon = 0;
    AnnotationText assembly{};
    AnnotationText release{};
    AnnotationText identifier_namespace{};
    AnnotationText revision{};
};

struct ReferenceView {
    ReferenceIdentity identity{};
    GeneCatalog catalog{};
};

struct AnnotationKey {
    IdentifierKind kind = IdentifierKind::canonical_id;
    AnnotationText text{};
};

struct AxisMatch {
    size_t record = missing_position;
    AnnotationMatch status = AnnotationMatch::missing;
};

// Each mapped occurrence names a canonical ID through reference.catalog.records.
// Storage and catalog contents must stay live and immutable while in use.
struct AnnotationAxis {
    ReferenceView reference{};
    const AxisMatch* matches = nullptr;
    size_t count = 0;
};

struct SubsetMatch {
    size_t position = missing_position;
    AnnotationMatch status = AnnotationMatch::missing;
};

bool same_reference(const ReferenceIdentity& a, const ReferenceIdentity& b) noexcept;

// Use exact, case-sensitive bytes for the declared kind. Empty keys are missing.
// Matching duplicate rows with the same canonical ID yield one identity if
// their nonempty symbols agree. Different canonical IDs are always ambiguous.
// The caller assigns a revision to the exact ordered reference catalog.
// Provide disjoint matches and key_order arrays of count elements and
// record_order of reference.catalog.count elements. Both order arrays are scratch.
AnnotationBindStatus bind_axis(
    ReferenceView reference, const ReferenceIdentity& expected,
    const AnnotationKey* keys, size_t count, AxisMatch* matches, size_t match_capacity,
    size_t* key_order, size_t key_capacity, size_t* record_order, size_t record_capacity,
    AnnotationAxis* out) noexcept;

// The subset addresses the same catalog as axis.reference. Each output
// corresponds to one dictionary entry, in dictionary order. Only resolved
// axis positions are considered. Multiple resolved occurrences of a gene
// are ambiguous. Supply disjoint matches of subset.count elements and
// axis_order scratch of axis.count elements.
AnnotationBindStatus bind_subset(
    ReferenceView reference, AnnotationAxis axis, GeneSubset subset,
    SubsetMatch* matches, size_t match_capacity, size_t* axis_order,
    size_t axis_capacity) noexcept;

} // namespace cellerator::knowledge::annotation

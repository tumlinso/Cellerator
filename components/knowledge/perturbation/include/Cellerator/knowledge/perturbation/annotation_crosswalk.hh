#pragma once

#include <Cellerator/knowledge/annotation/axis.hh>
#include <Cellerator/knowledge/perturbation/binding.hh>

namespace cellerator::knowledge::perturbation {

struct AnnotationCrosswalkEntry {
    annotation::AnnotationText canonical_id{};
    const char* catalog_id = nullptr;
};

struct AnnotationCrosswalk {
    annotation::ReferenceIdentity reference{};
    const char* catalog_revision = nullptr;
    // Identifies this mapping and its source reference revision together.
    const char* revision = nullptr;
    // Caller-supplied mapping of exact canonical IDs to exact catalog gene
    // IDs. Entries are sorted in ascending byte order by canonical ID.
    const AnnotationCrosswalkEntry* entries = nullptr;
    size_t count = 0;
};

struct AnnotationCrosswalkStorage {
    FeatureKey* keys = nullptr;
    uint32_t* order = nullptr;
    uint32_t* entities = nullptr;
    MatchStatus* matches = nullptr;
    uint32_t capacity = 0;
};

struct BoundAnnotationAxis {
    annotation::AnnotationAxis annotation{};
    AnnotationCrosswalk mapping{};
    FeatureAxis features{};
};

// Each output retains its annotation occurrence position. The mapping
// applies to exactly its declared reference and catalog revisions, within
// the reference taxon. Missing mappings stay missing. Supply disjoint
// storage with one entry per input position. The binding borrows the
// annotation, mapping, catalog revision and output arrays. Keys and order
// are scratch and may be reused after the call. A supplied model axis names
// the exact occurrence order and must match its extent.
BindStatus bind_annotation_crosswalk(
    const KnowledgeCatalogView& catalog, annotation::AnnotationAxis axis,
    AnnotationCrosswalk mapping, AnnotationCrosswalkStorage storage,
    BoundAnnotationAxis* out, structure::LogicalAxis model = {}) noexcept;

} // namespace cellerator::knowledge::perturbation

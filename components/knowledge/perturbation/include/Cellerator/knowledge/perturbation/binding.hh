#pragma once

#include <Cellerator/knowledge/perturbation/catalog.hh>
#include <Cellerator/structure/identity.hh>

namespace cellerator::knowledge::perturbation {

enum class BindStatus : uint8_t {
    success, invalid_catalog, invalid_axis, insufficient_storage, invalid_complex, cycle,
    invalid_argument, catalog_mismatch, ambiguous_axis
};

enum class MatchStatus : uint8_t { mapped, missing, ambiguous, structural };

struct FeatureKey {
    EntityKind kind = EntityKind::other;
    uint32_t taxon = 0;
    const char* id = nullptr;
};

struct FeatureAxis {
    const uint32_t* entities = nullptr;
    uint32_t count = 0;
    const MatchStatus* resolved_matches = nullptr;
    const char* catalog_revision = nullptr;
    structure::LogicalAxis model_axis{};
    const char* mapping_revision = nullptr;

    constexpr FeatureAxis() noexcept = default;

    // Ordinals belong to this catalog revision. Borrow the axis arrays and
    // revision text for as long as the binding is used. Pass the match array
    // when using resolve_features to distinguish ambiguous keys from absent keys.
    // The logical order names every model position, including unmapped features.
    // Projections require it. A mapping revision names the reference and crosswalk.
    constexpr FeatureAxis(const KnowledgeCatalogView& catalog, const uint32_t* indices,
                          uint32_t size, const MatchStatus* matches = nullptr,
                          structure::LogicalAxis model = {}, const char* mapping = nullptr) noexcept
        : entities(indices), count(size), resolved_matches(matches), catalog_revision(catalog.revision),
          model_axis(model), mapping_revision(mapping) {}
};

// Resolve exact typed and species-aware IDs once. The caller supplies count
// entries for each output and for order scratch. Unknown or ambiguous keys
// write invalid_index and their match status. Names and aliases stay explicit.
BindStatus resolve_features(const KnowledgeCatalogView& catalog, const FeatureKey* keys,
                            uint32_t count, uint32_t* entities, MatchStatus* matches,
                            uint32_t* order, uint32_t capacity) noexcept;

struct AxisPosition {
    uint32_t feature = invalid_index;
    MatchStatus match = MatchStatus::missing;
};

struct RegulatoryCandidate {
    uint32_t source;
    uint32_t target;
    uint32_t assertion;
};

// A null selection selects the full catalog. An explicit empty selection
// selects none. Ordinals are strictly increasing in the named revision.
struct RegulatorySelection {
    const char* catalog_revision = nullptr;
    const uint32_t* assertions = nullptr;
    uint32_t count = 0;
};

struct RegulatoryRequirements {
    uint64_t target_offsets;
    uint32_t edges;
    uint64_t edge_assertion_offsets;
    uint32_t assertions;
    uint32_t source_matches;
    uint32_t target_matches;
    uint32_t entity_maps;
    uint32_t candidates;
};

struct RegulatoryStorage {
    uint64_t* target_offsets = nullptr;
    uint64_t target_offset_capacity = 0;
    uint64_t* source_indices = nullptr;
    uint64_t* logical_edge_ids = nullptr;
    uint32_t edge_capacity = 0;
    uint32_t* edge_assertion_offsets = nullptr;
    uint64_t edge_assertion_offset_capacity = 0;
    uint32_t* assertion_indices = nullptr;
    uint32_t assertion_capacity = 0;
    MatchStatus* source_matches = nullptr;
    uint32_t source_match_capacity = 0;
    MatchStatus* target_matches = nullptr;
    uint32_t target_match_capacity = 0;
    AxisPosition* source_map = nullptr;
    AxisPosition* target_map = nullptr;
    uint32_t entity_map_capacity = 0;
    RegulatoryCandidate* candidates = nullptr;
    uint32_t candidate_capacity = 0;
};

struct RegulatoryDiagnostics {
    uint32_t missing_assertions = 0;
    uint32_t ambiguous_assertions = 0;
};

// Target-major CSR. Each row is sorted by source position. Logical edge IDs
// are dense in this prepared ordering. Assertion offsets address source
// assertions through assertion_indices, including disagreeing reported modes.
// A zero-length row or absent pair reflects partial catalog coverage.
struct RegulatoryView {
    KnowledgeCatalogView catalog{};
    uint32_t taxon = 0;
    FeatureAxis source_axis{};
    FeatureAxis target_axis{};
    const uint64_t* target_offsets = nullptr;
    const uint64_t* source_indices = nullptr;
    const uint64_t* logical_edge_ids = nullptr;
    const uint32_t* edge_assertion_offsets = nullptr;
    const uint32_t* assertion_indices = nullptr;
    const MatchStatus* source_matches = nullptr;
    const MatchStatus* target_matches = nullptr;
    uint32_t edge_count = 0;
    uint32_t assertion_count = 0;
    RegulatoryDiagnostics diagnostics{};
};

// Sufficient upper bounds before binding. Actual counts come from the bound
// view; provisioned buffers can be reused for compatible smaller selections.
RegulatoryRequirements regulatory_requirements(const KnowledgeCatalogView& catalog,
                                               FeatureAxis sources, FeatureAxis targets,
                                               const RegulatorySelection* selection = nullptr) noexcept;

// Axes contain catalog gene indices of the selected taxon or invalid_index.
// Duplicate indices on one axis are ambiguous and excluded from that axis.
// A different revision returns catalog_mismatch. A key that resolved to
// several catalog entities returns ambiguous_axis since it has no unique index.
// Storage arrays are disjoint. The maps and candidates are reusable scratch.
// The view borrows the other arrays, catalog tables and original axis orders.
// On failure the view is empty and storage may contain partial results.
BindStatus bind_regulatory(const KnowledgeCatalogView& catalog, uint32_t taxon,
                            FeatureAxis sources, FeatureAxis targets,
                            RegulatoryStorage storage, RegulatoryView* out,
                            const RegulatorySelection* selection = nullptr) noexcept;

struct ComplexNode {
    uint32_t entity = invalid_index;
    uint32_t feature = invalid_index;
    MatchStatus match = MatchStatus::structural;
    Range membership{};
};

struct ComplexStackEntry {
    uint32_t entity;
    uint32_t next;
};

struct ComplexRequirements {
    uint32_t nodes;
    uint32_t memberships;
    uint32_t feature_matches;
    uint32_t entities;
};

struct ComplexStorage {
    ComplexNode* nodes = nullptr;
    uint32_t node_capacity = 0;
    Membership* memberships = nullptr;
    uint32_t membership_capacity = 0;
    MatchStatus* feature_matches = nullptr;
    uint32_t feature_match_capacity = 0;
    AxisPosition* feature_map = nullptr;
    uint32_t* entity_nodes = nullptr;
    ComplexStackEntry* stack = nullptr;
    uint32_t entity_capacity = 0;
};

// Children precede parents. Membership child indices address nodes, while
// node.entity addresses the catalog. Each reachable entity appears once and
// every membership occurrence is preserved in its parent's source order.
struct ComplexView {
    KnowledgeCatalogView catalog{};
    FeatureAxis axis{};
    const ComplexNode* nodes = nullptr;
    const Membership* memberships = nullptr;
    const MatchStatus* feature_matches = nullptr;
    uint32_t node_count = 0;
    uint32_t membership_count = 0;
    uint32_t root_node = invalid_index;
};

ComplexRequirements complex_requirements(const KnowledgeCatalogView& catalog,
                                         FeatureAxis axis) noexcept;

// Axis indices identify explicit measurements. An omitted leaf has missing
// status even when some other member of its set is present. Structural nodes
// contain complex or set membership and are traversed independently of data.
// The root index and feature axis belong to the supplied catalog revision.
// An unmatched ambiguous feature returns ambiguous_axis.
// The map, entity_nodes and stack are reusable scratch. The view borrows the
// other disjoint output arrays, catalog tables and original axis order.
// On failure the view is empty and storage may contain partial results.
BindStatus bind_complex(const KnowledgeCatalogView& catalog, uint32_t root_entity,
                       FeatureAxis axis, ComplexStorage storage, ComplexView* out) noexcept;

} // namespace cellerator::knowledge::perturbation

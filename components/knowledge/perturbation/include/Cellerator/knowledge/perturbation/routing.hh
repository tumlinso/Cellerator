#pragma once

#include <Cellerator/geometry/dependency/applicability.hh>
#include <Cellerator/knowledge/perturbation/binding.hh>

namespace cellerator::knowledge::perturbation {

// Sources have distinct identities even when they share a biological domain
// and feature order. Include the exact model axis in each FeatureAxis.
struct RouteAxis {
    geometry::dependency::source_id identity{};
    FeatureAxis features{};
};

struct RouteCoordinate {
    geometry::dependency::source_id axis{};
    uint32_t entity = invalid_index;
};

struct RoutePosition {
    uint32_t axis = invalid_index;
    uint32_t coordinate = invalid_index;
};

enum class RouteConditionKind : uint8_t { unspecified, unconditional, declared };

struct RouteCondition {
    RouteConditionKind kind = RouteConditionKind::unspecified;
    geometry::dependency::condition_id identity{};
    Range reads{};
};

struct RouteEvidence {
    uint32_t source = invalid_index;
    const char* record = nullptr;
};

struct ParticipantDeclaration {
    geometry::dependency::role_id role{};
    RouteCoordinate read{};
};

struct MechanismDeclaration {
    geometry::dependency::mechanism_id identity{};
    RouteCoordinate output{};
    Range participants{};
    RouteCondition condition{};
    Range evidence{};
};

// One set of declarations has one applicability and coverage. The caller
// assigns a new foundation identity or structure epoch when admissions or
// declarations change. The tables are immutable and may share subranges. Each coordinate names
// an axis by source ID and a feature by catalog ordinal.
// A condition identity shared by several mechanisms refers to the same reads.
// Evidence records cite source artifacts without prescribing a numerical law.
struct RouteDeclarations {
    const char* catalog_revision = nullptr;
    geometry::dependency::foundation_id identity{};
    geometry::dependency::Applicability applicability{};
    geometry::dependency::Coverage coverage = geometry::dependency::Coverage::partial_knowledge;
    geometry::dependency::Knowledge authority = geometry::dependency::Knowledge::prior;
    const MechanismDeclaration* mechanisms = nullptr;
    uint32_t mechanism_count = 0;
    const ParticipantDeclaration* participants = nullptr;
    uint32_t participant_count = 0;
    const RouteCoordinate* condition_reads = nullptr;
    uint32_t condition_read_count = 0;
    const RouteEvidence* evidence = nullptr;
    uint32_t evidence_count = 0;
    const SourceArtifact* sources = nullptr;
    uint32_t source_count = 0;
};

struct BoundParticipant {
    geometry::dependency::role_id role{};
    RoutePosition read{};
};

struct MechanismRoute {
    geometry::dependency::mechanism_id identity{};
    RoutePosition output{};
    Range participants{};
    RouteCondition condition{};
    Range evidence{};
    uint32_t declaration = invalid_index;
};

// Mechanisms are grouped by output axis and logical coordinate, with the
// declaration order retained within an output. Participant and condition
// ranges address the corresponding bound arrays. Entries outside those ranges
// are unspecified. Evidence ranges address the original declarations. All
// arrays are borrowed.
struct RouteView {
    KnowledgeCatalogView catalog{};
    RouteDeclarations declarations{};
    const RouteAxis* axes = nullptr;
    uint32_t axis_count = 0;
    const MechanismRoute* mechanisms = nullptr;
    const BoundParticipant* participants = nullptr;
    const RoutePosition* condition_reads = nullptr;
    bool resolved_axes = false;
};

struct RouteAxisEntry {
    uint32_t axis, entity, coordinate;
};

enum class RouteCode : uint8_t {
    success, invalid_argument, invalid_catalog, catalog_mismatch, invalid_axis,
    invalid_scope, invalid_mechanism, invalid_condition, invalid_evidence,
    missing_coordinate, ambiguous_coordinate, insufficient_capacity
};

struct RouteStatus {
    RouteCode code = RouteCode::success;
    // Ordinal of the rejected axis or mechanism, where applicable.
    uint32_t index = 0;
    constexpr explicit operator bool() const noexcept { return code == RouteCode::success; }
};

struct RouteRequirements {
    uint32_t mechanisms = 0, participants = 0, condition_reads = 0;
    uint32_t axis_entries = 0, condition_order = 0;
};

struct RouteStorage {
    MechanismRoute* mechanisms = nullptr;
    uint32_t mechanism_capacity = 0;
    BoundParticipant* participants = nullptr;
    uint32_t participant_capacity = 0;
    RoutePosition* condition_reads = nullptr;
    uint32_t condition_capacity = 0;
    RouteAxisEntry* axis_entries = nullptr;
    uint32_t axis_entry_capacity = 0;
    uint32_t* condition_order = nullptr;
    uint32_t condition_order_capacity = 0;
};

RouteStatus route_requirements(const RouteDeclarations& declarations,
                               const RouteAxis* axes, uint32_t axis_count,
                               RouteRequirements& out) noexcept;

// Index the declared reads in the supplied immutable feature orders. Physical
// positions, values, runtime conditions and derivatives belong to the chosen
// operation. A missing or ambiguous required coordinate fails preparation.
// Axes, declarations, storage buffers and the result are disjoint. Only the
// axis entries and condition order arrays are scratch. On failure the view is
// empty and storage may contain partial results.
RouteStatus bind_routes(const KnowledgeCatalogView& catalog,
                        const RouteDeclarations& declarations,
                        const RouteAxis* axes, uint32_t axis_count,
                        const geometry::dependency::Applicability& requested,
                        RouteStorage storage, RouteView& out) noexcept;

// This range addresses RouteView::mechanisms. An empty range is also a valid
// result for a represented output with no declared mechanisms.
Range routes_for_output(const RouteView& view, RoutePosition output) noexcept;

// Check the exact axes and admitted declaration tables before reusing a
// view at another preparation boundary. Keep the original declarations,
// coordinates, revision strings and bound storage immutable during reuse.
bool routes_match(const RouteView& view, const RouteDeclarations& declarations,
                  const RouteAxis* axes, uint32_t axis_count) noexcept;

// This authorizes exclusion by absence only in fully resolved axes and the
// stored scope. It supplies no runtime predicate or permission to omit derivative work.
bool routes_allow_absence_exclusion(const RouteView& view,
    const geometry::dependency::Applicability& requested) noexcept;

} // namespace cellerator::knowledge::perturbation

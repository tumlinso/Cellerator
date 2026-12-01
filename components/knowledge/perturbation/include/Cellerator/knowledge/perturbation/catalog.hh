#pragma once

#include <stdint.h>

namespace cellerator::knowledge::perturbation {

inline constexpr uint32_t invalid_index = UINT32_MAX;

struct Range {
    uint32_t begin = 0;
    uint32_t count = 0;
};

enum class EntityKind : uint8_t { gene, protein, complex, defined_set, candidate_set, open_set, other };
enum class MembershipRole : uint8_t { component, member, candidate };
enum class RegulatoryMode : uint8_t { unknown, activation, repression };
enum class CitationKind : uint8_t { pubmed, unclassified };

struct Entity {
    EntityKind kind = EntityKind::other;
    uint32_t taxon = 0;
    uint32_t source = invalid_index;
    const char* id = nullptr;
    const char* label = nullptr;
    const char* schema_class = nullptr;
    const char* reference = nullptr;
    const char* compartment = nullptr;
    Range membership{};
    Range citations{};
    const char* versioned_id = nullptr;
    Range summations{};
};

struct Membership {
    uint32_t child = invalid_index;
    MembershipRole role = MembershipRole::component;
    uint32_t count = 0;
};

struct RegulatoryAssertion {
    uint32_t regulator = invalid_index;
    uint32_t target = invalid_index;
    uint32_t source = invalid_index;
    uint32_t source_row = 0;
    RegulatoryMode mode = RegulatoryMode::unknown;
    Range citations{};
};

struct Citation {
    CitationKind kind = CitationKind::unclassified;
    const char* token = nullptr;
};

struct SourceArtifact {
    const char* url = nullptr;
    const char* release = nullptr;
    const char* sha256 = nullptr;
    const char* license = nullptr;
    const char* attribution = nullptr;
};

// All pointers borrow immutable storage. Array indices are local to this
// revision. Entity IDs and assertion source/row locators are biological and
// evidentiary identifiers. Ranges address the corresponding catalog tables.
// Membership count zero means the source leaves stoichiometry unspecified.
// A revision identifies one ordered catalog. Independently loaded copies
// may share the same revision text. Change it if catalog contents or order change.
struct KnowledgeCatalogView {
    const char* revision = nullptr;
    const SourceArtifact* sources = nullptr;
    uint32_t source_count = 0;
    const Entity* entities = nullptr;
    uint32_t entity_count = 0;
    const Membership* memberships = nullptr;
    uint32_t membership_count = 0;
    const RegulatoryAssertion* assertions = nullptr;
    uint32_t assertion_count = 0;
    const Citation* citations = nullptr;
    uint32_t citation_count = 0;
    const char* const* summations = nullptr;
    uint32_t summation_count = 0;
};

} // namespace cellerator::knowledge::perturbation

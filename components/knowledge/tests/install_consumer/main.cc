#include <Cellerator/knowledge/binding.hh>
#include <Cellerator/knowledge/generated.hh>

const cellerator::knowledge::KnowledgeCatalogView *second_catalog();

int main() {
    namespace k = cellerator::knowledge;
    const auto& catalog = k::generated::catalog();
    if (&catalog != second_catalog() || !catalog.revision || !catalog.assertion_count) return 1;
    const auto& assertion = catalog.assertions[0];
    if (assertion.regulator >= catalog.entity_count || assertion.source >= catalog.source_count
        || !assertion.source_row || !catalog.sources[assertion.source].sha256) return 1;
    const auto& regulator = catalog.entities[assertion.regulator];
    const k::FeatureKey key{regulator.kind, regulator.taxon, regulator.id};
    uint32_t entity, order;
    k::MatchStatus match;
    if (k::resolve_features(catalog, &key, 1, &entity, &match, &order, 1)
        != k::BindStatus::success) return 1;
    return match == k::MatchStatus::mapped && entity == assertion.regulator ? 0 : 1;
}

#ifdef USE_KNOWLEDGE_MODULES
import cellerator.knowledge.annotation;
import cellerator.knowledge.perturbation;
#else
#include <Cellerator/knowledge/annotation/gene_catalog.hh>
#include <Cellerator/knowledge/perturbation/binding.hh>
#endif
#include <Cellerator/knowledge/generated.hh>

const cellerator::knowledge::perturbation::KnowledgeCatalogView *second_catalog();

int main() {
    namespace k = cellerator::knowledge::perturbation;
    namespace a = cellerator::knowledge::annotation;
    const auto* reference = a::builtin_gene_catalog();
    if (reference && !reference->catalog.count) return 1;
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

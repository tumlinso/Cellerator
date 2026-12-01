#include <Cellerator/knowledge/perturbation/binding.hh>
#include <Cellerator/knowledge/generated.hh>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

namespace {

namespace k = cellerator::knowledge::perturbation;

constexpr char tal1_complex[] = "R-HSA-8956524";
constexpr uint32_t groups = 5, features = 9;
enum Feature : uint32_t { gata2, tcf3, tal1, lmo2, gata3, ldb1, tcf12, gata1, lmo1 };
// The model axis deliberately differs from source occurrence order.
constexpr const char *axis_ids[features] = {
    "R-HSA-996735", "R-HSA-3209896", "R-HSA-8956511", "R-HSA-8956513",
    "R-HSA-996768", "R-HSA-8956515", "R-HSA-445670", "R-HSA-996772", "R-HSA-8956514"
};

struct Tal1Plan {
    uint32_t offsets[groups+1];
    uint32_t feature[features];
    bool weighted[groups];
};

struct Score {
    float value;
    float activity_grad[features];
    float weight_grad[features];
};

struct ComplexWorkspace {
    k::ComplexStorage storage{};

    explicit ComplexWorkspace(k::ComplexRequirements r) noexcept
        : storage{
              static_cast<k::ComplexNode *>(malloc(size_t(r.nodes)*sizeof(k::ComplexNode))), r.nodes,
              static_cast<k::Membership *>(malloc(size_t(r.memberships)*sizeof(k::Membership))), r.memberships,
              static_cast<k::MatchStatus *>(malloc(size_t(r.feature_matches)*sizeof(k::MatchStatus))), r.feature_matches,
              static_cast<k::AxisPosition *>(malloc(size_t(r.entities)*sizeof(k::AxisPosition))),
              static_cast<uint32_t *>(malloc(size_t(r.entities)*sizeof(uint32_t))),
              static_cast<k::ComplexStackEntry *>(malloc(size_t(r.entities)*sizeof(k::ComplexStackEntry))), r.entities} {}

    ComplexWorkspace(const ComplexWorkspace &) = delete;
    ComplexWorkspace &operator=(const ComplexWorkspace &) = delete;

    ~ComplexWorkspace() {
        free(storage.nodes);
        free(storage.memberships);
        free(storage.feature_matches);
        free(storage.feature_map);
        free(storage.entity_nodes);
        free(storage.stack);
    }
};

enum class PrepareStatus { ready, missing_activity, unsupported_complex };

PrepareStatus prepare(const k::ComplexView &view, Tal1Plan &plan) noexcept {
    const auto &root = view.nodes[view.root_node];
    if (root.membership.count != groups) return PrepareStatus::unsupported_complex;

    Tal1Plan p{};
    uint32_t terms = 0, weighted = 0, seen = 0;
    for (uint32_t g = 0; g < groups; ++g) {
        const auto &entry = view.memberships[root.membership.begin + g];
        const auto &component = view.nodes[entry.child];
        const auto kind = view.catalog.entities[component.entity].kind;
        if (entry.role != k::MembershipRole::component || entry.count > 1 ||
            (kind != k::EntityKind::defined_set && kind != k::EntityKind::protein))
            return PrepareStatus::unsupported_complex;

        const bool is_set = kind == k::EntityKind::defined_set;
        p.weighted[g] = is_set;
        weighted += uint32_t(is_set);
        const uint32_t width = is_set ? component.membership.count : 1;
        if (width > features - terms || (is_set && width < 2))
            return PrepareStatus::unsupported_complex;
        for (uint32_t j = 0; j < width; ++j) {
            const auto *leaf = &component;
            if (is_set) {
                const auto &m = view.memberships[component.membership.begin + j];
                leaf = view.nodes + m.child;
                if (m.role != k::MembershipRole::member || m.count > 1 ||
                    view.catalog.entities[leaf->entity].kind != k::EntityKind::protein)
                    return PrepareStatus::unsupported_complex;
            }
            if (leaf->match != k::MatchStatus::mapped) return PrepareStatus::missing_activity;
            if (leaf->feature >= features || (seen & (1U << leaf->feature)))
                return PrepareStatus::unsupported_complex;
            seen |= 1U << leaf->feature;
            p.feature[terms++] = leaf->feature;
        }
        p.offsets[g+1] = terms;
    }
    if (terms != features || weighted != 3) return PrepareStatus::unsupported_complex;
    plan = p;
    return PrepareStatus::ready;
}

// Molecule activities and model-owned weights are FP32. The score and its
// reverse pass use the same group summaries even when a summary is zero.
bool score(const Tal1Plan &p, const float *x, const float *w, const bool *observed,
           float cotangent, Score &out) noexcept {
    for (uint32_t j = 0; j < features; ++j)
        if (!observed[p.feature[j]]) return false;

    float summary[groups]{}, prefix[groups+1]{1.0F};
    for (uint32_t g = 0; g < groups; ++g) {
        for (uint32_t j = p.offsets[g]; j < p.offsets[g+1]; ++j) {
            const uint32_t f = p.feature[j];
            summary[g] += p.weighted[g] ? w[f]*x[f] : x[f];
        }
        prefix[g+1] = prefix[g]*summary[g];
    }
    out = {prefix[groups], {}, {}};
    float suffix = cotangent;
    for (uint32_t g = groups; g-- > 0;) {
        const float adjoint = prefix[g]*suffix;
        for (uint32_t j = p.offsets[g]; j < p.offsets[g+1]; ++j) {
            const uint32_t f = p.feature[j];
            out.activity_grad[f] += p.weighted[g] ? adjoint*w[f] : adjoint;
            if (p.weighted[g]) out.weight_grad[f] += adjoint*x[f];
        }
        suffix *= summary[g];
    }
    return true;
}

// Independent oracle on the nine physical entities in the pinned record.
// Its 12 monomials use the expected biology directly, without the binding.
Score enumerate(const float *x, const float *w, float cotangent) noexcept {
    constexpr uint32_t gata[]{gata1, gata2, gata3};
    constexpr uint32_t lmo[]{lmo1, lmo2}, tcf[]{tcf3, tcf12};
    Score out{};
    for (uint32_t a : gata) for (uint32_t b : lmo) for (uint32_t c : tcf) {
        const uint32_t f[groups]{tal1, ldb1, a, b, c};
        const float factors[groups]{x[tal1], x[ldb1], w[a]*x[a], w[b]*x[b], w[c]*x[c]};
        out.value += factors[0]*factors[1]*factors[2]*factors[3]*factors[4];
        for (uint32_t j = 0; j < groups; ++j) {
            float partial = cotangent;
            for (uint32_t i = 0; i < groups; ++i)
                if (i != j) partial *= factors[i];
            out.activity_grad[f[j]] += j < 2 ? partial : partial*w[f[j]];
            if (j >= 2) out.weight_grad[f[j]] += partial*x[f[j]];
        }
    }
    return out;
}

bool equal(const Score &actual, const Score &expected) noexcept {
    if (actual.value != expected.value) return false;
    for (uint32_t f = 0; f < features; ++f)
        if (actual.activity_grad[f] != expected.activity_grad[f] ||
            actual.weight_grad[f] != expected.weight_grad[f]) return false;
    return true;
}

int check_score(const Tal1Plan &p) noexcept {
    float x[features]{3, 2, 2, 1, 1, 3, 2, 0, 4};
    float w[features]{1, 1, 1, 2, 1, 1, 1, 2, 1};
    bool observed[features]{true, true, true, true, true, true, true, true, true};
    constexpr float cotangent = -2.0F;
    Score full{};
    if (!score(p, x, w, observed, cotangent, full) ||
        !equal(full, enumerate(x, w, cotangent)) || full.value != 576.0F ||
        full.activity_grad[gata1] != -576.0F || full.weight_grad[gata1] != 0.0F) {
        fputs("TAL1 score or derivatives differ from 12-combination reference\n", stderr);
        return 1;
    }

    w[gata3] = -3.0F;
    Score canceled{};
    if (!score(p, x, w, observed, cotangent, canceled) ||
        !equal(canceled, enumerate(x, w, cotangent)) || canceled.value != 0.0F ||
        canceled.weight_grad[gata3] != -288.0F) {
        fputs("TAL1 reused binding gives wrong derivatives at a canceled alternative-set summary\n", stderr);
        return 1;
    }
    w[gata3] = 1.0F;

    x[tal1] = 0.0F;
    Score zero{};
    if (!score(p, x, w, observed, cotangent, zero) ||
        !equal(zero, enumerate(x, w, cotangent)) || zero.value != 0.0F ||
        zero.activity_grad[tal1] != -576.0F) {
        fputs("TAL1 measured-zero score or derivatives differ from reference\n", stderr);
        return 1;
    }
    observed[tal1] = false;
    Score missing{-1.0F, {}, {}};
    if (score(p, x, w, observed, cotangent, missing) || missing.value != -1.0F) {
        fputs("TAL1 unobserved activity incorrectly produced a score\n", stderr);
        return 1;
    }

    printf("TAL1 model score %.0f agrees with 12 combinations and the activity and weight VJPs.\n"
           "Measured-zero TAL1 gives score %.0f and TAL1 VJP %.0f. An unobserved TAL1 gives no score.\n",
           double(full.value), double(zero.value), double(zero.activity_grad[tal1]));
    return 0;
}

} // namespace

int main() {
    constexpr uint32_t human = 9606;
    const auto &catalog = k::generated::catalog();
    const k::FeatureKey root_key{k::EntityKind::complex, human, tal1_complex};
    uint32_t root = k::invalid_index, order[features]{};
    k::MatchStatus matches[features]{};
    if (k::resolve_features(catalog, &root_key, 1, &root, matches, order, 1) != k::BindStatus::success ||
        matches[0] == k::MatchStatus::ambiguous) {
        fputs("TAL1 root identity could not be resolved\n", stderr);
        return 1;
    }
    if (matches[0] == k::MatchStatus::missing) {
        fputs("Catalog selection omits Reactome TAL1 core complex R-HSA-8956524\n", stderr);
        return 77;
    }

    uint32_t entities[features]{};
    k::FeatureKey keys[features]{};
    for (uint32_t f = 0; f < features; ++f) keys[f] = {k::EntityKind::protein, human, axis_ids[f]};
    if (k::resolve_features(catalog, keys, features, entities, matches, order, features) != k::BindStatus::success) {
        fputs("Could not resolve the TAL1 activity axis\n", stderr);
        return 1;
    }
    const k::FeatureAxis axis{catalog, entities, features, matches};
    const ComplexWorkspace workspace(k::complex_requirements(catalog, axis));
    k::ComplexView view{};
    Tal1Plan plan{};
    if (k::bind_complex(catalog, root, axis, workspace.storage, &view) != k::BindStatus::success ||
        prepare(view, plan) != PrepareStatus::ready) {
        fputs("Compiled TAL1 incidence does not match the model's complete activity axis\n", stderr);
        return 1;
    }
    if (const int rc = check_score(plan)) return rc;

    uint32_t incomplete[features]{};
    for (uint32_t f = 0; f < features; ++f) incomplete[f] = f == gata1 ? k::invalid_index : entities[f];
    if (k::bind_complex(catalog, root, {catalog, incomplete, features}, workspace.storage, &view) != k::BindStatus::success ||
        prepare(view, plan) != PrepareStatus::missing_activity) {
        fputs("An omitted GATA1 axis feature must remain missing even when GATA2 and GATA3 are measured\n", stderr);
        return 1;
    }
    return 0;
}

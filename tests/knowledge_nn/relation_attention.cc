#include <Cellerator/execution/identity.hh>
#include <Cellerator/knowledge/perturbation/binding.hh>
#include <Cellerator/knowledge/perturbation/projection.hh>
#include <Cellerator/layout/axis_binding.hh>
#include <Cellerator/layout/projection/family/forward_relation_apply_v1.hh>
#include <Cellerator/nn/attention.hh>
#include <Cellerator/ops/relation/relation_algebra.hh>
#include <Cellerator/structure/coordinates.hh>

#include <ATen/Functions.h>
#include <torch/csrc/autograd/autograd.h>

#include <stdexcept>

namespace {

namespace perturbation = cellerator::knowledge::perturbation;
namespace projection = cellerator::layout::projection::family;
namespace execution = cellerator::execution;
namespace layout = cellerator::layout;
namespace nn = cellerator::nn;
namespace structure = cellerator::structure;
using Order = structure::OccurrenceCoordinates<perturbation::FeatureKey>;

constexpr uint32_t human = 9606;
constexpr auto gene = perturbation::EntityKind::gene;
constexpr uint64_t generation = 7;

constexpr perturbation::Entity entities[] = {
    {.kind = gene, .taxon = human, .source = 0, .id = "A"},
    {.kind = gene, .taxon = human, .source = 0, .id = "B"},
    {.kind = gene, .taxon = human, .source = 0, .id = "C"},
    {.kind = gene, .taxon = human, .source = 0, .id = "D"},
    {.kind = gene, .taxon = human, .source = 0, .id = "E"},
    {.kind = gene, .taxon = human, .source = 0, .id = "X"},
};
constexpr perturbation::SourceArtifact source_artifacts[] = {
    {"https://example.com/fixture", "fixture-v1", "fixture-digest", "fixture", "test fixture"},
};
constexpr perturbation::RegulatoryAssertion assertions[] = {
    {1, 2, 0, 1, perturbation::RegulatoryMode::unknown, {}},
    {0, 2, 0, 2, perturbation::RegulatoryMode::activation, {}},
    {1, 3, 0, 3, perturbation::RegulatoryMode::repression, {}},
    {0, 2, 0, 4, perturbation::RegulatoryMode::repression, {}},
};
constexpr perturbation::KnowledgeCatalogView catalog{
    .revision = "fixture-v1",
    .sources = source_artifacts, .source_count = 1,
    .entities = entities, .entity_count = 6,
    .assertions = assertions, .assertion_count = 4,
};

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

perturbation::FeatureAxis resolve(const Order& order, uint32_t (&result)[3],
                                  perturbation::MatchStatus (&matches)[3]) {
    const auto& keys = order.identities();
    uint32_t scratch[3]{};
    require(order.axis() && keys.size() == 3 && perturbation::resolve_features(catalog,
        keys.data(), 3, result, matches, scratch, 3) == perturbation::BindStatus::success,
        "could not resolve fixture feature IDs");
    return {catalog, result, 3, matches, *order.axis()};
}

execution::persistent_axis_identity realize(const layout::AxisBinding& binding) {
    return {{execution::biological_abi_version,
             execution::serialized_record_kind::persistent_axis_identity,
             sizeof(execution::persistent_axis_identity)},
            binding.logical.domain, binding.logical.logical_order,
            binding.geometry, binding.partition};
}

nn::PreparedRelation prepare(const perturbation::RegulatoryView& bound,
                             const Order& source, const Order& target,
                             const layout::AxisBinding& source_layout,
                             const layout::AxisBinding& target_layout) {
    require(source.group_offsets().size() == 2 && target.group_offsets().size() == 2,
            "fixture requires one group of model occurrences");
    uint32_t src[3]{}, dst[3]{};
    perturbation::MatchStatus src_matches[3]{}, dst_matches[3]{};
    const perturbation::ProjectionAxes axes{
        resolve(source, src, src_matches), resolve(target, dst, dst_matches),
        realize(source_layout), realize(target_layout),
    };
    const perturbation::ProjectionScope scope{{1, 0}, {source.structure_generation()}};
    projection::forward_relation_apply_view_v1 relation{};
    if (perturbation::project_regulatory(bound, axes, scope, relation)
        != perturbation::ProjectionStatus::success)
        throw std::invalid_argument("knowledge binding does not match model endpoint order");
    require(execution::operation::same_persistent_axis(relation.family.source_axis,
                                                       axes.source_realization)
            && execution::operation::same_persistent_axis(relation.family.destination_axis,
                                                          axes.target_realization),
            "projection did not preserve the model's endpoint identities");
    return nn::PreparedRelation::from_csr(
        nn::CsrView<uint64_t>{relation.destination_offsets, size_t(relation.destination_count) + 1,
                              relation.source_indices, size_t(relation.logical_edge_count)},
        source.order_token(), target.order_token(), source.structure_generation(),
        at::Device(at::kCPU), source_layout, target_layout);
}

template<class Call> bool rejects(const Call& call) {
    try { call(); }
    catch (const std::invalid_argument&) { return true; }
    return false;
}

at::Tensor expected_attention(const at::Tensor& source, const at::Tensor& target,
                              const nn::AttentionParameters& weights) {
    // Independent one-head reference for the model's declared A,B,X and D,C,E
    // orders. D receives B, C receives A and B, and E has an empty neighborhood.
    const auto values = at::matmul(source, weights.value.weight.t());
    const auto keys = at::matmul(source.narrow(0, 0, 2), weights.key.weight.t());
    const auto query_c = at::matmul(target[1], weights.query.weight.t());
    const auto scores = at::matmul(query_c, keys.t()) / __builtin_sqrt(2.0);
    const auto c = at::matmul(at::softmax(scores, 0), values.narrow(0, 0, 2));
    return at::matmul(at::stack({values[1], c, at::zeros_like(c)}), weights.output.weight.t());
}

at::Tensor parameter(at::ArrayRef<double> values) {
    return at::tensor(values, at::TensorOptions().device(at::kCPU).dtype(at::kDouble))
        .reshape({-1, 2}).set_requires_grad(true);
}

void check_attention(const nn::PreparedRelation& relation,
                     const Order& source_order, const Order& target_order) {
    nn::AttentionParameters weights;
    weights.query = nn::LinearParameters(parameter({0.7, -0.3, 0.1, 0.9}));
    weights.key = nn::LinearParameters(parameter({0.6, 0.2, -0.1, 0.8}));
    weights.value = nn::LinearParameters(parameter({0.8, 0.2, -0.1, 0.4}));
    weights.output = nn::LinearParameters(parameter({0.9, -0.7, 0.3, 0.4}));
    const nn::RelationAttention attention(weights, {.width = 2, .heads = 1, .dropout = 0.0});
    const auto source = parameter({1.2, -0.6, 0.4, 0.9, 29.0, -39.0});
    const auto target = parameter({-0.8, 0.7, 1.1, -0.4, 3.0, 1.0});
    relation.validate_for(source_order.order_token(), target_order.order_token(),
                          source.size(0), target.size(0), generation, source.device());

    const auto actual = attention(source, target, relation, {.training = true});
    const auto expected = expected_attention(source, target, weights);
    require(at::allclose(actual, expected, 1e-12, 1e-12), "attention differs from explicit support");
    const auto cotangent = parameter({0.4, -0.2, 0.3, 0.7, -0.8, 0.1}).detach();
    const torch::autograd::variable_list inputs{
        source, target, weights.query.weight, weights.key.weight,
        weights.value.weight, weights.output.weight,
    };
    const auto actual_grad = torch::autograd::grad({actual}, inputs, {cotangent});
    const auto expected_grad = torch::autograd::grad({expected}, inputs, {cotangent});
    for (size_t i = 0; i < inputs.size(); ++i)
        require(at::allclose(actual_grad[i], expected_grad[i], 1e-12, 1e-12),
                "attention VJP differs from explicit support");
    require(actual_grad[2].abs().sum().item<double>() > 0.0 &&
            actual_grad[3].abs().sum().item<double>() > 0.0,
            "fixture did not exercise query and key VJPs");
    require(actual_grad[0][2].eq(0).all().item<bool>() &&
            actual_grad[1][2].eq(0).all().item<bool>(),
            "an unused source or empty target affected attention gradients");

    const auto new_source = source.detach() * 1.2;
    require(at::allclose(attention(new_source, target, relation),
                         expected_attention(new_source, target, weights), 1e-12, 1e-12),
            "changed feature values could not reuse the prepared relation");
}

} // namespace

int main() {
    const structure::LogicalAxis source_order{{1, 0}, {1, 0}, 3};
    const structure::LogicalAxis target_order{{1, 0}, {2, 0}, 3};
    const structure::LogicalAxis reordered_axis{{1, 0}, {3, 0}, 3};
    const auto source = Order::from_ids(
        {{gene, human, "A"}, {gene, human, "B"}, {gene, human, "X"}}, {}, source_order, generation);
    const auto target = Order::from_ids(
        {{gene, human, "D"}, {gene, human, "C"}, {gene, human, "E"}}, {}, target_order, generation);
    const auto reordered = Order::from_ids(
        {{gene, human, "C"}, {gene, human, "D"}, {gene, human, "E"}}, {}, reordered_axis, generation);
    const layout::AxisBinding source_layout{source_order, {11, 0}, {31, 0}};
    const layout::AxisBinding target_layout{target_order, {12, 0}, {32, 0}};
    const layout::AxisBinding reordered_layout{reordered_axis, {13, 0}, {33, 0}};
    uint32_t source_entities[3]{}, target_entities[3]{};
    perturbation::MatchStatus source_matches[3]{}, target_matches[3]{};
    const auto source_axis = resolve(source, source_entities, source_matches);
    const auto target_axis = resolve(target, target_entities, target_matches);

    uint64_t row_offsets[4]{}, indices[4]{}, edge_ids[4]{};
    uint32_t assertion_offsets[5]{}, assertion_ids[4]{};
    perturbation::MatchStatus bound_source[3]{}, bound_target[3]{};
    perturbation::AxisPosition source_map[6]{}, target_map[6]{};
    perturbation::RegulatoryCandidate candidates[4]{};
    const perturbation::RegulatoryStorage storage{
        row_offsets, 4, indices, edge_ids, 4, assertion_offsets, 5, assertion_ids, 4,
        bound_source, 3, bound_target, 3, source_map, target_map, 6, candidates, 4,
    };
    perturbation::RegulatoryView bound{};
    require(perturbation::bind_regulatory(catalog, human, source_axis, target_axis,
        storage, &bound) == perturbation::BindStatus::success, "regulatory binding failed");
    require(bound.edge_count == 3 && bound.assertion_count == 4,
            "multiple assertions must share one directed attention route");
    require(rejects([&] { (void)prepare(bound, source, reordered, source_layout, reordered_layout); }),
            "equal-shape target reorder reached preparation");

    const auto relation = prepare(bound, source, target, source_layout, target_layout);
    require(rejects([&] {
        relation.validate_for(source.order_token(), reordered.order_token(),
                              3, 3, generation, at::Device(at::kCPU));
    }), "equal-shape target reorder reached evaluation");
    check_attention(relation, source, target);
}

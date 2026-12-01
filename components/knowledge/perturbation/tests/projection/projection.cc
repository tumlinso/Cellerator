#include <Cellerator/knowledge/perturbation/projection.hh>
#include <Cellerator/ops/relation/cpu/cpu_transpose_and_contraction_v1.hh>
#include <Cellerator/ops/relation/cpu/generic_cpu_relation_apply_v1.hh>

#include <stdio.h>

namespace {

namespace k = cellerator::knowledge::perturbation;
namespace ex = cellerator::execution;
namespace op = ex::operation;
namespace cpu = cellerator::ops::relation::cpu::v1;
namespace pf = cellerator::layout::projection::family;
using k::ProjectionStatus;

#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); return false; } } while (0)

constexpr uint32_t human = 9606;
constexpr k::SourceArtifact source_artifacts[] = {{"test", "release", "sha256", "test", "test"}};
constexpr k::Entity entities[] = {
    {.kind = k::EntityKind::gene, .taxon = human, .source = 0, .id = "A"},
    {.kind = k::EntityKind::gene, .taxon = human, .source = 0, .id = "B"},
    {.kind = k::EntityKind::gene, .taxon = human, .source = 0, .id = "C"},
    {.kind = k::EntityKind::gene, .taxon = human, .source = 0, .id = "D"},
};
constexpr k::RegulatoryAssertion assertions[] = {
    {0, 2, 0, 1, k::RegulatoryMode::activation, {}},
    {0, 2, 0, 2, k::RegulatoryMode::repression, {}},
    {1, 2, 0, 3, k::RegulatoryMode::unknown, {}},
};
constexpr auto catalog = k::KnowledgeCatalogView{
    .revision = "projection-v1", .sources = source_artifacts, .source_count = 1,
    .entities = entities, .entity_count = 4,
    .assertions = assertions, .assertion_count = 3,
};
constexpr k::ProjectionScope scope{{100, 4}, {1}};

bool run_operators(pf::forward_relation_apply_view_v1 view, const float* weights) {
    const float x[]{3.5F, -2}, dy[]{2, 0.75F};
    float y[2]{}, dx[2]{}, dw[2]{};
    cpu::cpu_relation_apply_request_v1 apply{};
    apply.projection = view;
    const auto& id = view.family;
    apply.problem.operation_identity = {8, 2};
    apply.problem.relation = {id.structure_identity, id.structure_epoch,
                              id.source_axis, id.destination_axis, id.logical_edge_count};
    constexpr auto f32 = ex::numeric_type::f32;
    apply.problem.numeric = {f32, f32, f32, f32, f32, f32,
        op::core::rounding_policy::nearest_even, op::core::saturation_policy::none, op::nan_policy_v1::reject, {}};
    apply.problem.semantic_flags = op::alpha_applied_once | op::beta_applied_once;
    apply.problem.dense_width = 1;
    apply.input = x;
    apply.relation_values = weights;
    apply.output = y;
    REQUIRE(cpu::apply_cpu_relation_v1(apply) == cpu::cpu_relation_apply_status_v1::success);
    cpu::cpu_transpose_request_v1 input_gradient{};
    input_gradient.projection = view;
    input_gradient.relation_values = weights;
    input_gradient.destination_values = dy;
    input_gradient.source_output = dx;
    input_gradient.dense_width = 1;
    REQUIRE(cpu::apply_cpu_relation_transpose_v1(input_gradient) == cpu::cpu_transpose_status_v1::success);
    cpu::cpu_edge_contraction_request_v1 edge_gradient{};
    edge_gradient.projection = view;
    edge_gradient.source_values = x;
    edge_gradient.destination_values = dy;
    edge_gradient.logical_edge_output = dw;
    edge_gradient.dense_width = 1;
    REQUIRE(cpu::contract_cpu_relation_support_v1(edge_gradient) == cpu::cpu_transpose_status_v1::success);
    // Columns B,A. Rows D,C. Both dependencies feed C, and D is empty.
    REQUIRE(y[0] == 0 && y[1] == double(weights[0])*x[0] + double(weights[1])*x[1]);
    REQUIRE(dx[0] == double(weights[0])*dy[1] && dx[1] == double(weights[1])*dy[1]);
    REQUIRE(dw[0] == double(x[0])*dy[1] && dw[1] == double(x[1])*dy[1]);
    return true;
}

bool check_projection() {
    const uint32_t source[]{1, 0}, target[]{3, 2};
    const cellerator::structure::LogicalAxis source_order{{100, 1}, {200, 1}, 2};
    const cellerator::structure::LogicalAxis target_order{{100, 2}, {200, 2}, 2};
    constexpr ex::serialized_record_header axis_header{ex::biological_abi_version,
        ex::serialized_record_kind::persistent_axis_identity, sizeof(ex::persistent_axis_identity)};
    const k::ProjectionAxes axes{{catalog, source, 2, nullptr, source_order, "xref-v1"},
        {catalog, target, 2, nullptr, target_order},
        {axis_header, source_order.domain, source_order.logical_order, {300, 1}, {400, 1}},
        {axis_header, target_order.domain, target_order.logical_order, {300, 2}, {400, 2}}};
    uint64_t offsets[3]{}, columns[3]{}, ids[3]{};
    uint32_t assertion_offsets[4]{}, refs[3]{};
    k::MatchStatus source_matches[2]{}, target_matches[2]{};
    k::AxisPosition source_map[4]{}, target_map[4]{};
    k::RegulatoryCandidate candidates[3]{};
    const k::RegulatoryStorage storage{offsets, 3, columns, ids, 3, assertion_offsets, 4, refs, 3,
        source_matches, 2, target_matches, 2, source_map, target_map, 4, candidates, 3};
    k::RegulatoryView bound;
    REQUIRE(k::bind_regulatory(catalog, human, axes.source, axes.target, storage, &bound) == k::BindStatus::success);
    pf::forward_relation_apply_view_v1 view;
    REQUIRE(k::project_regulatory(bound, axes, scope, view) == ProjectionStatus::success);
    REQUIRE(pf::validate_support_family_identity_v1(view.family).valid());
    REQUIRE(op::same_persistent_axis(view.family.source_axis, axes.source_realization));
    REQUIRE(op::same_persistent_axis(view.family.destination_axis, axes.target_realization));
    REQUIRE(view.destination_offsets == offsets && view.source_indices == columns && view.logical_edge_ids == ids);
    REQUIRE(view.destination_offsets[1] == 0 && view.logical_edge_count == 2);
    REQUIRE(bound.edge_assertion_offsets[0] == 0 && bound.edge_assertion_offsets[1] == 1
            && bound.edge_assertion_offsets[2] == 3 && refs[0] == 2 && refs[1] == 0 && refs[2] == 1);
    float weights[]{1.25F, 2.5F};
    REQUIRE(run_operators(view, weights));
    weights[1] = -1.5F;
    REQUIRE(run_operators(view, weights));

    pf::forward_relation_apply_view_v1 check;
    const uint32_t same_source[]{1, 0};
    auto other = axes;
    other.source.entities = same_source;
    REQUIRE(k::project_regulatory(bound, other, scope, check) == ProjectionStatus::success);
    REQUIRE(pf::same_support_family_identity_v1(view.family, check.family));
    other.source_realization.geometry = {301, 1};
    other.target_realization.partition = {401, 2};
    REQUIRE(k::project_regulatory(bound, other, scope, check) == ProjectionStatus::success);
    REQUIRE(op::same_persistent_axis(check.family.source_axis, other.source_realization));
    REQUIRE(op::same_persistent_axis(check.family.destination_axis, other.target_realization));
    REQUIRE(op::v2::same_stable_id(view.family.exact_support_identity, check.family.exact_support_identity));
    REQUIRE(!cellerator::structure::same_identity(view.projection_identity, check.projection_identity));
    other = axes;
    other.source_realization.domain = target_order.domain;
    REQUIRE(k::project_regulatory(bound, other, scope, check) == ProjectionStatus::axis_mismatch);
    other = axes;
    other.target_realization.order = source_order.logical_order;
    REQUIRE(k::project_regulatory(bound, other, scope, check) == ProjectionStatus::axis_mismatch);
    other = axes;
    other.source_realization.header.schema_version = 0;
    REQUIRE(k::project_regulatory(bound, other, scope, check) == ProjectionStatus::axis_mismatch);
    other = axes;
    other.target_realization.header.kind = {};
    REQUIRE(k::project_regulatory(bound, other, scope, check) == ProjectionStatus::axis_mismatch);
    other = axes;
    other.source_realization.partition = {};
    REQUIRE(k::project_regulatory(bound, other, scope, check) == ProjectionStatus::axis_mismatch);
    other = axes;
    const uint32_t reordered[]{0, 1};
    other.source.entities = reordered;
    REQUIRE(k::project_regulatory(bound, other, scope, check) == ProjectionStatus::axis_mismatch);
    REQUIRE(!check.destination_offsets);
    other.source = axes.source;
    other.source.mapping_revision = "xref-v2";
    REQUIRE(k::project_regulatory(bound, other, scope, check) == ProjectionStatus::catalog_mismatch);
    other.source = axes.source;
    other.target.catalog_revision = "stale";
    REQUIRE(k::project_regulatory(bound, other, scope, check) == ProjectionStatus::catalog_mismatch);
    REQUIRE(k::project_regulatory(bound, axes, {{100, 4}, {}}, check) == ProjectionStatus::invalid_scope);
    ids[1] = 0;
    REQUIRE(k::project_regulatory(bound, axes, scope, check) == ProjectionStatus::invalid_relation);
    ids[1] = 1;
    refs[0] = 0;
    REQUIRE(k::project_regulatory(bound, axes, scope, check) == ProjectionStatus::invalid_relation);

    auto empty = axes;
    const uint32_t empty_target[]{3};
    empty.target = {catalog, empty_target, 1, nullptr, {{100, 2}, {201, 2}, 1}};
    empty.target_realization.order = empty.target.model_axis.logical_order;
    REQUIRE(k::bind_regulatory(catalog, human, empty.source, empty.target, storage, &bound) == k::BindStatus::success);
    REQUIRE(k::project_regulatory(bound, empty, scope, check) == ProjectionStatus::empty);
    REQUIRE(!check.destination_offsets && !check.logical_edge_count);
    const uint32_t missing[]{k::invalid_index, k::invalid_index};
    empty.target = {catalog, missing, 2, nullptr, {{100, 2}, {202, 2}, 2}};
    empty.target_realization.order = empty.target.model_axis.logical_order;
    REQUIRE(k::bind_regulatory(catalog, human, empty.source, empty.target, storage, &bound) == k::BindStatus::success);
    REQUIRE(k::project_regulatory(bound, empty, scope, check) == ProjectionStatus::empty);
    // Both positions lack catalog matches, but these model axes have
    // different orders.
    empty.target.model_axis.logical_order = {203, 2};
    REQUIRE(k::project_regulatory(bound, empty, scope, check) == ProjectionStatus::axis_mismatch);
    return true;
}

} // namespace

int main() { return check_projection() ? 0 : 1; }

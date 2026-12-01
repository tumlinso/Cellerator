#pragma once

#include <Cellerator/execution/identity.hh>
#include <Cellerator/knowledge/perturbation/binding.hh>

namespace cellerator::layout::projection::family {
struct forward_relation_apply_view_v1;
}

namespace cellerator::knowledge::perturbation {

struct ProjectionAxes {
    FeatureAxis source{};
    FeatureAxis target{};
    execution::persistent_axis_identity source_realization{};
    execution::persistent_axis_identity target_realization{};
};

struct ProjectionScope {
    structure::structure_id identity{};
    structure::structure_epoch epoch{};
};

enum class ProjectionStatus : uint8_t {
    success, empty, invalid_scope, catalog_mismatch, axis_mismatch, invalid_relation
};

// The model supplies its endpoint orders, core axis realizations, branch
// identity, and current structure epoch. Each realization must use the
// bound feature order. Its geometry and partition are preserved as supplied.
// Advance the epoch when replacing the branch's logical structure.
// The projection borrows the original target-major topology without copying.
// Keep the binding and its arrays immutable and alive through use. The
// projection and the binding share local edge IDs for weights and evidence.
// Empty support leaves out empty so the model can omit this branch entirely.
ProjectionStatus project_regulatory(const RegulatoryView& bound, const ProjectionAxes& axes,
                                    ProjectionScope scope,
                                    layout::projection::family::forward_relation_apply_view_v1& out) noexcept;

} // namespace cellerator::knowledge::perturbation

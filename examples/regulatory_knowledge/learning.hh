#pragma once

#include <Cellerator/ops/relation/cpu/generic_cpu_relation_apply_v1.hh>

#include <stddef.h>
#include <stdint.h>

namespace cellerator::example::pbmc {

namespace relation_cpu = ops::relation::cpu::v1;
namespace family = layout::projection::family;

inline constexpr unsigned rank = 4;

// Inputs and targets are feature-major with cells contiguous. Each split
// is packed separately with the same feature axes.
struct Batch {
    const float *inputs;
    const float *targets;
    unsigned cells;
};

// Parameter order is edge weight, target bias, U[target, rank], V[rank, TF].
// Both parameter values and gradients use this layout.
struct Parameters {
    float *weights, *bias, *u, *v;
};

struct LearningWorkspace {
    float *one_input;
    float *one_prediction;
    float *predictions; // [target, cell], overwritten by the loss gradient
    float *latent;      // [rank, cell]
};

size_t parameter_count(const family::forward_relation_apply_view_v1 &view) noexcept;
Parameters bind_parameters(const family::forward_relation_apply_view_v1 &view,
                           float *storage) noexcept;
void initialize(const family::forward_relation_apply_view_v1 &view,
                Batch training, Parameters p) noexcept;

relation_cpu::cpu_relation_apply_request_v1
make_apply_request(const family::forward_relation_apply_view_v1 &view) noexcept;

bool forward(relation_cpu::cpu_relation_apply_request_v1 apply, Batch batch,
             Parameters p, LearningWorkspace work, double &mse) noexcept;
bool backward(const family::forward_relation_apply_view_v1 &view, Batch batch,
              Parameters p, LearningWorkspace work, Parameters dp,
              float *input_gradient = nullptr) noexcept;

int self_test() noexcept;

} // namespace cellerator::example::pbmc

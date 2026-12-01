#include "learning.hh"

#include <Cellerator/geometry/discovery/gene_candidate_hash.cuh>
#include <Cellerator/ops/relation/cpu/cpu_transpose_and_contraction_v1.hh>

#include <stdio.h>

namespace cellerator::example::pbmc {
namespace op = execution::operation;
using geometry::discovery::gene_candidates::detail::splitmix64_v1;

size_t parameter_count(const family::forward_relation_apply_view_v1 &view) noexcept {
    return view.logical_edge_count + view.destination_count
        + rank*(view.destination_count + view.source_count);
}

Parameters bind_parameters(const family::forward_relation_apply_view_v1 &view,
                           float *storage) noexcept {
    float *bias = storage + view.logical_edge_count;
    float *u = bias + view.destination_count;
    return {storage, bias, u, u + rank*view.destination_count};
}

void initialize(const family::forward_relation_apply_view_v1 &view,
                Batch training, Parameters p) noexcept {
    const size_t f = view.source_count, t = view.destination_count;
    __builtin_memset(p.weights, 0, view.logical_edge_count*sizeof(float));
    __builtin_memset(p.u, 0, t*rank*sizeof(float));
    for (size_t j = 0; j < t; ++j) {
        double sum = 0;
        for (unsigned i = 0; i < training.cells; ++i)
            sum += training.targets[j*training.cells + i];
        p.bias[j] = float(sum/training.cells);
    }
    const float scale = 0.1F/__builtin_sqrtf(float(f));
    for (size_t j = 0; j < rank*f; ++j)
        p.v[j] = (float(splitmix64_v1(j ^ 71u) >> 48u)/32767.5F - 1.0F)*scale;
}

relation_cpu::cpu_relation_apply_request_v1
make_apply_request(const family::forward_relation_apply_view_v1 &view) noexcept {
    relation_cpu::cpu_relation_apply_request_v1 request{};
    const auto &id = view.family;
    request.projection = view;
    request.problem.operation_identity = {0x50424d435f415050ULL, 1};
    request.problem.relation = {id.structure_identity, id.structure_epoch, id.source_axis,
        id.destination_axis, id.logical_edge_count};
    constexpr auto f32 = execution::numeric_type::f32;
    request.problem.numeric = {f32, f32, f32, f32, f32, f32,
        op::core::rounding_policy::nearest_even, op::core::saturation_policy::none,
        op::nan_policy_v1::reject, {}};
    request.problem.semantic_flags = op::alpha_applied_once | op::beta_applied_once;
    request.problem.dense_width = 1;
    return request;
}

bool forward(relation_cpu::cpu_relation_apply_request_v1 apply, Batch batch,
             Parameters p, LearningWorkspace work, double &mse) noexcept {
    const size_t f = apply.projection.source_count, t = apply.projection.destination_count;
    const size_t n = batch.cells;
    apply.relation_values = p.weights;
    apply.input = work.one_input;
    apply.output = work.one_prediction;
    double squared_error = 0;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < f; ++j) work.one_input[j] = batch.inputs[j*n + i];
        for (size_t j = 0; j < t; ++j) work.one_prediction[j] = 0;
        if (relation_cpu::apply_cpu_relation_v1(apply)
            != relation_cpu::cpu_relation_apply_status_v1::success) return false;
        float h[rank]{};
        for (unsigned k = 0; k < rank; ++k) {
            for (size_t j = 0; j < f; ++j) h[k] += p.v[k*f + j]*work.one_input[j];
            work.latent[k*n + i] = h[k];
        }
        for (size_t j = 0; j < t; ++j) {
            float y = p.bias[j] + work.one_prediction[j];
            for (unsigned k = 0; k < rank; ++k) y += p.u[j*rank + k]*h[k];
            work.predictions[j*n + i] = y;
            const double error = double(y) - batch.targets[j*n + i];
            squared_error += error*error;
        }
    }
    mse = squared_error/(n*t);
    return __builtin_isfinite(mse);
}

bool backward(const family::forward_relation_apply_view_v1 &view, Batch batch,
              Parameters p, LearningWorkspace work, Parameters dp,
              float *input_gradient) noexcept {
    const size_t f = view.source_count, t = view.destination_count, n = batch.cells;
    const float scale = 2.0F/float(t*n);
    float *dy = work.predictions;
    for (size_t j = 0; j < t; ++j) {
        float db = 0;
        for (size_t i = 0; i < n; ++i) {
            const size_t q = j*n + i;
            dy[q] = (dy[q] - batch.targets[q])*scale;
            db += dy[q];
        }
        dp.bias[j] = db;
        for (unsigned k = 0; k < rank; ++k) {
            float du = 0;
            for (size_t i = 0; i < n; ++i) du += dy[j*n + i]*work.latent[k*n + i];
            dp.u[j*rank + k] = du;
        }
    }
    relation_cpu::cpu_edge_contraction_request_v1 edge_gradient{};
    edge_gradient.projection = view;
    edge_gradient.dense_width = batch.cells;
    edge_gradient.source_values = batch.inputs;
    edge_gradient.destination_values = dy;
    edge_gradient.logical_edge_output = dp.weights;
    if (relation_cpu::contract_cpu_relation_support_v1(edge_gradient)
        != relation_cpu::cpu_transpose_status_v1::success) return false;

    float *dh = work.latent;
    for (unsigned k = 0; k < rank; ++k) {
        for (size_t i = 0; i < n; ++i) dh[k*n + i] = 0;
        for (size_t j = 0; j < t; ++j) {
            const float u = p.u[j*rank + k];
            for (size_t i = 0; i < n; ++i) dh[k*n + i] += u*dy[j*n + i];
        }
        for (size_t j = 0; j < f; ++j) {
            float dv = 0;
            for (size_t i = 0; i < n; ++i) dv += dh[k*n + i]*batch.inputs[j*n + i];
            dp.v[k*f + j] = dv;
        }
    }
    if (input_gradient) {
        relation_cpu::cpu_transpose_request_v1 input_vjp{};
        input_vjp.projection = view;
        input_vjp.relation_values = p.weights;
        input_vjp.destination_values = dy;
        input_vjp.source_output = input_gradient;
        input_vjp.dense_width = batch.cells;
        if (relation_cpu::apply_cpu_relation_transpose_v1(input_vjp)
            != relation_cpu::cpu_transpose_status_v1::success) return false;
        for (size_t j = 0; j < f; ++j)
            for (unsigned k = 0; k < rank; ++k)
                for (size_t i = 0; i < n; ++i)
                    input_gradient[j*n + i] += p.v[k*f + j]*dh[k*n + i];
    }
    return true;
}

namespace {

double reference_loss(const float *x, const float *y, Parameters p,
                      double *expected = nullptr) noexcept {
    const double w[2][3] = {{p.weights[2], 0, p.weights[0]}, {0, p.weights[1], 0}};
    double loss = 0;
    for (size_t j = 0; j < 2; ++j) {
        for (size_t i = 0; i < 3; ++i) {
            double predicted = p.bias[j];
            for (size_t r = 0; r < 3; ++r) {
                double coefficient = w[j][r];
                for (unsigned k = 0; k < rank; ++k)
                    coefficient += double(p.u[j*rank + k])*p.v[k*3 + r];
                predicted += coefficient*x[r*3 + i];
            }
            if (expected) expected[j*3 + i] = predicted;
            const double error = predicted - y[j*3 + i];
            loss += error*error;
        }
    }
    return loss/6;
}

execution::persistent_axis_identity test_axis(uint64_t seed) noexcept {
    return {{execution::biological_abi_version,
             execution::serialized_record_kind::persistent_axis_identity,
             sizeof(execution::persistent_axis_identity)},
        {seed, 1}, {seed + 1, 1}, {seed + 2, 1}, {seed + 3, 1}};
}

} // namespace

int self_test() noexcept {
    const uint64_t offsets[]{0, 2, 3}, sources[]{0, 2, 1}, edges[]{2, 0, 1};
    family::forward_relation_apply_view_v1 view{};
    view.family.family_identity = {1, 2};
    view.family.exact_support_identity = {2, 3};
    view.family.structure_identity = {3, 4};
    view.family.structure_epoch = {1};
    view.family.source_axis = test_axis(20);
    view.family.destination_axis = test_axis(30);
    view.family.logical_edge_order = {4, 5};
    view.family.logical_edge_count = 3;
    view.destination_offsets = offsets;
    view.source_indices = sources;
    view.logical_edge_ids = edges;
    view.source_count = 3;
    view.destination_count = 2;
    view.logical_edge_count = 3;
    float x[]{0.8F, 0, -0.2F, 0.9F, -0.3F, 0.2F, -0.5F, 0.7F, 1.2F};
    const float y[]{-1.0F, 0, 0.2F, 0.9F, 0.5F, -0.4F};
    float storage[25], gradient[25], dx[9];
    float input[3], prediction[2], predicted[6], latent[rank*3];
    const Batch batch{x, y, 3};
    const LearningWorkspace work{input, prediction, predicted, latent};
    const Parameters p = bind_parameters(view, storage);
    const Parameters dp = bind_parameters(view, gradient);
    const size_t count = parameter_count(view);
    for (size_t i = 0; i < count; ++i) storage[i] = float(int(i%13) - 6)*0.09F;
    double mse = 0, expected[6];
    const double oracle = reference_loss(x, y, p, expected);
    if (!forward(make_apply_request(view), batch, p, work, mse)
        || __builtin_fabs(mse - oracle) > 1e-6) return 1;
    for (size_t i = 0; i < 6; ++i)
        if (__builtin_fabs(predicted[i] - expected[i]) > 1e-6) return 1;
    if (!backward(view, batch, p, work, dp, dx)) return 1;
    double maximum_error = 0;
    for (size_t i = 0; i < count + 9; ++i) {
        float &variable = i < count ? storage[i] : x[i - count];
        const float original = variable, analytic = i < count ? gradient[i] : dx[i - count];
        const float low = original - 0.001F, high = original + 0.001F;
        variable = low;
        const double below = reference_loss(x, y, p);
        variable = high;
        const double above = reference_loss(x, y, p);
        variable = original;
        const double error = __builtin_fabs(analytic - (above - below)/(double(high) - low));
        if (!__builtin_isfinite(error)) return 1;
        if (error > maximum_error) maximum_error = error;
    }
    printf("Masked-target dense oracle gradient max absolute error %.9g\n", maximum_error);
    return maximum_error <= 1e-6 ? 0 : 1;
}

} // namespace cellerator::example::pbmc

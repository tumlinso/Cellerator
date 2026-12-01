#include <Cellerator/knowledge/perturbation/projection.hh>
#include <Cellerator/knowledge/generated.hh>
#include <Cellerator/ops/relation/cpu/cpu_transpose_and_contraction_v1.hh>
#include <Cellerator/ops/relation/cpu/generic_cpu_relation_apply_v1.hh>

#include <cblas.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

namespace k = cellerator::knowledge::perturbation;
namespace ex = cellerator::execution;
namespace structure = cellerator::structure;
namespace op = ex::operation;
namespace cpu = cellerator::ops::relation::cpu::v1;
namespace proj = cellerator::layout::projection::family;

namespace {

constexpr uint32_t human = 9606;

template<class T>
struct Array {
    explicit Array(uint64_t count) : p(new T[count]{}) {}
    ~Array() { delete[] p; }
    Array(const Array&) = delete;
    Array& operator=(const Array&) = delete;
    T* const p;
};

double seconds() {
    timespec t{};
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &t) != 0) abort();
    return double(t.tv_sec) + 1.0e-9*double(t.tv_nsec);
}

float signal(uint64_t i, uint64_t salt) {
    uint64_t h = (i + salt*0xd2b74407b1ce6e93ull)*0x9e3779b97f4a7c15ull;
    h = (h ^ (h >> 30))*0xbf58476d1ce4e5b9ull;
    h = (h ^ (h >> 27))*0x94d049bb133111ebull;
    return float(int(h >> 40) - 8388608)*0x1p-23f;
}

struct Axes {
    explicit Axes(uint32_t count) : sources(count), targets(count) {}
    Array<uint32_t> sources, targets;
    uint32_t source_count = 0, target_count = 0;
};

void select_human_axes(const k::KnowledgeCatalogView& catalog, Axes& axes) {
    Array<uint8_t> included(catalog.entity_count);
    for (uint32_t i = 0; i < catalog.assertion_count; ++i) {
        const auto& a = catalog.assertions[i];
        if (catalog.entities[a.regulator].taxon != human) continue;
        included.p[a.regulator] |= 1;
        included.p[a.target] |= 2;
    }
    for (uint32_t i = 0; i < catalog.entity_count; ++i) {
        if (included.p[i] & 1) axes.sources.p[axes.source_count++] = i;
        if (included.p[i] & 2) axes.targets.p[axes.target_count++] = i;
    }
}

struct BoundRelation {
    explicit BoundRelation(const k::RegulatoryRequirements& r)
        : offsets(r.target_offsets), sources(r.edges), edge_ids(r.edges),
          assertion_offsets(r.edge_assertion_offsets), assertions(r.assertions),
          source_matches(r.source_matches), target_matches(r.target_matches) {}

    Array<uint64_t> offsets, sources, edge_ids;
    Array<uint32_t> assertion_offsets, assertions;
    Array<k::MatchStatus> source_matches, target_matches;
    k::RegulatoryView view{};
};

bool prepare(const k::KnowledgeCatalogView& catalog, k::FeatureAxis sources, k::FeatureAxis targets,
             const k::RegulatoryRequirements& r, BoundRelation& binding) {
    Array<k::AxisPosition> source_map(r.entity_maps), target_map(r.entity_maps);
    Array<k::RegulatoryCandidate> candidates(r.candidates);
    const k::RegulatoryStorage storage{
        binding.offsets.p, r.target_offsets, binding.sources.p, binding.edge_ids.p, r.edges,
        binding.assertion_offsets.p, r.edge_assertion_offsets, binding.assertions.p, r.assertions,
        binding.source_matches.p, r.source_matches, binding.target_matches.p, r.target_matches,
        source_map.p, target_map.p, r.entity_maps, candidates.p, r.candidates};
    return k::bind_regulatory(catalog, human, sources, targets, storage, &binding.view)
            == k::BindStatus::success &&
        !binding.view.diagnostics.missing_assertions && !binding.view.diagnostics.ambiguous_assertions;
}

struct SparseProvider {
    SparseProvider(proj::forward_relation_apply_view_v1 view, const float* weights)
        : projection(view) {
        forward.projection = projection;
        forward.relation_values = weights;
        const auto& id = projection.family;
        auto& p = forward.problem;
        p.operation_identity = {0x5452525553544f50ULL, 1};
        p.relation = {id.structure_identity, id.structure_epoch,
                      id.source_axis, id.destination_axis, id.logical_edge_count};
        constexpr auto f32 = ex::numeric_type::f32;
        p.numeric = {f32, f32, f32, f32, f32, f32, op::core::rounding_policy::nearest_even,
                     op::core::saturation_policy::none, op::nan_policy_v1::propagate, {}};
        p.semantic_flags = op::alpha_applied_once | op::beta_applied_once;
        p.dense_width = 1;
    }

    proj::forward_relation_apply_view_v1 projection{};
    cpu::cpu_relation_apply_request_v1 forward{};
};

struct Results {
    Results(int f, int t, int batch, uint32_t edges)
        : y(uint64_t(t)*batch), dx(uint64_t(f)*batch), dw(edges) {}
    Array<float> y, dx, dw;
};

struct Batch {
    Batch(const proj::forward_relation_apply_view_v1& projection, int width)
        : f(int(projection.source_count)), t(int(projection.destination_count)), b(width),
          x(uint64_t(f)*b), dy(uint64_t(t)*b), gather(b == 1 ? 0 : f), scatter(b == 1 ? 0 : t) {
        for (uint64_t i = 0; i < uint64_t(f)*b; ++i) x.p[i] = signal(i, 2);
        for (uint64_t i = 0; i < uint64_t(t)*b; ++i) dy.p[i] = signal(i, 3);
    }
    const int f, t, b;
    Array<float> x, dy, gather, scatter;
};

void edge_gradient(const proj::forward_relation_apply_view_v1& projection,
                   const Batch& data, float* dw) {
    cpu::cpu_edge_contraction_request_v1 request{};
    request.projection = projection;
    request.source_values = data.x.p;
    request.destination_values = data.dy.p;
    request.logical_edge_output = dw;
    request.dense_width = uint32_t(data.b);
    if (cpu::contract_cpu_relation_support_v1(request) != cpu::cpu_transpose_status_v1::success) abort();
}

void sparse_step(const SparseProvider& provider, const Batch& data, const Results& result) {
    auto forward = provider.forward;
    if (data.b == 1) {
        forward.input = data.x.p;
        forward.output = result.y.p;
        if (cpu::apply_cpu_relation_v1(forward) != cpu::cpu_relation_apply_status_v1::success) abort();
    } else {
        forward.input = data.gather.p;
        forward.output = data.scatter.p;
        for (int j = 0; j < data.b; ++j) {
            for (int i = 0; i < data.f; ++i) data.gather.p[i] = data.x.p[uint64_t(i)*data.b+j];
            if (cpu::apply_cpu_relation_v1(forward) != cpu::cpu_relation_apply_status_v1::success) abort();
            for (int i = 0; i < data.t; ++i) result.y.p[uint64_t(i)*data.b+j] = data.scatter.p[i];
        }
    }
    cpu::cpu_transpose_request_v1 reverse{};
    reverse.projection = provider.projection;
    reverse.relation_values = forward.relation_values;
    reverse.destination_values = data.dy.p;
    reverse.source_output = result.dx.p;
    reverse.dense_width = uint32_t(data.b);
    if (cpu::apply_cpu_relation_transpose_v1(reverse) != cpu::cpu_transpose_status_v1::success) abort();
    edge_gradient(provider.projection, data, result.dw.p);
}

void dense_step(const proj::forward_relation_apply_view_v1& projection, const float* weights,
                const Batch& data, const Results& result) {
    int f = data.f, t = data.t, b = data.b;
    if (b == 1) {
        cblas_sgemv(CblasRowMajor, CblasNoTrans, t, f, 1, weights, f, data.x.p, 1, 0, result.y.p, 1);
        cblas_sgemv(CblasRowMajor, CblasTrans, t, f, 1, weights, f, data.dy.p, 1, 0, result.dx.p, 1);
    } else {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, t, b, f, 1, weights, f,
                    data.x.p, b, 0, result.y.p, b);
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, f, b, t, 1, weights, f,
                    data.dy.p, b, 0, result.dx.p, b);
    }
    edge_gradient(projection, data, result.dw.p);
}

struct Errors {
    double forward = 0, input_gradient = 0, weight_gradient = 0;
};

using Ref = double;

double compare(const float* sparse, const float* dense, const Ref* reference, uint64_t n) {
    double maximum = 0;
    for (uint64_t i = 0; i < n; ++i) {
        if (!__builtin_isfinite(sparse[i]) || !__builtin_isfinite(dense[i])) return __builtin_inf();
        maximum = __builtin_fmax(maximum,
            __builtin_fmax(__builtin_fabs(sparse[i]-reference[i]), __builtin_fabs(dense[i]-reference[i]))
            / (1.0 + __builtin_fabs(reference[i])));
    }
    return maximum;
}

Errors check(const SparseProvider& provider, const Batch& data, const Results& sparse, const Results& dense) {
    const auto& p = provider.projection;
    const float* w = provider.forward.relation_values;
    uint64_t nx = uint64_t(data.f)*data.b, ny = uint64_t(data.t)*data.b;
    Array<Ref> y(ny), dx(nx), dw(p.logical_edge_count);
    for (int i = 0; i < data.t; ++i) {
        for (uint64_t e = p.destination_offsets[i]; e < p.destination_offsets[i+1]; ++e) {
            uint64_t s = p.source_indices[e], k = p.logical_edge_ids[e];
            for (int j = 0; j < data.b; ++j) {
                uint64_t a = s*data.b+j, b = uint64_t(i)*data.b+j;
                y.p[b] += double(w[k])*data.x.p[a];
                dx.p[a] += double(w[k])*data.dy.p[b];
                dw.p[k] += double(data.x.p[a])*data.dy.p[b];
            }
        }
    }
    return {compare(sparse.y.p, dense.y.p, y.p, ny),
            compare(sparse.dx.p, dense.dx.p, dx.p, nx),
            compare(sparse.dw.p, dense.dw.p, dw.p, p.logical_edge_count)};
}

constexpr int samples = 7;

void write_samples(FILE* metrics, const char* key, double (&values)[samples]) {
    for (int i = 1; i < samples; ++i) {
        for (int j = i; j > 0 && values[j-1] > values[j]; --j) {
            double tmp = values[j];
            values[j] = values[j-1];
            values[j-1] = tmp;
        }
    }
    fprintf(metrics, "    \"%s_median_seconds\": %.9g, \"%s_min_seconds\": %.9g, \"%s_max_seconds\": %.9g",
            key, values[samples/2], key, values[0], key, values[samples-1]);
}

bool measure(const SparseProvider& provider, const float* weights, FILE* metrics, int width) {
    const auto& p = provider.projection;
    Batch data(p, width);
    Results sparse(data.f, data.t, data.b, uint32_t(p.logical_edge_count));
    Results dense(data.f, data.t, data.b, uint32_t(p.logical_edge_count));
    sparse_step(provider, data, sparse);
    dense_step(p, weights, data, dense);
    const auto error = check(provider, data, sparse, dense);
    if (error.forward > 3e-5 || error.input_gradient > 3e-5 || error.weight_gradient > 3e-5) {
        fprintf(stderr, "batch %d: error %.9g %.9g %.9g\n",
                width, error.forward, error.input_gradient, error.weight_gradient);
        return false;
    }
    if (!metrics) {
        printf("batch %d: maximum scaled FP32 errors: forward %.9g, input gradient %.9g, "
               "supported weight gradient %.9g\n", width, error.forward, error.input_gradient,
               error.weight_gradient);
        return true;
    }

    constexpr int iterations = 32;
    double elapsed[2][samples]{};
    for (int sample = 0; sample < samples; ++sample) {
        for (int run = 0; run < 2; ++run) {
            int which = (run + sample) & 1;
            const double begin = seconds();
            if (which == 0) {
                for (int i = 0; i < iterations; ++i) sparse_step(provider, data, sparse);
            } else {
                for (int i = 0; i < iterations; ++i) dense_step(p, weights, data, dense);
            }
            elapsed[which][sample] = (seconds() - begin)/iterations;
        }
    }
    const uint64_t features = uint64_t(data.f) + data.t;
    const uint64_t common = sizeof(float)*(2*features*width + p.logical_edge_count);
    fprintf(metrics, ",\n  \"batch_%d\": {\n", width);
    fprintf(metrics, "    \"common_input_output_gradient_bytes\": %llu,\n", static_cast<unsigned long long>(common));
    fprintf(metrics, "    \"sparse_batch_scratch_bytes\": %llu,\n",
            static_cast<unsigned long long>(width == 1 ? 0 : sizeof(float)*features));
    fprintf(metrics, "    \"max_scaled_forward_error\": %.9g, \"max_scaled_input_gradient_error\": %.9g, "
            "\"max_scaled_weight_gradient_error\": %.9g,\n", error.forward, error.input_gradient, error.weight_gradient);
    write_samples(metrics, "sparse", elapsed[0]);
    fprintf(metrics, ",\n");
    write_samples(metrics, "openblas", elapsed[1]);
    fprintf(metrics, "\n  }");
    return true;
}

} // namespace

int main(int argc, char** argv) {
    const bool verify_only = argc == 2 && strcmp(argv[1], "--check") == 0;
    if (!verify_only && !(argc == 3 && strcmp(argv[1], "--metrics") == 0)) {
        fprintf(stderr, "usage: %s --check | --metrics FILE\n", argv[0]);
        return 2;
    }
    cpu_set_t allowed{};
    if (!verify_only) {
        const int core = sched_getcpu();
        if (core < 0 || core >= CPU_SETSIZE) return 2;
        CPU_SET(core, &allowed);
        if (sched_setaffinity(0, sizeof(allowed), &allowed) != 0) {
            perror("pin benchmark CPU");
            return 2;
        }
    }
    openblas_set_num_threads(1);
    const auto& catalog = k::generated::catalog();
    const double start = verify_only ? 0 : seconds();
    Axes axes(catalog.entity_count);
    select_human_axes(catalog, axes);
    constexpr uint64_t domain = 0x545252555354ULL;
    const k::FeatureAxis sources{catalog, axes.sources.p, axes.source_count, nullptr,
        {{domain, 1}, {domain, 1}, axes.source_count}};
    const k::FeatureAxis targets{catalog, axes.targets.p, axes.target_count, nullptr,
        {{domain, 2}, {domain, 2}, axes.target_count}};
    if (!sources.count || !targets.count || sources.count > INT32_MAX || targets.count > INT32_MAX) {
        fprintf(stderr, "human TRRUST axes are unavailable or exceed OpenBLAS integer dimensions\n");
        return 1;
    }
    const auto req = k::regulatory_requirements(catalog, sources, targets);
    BoundRelation binding(req);
    if (!prepare(catalog, sources, targets, req, binding) || !binding.view.edge_count) {
        fprintf(stderr, "human TRRUST binding failed\n");
        return 1;
    }
    Array<float> weights(binding.view.edge_count);
    for (uint32_t i = 0; i < binding.view.edge_count; ++i) weights.p[i] = signal(i, 1);
    // Each CPU operand covers one complete dense feature axis in catalog order.
    constexpr ex::serialized_record_header axis_header{ex::biological_abi_version,
        ex::serialized_record_kind::persistent_axis_identity, sizeof(ex::persistent_axis_identity)};
    constexpr structure::geometry_id dense_feature_axis{domain, 4};
    constexpr structure::partition_id single_partition{domain, 5};
    const k::ProjectionAxes projection_axes{sources, targets,
        {axis_header, sources.model_axis.domain, sources.model_axis.logical_order,
            dense_feature_axis, single_partition},
        {axis_header, targets.model_axis.domain, targets.model_axis.logical_order,
            dense_feature_axis, single_partition}};
    proj::forward_relation_apply_view_v1 view;
    if (k::project_regulatory(binding.view, projection_axes, {{domain, 3}, {1}}, view)
        != k::ProjectionStatus::success) {
        fprintf(stderr, "human TRRUST projection failed\n");
        return 1;
    }
    const SparseProvider provider(view, weights.p);
    const double sparse_prepared = verify_only ? 0 : seconds();
    const uint64_t dense_count = uint64_t(sources.count)*targets.count;
    Array<float> dense(dense_count);
    double weight_checksum = 0;
    for (uint32_t i = 0; i < targets.count; ++i) {
        for (uint64_t e = binding.offsets.p[i]; e < binding.offsets.p[i+1]; ++e) {
            float w = weights.p[binding.edge_ids.p[e]];
            dense.p[uint64_t(i)*sources.count+binding.sources.p[e]] = w;
            weight_checksum += double(w);
        }
    }
    const double dense_prepared = verify_only ? 0 : seconds();
    printf("human TRRUST %s: %u regulators, %u targets, %u edges, %u source assertions\n",
            catalog.revision, sources.count, targets.count, binding.view.edge_count, binding.view.assertion_count);
    const uint64_t mapping_capacity_bytes =
        2*uint64_t(catalog.entity_count)*sizeof(uint32_t) +
        sizeof(uint64_t)*(req.target_offsets + 2*uint64_t(req.edges)) +
        sizeof(uint32_t)*(req.edge_assertion_offsets + req.assertions) +
        sizeof(k::MatchStatus)*(uint64_t(req.source_matches) + req.target_matches);
    const uint64_t binding_scratch_bytes =
        2*uint64_t(req.entity_maps)*sizeof(k::AxisPosition) + sizeof(k::RegulatoryCandidate)*uint64_t(req.candidates);
    const uint64_t edge_weight_bytes = sizeof(float)*uint64_t(binding.view.edge_count);
    const uint64_t dense_weight_bytes = sizeof(float)*dense_count;
    if (verify_only) {
        printf("caller bytes: mapping %llu, binding scratch %llu, edge weights %llu, expanded dense weights %llu\n",
                static_cast<unsigned long long>(mapping_capacity_bytes),
                static_cast<unsigned long long>(binding_scratch_bytes),
                static_cast<unsigned long long>(edge_weight_bytes),
                static_cast<unsigned long long>(dense_weight_bytes));
        return measure(provider, dense.p, nullptr, 1) && measure(provider, dense.p, nullptr, 32) ? 0 : 1;
    }

    FILE* metrics = fopen(argv[2], "w");
    if (!metrics) {
        perror(argv[2]);
        return 2;
    }
    fprintf(metrics, "{\n  \"revision\": \"%s\", \"openblas\": \"%s\", \"logical_cpu\": %d,\n",
            catalog.revision, openblas_get_config(), sched_getcpu());
    fprintf(metrics, "  \"regulators\": %u, \"targets\": %u, \"supported_pairs\": %u, \"assertions\": %u,\n",
            sources.count, targets.count, binding.view.edge_count, binding.view.assertion_count);
    fprintf(metrics, "  \"bind_allocate_fill_seconds\": %.9g, \"dense_expand_additional_seconds\": %.9g,\n",
            sparse_prepared-start, dense_prepared-sparse_prepared);
    fprintf(metrics, "  \"common_mapping_capacity_bytes\": %llu, \"binding_scratch_capacity_bytes\": %llu,\n",
            static_cast<unsigned long long>(mapping_capacity_bytes),
            static_cast<unsigned long long>(binding_scratch_bytes));
    fprintf(metrics, "  \"common_edge_weights_bytes\": %llu, \"dense_additional_weights_bytes\": %llu,\n",
            static_cast<unsigned long long>(edge_weight_bytes), static_cast<unsigned long long>(dense_weight_bytes));
    fprintf(metrics, "  \"weight_checksum\": %.9g", weight_checksum);
    const bool ok = measure(provider, dense.p, metrics, 1) && measure(provider, dense.p, metrics, 32);
    fprintf(metrics, "\n}\n");
    return fclose(metrics) == 0 && ok ? 0 : 1;
}

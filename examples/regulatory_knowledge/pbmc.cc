#include "learning.hh"
#include "pbmc_fixture.hh"

#include <Cellerator/geometry/discovery/gene_candidate_hash.cuh>
#include <Cellerator/knowledge/perturbation/projection.hh>
#include <Cellerator/knowledge/generated.hh>
#include <Cellerator/memory/workspace.hh>

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

namespace cellerator::example::pbmc {
namespace knowledge = cellerator::knowledge::perturbation;
namespace {

using geometry::discovery::gene_candidates::detail::splitmix64_v1;

constexpr uint32_t human = 9606;
constexpr unsigned cells = 2700, train_cells = 2160, validation_cells = 270, test_cells = 270;
constexpr unsigned min_detected_training_cells = train_cells/20;
constexpr unsigned steps = 60;

struct Storage {
    unsigned char *data = nullptr;
    ~Storage() { free(data); }
    Storage() = default;
    Storage(const Storage&) = delete;
    Storage &operator=(const Storage&) = delete;

    // Each setup phase requests a single fixed-size block.
    memory::workspace allocate(size_t bytes) noexcept {
        if (data) return {};
        data = static_cast<unsigned char*>(malloc(bytes));
        return {data, bytes};
    }
};

double seconds() noexcept {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return double(t.tv_sec) + 1e-9*double(t.tv_nsec);
}

void rank_rows(unsigned (&rows)[cells]) noexcept {
    uint64_t hash[cells];
    for (unsigned i = 0; i < cells; ++i) {
        rows[i] = i;
        hash[i] = splitmix64_v1(7u ^ i);
    }
    for (unsigned gap = cells/2; gap; gap /= 2) {
        for (unsigned i = gap; i < cells; ++i) {
            const unsigned row = rows[i];
            unsigned j = i;
            while (j >= gap && hash[row] < hash[rows[j - gap]]) {
                rows[j] = rows[j - gap];
                j -= gap;
            }
            rows[j] = row;
        }
    }
}

// Retained arrays use the fixture's original feature order. Axis entries
// address the catalog; column maps address the independently ordered H5AD.
struct SelectedAxes {
    Storage identities;
    uint32_t *source_entities = nullptr, *target_entities = nullptr;
    unsigned source_count = 0, target_count = 0;
    uint32_t supported_assertions = 0;
};

bool select_axes(const knowledge::KnowledgeCatalogView &catalog, const Fixture &fixture,
                 const unsigned (&rows)[cells], uint32_t *source_slot,
                 uint32_t *target_slot, SelectedAxes &out) noexcept {
    Storage scratch;
    const size_t c = fixture.columns;
    auto storage = scratch.allocate(c*(sizeof(knowledge::FeatureKey) + 2*sizeof(uint32_t)
        + sizeof(unsigned) + sizeof(knowledge::MatchStatus)) + catalog.entity_count);
    knowledge::FeatureKey *keys;
    knowledge::MatchStatus *matches;
    uint32_t *columns, *order;
    unsigned *detections;
    uint8_t *flags;
    using memory::status;
    if (memory::take(&storage, c, &keys) != status::success
        || memory::take(&storage, c, &columns) != status::success
        || memory::take(&storage, c, &order) != status::success
        || memory::take(&storage, c, &detections) != status::success
        || memory::take(&storage, c, &matches) != status::success
        || memory::take(&storage, catalog.entity_count, &flags) != status::success) return false;
    for (unsigned col = 0; col < c; ++col)
        keys[col] = {knowledge::EntityKind::gene, human, fixture.symbols + size_t(col)*fixture.symbol_stride};
    if (knowledge::resolve_features(catalog, keys, fixture.columns, columns, matches, order,
            fixture.columns) != knowledge::BindStatus::success)
        return false;

    __builtin_memset(detections, 0, c*sizeof(unsigned));
    for (unsigned i = validation_cells + test_cells; i < cells; ++i) {
        const unsigned row = rows[i];
        for (unsigned p = fixture.row_offsets[row]; p < fixture.row_offsets[row + 1]; ++p)
            if (fixture.counts[p] > 0) ++detections[fixture.column_indices[p]];
    }
    __builtin_memset(flags, 0, catalog.entity_count);
    constexpr uint8_t observed = 1, regulator = 2, source = 4, target = 8;
    for (unsigned col = 0; col < c; ++col)
        if (columns[col] != knowledge::invalid_index && detections[col] >= min_detected_training_cells)
            flags[columns[col]] |= observed;
    for (uint32_t i = 0; i < catalog.assertion_count; ++i) {
        const auto &edge = catalog.assertions[i];
        if (edge.regulator >= catalog.entity_count || edge.target >= catalog.entity_count) return false;
        if (catalog.entities[edge.regulator].taxon == human) flags[edge.regulator] |= regulator;
    }
    for (uint32_t i = 0; i < catalog.assertion_count; ++i) {
        const auto &edge = catalog.assertions[i];
        if ((flags[edge.regulator] & observed) && (flags[edge.target] & observed)
            && !(flags[edge.target] & regulator)) {
            flags[edge.regulator] |= source;
            flags[edge.target] |= target;
            ++out.supported_assertions;
        }
    }
    unsigned f = 0, t = 0;
    for (unsigned col = 0; col < c; ++col) {
        const auto entity = columns[col];
        if (entity == knowledge::invalid_index) continue;
        f += (flags[entity] & source) != 0;
        t += (flags[entity] & target) != 0;
    }
    if (f < 2 || t < 2) return false;
    auto axis_storage = out.identities.allocate((size_t(f) + t)*sizeof(uint32_t));
    if (memory::take(&axis_storage, f, &out.source_entities) != status::success
        || memory::take(&axis_storage, t, &out.target_entities) != status::success) return false;
    out.source_count = f;
    out.target_count = t;
    f = 0;
    t = 0;
    for (unsigned col = 0; col < c; ++col) {
        source_slot[col] = knowledge::invalid_index;
        target_slot[col] = knowledge::invalid_index;
        const auto entity = columns[col];
        if (entity == knowledge::invalid_index) continue;
        if (flags[entity] & source) {
            out.source_entities[f] = entity;
            source_slot[col] = f++;
        }
        if (flags[entity] & target) {
            out.target_entities[t] = entity;
            target_slot[col] = t++;
        }
    }
    return true;
}

struct BoundRelation {
    Storage storage;
    size_t bytes = 0;
    knowledge::RegulatoryView view{};
};

bool prepare_relation(const knowledge::KnowledgeCatalogView &catalog,
                      const SelectedAxes &axes, knowledge::FeatureAxis source,
                      knowledge::FeatureAxis target, BoundRelation &out) noexcept {
    auto sizes = knowledge::regulatory_requirements(catalog, source, target);
    sizes.edges = sizes.assertions = sizes.candidates = axes.supported_assertions;
    sizes.edge_assertion_offsets = uint64_t(axes.supported_assertions) + 1;
    out.bytes = sizeof(uint64_t)*(sizes.target_offsets + 2*size_t(sizes.edges))
        + sizeof(uint32_t)*(sizes.edge_assertion_offsets + sizes.assertions)
        + sizeof(knowledge::MatchStatus)*(size_t(sizes.source_matches) + sizes.target_matches);
    auto retained = out.storage.allocate(out.bytes);
    Storage scratch_storage;
    auto scratch = scratch_storage.allocate(2*size_t(sizes.entity_maps)*sizeof(knowledge::AxisPosition)
        + size_t(sizes.candidates)*sizeof(knowledge::RegulatoryCandidate));
    knowledge::RegulatoryStorage storage{};
    using memory::status;
    if (memory::take(&retained, sizes.target_offsets, &storage.target_offsets) != status::success
        || memory::take(&retained, sizes.edges, &storage.source_indices) != status::success
        || memory::take(&retained, sizes.edges, &storage.logical_edge_ids) != status::success
        || memory::take(&retained, sizes.edge_assertion_offsets, &storage.edge_assertion_offsets) != status::success
        || memory::take(&retained, sizes.assertions, &storage.assertion_indices) != status::success
        || memory::take(&retained, sizes.source_matches, &storage.source_matches) != status::success
        || memory::take(&retained, sizes.target_matches, &storage.target_matches) != status::success
        || memory::take(&scratch, sizes.entity_maps, &storage.source_map) != status::success
        || memory::take(&scratch, sizes.entity_maps, &storage.target_map) != status::success
        || memory::take(&scratch, sizes.candidates, &storage.candidates) != status::success) return false;
    storage.target_offset_capacity = sizes.target_offsets;
    storage.edge_capacity = sizes.edges;
    storage.edge_assertion_offset_capacity = sizes.edge_assertion_offsets;
    storage.assertion_capacity = sizes.assertions;
    storage.source_match_capacity = sizes.source_matches;
    storage.target_match_capacity = sizes.target_matches;
    storage.entity_map_capacity = sizes.entity_maps;
    storage.candidate_capacity = sizes.candidates;
    return knowledge::bind_regulatory(catalog, human, source, target, storage, &out.view)
        == knowledge::BindStatus::success && out.view.edge_count > 1
        && out.view.assertion_count == axes.supported_assertions;
}

// Make a graph of the same degree on both axes by exchanging source slots
// between two distinct rows. Self/duplicate pairs are excluded by construction.
unsigned shuffle_sources(const knowledge::RegulatoryView &view, uint64_t *control,
                         uint32_t *edge_targets, int *degree_delta) noexcept {
    const auto *offsets = view.target_offsets;
    for (uint32_t j = 0; j < view.target_axis.count; ++j)
        for (uint64_t i = offsets[j]; i < offsets[j + 1]; ++i) edge_targets[i] = j;
    for (uint32_t i = 0; i < view.edge_count; ++i) control[i] = view.source_indices[i];

    uint64_t state = 379;
    for (uint64_t i = 0; i < uint64_t(view.edge_count)*20; ++i) {
        state = splitmix64_v1(state);
        const auto a = uint32_t(state % view.edge_count);
        state = splitmix64_v1(state);
        const auto b = uint32_t(state % view.edge_count);
        const uint32_t j = edge_targets[a], k = edge_targets[b];
        const uint64_t p = control[a], q = control[b];
        if (j == k || p == q) continue;
        bool duplicate = false;
        for (uint64_t e = offsets[j]; e < offsets[j + 1]; ++e) duplicate |= control[e] == q;
        for (uint64_t e = offsets[k]; e < offsets[k + 1]; ++e) duplicate |= control[e] == p;
        if (!duplicate) {
            control[a] = q;
            control[b] = p;
        }
    }

    for (uint32_t f = 0; f < view.source_axis.count; ++f) degree_delta[f] = 0;
    for (uint32_t i = 0; i < view.edge_count; ++i) {
        ++degree_delta[control[i]];
        --degree_delta[view.source_indices[i]];
    }
    for (uint32_t f = 0; f < view.source_axis.count; ++f)
        if (degree_delta[f] != 0) return 0;

    unsigned added = 0;
    for (uint32_t j = 0; j < view.target_axis.count; ++j) {
        const uint64_t begin = offsets[j], end = offsets[j + 1];
        for (uint64_t i = begin + 1; i < end; ++i) {
            const auto p = control[i];
            uint64_t q = i;
            for (; q > begin && control[q - 1] > p; --q) control[q] = control[q - 1];
            control[q] = p;
        }
        uint64_t original = begin;
        for (uint64_t i = begin; i < end; ++i) {
            while (original < end && view.source_indices[original] < control[i]) ++original;
            added += original == end || view.source_indices[original] != control[i];
        }
    }
    return added;
}

family::forward_relation_apply_view_v1 shuffled_projection(
    family::forward_relation_apply_view_v1 view, const uint64_t *sources) noexcept {
    // The control shares endpoint order and degree counts with the curated
    // branch. Its local edge slots refer to the rewired pairs.
    constexpr uint64_t domain = 0x50424d4353485546ULL;
    uint64_t support = splitmix64_v1(view.family.exact_support_identity.low ^ domain);
    for (uint64_t k = 0; k < view.logical_edge_count; ++k)
        support = splitmix64_v1(support ^ sources[k]);
    view.family.family_identity = {domain, 1};
    view.family.exact_support_identity = {support, domain};
    view.family.structure_identity = {domain, 1};
    view.family.logical_edge_order = {support, domain};
    view.projection_identity = {splitmix64_v1(support ^ view.projection_identity.low), domain};
    view.physical_edge_order = view.family.logical_edge_order;
    view.source_indices = sources;
    return view;
}

Batch pack(const Fixture &fixture, const SelectedAxes &axes, const uint32_t *source_slot,
           const uint32_t *target_slot, const unsigned *rows, unsigned n, float *storage) noexcept {
    const size_t f = axes.source_count, t = axes.target_count;
    float *x = storage, *y = x + f*n;
    __builtin_memset(storage, 0, (f + t)*n*sizeof(float));
    for (unsigned i = 0; i < n; ++i) {
        const unsigned row = rows[i];
        for (unsigned p = fixture.row_offsets[row]; p < fixture.row_offsets[row + 1]; ++p) {
            const unsigned col = fixture.column_indices[p];
            const auto s = source_slot[col], t_slot = target_slot[col];
            if (s != knowledge::invalid_index) x[size_t(s)*n + i] = __builtin_log1pf(fixture.counts[p]);
            if (t_slot != knowledge::invalid_index) y[size_t(t_slot)*n + i] = __builtin_log1pf(fixture.counts[p]);
        }
    }
    return {x, y, n};
}

bool train(const char *label, const family::forward_relation_apply_view_v1 &view,
           Batch training, Batch validation, Batch testing,
           float *storage, size_t workspace_bytes) noexcept {
    const double fit_start = seconds();
    const size_t n = parameter_count(view), f = view.source_count, t = view.destination_count;
    const auto apply = make_apply_request(view);
    const Parameters p = bind_parameters(view, storage), dp = bind_parameters(view, storage + n);
    float *m = storage + 2*n, *v = m + n, *best = v + n;
    float *input = best + n, *prediction = input + f;
    float *predictions = prediction + t, *latent = predictions + t*training.cells;
    const LearningWorkspace work{input, prediction, predictions, latent};
    initialize(view, training, p);
    __builtin_memset(m, 0, 2*n*sizeof(float));
    double initial_val = 0;
    if (!forward(apply, validation, p, work, initial_val)) return false;
    double best_val = initial_val, train_ms = 0, derivative_ms = 0;
    __builtin_memcpy(best, storage, n*sizeof(float));
    unsigned best_step = 0;
    float beta1_power = 1, beta2_power = 1;
    for (unsigned step = 1; step <= steps; ++step) {
        double train_loss = 0, validation_loss = 0;
        const double start = seconds();
        if (!forward(apply, training, p, work, train_loss)) return false;
        const double ready = seconds();
        if (!backward(view, training, p, work, dp)) return false;
        const double gradient = seconds();
        train_ms += 1000*(ready - start);
        derivative_ms += 1000*(gradient - ready);
        beta1_power *= .9F;
        beta2_power *= .999F;
        // Full-batch Adam uses identical initialization, updates and budget
        // for both support graphs. The validation split selects the checkpoint.
        const float rate = 0.03F*__builtin_sqrtf(1 - beta2_power)/(1 - beta1_power);
        for (size_t j = 0; j < n; ++j) {
            const float g = storage[n + j];
            m[j] = 0.9F*m[j] + 0.1F*g;
            v[j] = 0.999F*v[j] + 0.001F*g*g;
            storage[j] -= rate*m[j]/(__builtin_sqrtf(v[j]) + 1e-8F);
        }
        if (!forward(apply, validation, p, work, validation_loss)) return false;
        if (validation_loss < best_val) {
            best_val = validation_loss;
            best_step = step;
            __builtin_memcpy(best, storage, n*sizeof(float));
        }
    }
    double test_loss = 0;
    if (!forward(apply, testing, bind_parameters(view, best), work, test_loss)) return false;
    printf("%s initial_validation_mse=%.7f validation_mse=%.7f test_mse=%.7f best_step=%u\n",
        label, initial_val, best_val, test_loss, best_step);
    printf("%s mean_train_forward_ms=%.3f mean_train_backward_ms=%.3f fit_and_evaluate_ms=%.3f "
           "workspace_bytes=%zu\n", label, train_ms/steps, derivative_ms/steps,
        1000*(seconds() - fit_start), workspace_bytes);
    return best_step != 0;
}

int run(const char *path) {
    const auto &catalog = knowledge::generated::catalog();
    constexpr uint64_t domain = 0x50424d4354525255ULL;
    SelectedAxes axes;
    knowledge::FeatureAxis model_source, model_target;
    BoundRelation relation;
    Storage batches;
    Batch training{}, validation{}, testing{};
    double read_ms = 0, prepare_ms = 0, pack_ms = 0;
    {
        Fixture fixture;
        const double read_start = seconds();
        if (!load_fixture(path, fixture)) return 1;
        const double start = seconds();
        unsigned rows[cells];
        rank_rows(rows);
        Storage column_index;
        auto slots = column_index.allocate(2*size_t(fixture.columns)*sizeof(uint32_t));
        uint32_t *source_slot, *target_slot;
        using memory::status;
        if (memory::take(&slots, fixture.columns, &source_slot) != status::success
            || memory::take(&slots, fixture.columns, &target_slot) != status::success
            || !select_axes(catalog, fixture, rows, source_slot, target_slot, axes)) {
            fputs("No usable human regulator-target binding for this PBMC fixture.\n", stderr);
            return 1;
        }
        // The two axes are defined by the pinned fixture order and the
        // documented training-only selection, with separate model roles.
        model_source = {catalog, axes.source_entities, axes.source_count, nullptr,
            {{domain, 1}, {domain, 1}, axes.source_count}};
        model_target = {catalog, axes.target_entities, axes.target_count, nullptr,
            {{domain, 2}, {domain, 2}, axes.target_count}};
        if (!prepare_relation(catalog, axes, model_source, model_target, relation)) {
            fputs("Could not bind the curated PBMC assertions to the model axes.\n", stderr);
            return 1;
        }
        const double prepared = seconds();
        const size_t width = size_t(axes.source_count) + axes.target_count;
        if (!batches.allocate(width*cells*sizeof(float)).base) return 1;
        auto *data = reinterpret_cast<float*>(batches.data);
        testing = pack(fixture, axes, source_slot, target_slot, rows, test_cells, data);
        validation = pack(fixture, axes, source_slot, target_slot, rows + test_cells,
            validation_cells, data + width*test_cells);
        training = pack(fixture, axes, source_slot, target_slot, rows + test_cells + validation_cells,
            train_cells, data + width*(test_cells + validation_cells));
        read_ms = 1000*(start - read_start);
        prepare_ms = 1000*(prepared - start);
        pack_ms = 1000*(seconds() - prepared);
    }
    const size_t f = axes.source_count, t = axes.target_count, e = relation.view.edge_count;
    const double control_start = seconds();
    Storage control_storage;
    if (!control_storage.allocate(e*sizeof(uint64_t)).base) return 1;
    auto *control = reinterpret_cast<uint64_t*>(control_storage.data);
    unsigned changed = 0;
    {
        Storage scratch;
        auto bytes = scratch.allocate(e*sizeof(uint32_t) + f*sizeof(int));
        uint32_t *edge_targets;
        int *degree_delta;
        if (memory::take(&bytes, e, &edge_targets) != memory::status::success
            || memory::take(&bytes, f, &degree_delta) != memory::status::success) return 1;
        changed = shuffle_sources(relation.view, control, edge_targets, degree_delta);
    }
    if (!changed) {
        fputs("Could not make a distinct degree-preserving support control.\n", stderr);
        return 1;
    }
    // Both operands use the complete feature order as one dense CPU axis.
    constexpr execution::serialized_record_header axis_header{
        execution::biological_abi_version, execution::serialized_record_kind::persistent_axis_identity,
        sizeof(execution::persistent_axis_identity)};
    constexpr structure::geometry_id dense_feature_axis{domain, 4};
    constexpr structure::partition_id single_partition{domain, 5};
    const knowledge::ProjectionAxes projection_axes{model_source, model_target,
        {axis_header, model_source.model_axis.domain, model_source.model_axis.logical_order,
            dense_feature_axis, single_partition},
        {axis_header, model_target.model_axis.domain, model_target.model_axis.logical_order,
            dense_feature_axis, single_partition}};
    family::forward_relation_apply_view_v1 curated;
    if (knowledge::project_regulatory(relation.view, projection_axes, {{domain, 3}, {1}}, curated)
        != knowledge::ProjectionStatus::success) {
        fputs("Could not project the curated PBMC support onto the model axes.\n", stderr);
        return 1;
    }
    const auto shuffled = shuffled_projection(curated, control);
    const double control_ready = seconds();
    const size_t parameters = parameter_count(curated);
    const size_t workspace = 5*parameters + f + t + (t + rank)*train_cells;
    Storage training_storage;
    if (!training_storage.allocate(workspace*sizeof(float)).base) return 1;
    auto *storage = reinterpret_cast<float*>(training_storage.data);
    const size_t retained_relation_bytes = relation.bytes + (f + t)*sizeof(uint32_t);
    printf("cells train=%u validation=%u test=%u min_training_detections=%u updates=%u\n",
        train_cells, validation_cells, test_cells, min_detected_training_cells, steps);
    printf("regulators=%zu targets=%zu curated_pairs=%zu possible_pairs=%zu assertions=%u "
           "omitted_assertions=%u shuffled_pairs_added=%u trainable_values=%zu\n",
        f, t, e, f*t, relation.view.assertion_count, relation.view.diagnostics.missing_assertions,
        changed, parameters);
    printf("fixture_read_ms=%.3f prepare_ms=%.3f pack_ms=%.3f shuffle_and_projection_ms=%.3f "
           "model_provision_ms=%.3f retained_relation_bytes=%zu additional_control_bytes=%zu model_batch_bytes=%zu\n",
        read_ms, prepare_ms, pack_ms, 1000*(control_ready - control_start), 1000*(seconds() - control_ready),
        retained_relation_bytes, e*sizeof(uint64_t), (f + t)*cells*sizeof(float));
    if (!train("curated", curated, training, validation, testing, storage, workspace*sizeof(float))
        || !train("degree_shuffled", shuffled, training, validation, testing, storage, workspace*sizeof(float))) {
        fputs("PBMC model fit failed or did not improve its initial validation loss.\n", stderr);
        return 1;
    }
    return 0;
}

} // namespace
} // namespace cellerator::example::pbmc

int main(int argc, char **argv) {
    using namespace cellerator::example::pbmc;
    if (argc == 2 && !__builtin_strcmp(argv[1], "--self-test")) return self_test();
    if (argc > 2 || (argc == 2 && argv[1][0] == '-')) {
        puts("Usage: cellerator_knowledge_pbmc [ABSOLUTE_FIXTURE_PATH | --self-test]");
        return argc == 2 && !__builtin_strcmp(argv[1], "--help") ? 0 : 2;
    }
    return run(argc == 2 ? argv[1] : nullptr);
}

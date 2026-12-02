#include <Cellerator/memory/cuda/resources.hh>
#include <Cellerator/geometry/packing/predictive_tiles.hh>
#include <Cellerator/ops/matrix/tile_mix_cuda.cuh>
#include <Cellerator/ops/matrix/tile_mix_worklist.cuh>
#include <Cellerator/ops/routing/tile_router_cuda.cuh>

#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
namespace rt = cellerator::ops::routing;
namespace packing = cellerator::geometry::packing;
namespace mm = cellerator::ops::matrix;
namespace mem = cellerator::memory;
namespace tensor = cellerator::tensor;
namespace gpu = mem::cuda;
using Tile = mm::MixHalfTile;

constexpr uint32_t cells = 3, genes = 6, channels = 2, tiles = 64, budget = 4;
constexpr uint32_t none = UINT32_MAX;
constexpr unsigned width = Tile::rows;
constexpr float canary = -27.0f;

void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

template<class T, size_t N>
class DeviceArray {
public:
    explicit DeviceArray(int device)
        : owner_(N*sizeof(T), device), where_{mem::domain::device, int16_t(device)} {}

    T *data() { return static_cast<T *>(owner_.data()); }
    mem::const_array_view<T> read(size_t count = N) { return {data(), count, where_}; }
    mem::array_view<T> write(size_t count = N) { return {data(), count, where_}; }
    void upload(const std::array<T, N>& array, const gpu::Stream& stream) {
        owner_.upload_async(array.data(), N*sizeof(T), stream);
        stream.synchronize();
    }
    std::array<T, N> download(const gpu::Stream& stream) {
        std::array<T, N> array{};
        owner_.download_async(array.data(), N*sizeof(T), stream);
        stream.synchronize();
        return array;
    }

private:
    gpu::DeviceBuffer owner_;
    mem::placement where_;
};

void set(Tile& t, unsigned r, unsigned c, float x) { t.data()[r*width+c] = __float2half_rn(x); }

Tile filled(float x) {
    Tile t{};
    for (unsigned r = 0; r < width; ++r)
        for (unsigned c = 0; c < width; ++c) set(t,r,c,x);
    return t;
}

Tile identity() {
    Tile t = filled(0);
    for (unsigned k = 0; k < width; ++k) set(t,k,k,1);
    return t;
}

void check_tile(const Tile& actual, const Tile& expected) {
    for (unsigned i = 0; i < width*width; ++i)
        check(__half2float(actual.data()[i]) == __half2float(expected.data()[i]),
            "routed or downstream FP16 state differs from the hand-computed result");
}

void edge(rt::TileMenu& menu, uint32_t destination, float bias, float channel1 = 0) {
    auto& e = menu.edges[menu.count++];
    e.destination = destination;
    e.gate.bias = bias;
    e.gate.linear = 1;
    e.gate.row[0] = 1;
    e.gate.channel[1] = channel1;
}

void test_routing(int device, const gpu::Stream& stream) {
    std::array<rt::TileMembers, tiles> members{};
    for (auto& m : members) for (auto& g : m.gene) g = rt::no_tile_gene;
    members[0].gene[0] = 0;
    members[1].gene[0] = 1;
    members[2].gene[0] = 2;
    members[3].gene[0] = 0;
    members[3].gene[1] = 2;
    members[4].gene[0] = 3;
    members[5].gene[0] = 4;
    members[6].gene[0] = 5;
    members[7].gene[0] = 3;
    members[63].gene[0] = 4;

    std::array<rt::TileMenu, tiles> menus{};
    edge(menus[0],3,3); edge(menus[0],4,1); edge(menus[0],2,0,1); edge(menus[0],0,100);
    // The higher ID comes first. Deduplication preserves the higher gain and
    // the destination tie then goes to the lower ID.
    edge(menus[1],4,5); edge(menus[1],3,5); edge(menus[1],2,4); edge(menus[1],0,100);
    edge(menus[2],5,9); edge(menus[2],0,100);
    edge(menus[3],7,3);
    edge(menus[4],1,100);
    edge(menus[6],63,2);
    edge(menus[63],5,100);

    std::array<__half, cells*genes*channels> features{};
    for (uint32_t c = 0; c < cells; ++c) {
        constexpr float values[genes][channels] = {{-2,8},{3,1},{2,-1},{4,0},{1,-3},{6,1}};
        for (uint32_t g = 0; g < genes; ++g)
            for (uint32_t k = 0; k < channels; ++k)
                features[(c*genes+g)*channels+k] = __float2half_rn(values[g][k]);
    }
    std::array<uint8_t, cells*genes> observed{};
    observed.fill(1);
    observed[genes] = 0;
    const std::array<uint32_t, cells*3> seeds{0,1,none, 1,0,none, 6,7,none};
    const std::array<uint32_t, 2> broadcast{0,1};

    std::array<Tile, tiles> left{}, right{};
    left.fill(identity());
    right.fill(identity());
    set(right[0],0,0,0); set(right[0],0,1,1);
    set(right[0],1,0,1); set(right[0],1,1,0);
    set(left[3],1,1,2);

    DeviceArray<rt::TileMembers, tiles> m_gpu(device);
    DeviceArray<rt::TileMenu, tiles> e_gpu(device);
    DeviceArray<__half, features.size()> f_gpu(device);
    DeviceArray<uint8_t, observed.size()> vis_gpu(device);
    DeviceArray<uint32_t, seeds.size()> seeds_gpu(device);
    DeviceArray<uint32_t, broadcast.size()> broadcast_gpu(device);
    DeviceArray<Tile, tiles> l_gpu(device), r_gpu(device);
    DeviceArray<uint32_t, cells*budget+1> visited_gpu(device);
    DeviceArray<rt::TileRouteCounts, cells+1> counts_gpu(device);
    DeviceArray<rt::TileCandidate, cells*budget> candidates_gpu(device);
    DeviceArray<Tile, cells*budget+1> states_gpu(device);
    m_gpu.upload(members,stream); e_gpu.upload(menus,stream); f_gpu.upload(features,stream);
    vis_gpu.upload(observed,stream); seeds_gpu.upload(seeds,stream); broadcast_gpu.upload(broadcast,stream);
    l_gpu.upload(left,stream); r_gpu.upload(right,stream);

    const rt::TileRouteCudaInput input{
        cells,channels,m_gpu.read(),e_gpu.read(),genes,f_gpu.read(),vis_gpu.read(),2,3,seeds_gpu.read()};
    const rt::TileRouteCudaExperts weights{l_gpu.read(),r_gpu.read()};
    const rt::TileRouteCudaStorage outputs{
        visited_gpu.write(),counts_gpu.write(),candidates_gpu.write(),states_gpu.write()};

    std::array<uint32_t, cells*budget+1> visited_sentinel{};
    visited_sentinel.fill(none);
    std::array<rt::TileRouteCounts, cells+1> counts_sentinel{};
    counts_sentinel.fill({99,999});
    std::array<Tile, cells*budget+1> state_sentinel{};
    state_sentinel.fill(filled(canary));
    auto reset = [&] {
        visited_gpu.upload(visited_sentinel,stream);
        counts_gpu.upload(counts_sentinel,stream);
        states_gpu.upload(state_sentinel,stream);
    };

    const auto check_run = [&](bool mixed, const std::array<uint32_t, cells*budget+1>& expected,
                               const std::array<uint32_t, cells>& opened,
                               const std::array<uint64_t, cells>& scored, bool keep_states,
                               uint32_t output_stride = budget, bool has_mask = true) {
        check(visited_gpu.download(stream) == expected,"routed tile IDs or unused tails differ");
        const auto counts = counts_gpu.download(stream);
        const auto states = states_gpu.download(stream);
        for (uint32_t c = 0; c < cells; ++c) {
            check(counts[c].opened == opened[c],"wrong opened count");
            check(counts[c].scored == scored[c],"router scored outside the opened menus");
            for (uint32_t i = 0; i < output_stride; ++i) {
                const size_t slot = c*output_stride+i;
                if (!keep_states || i >= opened[c]) {
                    check_tile(states[slot],state_sentinel[slot]);
                    continue;
                }
                const uint32_t t = expected[slot];
                Tile want = filled(0);
                for (unsigned r = 0; r < width; ++r) {
                    const uint32_t g = members[t].gene[r];
                    if (g == rt::no_tile_gene || (has_mask && !observed[c*genes+g])) continue;
                    for (unsigned k = 0; k < channels; ++k) {
                        const unsigned column = mixed && t == 0 ? 1-k : k;
                        const float scale = mixed && t == 3 && r == 1 ? 2 : 1;
                        set(want,r,column,scale*__half2float(features[(c*genes+g)*channels+k]));
                    }
                }
                check_tile(states[slot],want);
            }
        }
        for (size_t i = cells*output_stride; i < states.size(); ++i) check_tile(states[i],state_sentinel[i]);
        check(counts.back().opened == 99 && counts.back().scored == 999,"wrote past cell count");
    };

    reset();
    auto short_storage = outputs;
    short_storage.candidates.count--;
    check(rt::enqueue_tile_routes(input,{},budget,2,short_storage,stream.get()) == cudaErrorInvalidValue,
        "undersized frontier was accepted");
    short_storage = outputs;
    short_storage.visited.count = cells*budget-1;
    check(rt::enqueue_tile_routes(input,{},budget,2,short_storage,stream.get()) == cudaErrorInvalidValue,
        "undersized output was accepted");
    auto short_input = input;
    short_input.features.count--;
    check(rt::enqueue_tile_routes(short_input,{},budget,2,outputs,stream.get()) == cudaErrorInvalidValue,
        "undersized feature plane was accepted");
    check(rt::enqueue_tile_routes(input,{weights.left,{}},budget,2,outputs,stream.get()) == cudaErrorInvalidValue,
        "partial expert weights were accepted");
    check_run(false,visited_sentinel,{99,99,99},{999,999,999},false);

    const std::array<uint32_t, cells*budget+1> raw{0,1,2,5, 1,0,3,4, 6,7,none,none, none};
    gpu::check(rt::enqueue_tile_routes(input,{},budget,2,outputs,stream.get()),"route raw tiles");
    check_run(false,raw,{4,4,2},{10,9,1},true);

    reset();
    const std::array<uint32_t, cells*budget+1> mixed{0,1,3,4, 1,0,3,4, 6,7,none,none, none};
    gpu::check(rt::enqueue_tile_routes(input,weights,budget,2,outputs,stream.get()),"route mixed tiles");
    check_run(true,mixed,{4,4,2},{9,9,1},true);

    // Feed the selected tile at visit ordinal 2 into the existing matrix mixer.
    // Its gene 0 occurrence was masked while its second row was doubled in the
    // expert. Identity matrices yield exactly that state.
    DeviceArray<mm::TileMixJob, 1> jobs_gpu(device);
    DeviceArray<Tile, 1> y_gpu(device);
    const std::array<mm::TileMixJob, 1> jobs{{{budget+2,1,1}}};
    const mm::TileMixBanks banks{states_gpu.read(),l_gpu.read(),r_gpu.read()};
    gpu::check(mm::validate_tile_mix_list(banks,{{jobs.data(),jobs.size(),{}}}),"validate downstream mixer job");
    jobs_gpu.upload(jobs,stream);
    gpu::check(mm::enqueue_tile_mix(banks,{jobs_gpu.read()},y_gpu.write(),stream.get()),"consume selected mixed state");
    Tile expected = filled(0);
    set(expected,1,0,4); set(expected,1,1,-2);
    check_tile(y_gpu.download(stream)[0],expected);

    // Broadcast seeds and disable optional mask and output states.
    reset();
    auto common = input;
    common.seed_stride = 0;
    common.seeds = broadcast_gpu.read();
    common.observed = {};
    auto ids_only = outputs;
    ids_only.states = {};
    const std::array<uint32_t, cells*budget+1> all{0,1,2, 0,1,2, 0,1,2, none,none,none,none};
    gpu::check(rt::enqueue_tile_routes(common,{},3,2,ids_only,stream.get()),"route broadcast seeds");
    check_run(false,all,{3,3,3},{8,8,8},false,3,false);

    // Forced seeds can consume the budget. Their states still need to be
    // gathered, while no destinations need to be scored.
    reset();
    const std::array<uint32_t, cells*budget+1> seed_only{
        0,1, 1,0, 6,7, none,none,none,none,none,none,none};
    gpu::check(rt::enqueue_tile_routes(input,{},2,2,outputs,stream.get()),"route seed-only budget");
    check_run(false,seed_only,{2,2,2},{0,0,0},true,2);

    // A malformed device-supplied seed segment must fail closed for its cell.
    reset();
    auto bad_seeds = seeds;
    bad_seeds[4] = bad_seeds[3];
    bad_seeds[7] = tiles;
    seeds_gpu.upload(bad_seeds,stream);
    const std::array<uint32_t, cells*budget+1> valid_cell_only{
        0,1,2,5, none,none,none,none, none,none,none,none, none};
    gpu::check(rt::enqueue_tile_routes(input,{},budget,2,outputs,stream.get()),"route with malformed device seeds");
    check_run(false,valid_cell_only,{4,0,0},{10,0,0},true);

    reset();
    rt::TileRouteCudaInput empty{};
    empty.cell_count = cells;
    rt::TileRouteCudaStorage zero_storage{};
    zero_storage.counts = counts_gpu.write();
    gpu::check(rt::enqueue_tile_routes(empty,{},0,2,zero_storage,stream.get()),"route zero-budget cells");
    check_run(false,visited_sentinel,{0,0,0},{0,0,0},false,0);
}

void test_prepared_route(int device, const gpu::Stream& stream) {
    constexpr uint32_t genes = width + 1, tiles = 2, budget = 2;
    std::array<rt::TileMembers, tiles> members{};
    for (unsigned r = 0; r < width; ++r) {
        members[0].gene[r] = r + 1;
        members[1].gene[r] = rt::no_tile_gene;
    }
    members[1].gene[0] = 0;
    std::array<rt::TileMenu, tiles> menus{};
    edge(menus[0], 1, 0, 1);
    std::array<__half, genes*width + 1> features{};
    for (uint32_t g = 0; g < genes; ++g)
        for (unsigned c = 0; c < width; ++c)
            features[g*width + c] = __float2half_rn(float(g + c));
    std::array<uint8_t, genes> observed{};
    observed.fill(1);
    observed[1] = 0;
    std::array<Tile, tiles> left{identity(), identity()}, right{identity(), identity()};
    set(right[0], 0, 0, 0); set(right[0], 0, 1, 1);
    set(right[0], 1, 0, 1); set(right[0], 1, 1, 0);

    DeviceArray<rt::TileMembers, tiles> members_gpu(device);
    DeviceArray<rt::TileMenu, tiles> menus_gpu(device);
    DeviceArray<tensor::TileOperandRows, tiles> maps_gpu(device);
    DeviceArray<uint32_t, tiles*width> row_slots_gpu(device);
    DeviceArray<__half, features.size()> features_gpu(device);
    DeviceArray<uint8_t, genes> observed_gpu(device);
    DeviceArray<Tile, tiles> left_gpu(device), right_gpu(device);
    DeviceArray<uint32_t, 1> seed_gpu(device);
    DeviceArray<uint32_t, budget> visited_gpu(device);
    DeviceArray<rt::TileCandidate, budget> candidates_gpu(device);
    DeviceArray<rt::TileRouteCounts, 1> counts_gpu(device);
    DeviceArray<Tile, budget> states_gpu(device);
    members_gpu.upload(members, stream);
    menus_gpu.upload(menus, stream);
    features_gpu.upload(features, stream);
    observed_gpu.upload(observed, stream);
    left_gpu.upload(left, stream);
    right_gpu.upload(right, stream);
    seed_gpu.upload({0}, stream);
    rt::TileRouteCudaInput input{1, width, members_gpu.read(), menus_gpu.read(), genes,
        features_gpu.read(), {}, 1, 0, seed_gpu.read()};
    const rt::TileRouteCudaExperts experts{left_gpu.read(), right_gpu.read()};
    const rt::TileRouteCudaStorage outputs{
        visited_gpu.write(), counts_gpu.write(), candidates_gpu.write(), states_gpu.write()};
    std::array<tensor::TileOperandRows, tiles> maps{};
    std::array<uint32_t, tiles*width> row_slots{};
    const rt::TileRoutePreparedRows prepared{maps_gpu.read(), row_slots_gpu.read()};
    const auto publish_maps = [&] {
        for (uint32_t t = 0; t < tiles; ++t) {
            tensor::TileRowMap rows;
            check(tensor::prepare_tile_rows(members[t].gene, width, 0, genes, &rows),
                "prepare ordered rows");
            maps[t] = {rows.rows ? t*width : tensor::no_tile_row, rows.first_row};
            if (rows.rows)
                for (unsigned r = 0; r < width; ++r) row_slots[t*width + r] = rows.rows[r];
        }
        check(tensor::validate_tile_maps(maps.data(), maps.size(), row_slots.data(),
            row_slots.size(), genes), "validate relocatable maps before publishing");
        maps_gpu.upload(maps, stream);
        row_slots_gpu.upload(row_slots, stream);
    };
    publish_maps();
    check(maps[0].row_offset == tensor::no_tile_row && maps[0].first_row == 1
        && maps[1].row_offset == width, "fixture did not prepare direct and indexed maps");

    check(rt::enqueue_tile_routes(input, prepared, experts, budget, 0, outputs, stream.get())
        == cudaErrorInvalidValue, "accepted both legacy and prepared rows");
    auto short_maps = prepared;
    --short_maps.maps.count;
    auto no_members = input;
    no_members.members = {};
    check(rt::enqueue_tile_routes(no_members, short_maps, experts, budget, 0, outputs, stream.get())
        == cudaErrorInvalidValue, "accepted mismatched prepared map and menu counts");

    const auto run = [&](bool use_prepared, bool malformed_span = false) {
        if (use_prepared) {
            auto prepared_input = input;
            prepared_input.members = {};
            gpu::check(rt::enqueue_tile_routes(prepared_input, prepared, experts, budget, 0.5f,
                outputs, stream.get()), "route a prepared operand");
        } else {
            gpu::check(rt::enqueue_tile_routes(input, experts, budget, 0.5f, outputs, stream.get()),
                "route a legacy operand");
        }
        const bool masked = input.observed.count != 0;
        const bool opens = !masked && !malformed_span;
        const auto counts = counts_gpu.download(stream);
        check(counts[0].opened == (opens ? 2u : 1u) && counts[0].scored == 1,
            "direct and gathered operands changed gate semantics");
        const auto visited = visited_gpu.download(stream);
        check(visited[0] == 0 && (!opens || visited[1] == 1), "wrong route for full-width operand");
        const auto actual = states_gpu.download(stream);
        Tile expected = filled(0);
        for (unsigned r = 0; r < width; ++r) {
            const uint32_t g = members[0].gene[r];
            if (malformed_span || g >= genes || (masked && !observed[g])) continue;
            set(expected, r, 0, float(g + 1));
            set(expected, r, 1, float(g));
            for (unsigned c = 2; c < width; ++c) set(expected, r, c, float(g + c));
        }
        check_tile(actual[0], expected);
    };

    run(true);
    input.observed = observed_gpu.read();
    run(true);
    input.observed = {};
    members[0].gene[1] = members[0].gene[0];
    members[0].gene[2] = rt::no_tile_gene;
    publish_maps();
    check(maps[0].row_offset == 0, "repeated row was encoded as a contiguous operand");
    run(true);
    for (size_t i = features.size() - 1; i; --i) features[i] = features[i - 1];
    features_gpu.upload(features, stream);
    ++input.features.data;
    --input.features.count;
    run(true);
    maps[0].row_offset = width + 1;
    maps_gpu.upload(maps, stream);
    run(true, true);

    members[0].gene[2] = genes;
    members_gpu.upload(members, stream);
    run(false);
}

int find_volta() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return -1;
    for (int device = 0; device < count; ++device) {
        cudaDeviceProp p{};
        gpu::check(cudaGetDeviceProperties(&p,device),"read CUDA device properties");
        if (p.major == 7 && p.minor == 0) return device;
    }
    return -1;
}

void test_learned_route(int device, const gpu::Stream& stream) {
    constexpr uint32_t fit_cells = 4, select_cells = 4, held_cells = 4;
    constexpr uint32_t gene_count = 4, tile_count = 2, cap = 2;
    struct Samples { float values[fit_cells+select_cells+held_cells][gene_count]; } samples{};
    for (uint32_t c = 0; c < fit_cells+select_cells+held_cells; ++c) {
        samples.values[c][0] = float((c%4)/2);
        samples.values[c][1] = float(c%2);
        samples.values[c][2] = float(c/4)*0.25f;
        samples.values[c][3] = 0.5f;
    }
    const rt::TileStateReader reader{&samples,
        +[](void *context, uint32_t cell, uint32_t, const rt::TileMembers& members,
            float *state, uint32_t *observed) {
            const auto& input = *static_cast<const Samples *>(context);
            *observed = 0;
            for (uint32_t r = 0; r < width; ++r) {
                const uint32_t g = members.gene[r];
                for (uint32_t k = 0; k < width; ++k) state[r*width+k] = 0;
                if (g == rt::no_tile_gene) continue;
                state[r*width] = input.values[cell][g];
                ++*observed;
            }
            return true;
        }};

    std::array<rt::TileMembers, tile_count> members{};
    for (auto& m : members) for (auto& g : m.gene) g = rt::no_tile_gene;
    members[0].gene[0] = 2;
    members[0].gene[1] = 3;
    members[1].gene[0] = 3;
    std::array<rt::TileMenu, tile_count> menus{};
    const rt::TileModel model{members.data(),menus.data(),tile_count,gene_count};
    const uint32_t fit_ids[]{0,1,2,3}, select_ids[]{4,5,6,7};
    const uint32_t destination[]{1};
    const float gain[]{-1,1,1,-1};
    const packing::TileMembershipEdit edit{2,{{0,0},{1,1}}};
    packing::TileFitOptions options{};
    options.fanout = 1;
    options.min_observed_rows = 2;
    const packing::TilePackingFit fit{
        model,0,reader,destination,1,{fit_ids,gain,fit_cells},{select_ids,gain,select_cells},
        &edit,1,nullptr,options};
    packing::TileFitWorkspaceSize sizes{};
    check(packing::tile_fit_workspace_size(fit,sizes) == rt::TileRouteStatus::ok,"size learner workspace");
    std::vector<float> values(sizes.values);
    std::vector<uint32_t> indices(sizes.indices);
    std::vector<rt::TileGate> gates(sizes.gates);
    const packing::TileFitWorkspace workspace{
        values.data(),values.size(),indices.data(),indices.size(),gates.data(),gates.size()};
    packing::TileFitResult learned{};
    check(packing::fit_predictive_tile(fit,workspace,learned) == rt::TileRouteStatus::ok,"fit GPU test packing");
    check(learned.changed && learned.members.gene[0] == 0 && learned.members.gene[1] == 1
        && learned.menu.count == 1 && learned.menu.edges[0].destination == 1,"planted rule was not learned");
    members[0] = learned.members;
    menus[0] = learned.menu;
    check(rt::validate_tile_model(model) == rt::TileRouteStatus::ok,"validate learned model");

    constexpr uint32_t first_held = fit_cells+select_cells;
    const uint32_t seed = 0;
    constexpr std::array<uint32_t, held_cells*cap> expected{0,none,0,1,0,1,0,none};
    std::array<uint32_t, held_cells*cap> expected_cpu{};
    expected_cpu.fill(none);
    std::array<rt::TileRouteCounts, held_cells> cpu_counts{};
    std::array<__half, held_cells*gene_count> features{};
    for (uint32_t i = 0; i < held_cells; ++i) {
        rt::TileCandidate frontier[cap]{};
        check(rt::route_tile_cell(model,first_held+i,reader,&seed,1,cap,0,
            frontier,cap,expected_cpu.data()+i*cap,cap,&cpu_counts[i]) == rt::TileRouteStatus::ok,
            "route held-out cell on CPU");
        for (uint32_t g = 0; g < gene_count; ++g)
            features[i*gene_count+g] = __float2half_rn(samples.values[first_held+i][g]);
    }
    check(expected_cpu == expected,"CPU learned router disagrees with planted held-out choices");

    DeviceArray<rt::TileMembers, tile_count> member_gpu(device);
    DeviceArray<rt::TileMenu, tile_count> menu_gpu(device);
    DeviceArray<__half, held_cells*gene_count> features_gpu(device);
    DeviceArray<uint32_t, 1> seed_gpu(device);
    DeviceArray<uint32_t, held_cells*cap> visited_gpu(device);
    DeviceArray<rt::TileRouteCounts, held_cells> counts_gpu(device);
    DeviceArray<rt::TileCandidate, held_cells*cap> candidates_gpu(device);
    DeviceArray<Tile, held_cells*cap> states_gpu(device);
    member_gpu.upload(members,stream); menu_gpu.upload(menus,stream); features_gpu.upload(features,stream);
    seed_gpu.upload({seed},stream);
    std::array<uint32_t, held_cells*cap> initial{};
    initial.fill(none);
    visited_gpu.upload(initial,stream);
    std::array<Tile, held_cells*cap> initial_states{};
    initial_states.fill(filled(canary));
    states_gpu.upload(initial_states,stream);
    const rt::TileRouteCudaInput input{
        held_cells,1,member_gpu.read(),menu_gpu.read(),gene_count,features_gpu.read(),{},1,0,seed_gpu.read()};
    const rt::TileRouteCudaStorage output{
        visited_gpu.write(),counts_gpu.write(),candidates_gpu.write(),states_gpu.write()};
    gpu::check(rt::enqueue_tile_routes(input,{},cap,0,output,stream.get()),"route learned packing on CUDA");
    check(visited_gpu.download(stream) == expected,"CUDA learned router disagrees with CPU and planted choices");
    const auto counts = counts_gpu.download(stream);
    const auto states = states_gpu.download(stream);
    for (uint32_t i = 0; i < held_cells; ++i) {
        const bool opens_destination = i == 1 || i == 2;
        check(counts[i].opened == 1+unsigned(opens_destination) && counts[i].scored == 1
            && counts[i].opened == cpu_counts[i].opened && counts[i].scored == cpu_counts[i].scored,
            "CUDA learned router count differs from CPU and planted expectation");
        Tile seed_state = filled(0);
        set(seed_state,0,0,samples.values[first_held+i][0]);
        set(seed_state,1,0,samples.values[first_held+i][1]);
        check_tile(states[i*cap],seed_state);
        Tile other_state = filled(opens_destination ? 0 : canary);
        if (opens_destination) set(other_state,0,0,0.5f);
        check_tile(states[i*cap+1],other_state);
    }
}
} // namespace

int main() try {
    const int device = find_volta();
    if (device < 0) {
        std::puts("Volta (sm_70) required");
        return 77;
    }
    const gpu::DeviceGuard guard(device);
    const gpu::Stream stream(device);
    test_routing(device,stream);
    test_prepared_route(device,stream);
    test_learned_route(device,stream);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"predictive tile routing test: %s\n",e.what());
    return 1;
}

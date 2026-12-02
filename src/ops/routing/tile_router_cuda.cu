#include <Cellerator/ops/routing/tile_router_cuda.cuh>
#include <Cellerator/ops/matrix/tile_mix_cuda.cuh>
#include <Cellerator/tensor/tile_access_cuda.cuh>
#include <float.h>

namespace cellerator::ops::routing {
namespace {

constexpr unsigned width = tile_route_width, elements = width*width;
constexpr unsigned warp_size = 32, warps = 4, warp_mask = 0xffffffffu;
static_assert(warp_size == 2*width && matrix::MixHalfTile::rows == width
    && matrix::MixHalfTile::columns == width);

struct ByteRange { uintptr_t begin, end; };

bool product(size_t a, size_t b, size_t &out) noexcept {
    if (b && a > SIZE_MAX/b) return false;
    out = a*b;
    return true;
}

template<class View>
bool used_range(View view, size_t n, int device, ByteRange &range) noexcept {
    range = {};
    if (!n) return true;
    const auto p = reinterpret_cast<uintptr_t>(view.data);
    if (n > view.count || view.where.kind != memory::domain::device
        || view.where.device_ordinal != device || !p || p%alignof(decltype(*view.data))
        || n > (UINTPTR_MAX - p)/sizeof(*view.data)) return false;
    range = {p, p + n*sizeof(*view.data)};
    return true;
}

bool overlaps(ByteRange a, ByteRange b) noexcept {
    return a.begin < b.end && b.begin < a.end;
}

__device__ bool better(TileCandidate a, TileCandidate b) {
    return a.gain > b.gain || (a.gain == b.gain && a.tile < b.tile);
}

// Keep the highest-gain nomination for each unopened destination. Once every
// remaining opening has a better candidate, the least useful nomination can
// be dropped. Later nominations can still reinsert its destination at a higher gain.
__device__ void nominate(TileCandidate proposal, uint32_t tile_count, float min_gain,
    const uint32_t *visited, uint32_t visible, TileCandidate *frontier,
    uint32_t &queued, uint32_t room) {
    if (!(proposal.gain > min_gain && proposal.gain <= FLT_MAX) || proposal.tile >= tile_count)
        return;
    for (uint32_t i = 0; i < visible; ++i) if (visited[i] == proposal.tile) return;

    uint32_t i = 0;
    while (i < queued && frontier[i].tile != proposal.tile) ++i;
    if (i < queued) {
        if (proposal.gain <= frontier[i].gain) return;
    } else if (queued == room) {
        i = queued - 1;
        if (!better(proposal, frontier[i])) return;
    } else ++queued;

    while (i && better(proposal, frontier[i - 1])) {
        frontier[i] = frontier[i - 1];
        --i;
    }
    frontier[i] = proposal;
}

// Two destinations share a warp. A lane computes one row dot product, then a
// half-warp sums the weighted rows. The gate can detect a contrast across two
// feature rows even when either row alone leaves the next tile uncertain.
__device__ float score_row_group(const TileGate *gate, const __half *state, unsigned row) {
    float z = 0.0f;
    if (gate) {
#pragma unroll
        for (unsigned c = 0; c < width; ++c)
            z = __fadd_rn(z, __fmul_rn(__half2float(state[row*width + c]), gate->channel[c]));
        z = __fmul_rn(gate->row[row], z);
    }
#pragma unroll
    for (unsigned d = width/2; d; d /= 2)
        z = __fadd_rn(z, __shfl_down_sync(warp_mask, z, d, width));
    if (!gate || row) return 0.0f;
    const float signed_gain = __fmul_rn(gate->linear, z), absolute_gain = __fmul_rn(gate->absolute, fabsf(z));
    return __fadd_rn(__fadd_rn(gate->bias, signed_gain), absolute_gain);
}

__global__ void empty_routes(TileRouteCounts *counts, uint32_t cell_count) {
    const size_t cell = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (cell < cell_count) counts[cell] = {};
}

template<bool Mix, bool Prepared>
__global__ void route_cells(TileRouteCudaInput input, TileRoutePreparedRows prepared,
    TileRouteCudaExperts experts, uint32_t budget, float min_gain, TileRouteCudaStorage storage) {
    const unsigned warp = threadIdx.x/warp_size, lane = threadIdx.x%warp_size;
    const size_t cell = size_t(blockIdx.x)*warps + warp;
    if (cell >= input.cell_count) return;

    const uint32_t tile_count = uint32_t(input.menus.count);
    const uint32_t *seeds = input.seeds.data + cell*input.seed_stride;
    const size_t output_base = cell*budget;
    uint32_t *visited = storage.visited.data + output_base;
    TileCandidate *frontier = storage.candidates.data + output_base;
    bool valid = true;
    if (lane == 0) {
        for (uint32_t i = 0; i < input.seed_count && valid; ++i) {
            valid = seeds[i] < tile_count;
            for (uint32_t j = 0; j < i && valid; ++j) valid = seeds[i] != seeds[j];
        }
    }
    if (!__shfl_sync(warp_mask, unsigned(valid), 0)) {
        if (lane == 0) storage.counts.data[cell] = {};
        return;
    }
    if (lane == 0)
        for (uint32_t i = 0; i < input.seed_count; ++i) visited[i] = seeds[i];

    __shared__ __align__(32) __half tiles[warps][(Mix ? 3 : 1)*elements];
    __half *gathered = tiles[warp];
    const size_t gene_base = cell*input.gene_count;
    const tensor::TileStateView<__half> features{
        input.gene_count ? input.features.data + gene_base*input.channel_count : nullptr,
        input.observed.count && input.gene_count ? input.observed.data + gene_base : nullptr,
        input.gene_count, input.channel_count, input.channel_count, width};
    uint32_t opened = 0, queued = 0;
    uint64_t scored = 0;
    for (uint32_t visit = 0; visit < budget; ++visit) {
        uint32_t tile = no_tile_gene;
        if (lane == 0) {
            if (visit < input.seed_count) tile = visited[visit];
            else if (queued) {
                visited[visit] = tile = frontier[0].tile;
                --queued;
                for (uint32_t i = 0; i < queued; ++i) frontier[i] = frontier[i + 1];
            }
        }
        tile = __shfl_sync(warp_mask, tile, 0);
        if (tile == no_tile_gene) break;
        tensor::TileRowMap rows{nullptr, input.gene_count};
        if constexpr (Prepared)
            tensor::bind_tile_rows(prepared.maps.data[tile], prepared.row_slots.data,
                                   prepared.row_slots.count, &rows);
        else rows = {input.members.data[tile].gene, 0};

        const __half *state = nullptr;
        if constexpr (Mix && Prepared) state = tensor::tile_direct_operand(features, rows, 0);
        // Raw gates can read a state repeatedly. Keep its gathered rows in shared memory.
        if (!state) {
            tensor::tile_load_operand_warp<!Prepared>(features, rows, 0, gathered, lane);
            __syncwarp();
            state = gathered;
        }
        if constexpr (Mix) {
            __half *mixed = gathered + elements;
            matrix::mix_tile(state, experts.left.data[tile].data(), experts.right.data[tile].data(),
                             mixed, mixed + elements);
            __syncwarp();
            state = mixed;
        }
        if (storage.states.count) {
            __half *out = storage.states.data[output_base + visit].data();
            for (unsigned i = lane; i < elements; i += warp_size) out[i] = state[i];
        }

        opened = visit + 1;
        const uint32_t visible = opened < input.seed_count ? input.seed_count : opened;
        const uint32_t room = budget - visible;
        if (room) {
            const TileMenu &menu = input.menus.data[tile];
            const uint32_t degree = menu.count <= width ? menu.count : 0;
            if (lane == 0 && queued > room) queued = room;
            // All lanes still participate in shuffles for an odd final edge.
            for (unsigned j = 0; j < degree; j += 2) {
                const unsigned k = j + lane/width;
                const TileGate *gate = k < degree ? &menu.edges[k].gate : nullptr;
                const float gain = score_row_group(gate, state, lane%width);
                const float first = __shfl_sync(warp_mask, gain, 0);
                const float second = __shfl_sync(warp_mask, gain, width);
                if (lane == 0) {
                    nominate({menu.edges[j].destination, first}, tile_count, min_gain, visited,
                             visible, frontier, queued, room);
                    if (j + 1 < degree)
                        nominate({menu.edges[j + 1].destination, second}, tile_count, min_gain, visited,
                                 visible, frontier, queued, room);
                }
            }
            scored += degree;
        }
        // All loads from this warp's shared state finish before its next gather.
        __syncwarp();
    }
    if (lane == 0) storage.counts.data[cell] = {opened, scored};
}

template<bool Prepared>
cudaError_t enqueue_routes(TileRouteCudaInput input, TileRoutePreparedRows prepared,
    TileRouteCudaExperts experts, uint32_t budget, float min_gain,
    TileRouteCudaStorage storage, cudaStream_t stream) noexcept {
    if (!(min_gain >= -FLT_MAX && min_gain <= FLT_MAX) || input.seed_count > budget)
        return cudaErrorInvalidValue;
    if (!input.cell_count) return cudaSuccess;

    int device;
    const cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    ByteRange writes[4] = {};
    if (!used_range(storage.counts, input.cell_count, device, writes[0])) return cudaErrorInvalidValue;
    if (!input.seed_count) {
        constexpr unsigned threads = 256;
        empty_routes<<<(size_t(input.cell_count) + threads - 1)/threads, threads, 0, stream>>>(
            storage.counts.data, input.cell_count);
        return cudaPeekAtLastError();
    }

    const size_t tiles = Prepared ? prepared.maps.count : input.members.count;
    const bool mixed = experts.left.count != 0;
    if (tiles > UINT32_MAX || input.menus.count != tiles || input.seed_count > tiles
        || !input.channel_count || input.channel_count > width
        || (input.seed_stride && input.seed_stride < input.seed_count)
        || mixed != (experts.right.count != 0)) return cudaErrorInvalidValue;
    size_t genes, features, visits, seed_prefix;
    if (!product(input.cell_count, input.gene_count, genes)
        || !product(genes, input.channel_count, features)
        || !product(input.cell_count, budget, visits)
        || !product(input.cell_count - 1, input.seed_stride, seed_prefix)
        || seed_prefix > SIZE_MAX - input.seed_count) return cudaErrorInvalidValue;

    ByteRange reads[8] = {};
    if constexpr (Prepared) {
        if (!used_range(prepared.maps, tiles, device, reads[0])
            || !used_range(prepared.row_slots, prepared.row_slots.count, device, reads[7]))
            return cudaErrorInvalidValue;
    } else if (!used_range(input.members, tiles, device, reads[0])) return cudaErrorInvalidValue;
    if (!used_range(input.menus, tiles, device, reads[1])
        || !used_range(input.features, features, device, reads[2])
        || !used_range(input.observed, input.observed.count ? genes : 0, device, reads[3])
        || !used_range(input.seeds, seed_prefix + input.seed_count, device, reads[4])
        || !used_range(experts.left, mixed ? tiles : 0, device, reads[5])
        || !used_range(experts.right, mixed ? tiles : 0, device, reads[6])
        || !used_range(storage.visited, visits, device, writes[1])
        || !used_range(storage.candidates, visits, device, writes[2])
        || !used_range(storage.states, storage.states.count ? visits : 0, device, writes[3]))
        return cudaErrorInvalidValue;
    for (unsigned i = 0; i < 4; ++i) {
        for (unsigned j = 0; j < i; ++j) if (overlaps(writes[i], writes[j])) return cudaErrorInvalidValue;
        for (const auto &read : reads) if (overlaps(writes[i], read)) return cudaErrorInvalidValue;
    }

    const unsigned blocks = unsigned((size_t(input.cell_count) + warps - 1)/warps);
    if (mixed)
        route_cells<true, Prepared><<<blocks, warps*warp_size, 0, stream>>>(
            input, prepared, experts, budget, min_gain, storage);
    else
        route_cells<false, Prepared><<<blocks, warps*warp_size, 0, stream>>>(
            input, prepared, experts, budget, min_gain, storage);
    return cudaPeekAtLastError();
}

} // namespace

cudaError_t enqueue_tile_routes(TileRouteCudaInput input, TileRouteCudaExperts experts,
    uint32_t budget, float min_gain, TileRouteCudaStorage storage, cudaStream_t stream) noexcept {
    return enqueue_routes<false>(input, {}, experts, budget, min_gain, storage, stream);
}

cudaError_t enqueue_tile_routes(TileRouteCudaInput input, TileRoutePreparedRows prepared,
    TileRouteCudaExperts experts, uint32_t budget, float min_gain,
    TileRouteCudaStorage storage, cudaStream_t stream) noexcept {
    if (input.members.count) return cudaErrorInvalidValue;
    return enqueue_routes<true>(input, prepared, experts, budget, min_gain, storage, stream);
}

} // namespace cellerator::ops::routing

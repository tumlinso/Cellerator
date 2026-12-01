#include <Cellerator/memory/cuda/resources.hh>
#include <Cellerator/ops/matrix/tile_mix_backward.cuh>
#include <Cellerator/ops/matrix/tile_mix_cuda.cuh>
#include <Cellerator/ops/matrix/tile_mix_worklist.cuh>

#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

namespace matrix = cellerator::ops::matrix;
namespace memory = cellerator::memory;
namespace gpu = memory::cuda;
using matrix::MixHalfTile;
using matrix::TileCrossPair;
using matrix::TileMixCount;
using matrix::TileMixJob;
using matrix::TileMixRole;

constexpr unsigned width = MixHalfTile::rows, elements = width*width;
constexpr unsigned bank_slots = 6;
constexpr float sentinel = -777.0f;
using DenseTile = std::array<double, elements>;

void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

int find_volta() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return -1;
    for (int device = 0; device < count; ++device) {
        cudaDeviceProp properties{};
        gpu::check(cudaGetDeviceProperties(&properties, device), "read device properties");
        if (properties.major == 7 && properties.minor == 0) return device;
    }
    return -1;
}

template<class T>
struct DeviceArray {
    DeviceArray(size_t count, int device)
        : storage(count*sizeof(T), device), size(count),
          where{memory::domain::device, int16_t(device)} {}

    memory::array_view<T> write() {
        return {static_cast<T *>(storage.data()), size, where};
    }

    memory::const_array_view<T> read() const {
        return {static_cast<const T *>(storage.data()), size, where};
    }

    memory::const_array_view<T> prefix(size_t count) const {
        require(count <= size, "test prefix exceeds allocation");
        return {read().data, count, where};
    }

    void upload(const std::vector<T> &source, const gpu::Stream &stream) {
        require(source.size() <= size, "test upload exceeds allocation");
        storage.upload_async(source.data(), source.size()*sizeof(T), stream);
    }

    std::vector<T> download(const gpu::Stream &stream, size_t count) const {
        require(count <= size, "test download exceeds allocation");
        std::vector<T> result(count);
        if (count) storage.download_async(result.data(), count*sizeof(T), stream);
        stream.synchronize();
        return result;
    }

    std::vector<T> download(const gpu::Stream &stream) const {
        return download(stream, size);
    }

    gpu::DeviceBuffer storage;
    size_t size;
    memory::placement where;
};

struct ReverseStorage {
    ReverseStorage(size_t occurrences, size_t slots, int device)
        : slots(slots, device), offsets(slots + 1, device), count(1, device),
          keys(occurrences, device) {}

    matrix::TileReverseIndex write() {
        return {slots.write(), offsets.write(), count.write(), keys.write()};
    }

    DeviceArray<uint32_t> slots, offsets, count;
    DeviceArray<uint64_t> keys;
};

struct GradientStorage {
    explicit GradientStorage(int device)
        : half(bank_slots, device), full(bank_slots*elements, device) {}

    matrix::TileGradientView write(bool narrow) {
        matrix::TileGradientView result{};
        if (narrow) result.f16 = half.write();
        else result.f32 = full.write();
        return result;
    }

    void reset(const gpu::Stream &stream) {
        const std::vector<MixHalfTile> half_sentinels(bank_slots, filled_tile(sentinel));
        const std::vector<float> full_sentinels(bank_slots*elements, sentinel);
        half.upload(half_sentinels, stream);
        full.upload(full_sentinels, stream);
        stream.synchronize();
    }

    static MixHalfTile filled_tile(float value) {
        MixHalfTile tile;
        for (unsigned i = 0; i < elements; ++i) tile.data()[i] = __float2half_rn(value);
        return tile;
    }

    DeviceArray<MixHalfTile> half;
    DeviceArray<float> full;
};

struct Square {
    __host__ __device__ __half operator()(__half value) const {
        const float x = __half2float(value);
        return __float2half_rn(x*x);
    }

    __host__ __device__ float derivative(__half value) const {
        return 2.0f*__half2float(value);
    }
};

double half_round(double value) {
    return __half2float(__double2half(value));
}

DenseTile widen(const MixHalfTile &tile) {
    DenseTile result;
    for (unsigned i = 0; i < elements; ++i) result[i] = __half2float(tile.data()[i]);
    return result;
}

DenseTile product(const DenseTile &a, const DenseTile &b,
                  bool transpose_a = false, bool transpose_b = false) {
    DenseTile result{};
    for (unsigned i = 0; i < width; ++i)
        for (unsigned j = 0; j < width; ++j)
            for (unsigned k = 0; k < width; ++k)
                result[i*width + j] += a[transpose_a ? k*width + i : i*width + k] *
                    b[transpose_b ? j*width + k : k*width + j];
    return result;
}

struct ExpectedGradient {
    void add(unsigned slot, const DenseTile &contribution) {
        touched[slot] = true;
        ++occurrences[slot];
        for (unsigned i = 0; i < elements; ++i) tiles[slot][i] += contribution[i];
    }

    std::array<DenseTile, bank_slots> tiles{};
    std::array<bool, bank_slots> touched{};
    std::array<unsigned, bank_slots> occurrences{};
};

void check_gradients(const GradientStorage &gpu, const ExpectedGradient &reference,
                     bool narrow, const gpu::Stream &stream, const char *role) {
    const auto half = gpu.half.download(stream);
    const auto full = gpu.full.download(stream);
    for (unsigned slot = 0; slot < bank_slots; ++slot)
        for (unsigned i = 0; i < elements; ++i) {
            const double expected = reference.touched[slot] ? reference.tiles[slot][i] : sentinel;
            const double half_actual = __half2float(half[slot].data()[i]);
            const double full_actual = full[slot*elements + i];
            const double half_expected = narrow ? half_round(expected) : sentinel;
            const double full_expected = narrow ? sentinel : expected;
            // The dyadic fixture sums are exact in FP32 in any reduction order.
            if (half_actual != half_expected || full_actual != full_expected) {
                std::fprintf(stderr, "%s slot %u element %u expected (half %.10g, float %.10g), "
                    "received (half %.10g, float %.10g)\n", role, slot, i, half_expected,
                    full_expected, half_actual, full_actual);
                throw std::runtime_error("tile gradient differs from the FP64 reference");
            }
        }
}

void check_reverse(const ReverseStorage &reverse, const ExpectedGradient &reference,
                   const gpu::Stream &stream) {
    const uint32_t count = reverse.count.download(stream)[0];
    const auto slots = reverse.slots.download(stream, count);
    const auto offsets = reverse.offsets.download(stream, size_t(count) + 1);
    const auto keys = reverse.keys.download(stream, offsets.back());
    uint32_t run = 0;
    require(offsets[0] == 0, "first reverse offset must be zero");
    for (unsigned slot = 0; slot < bank_slots; ++slot) {
        if (!reference.touched[slot]) continue;
        require(run < count && run < slots.size() && slots[run] == slot,
            "reverse index omitted or misordered a destination slot");
        require(offsets[run + 1] <= keys.size() &&
            offsets[run + 1] - offsets[run] == reference.occurrences[slot],
            "reverse index lost repeated occurrences");
        for (uint32_t i = offsets[run]; i < offsets[run + 1]; ++i) {
            require(uint32_t(keys[i] >> 32) == slot, "reverse key identifies the wrong slot");
            if (i > offsets[run]) require(uint32_t(keys[i - 1]) < uint32_t(keys[i]),
                "reverse slot occurrences are out of forward order");
        }
        ++run;
    }
    require(run == count, "reverse index included an inactive destination slot");
}

std::vector<MixHalfTile> make_tiles(unsigned count, unsigned salt) {
    std::vector<MixHalfTile> tiles(count);
    for (unsigned slot = 0; slot < count; ++slot) {
        auto &tile = tiles[slot];
        tile = GradientStorage::filled_tile(0.0f);
        for (unsigned row = 0; row < width; ++row) {
            const unsigned col = (row + 1 + (slot + salt)%5)%width;
            const float diag = float(3 + (row + slot + salt)%5)/8.0f;
            const float off_diag = float(2 + (row + slot + salt)%4)/8.0f;
            tile.data()[row*width + row] = __float2half_rn(diag);
            tile.data()[row*width + col] = __float2half_rn((row + salt)%2 ? off_diag : -off_diag);
        }
    }
    return tiles;
}

std::array<ExpectedGradient, 3> mixer_reference(const std::vector<MixHalfTile> &x,
    const std::vector<MixHalfTile> &l, const std::vector<MixHalfTile> &r,
    const std::vector<MixHalfTile> &g, const std::vector<TileMixJob> &jobs,
    unsigned job_count, bool square) {
    std::array<ExpectedGradient, 3> result{};
    for (unsigned i = 0; i < job_count; ++i) {
        const TileMixJob job = jobs[i];
        const DenseTile a = widen(x[job.x]), left = widen(l[job.l]), right = widen(r[job.r]);
        const DenseTile grad = widen(g[i]), u = product(a, right);
        DenseTile activated{}, handoff = product(left, grad, true);
        for (unsigned j = 0; j < elements; ++j) {
            const double preactivation = half_round(u[j]);
            activated[j] = square ? half_round(preactivation*preactivation) : preactivation;
            handoff[j] = half_round(handoff[j]*(square ? 2.0*preactivation : 1.0));
        }
        result[0].add(job.x, product(handoff, right, false, true));
        result[1].add(job.l, product(grad, activated, false, true));
        result[2].add(job.r, product(a, handoff, true));
    }
    return result;
}

std::array<ExpectedGradient, 2> cross_reference(const std::vector<MixHalfTile> &k,
    const std::vector<MixHalfTile> &q, const std::vector<MixHalfTile> &g,
    const std::vector<uint32_t> &offsets, const std::vector<TileCrossPair> &pairs,
    unsigned groups) {
    std::array<ExpectedGradient, 2> result{};
    for (unsigned group = 0; group < groups; ++group) {
        const DenseTile grad = widen(g[group]);
        for (unsigned i = offsets[group]; i < offsets[group + 1]; ++i) {
            const TileCrossPair pair = pairs[i];
            result[0].add(pair.k, product(widen(q[pair.q]), grad, false, true));
            result[1].add(pair.q, product(widen(k[pair.k]), grad));
        }
    }
    return result;
}

__global__ void revise_live_mixer(TileMixCount *count, TileMixJob *jobs,
    uint32_t job_count, uint32_t job, TileMixJob replacement) {
    *count = {job_count, 0, 0};
    jobs[job] = replacement;
}

__global__ void revise_live_cross(TileMixCount *count, TileCrossPair *pairs,
    uint32_t groups, uint32_t pair_count, uint32_t pair, TileCrossPair replacement) {
    *count = {0, groups, pair_count};
    pairs[pair] = replacement;
}

void check_mixer(int device, const gpu::Stream &stream) {
    constexpr unsigned fixed_jobs = 5, live_jobs = 4, job_capacity = 6;
    constexpr TileMixJob replaced{2, 4, 1};
    constexpr TileMixJob invalid{bank_slots, 4, 1};
    std::vector<TileMixJob> jobs{
        {0, 0, 0}, {1, 3, 2}, {3, 1, 2}, {1, 1, 3}, {1, 3, 2}, invalid};

    auto x = make_tiles(bank_slots, 0), l = make_tiles(bank_slots, 1);
    auto r = make_tiles(bank_slots, 2), g = make_tiles(job_capacity, 3);
    for (auto *tile : {&x[0], &l[0], &r[0], &g[0]}) *tile = GradientStorage::filled_tile(0.0f);
    x[0].data()[0] = x[0].data()[1] = __float2half_rn(1.0f);
    r[0].data()[0] = __float2half_rn(1.0f);
    r[0].data()[width] = __float2half_rn(0.00048828125f);
    l[0].data()[0] = __float2half_rn(0.5f);
    l[0].data()[width] = __float2half_rn(0.000244140625f);
    g[0].data()[0] = g[0].data()[width] = __float2half_rn(1.0f);
    // U(0,0) and D(0,0) both narrow from 1+2^-11 to 1. dX(0,0) in FP32
    // exposes either missed rounding step even though its source is FP16.

    DeviceArray<MixHalfTile> device_x(bank_slots, device), device_l(bank_slots, device);
    DeviceArray<MixHalfTile> device_r(bank_slots, device), upstream(job_capacity, device);
    DeviceArray<MixHalfTile> output(job_capacity, device), saved(job_capacity, device);
    DeviceArray<MixHalfTile> activated(job_capacity, device), handoff(job_capacity, device);
    DeviceArray<TileMixJob> device_jobs(job_capacity, device);
    DeviceArray<TileMixCount> candidate(1, device), published(1, device);
    DeviceArray<uint32_t> status(1, device);
    GradientStorage dx(device), dl(device), dr(device);
    ReverseStorage rx(job_capacity, bank_slots, device), rl(job_capacity, bank_slots, device);
    ReverseStorage rr(job_capacity, bank_slots, device);
    size_t scratch_bytes = 0;
    gpu::check(matrix::tile_reverse_workspace_bytes(job_capacity, &scratch_bytes),
        "size mixer reverse workspace");
    DeviceArray<unsigned char> scratch(scratch_bytes, device);

    device_x.upload(x, stream);
    device_l.upload(l, stream);
    device_r.upload(r, stream);
    upstream.upload(g, stream);
    device_jobs.upload(jobs, stream);
    stream.synchronize();

    const matrix::TileMixBanks banks{device_x.read(), device_l.read(), device_r.read()};
    const matrix::TileMixBackwardWorkspace workspace{activated.write(), handoff.write()};
    auto run = [&](unsigned count, bool live, TileMixJob replacement, bool save,
                   bool square, std::array<bool, 3> narrow) {
        dx.reset(stream);
        dl.reset(stream);
        dr.reset(stream);
        const matrix::TileMixList list{device_jobs.prefix(live ? job_capacity : count)};
        const TileMixCount *device_count = nullptr;
        if (live) {
            revise_live_mixer<<<1, 1, 0, stream.get()>>>(
                candidate.write().data, device_jobs.write().data, live_jobs, 1, replacement);
            gpu::check(cudaPeekAtLastError(), "produce mixer jobs");
            gpu::check(matrix::publish_tile_mix_count(banks, list, candidate.read().data,
                published.write(), status.write(), stream.get()), "publish mixer jobs");
            if (count) jobs[1] = replacement;
            device_count = published.read().data;
        }
        const auto reference = mixer_reference(x, l, r, g, jobs, count, square);
        if (square && count) require(reference[0].tiles[0][0] == 1.0,
            "mixer rounding fixture lost its exact expectation");
        const matrix::TileMixReverseLists reverse{rx.write(), rl.write(), rr.write()};
        gpu::check(matrix::prepare_tile_mix_reverse(banks, list, TileMixRole::x, device_count,
            reverse.x, scratch.write(), stream.get()), "prepare X reverse index");
        gpu::check(matrix::prepare_tile_mix_reverse(banks, list, TileMixRole::l, device_count,
            reverse.l, scratch.write(), stream.get()), "prepare L reverse index");
        gpu::check(matrix::prepare_tile_mix_reverse(banks, list, TileMixRole::r, device_count,
            reverse.r, scratch.write(), stream.get()), "prepare R reverse index");

        if (save) {
            require(square, "saved fixture expects square activation");
            const cudaError_t save_result = live ? matrix::enqueue_tile_mix_save_live(banks, list,
                device_count, output.write(), saved.write(), stream.get(), Square{}) :
                matrix::enqueue_tile_mix_save(banks, list, output.write(), saved.write(),
                    stream.get(), Square{});
            gpu::check(save_result, "save mixer preactivation");
        }
        const matrix::TileMixGradients gradients{
            dx.write(narrow[0]), dl.write(narrow[1]), dr.write(narrow[2])};
        const auto preactivation = save ? saved.read() : memory::const_array_view<MixHalfTile>{};
        if (!live && count && !square) {
            auto ambiguous = gradients;
            ambiguous.x = {dx.half.write(), dx.full.write()};
            require(matrix::enqueue_tile_mix_backward(banks, list, upstream.read(),
                preactivation, reverse, ambiguous, workspace, stream.get()) == cudaErrorInvalidValue,
                "mixer backward accepted two destination formats for X");
        }
        const cudaError_t backward_result = square ?
            matrix::enqueue_tile_mix_backward(banks, list, upstream.read(), preactivation,
                reverse, gradients, workspace, Square{}, stream.get(), device_count) :
            matrix::enqueue_tile_mix_backward(banks, list, upstream.read(), preactivation,
                reverse, gradients, workspace, stream.get(), device_count);
        gpu::check(backward_result, "enqueue mixer backward");

        if (live) {
            require(status.download(stream)[0] == (count ? 0 : 1), "mixer publication status");
            require(published.download(stream)[0].jobs == count, "mixer published job count");
        }
        if (save && count) require(__half2float(saved.download(stream, 1)[0].data()[0]) == 1.0f,
            "saved mixer preactivation did not round to FP16");
        check_reverse(rx, reference[0], stream);
        check_reverse(rl, reference[1], stream);
        check_reverse(rr, reference[2], stream);
        check_gradients(dx, reference[0], narrow[0], stream, "dX");
        check_gradients(dl, reference[1], narrow[1], stream, "dL");
        check_gradients(dr, reference[2], narrow[2], stream, "dR");
    };

    run(fixed_jobs, false, {}, false, false, {true, false, true});
    run(fixed_jobs, false, {}, true, true, {false, true, false});
    run(fixed_jobs, false, {}, false, true, {false, true, false});
    run(live_jobs, true, replaced, true, true, {true, false, true});
    run(0, true, invalid, false, true, {false, true, false});
    run(live_jobs, true, replaced, false, true, {false, false, true});
    run(0, false, {}, false, false, {false, true, false});
}

void check_cross(int device, const gpu::Stream &stream) {
    constexpr unsigned fixed_groups = 4, live_groups = 3, group_capacity = 5;
    constexpr unsigned fixed_pairs = 7, live_pairs = 5, pair_capacity = 8;
    constexpr TileCrossPair replaced{2, 1}, invalid{2, bank_slots};
    const std::vector<uint32_t> offsets{0, 3, 3, 5, 7, UINT32_MAX}, empty_offsets{0, 0, 0};
    std::vector<TileCrossPair> pairs{
        {1, 2}, {1, 2}, {3, 0}, {3, 2}, {0, 1}, {1, 1}, {0, 2}, invalid};

    const auto k = make_tiles(bank_slots, 4);
    auto q = make_tiles(bank_slots, 5), g = make_tiles(group_capacity, 6);
    for (auto *tile : {&q[1], &q[2], &g[0], &g[3]})
        for (unsigned i = 0; i < width; ++i) tile->data()[i] = __float2half_rn(0.0f);
    q[1].data()[0] = q[2].data()[0] = __float2half_rn(0.5f);
    q[1].data()[1] = q[2].data()[1] = __float2half_rn(0.000244140625f);
    g[0].data()[0] = g[0].data()[1] = g[3].data()[0] = g[3].data()[1] = __float2half_rn(1.0f);
    // dK[1](0,0) receives three contributions of 0.5+2^-12 in the fixed list.
    // Their FP32 sum rounds to 1.5+2^-10, while narrowing each yields 1.5.
    DeviceArray<MixHalfTile> device_k(bank_slots, device), device_q(bank_slots, device);
    DeviceArray<MixHalfTile> upstream(group_capacity, device);
    DeviceArray<TileCrossPair> device_pairs(pair_capacity, device);
    DeviceArray<uint32_t> device_offsets(group_capacity + 1, device), device_empty(3, device);
    DeviceArray<TileMixCount> candidate(1, device), published(1, device);
    DeviceArray<uint32_t> status(1, device);
    GradientStorage dk(device), dq(device);
    ReverseStorage rk(pair_capacity, bank_slots, device), rq(pair_capacity, bank_slots, device);
    size_t scratch_bytes = 0;
    gpu::check(matrix::tile_reverse_workspace_bytes(pair_capacity, &scratch_bytes),
        "size cross-product reverse workspace");
    DeviceArray<unsigned char> scratch(scratch_bytes, device);

    device_k.upload(k, stream);
    device_q.upload(q, stream);
    upstream.upload(g, stream);
    device_pairs.upload(pairs, stream);
    device_offsets.upload(offsets, stream);
    device_empty.upload(empty_offsets, stream);
    stream.synchronize();

    const matrix::TileCrossBanks banks{device_k.read(), device_q.read()};
    auto run = [&](unsigned groups, bool live, bool empty, TileCrossPair replacement,
                   bool narrow_k, bool narrow_q) {
        dk.reset(stream);
        dq.reset(stream);
        const matrix::TileCrossList list = empty ?
            matrix::TileCrossList{device_empty.read(), device_pairs.prefix(0)} :
            matrix::TileCrossList{device_offsets.prefix(live ? group_capacity + 1 : groups + 1),
                device_pairs.prefix(live ? pair_capacity : fixed_pairs)};
        const TileMixCount *device_count = nullptr;
        if (live) {
            revise_live_cross<<<1, 1, 0, stream.get()>>>(candidate.write().data,
                device_pairs.write().data, live_groups, live_pairs, 3, replacement);
            gpu::check(cudaPeekAtLastError(), "produce cross-product pairs");
            gpu::check(matrix::publish_tile_cross_count(banks, list, candidate.read().data,
                published.write(), status.write(), stream.get()), "publish cross-product pairs");
            if (groups) pairs[3] = replacement;
            device_count = published.read().data;
        }
        const auto reference = cross_reference(k, q, g, empty ? empty_offsets : offsets,
            pairs, groups);
        if (!live && !empty) require(half_round(reference[0].tiles[1][0]) == 1.5009765625,
            "cross gradient fixture lost its exact rounding expectation");
        const matrix::TileCrossReverseLists reverse{rk.write(), rq.write()};
        gpu::check(matrix::prepare_tile_cross_reverse(banks, list, TileMixRole::k, device_count,
            reverse.k, scratch.write(), stream.get()), "prepare K reverse index");
        gpu::check(matrix::prepare_tile_cross_reverse(banks, list, TileMixRole::q, device_count,
            reverse.q, scratch.write(), stream.get()), "prepare Q reverse index");
        const matrix::TileCrossGradients gradients{dk.write(narrow_k), dq.write(narrow_q)};
        gpu::check(matrix::enqueue_tile_cross_backward(banks, list, upstream.read(),
            reverse, gradients, stream.get(), device_count), "enqueue cross-product backward");

        if (live) {
            require(status.download(stream)[0] == (groups ? 0 : 1), "cross publication status");
            const TileMixCount count = published.download(stream)[0];
            require(count.groups == groups && count.pairs == (groups ? live_pairs : 0),
                "cross published counts");
        }
        check_reverse(rk, reference[0], stream);
        check_reverse(rq, reference[1], stream);
        check_gradients(dk, reference[0], narrow_k, stream, "dK");
        check_gradients(dq, reference[1], narrow_q, stream, "dQ");
    };

    run(fixed_groups, false, false, {}, true, false);
    run(fixed_groups, false, false, {}, false, true);
    run(live_groups, true, false, replaced, false, true);
    run(0, true, false, invalid, true, false);
    run(live_groups, true, false, replaced, true, false);
    run(2, false, true, {}, false, true);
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
    check_mixer(device, stream);
    check_cross(device, stream);
} catch (const std::exception &error) {
    std::fprintf(stderr, "tile mixer backward test: %s\n", error.what());
    return 1;
}

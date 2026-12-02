#include <Cellerator/memory/cuda/resources.hh>
#include <Cellerator/ops/matrix/tile_mix_cuda.cuh>
#include <Cellerator/ops/matrix/tile_mix_worklist.cuh>

#include <array>
#include <cstdio>
#include <stdexcept>

namespace {

namespace matrix = cellerator::ops::matrix;
namespace memory = cellerator::memory;
namespace gpu = memory::cuda;
using HalfTile = matrix::MixHalfTile;
using matrix::TileCrossPair;
using matrix::TileMixCount;
using matrix::TileMixJob;

constexpr unsigned width = HalfTile::rows;
constexpr unsigned elements = width*width;
constexpr uint32_t bad_slot = UINT32_MAX;
constexpr float canary = -67.0f;
static_assert(width == 16 && sizeof(HalfTile) == 512);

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

template<class T, size_t N>
class DeviceArray {
public:
    explicit DeviceArray(int device)
        : storage_(N*sizeof(T), device), where_{memory::domain::device, int16_t(device)} {}

    T *data() { return static_cast<T *>(storage_.data()); }
    memory::const_array_view<T> read(size_t count = N) { return {data(), count, where_}; }
    memory::array_view<T> write(size_t count = N) { return {data(), count, where_}; }

    void upload(const std::array<T, N> &values, const gpu::Stream &stream) {
        storage_.upload_async(values.data(), N*sizeof(T), stream);
    }

    std::array<T, N> download(const gpu::Stream &stream) {
        std::array<T, N> values{};
        storage_.download_async(values.data(), N*sizeof(T), stream);
        stream.synchronize();
        return values;
    }

private:
    gpu::DeviceBuffer storage_;
    memory::placement where_;
};

template<class T, size_t N>
memory::const_array_view<T> host_view(const std::array<T, N> &values) {
    return {values.data(), values.size(), {}};
}

HalfTile filled(float value) {
    HalfTile tile{};
    for (unsigned i = 0; i < elements; ++i) tile.data()[i] = __float2half_rn(value);
    return tile;
}

HalfTile asymmetric(unsigned seed) {
    HalfTile tile{};
    for (unsigned i = 0; i < width; ++i)
        for (unsigned j = 0; j < width; ++j) {
            const int value = int((3*i + 5*j + (seed + 1)*i*j + 7*seed)%19) - 9;
            tile.data()[i*width + j] = __float2half_rn(float(value)/8);
        }
    return tile;
}

void check_tile(const HalfTile &actual, const HalfTile &expected, const char *message) {
    for (unsigned i = 0; i < elements; ++i) {
        const float a = __half2float(actual.data()[i]), e = __half2float(expected.data()[i]);
        if (a != e) {
            std::fprintf(stderr, "%s at [%u,%u], got %g, expected %g\n", message,
                i/width, i%width, double(a), double(e));
            throw std::runtime_error(message);
        }
    }
}

struct Relu {
    __host__ __device__ __half operator()(__half u) const {
        return __half2float(u) > 0.0f ? u : __float2half_rn(0.0f);
    }
};

HalfTile reference_product(const HalfTile &a, const HalfTile &b) {
    HalfTile result{};
    for (unsigned i = 0; i < width; ++i)
        for (unsigned j = 0; j < width; ++j) {
            double sum = 0;
            for (unsigned k = 0; k < width; ++k)
                sum += double(__half2float(a.data()[i*width + k]))*__half2float(b.data()[k*width + j]);
            result.data()[i*width + j] = __double2half(sum);
        }
    return result;
}

HalfTile reference_cross(const HalfTile *keys, const HalfTile *queries,
    const TileCrossPair *pairs, uint32_t begin, uint32_t end) {
    HalfTile result{};
    for (unsigned i = 0; i < width; ++i)
        for (unsigned j = 0; j < width; ++j) {
            double sum = 0;
            for (uint32_t p = begin; p < end; ++p)
                for (unsigned k = 0; k < width; ++k)
                    sum += double(__half2float(keys[pairs[p].k].data()[k*width + i]))
                        *__half2float(queries[pairs[p].q].data()[k*width + j]);
            result.data()[i*width + j] = __double2half(sum);
        }
    return result;
}

void test_operand_access(int device, const gpu::Stream &stream) {
    constexpr unsigned cells = 2, rows = 4, channels = 17;
    constexpr size_t row_stride = 20, channel_block_stride = 90, cell_stride = 180;
    constexpr unsigned active = 5, capacity = active + 1;
    constexpr size_t canonical_size = cells*rows*channels;
    std::array<__half, cells*cell_stride> values{};
    values.fill(__float2half_rn(canary));
    for (unsigned cell = 0; cell < cells; ++cell)
        for (unsigned row = 0; row < rows; ++row)
            for (unsigned c = 0; c < channels; ++c)
                values[cell*cell_stride + row*row_stride + (c/width)*channel_block_stride + c%width]
                    = __float2half_rn(float(int((5*cell + 3*row + c)%11) - 5)/4);
    const std::array<uint8_t, cells*rows> observed{1, 1, 0, 1, 1, 1, 1, 0};
    const std::array<uint32_t, width> row_slots{
        1, 0, 1, 2, 3, bad_slot, bad_slot, bad_slot, bad_slot, bad_slot, bad_slot, bad_slot,
        bad_slot, bad_slot, bad_slot, bad_slot};
    const std::array<matrix::TileOperandRows, 3> maps{{{0, 0}, {bad_slot, 0}, {1, 0}}};
    const std::array<matrix::TileOperandRequest, capacity> requests{{
        {0, 0, 0}, {0, 1, 1}, {0, 0, 1}, {1, 0, 0}, {0, 2, 0}, {1, 1, 0}}};
    const std::array<TileMixJob, 2> jobs{{{0, 0, 0}, {3, 1, 1}}};
    const std::array<TileCrossPair, 3> pairs{{{0, 1}, {3, 0}, {1, 2}}};
    const std::array<uint32_t, 3> offsets{0, 2, 3};
    const std::array<HalfTile, 2> l{asymmetric(3), asymmetric(4)}, r{asymmetric(5), asymmetric(6)};

    DeviceArray<__half, values.size()> values_gpu(device);
    DeviceArray<uint8_t, observed.size()> observed_gpu(device);
    DeviceArray<uint32_t, row_slots.size()> row_slots_gpu(device);
    DeviceArray<uint32_t, 1> count_gpu(device);
    DeviceArray<matrix::TileOperandRows, maps.size()> maps_gpu(device);
    DeviceArray<matrix::TileOperandRequest, capacity> requests_gpu(device);
    DeviceArray<HalfTile, capacity> operands_gpu(device);
    DeviceArray<HalfTile, 2> left_gpu(device), right_gpu(device), mixed_gpu(device), cross_gpu(device);
    DeviceArray<TileMixJob, jobs.size()> jobs_gpu(device);
    DeviceArray<TileCrossPair, pairs.size()> pairs_gpu(device);
    DeviceArray<uint32_t, offsets.size()> offsets_gpu(device);
    const std::array<uint32_t, 1> live_count{active}, invalid_count{capacity + 1};
    const HalfTile sentinel = filled(canary);
    std::array<HalfTile, capacity> initial{};
    initial.fill(sentinel);
    values_gpu.upload(values, stream);
    observed_gpu.upload(observed, stream);
    row_slots_gpu.upload(row_slots, stream);
    maps_gpu.upload(maps, stream);
    requests_gpu.upload(requests, stream);
    count_gpu.upload(live_count, stream);
    operands_gpu.upload(initial, stream);
    left_gpu.upload(l, stream);
    right_gpu.upload(r, stream);
    jobs_gpu.upload(jobs, stream);
    pairs_gpu.upload(pairs, stream);
    offsets_gpu.upload(offsets, stream);
    const matrix::TileOperandSource source{values_gpu.read(), observed_gpu.read(), maps_gpu.read(),
        row_slots_gpu.read(), cells, rows, channels, cell_stride, row_stride, channel_block_stride};
    const matrix::TileOperandList list{requests_gpu.read(), count_gpu.read()};

    require(matrix::enqueue_tile_operands(source, list, operands_gpu.write(capacity - 1), stream.get())
        == cudaErrorInvalidValue, "operand loader accepted a short bank");
    auto invalid_source = source;
    invalid_source.cell_stride = 1;
    require(matrix::enqueue_tile_operands(invalid_source, list, operands_gpu.write(), stream.get())
        == cudaErrorInvalidValue, "operand loader accepted overlapping cells");

    gpu::check(matrix::enqueue_tile_operands(source, list, operands_gpu.write(), stream.get()),
        "assemble matrix operands");
    const matrix::TileMixBanks mix_banks{operands_gpu.read(active), left_gpu.read(), right_gpu.read()};
    const matrix::TileCrossBanks cross_banks{operands_gpu.read(active), operands_gpu.read(active)};
    gpu::check(matrix::enqueue_tile_mix(mix_banks, {jobs_gpu.read()}, mixed_gpu.write(), stream.get()),
        "mix assembled operands");
    gpu::check(matrix::enqueue_tile_cross_products(cross_banks,
        {offsets_gpu.read(), pairs_gpu.read()}, cross_gpu.write(), stream.get()),
        "cross assembled operands");

    std::array<float, capacity*elements> upstream{};
    std::array<float, canonical_size> baseline{}, expected_gradient{};
    baseline.fill(7.0f);
    expected_gradient = baseline;
    std::array<HalfTile, capacity> expected{};
    expected.fill(filled(0));
    expected.back() = sentinel;
    for (unsigned i = 0; i < upstream.size(); ++i) upstream[i] = float(i%7 + 1);
    for (unsigned n = 0; n < active - 1; ++n) {
        const auto request = requests[n];
        for (unsigned lane = 0; lane < width; ++lane) {
            const uint32_t row = request.map == 0 ? row_slots[lane] : lane;
            if (row >= rows || !observed[request.cell*rows + row]) continue;
            for (unsigned c = 0; c < width; ++c) {
                const unsigned channel = request.channel_block*width + c;
                if (channel >= channels) continue;
                const size_t physical = request.cell*cell_stride + row*row_stride
                    + request.channel_block*channel_block_stride + c;
                expected[n].data()[lane*width + c] = values[physical];
                const size_t canonical = (request.cell*rows + row)*channels + channel;
                expected_gradient[canonical] += upstream[n*elements + lane*width + c];
            }
        }
    }
    const auto operands = operands_gpu.download(stream);
    for (unsigned n = 0; n < capacity; ++n) check_tile(operands[n], expected[n], "assembled tile");
    const auto mixed = mixed_gpu.download(stream);
    for (unsigned n = 0; n < jobs.size(); ++n) {
        const auto job = jobs[n];
        const auto projected = reference_product(expected[job.x], r[job.r]);
        check_tile(mixed[n], reference_product(l[job.l], projected), "assembled operand mixer");
    }
    const auto cross = cross_gpu.download(stream);
    for (unsigned n = 0; n < cross.size(); ++n)
        check_tile(cross[n], reference_cross(expected.data(), expected.data(), pairs.data(),
            offsets[n], offsets[n + 1]), "assembled operand cross-product");

    DeviceArray<float, upstream.size()> upstream_gpu(device);
    DeviceArray<float, canonical_size> gradient_gpu(device);
    upstream_gpu.upload(upstream, stream);
    gradient_gpu.upload(baseline, stream);
    auto gradient_source = source;
    gradient_source.values = {};
    require(matrix::enqueue_tile_operand_adjoint(gradient_source, list, upstream_gpu.read(),
        gradient_gpu.write(canonical_size - 1), stream.get()) == cudaErrorInvalidValue,
        "operand adjoint accepted short canonical storage");
    gpu::check(matrix::enqueue_tile_operand_adjoint(gradient_source, list, upstream_gpu.read(),
        gradient_gpu.write(), stream.get()), "reduce operand gradients");
    require(gradient_gpu.download(stream) == expected_gradient, "canonical gradient with aliases and masks");

    count_gpu.upload(invalid_count, stream);
    gpu::check(matrix::enqueue_tile_operands(source, list, operands_gpu.write(), stream.get()),
        "ignore oversized active operand count");
    gpu::check(matrix::enqueue_tile_operand_adjoint(gradient_source, list, upstream_gpu.read(),
        gradient_gpu.write(), stream.get()), "ignore oversized active adjoint count");
    const auto after_invalid = operands_gpu.download(stream);
    for (unsigned n = 0; n < capacity; ++n)
        check_tile(after_invalid[n], expected[n], "oversized active count changed an operand");
    require(gradient_gpu.download(stream) == expected_gradient, "oversized active count changed a gradient");
    gpu::check(matrix::enqueue_tile_operands({}, {}, {}, stream.get()), "empty operand list");
    gpu::check(matrix::enqueue_tile_operand_adjoint({}, {}, {}, {}, stream.get()), "empty operand adjoint");
}

__global__ void warp_cross_then_mix(const HalfTile *keys, const HalfTile *queries,
    const TileCrossPair *pairs, const HalfTile *x, const HalfTile *l, HalfTile *y) {
    __shared__ __align__(32) __half r[elements], scratch[elements];
    matrix::sum_tile_cross_products(keys, queries, pairs, 0, 2, r);
    __syncwarp();
    matrix::mix_tile(x->data(), l->data(), r, y->data(), scratch);
}

void test_mixer(int device, const gpu::Stream &stream) {
    const std::array<HalfTile, 3> x{asymmetric(1), asymmetric(2), filled(0)};
    const std::array<HalfTile, 2> l{asymmetric(3), asymmetric(4)};
    const std::array<HalfTile, 2> r{asymmetric(5), asymmetric(6)};
    const std::array<TileMixJob, 5> jobs{{{1, 0, 1}, {0, 1, 0}, {2, 0, 0}, {1, 1, 0}, {0, 0, 0}}};
    const HalfTile sentinel = filled(canary);
    const std::array<HalfTile, 6> initial{sentinel, sentinel, sentinel, sentinel, sentinel, sentinel};
    DeviceArray<HalfTile, 3> x_gpu(device);
    DeviceArray<HalfTile, 2> l_gpu(device), r_gpu(device);
    DeviceArray<TileMixJob, 5> jobs_gpu(device);
    DeviceArray<HalfTile, 6> y_gpu(device), u_gpu(device);
    x_gpu.upload(x, stream);
    l_gpu.upload(l, stream);
    r_gpu.upload(r, stream);
    jobs_gpu.upload(jobs, stream);
    y_gpu.upload(initial, stream);
    u_gpu.upload(initial, stream);
    const matrix::TileMixBanks banks{x_gpu.read(), l_gpu.read(), r_gpu.read()};
    const matrix::TileMixList list{jobs_gpu.read()};
    gpu::check(matrix::validate_tile_mix_list(banks, {host_view(jobs)}), "validate fixed mixer jobs");
    auto invalid_jobs = jobs;
    invalid_jobs[2].r = uint32_t(r.size());
    require(matrix::validate_tile_mix_list(banks, {host_view(invalid_jobs)}) == cudaErrorInvalidValue,
        "fixed validator accepted an out-of-range weight slot");
    require(matrix::enqueue_tile_mix(banks, list, y_gpu.write(jobs.size() - 1), stream.get())
        == cudaErrorInvalidValue, "fixed launcher accepted an undersized output");
    require(matrix::enqueue_tile_mix_save(banks, list, y_gpu.write(), u_gpu.write(jobs.size() - 1), stream.get())
        == cudaErrorInvalidValue, "fixed launcher accepted an undersized preactivation view");
    require(matrix::enqueue_tile_mix_save(banks, list, y_gpu.write(), y_gpu.write(), stream.get())
        == cudaErrorInvalidValue, "saved preactivation aliases mixer output");

    gpu::check(matrix::enqueue_tile_mix(banks, list, y_gpu.write(), stream.get()), "enqueue fixed mixer");
    auto y = y_gpu.download(stream);
    for (size_t i = 0; i < jobs.size(); ++i) {
        const auto job = jobs[i];
        const HalfTile u = reference_product(x[job.x], r[job.r]);
        check_tile(y[i], reference_product(l[job.l], u), "fixed identity mixer");
    }
    check_tile(y.back(), sentinel, "fixed mixer output tail");

    gpu::check(matrix::enqueue_tile_mix_save(banks, list, y_gpu.write(), u_gpu.write(), stream.get(), Relu{}),
        "enqueue fixed mixer with saved preactivation");
    y = y_gpu.download(stream);
    const auto saved = u_gpu.download(stream);
    for (size_t i = 0; i < jobs.size(); ++i) {
        const auto job = jobs[i];
        HalfTile u = reference_product(x[job.x], r[job.r]);
        check_tile(saved[i], u, "saved preactivation");
        for (unsigned j = 0; j < elements; ++j) u.data()[j] = Relu{}(u.data()[j]);
        check_tile(y[i], reference_product(l[job.l], u), "fixed ReLU mixer");
    }
    check_tile(y.back(), sentinel, "saved mixer output tail");
    check_tile(saved.back(), sentinel, "saved preactivation tail");
}

void test_mixer_rounding(int device, const gpu::Stream &stream) {
    std::array<HalfTile, 1> x{filled(0)}, l{filled(0)}, r{filled(0)};
    x[0].data()[0] = __float2half_rn(1);
    x[0].data()[1] = __float2half_rn(1);
    r[0].data()[0] = __float2half_rn(1);
    r[0].data()[width] = __float2half_rn(0x1p-11f);
    l[0].data()[0] = __float2half_rn(3);
    const std::array<TileMixJob, 1> jobs{{{0, 0, 0}}};
    DeviceArray<HalfTile, 1> x_gpu(device), l_gpu(device), r_gpu(device), y_gpu(device), u_gpu(device);
    DeviceArray<TileMixJob, 1> jobs_gpu(device);
    x_gpu.upload(x, stream);
    l_gpu.upload(l, stream);
    r_gpu.upload(r, stream);
    jobs_gpu.upload(jobs, stream);
    const matrix::TileMixBanks banks{x_gpu.read(), l_gpu.read(), r_gpu.read()};
    gpu::check(matrix::enqueue_tile_mix_save(banks, {jobs_gpu.read()}, y_gpu.write(), u_gpu.write(),
        stream.get(), Relu{}), "enqueue FP16 handoff fixture");
    const auto u = u_gpu.download(stream);
    const auto y = y_gpu.download(stream);
    require(__half_as_ushort(u[0].data()[0]) == 0x3c00, "mixer preactivation did not round the tie to 1");
    require(__half_as_ushort(y[0].data()[0]) == 0x4200, "mixer missed the FP16 handoff before the left product");
}

void test_fp32_within_dot(int device, const gpu::Stream &stream) {
    HalfTile a = filled(0), b = filled(0), identity = filled(0), key = filled(0);
    // The three products occupy different four-wide K steps. Their exact sum
    // 1 + 2^-11 + 2^-12 rounds to 1 + 2^-10 only if the smaller terms survive.
    for (unsigned k : {0u, 4u, 8u}) a.data()[k] = __float2half_rn(1);
    b.data()[0] = __float2half_rn(1);
    b.data()[4*width] = __float2half_rn(0x1p-11f);
    b.data()[8*width] = __float2half_rn(0x1p-12f);
    // Another diagonal contracts +65536 - 65536 + 1. The first two products
    // overflow FP16, yet the dot is exactly 1 in FP32 in any reduction order.
    a.data()[width + 1] = __float2half_rn(0x1p15f);
    a.data()[width + 5] = __float2half_rn(0x1p15f);
    a.data()[width + 9] = __float2half_rn(1);
    b.data()[width + 1] = __float2half_rn(2);
    b.data()[5*width + 1] = __float2half_rn(-2);
    b.data()[9*width + 1] = __float2half_rn(1);
    for (unsigned i = 0; i < width; ++i) {
        identity.data()[i*width + i] = __float2half_rn(1);
        for (unsigned j = 0; j < width; ++j) key.data()[j*width + i] = a.data()[i*width + j];
    }
    const std::array<HalfTile, 3> operands{a, b, identity};
    const std::array<HalfTile, 1> keys{key};
    const std::array<TileMixJob, 2> jobs{{{0, 2, 1}, {2, 0, 1}}};
    const std::array<TileCrossPair, 1> pairs{{{0, 1}}};
    const std::array<uint32_t, 2> offsets{0, 1};
    DeviceArray<HalfTile, 3> values_gpu(device);
    DeviceArray<HalfTile, 1> key_gpu(device), score_gpu(device);
    DeviceArray<HalfTile, 2> output_gpu(device), u_gpu(device);
    DeviceArray<TileMixJob, 2> jobs_gpu(device);
    DeviceArray<TileCrossPair, 1> pairs_gpu(device);
    DeviceArray<uint32_t, 2> offsets_gpu(device);
    values_gpu.upload(operands, stream);
    key_gpu.upload(keys, stream);
    jobs_gpu.upload(jobs, stream);
    pairs_gpu.upload(pairs, stream);
    offsets_gpu.upload(offsets, stream);
    const auto values = values_gpu.read();
    gpu::check(matrix::enqueue_tile_mix_save({values, values, values}, {jobs_gpu.read()},
        output_gpu.write(), u_gpu.write(), stream.get()), "enqueue mixer within-dot fixture");
    gpu::check(matrix::enqueue_tile_cross_products({key_gpu.read(), values},
        {offsets_gpu.read(), pairs_gpu.read()}, score_gpu.write(), stream.get()),
        "enqueue one-pair cross-product within-dot fixture");
    const auto u = u_gpu.download(stream);
    const auto y = output_gpu.download(stream);
    const auto s = score_gpu.download(stream);
    const auto check = [](const HalfTile &tile, const char *step) {
        const unsigned small = __half_as_ushort(tile.data()[0]);
        const unsigned cancellation = __half_as_ushort(tile.data()[width + 1]);
        if (small == 0x3c01 && cancellation == 0x3c00) return true;
        std::fprintf(stderr, "%s within-dot results were 0x%04x and 0x%04x, expected 0x3c01 and 0x3c00\n",
            step, small, cancellation);
        return false;
    };
    const bool right_ok = check(u[0], "X*R");
    const bool left_ok = check(y[1], "L*H");
    const bool cross_ok = check(s[0], "one-pair K^T*Q");
    require(right_ok && left_ok && cross_ok, "FP32 products must accumulate until the tile handoff");
}

void test_cross_and_compose(int device, const gpu::Stream &stream) {
    std::array<HalfTile, 4> k{filled(0), filled(0), asymmetric(7), asymmetric(8)};
    std::array<HalfTile, 4> q{filled(0), filled(0), asymmetric(9), asymmetric(10)};
    for (size_t i = 0; i < 2; ++i) {
        k[i].data()[0] = __float2half_rn(1);
        k[i].data()[width] = __float2half_rn(1);
    }
    q[0].data()[0] = __float2half_rn(1);
    q[0].data()[width] = __float2half_rn(0x1p-11f);
    q[1].data()[0] = __float2half_rn(0.5f);
    q[1].data()[width] = __float2half_rn(0x1p-12f);
    const std::array<TileCrossPair, 5> pairs{{{3, 2}, {3, 2}, {0, 0}, {1, 1}, {2, 3}}};
    const std::array<uint32_t, 5> offsets{0, 2, 2, 4, 5};
    const std::array<HalfTile, 1> x{asymmetric(11)}, l{asymmetric(12)};
    const std::array<TileMixJob, 2> jobs{{{0, 0, 0}, {0, 0, 3}}};
    const HalfTile sentinel = filled(canary);
    const std::array<HalfTile, 5> initial{sentinel, sentinel, sentinel, sentinel, sentinel};

    DeviceArray<HalfTile, 4> k_gpu(device), q_gpu(device);
    DeviceArray<HalfTile, 5> r_gpu(device);
    DeviceArray<HalfTile, 1> x_gpu(device), l_gpu(device);
    DeviceArray<HalfTile, 2> y_gpu(device);
    DeviceArray<TileCrossPair, 5> pairs_gpu(device);
    DeviceArray<uint32_t, 5> offsets_gpu(device);
    DeviceArray<TileMixJob, 2> jobs_gpu(device);
    k_gpu.upload(k, stream);
    q_gpu.upload(q, stream);
    r_gpu.upload(initial, stream);
    x_gpu.upload(x, stream);
    l_gpu.upload(l, stream);
    pairs_gpu.upload(pairs, stream);
    offsets_gpu.upload(offsets, stream);
    jobs_gpu.upload(jobs, stream);
    const matrix::TileCrossBanks banks{k_gpu.read(), q_gpu.read()};
    const matrix::TileCrossList list{offsets_gpu.read(), pairs_gpu.read()};
    gpu::check(matrix::validate_tile_cross_list(banks, {host_view(offsets), host_view(pairs)}),
        "validate fixed cross groups");
    const std::array<uint32_t, 5> invalid_offsets{0, 4, 2, 4, 5};
    require(matrix::validate_tile_cross_list(banks, {host_view(invalid_offsets), host_view(pairs)})
        == cudaErrorInvalidValue, "fixed cross validator accepted nonmonotone offsets");
    gpu::check(matrix::enqueue_tile_cross_products(banks, list, r_gpu.write(), stream.get()),
        "enqueue fixed cross products");

    // With the same X and L, another group supplies a different channel transform.
    gpu::check(matrix::enqueue_tile_mix({x_gpu.read(), l_gpu.read(), r_gpu.read(4)}, {jobs_gpu.read()},
        y_gpu.write(), stream.get()), "feed group cross-products into mixer weights");
    const auto r = r_gpu.download(stream);
    const auto y = y_gpu.download(stream);
    for (size_t i = 0; i + 1 < offsets.size(); ++i) {
        const HalfTile expected = reference_cross(k.data(), q.data(), pairs.data(), offsets[i], offsets[i + 1]);
        check_tile(r[i], expected, "fixed cross-product group");
    }
    check_tile(r.back(), sentinel, "cross-product output tail");
    require(__half_as_ushort(r[2].data()[0]) == 0x3e01, "cross-product group narrowed before its final addition");
    for (size_t i = 0; i < jobs.size(); ++i) {
        const uint32_t group = jobs[i].r;
        const HalfTile expected_r = reference_cross(k.data(), q.data(), pairs.data(), offsets[group], offsets[group + 1]);
        check_tile(y[i], reference_product(l[0], reference_product(x[0], expected_r)), "cross-to-mix composition");
    }
    bool changed = false;
    for (unsigned i = 0; i < elements; ++i)
        changed |= __half2float(y[0].data()[i]) != __half2float(y[1].data()[i]);
    require(changed, "different group selection did not change the same input's output");

    warp_cross_then_mix<<<1, 32, 0, stream.get()>>>(k_gpu.data(), q_gpu.data(), pairs_gpu.data(),
        x_gpu.data(), l_gpu.data(), y_gpu.data());
    gpu::check(cudaPeekAtLastError(), "enqueue single-warp cross-to-mix chain");
    check_tile(y_gpu.download(stream)[0], y[0], "single-warp shared-memory composition");

    gpu::check(matrix::enqueue_tile_cross_products({k_gpu.read(), k_gpu.read()}, list, r_gpu.write(),
        stream.get()), "enqueue overlapping K and Q read views");
    const auto gram = r_gpu.download(stream);
    check_tile(gram[0], reference_cross(k.data(), k.data(), pairs.data(), 0, 2), "overlapping read views");
}

__global__ void produce_lists(TileMixJob *jobs, uint32_t *offsets, TileCrossPair *pairs,
    TileMixCount *counts, unsigned mode) {
    // Capacity exceeds each live prefix. Invalid tails must never be read.
    jobs[0] = {0, 1, 0};
    jobs[1] = {1, 0, mode == 1 ? bad_slot : 1};
    jobs[2] = {bad_slot, bad_slot, bad_slot};
    offsets[0] = 0;
    offsets[1] = mode == 2 ? 4 : 1;
    offsets[2] = 1;
    offsets[3] = 2;
    offsets[4] = bad_slot;
    pairs[0] = {0, 1};
    pairs[1] = {1, mode == 3 ? bad_slot : 0};
    pairs[2] = {bad_slot, bad_slot};
    *counts = {mode == 4 ? 4u : 2u, mode == 4 ? 5u : 3u, 2u};
}

void test_live(int device, const gpu::Stream &stream) {
    const std::array<HalfTile, 2> x{asymmetric(1), asymmetric(2)};
    const std::array<HalfTile, 2> l{asymmetric(3), asymmetric(4)};
    const std::array<HalfTile, 2> r{asymmetric(5), asymmetric(6)};
    const HalfTile sentinel = filled(canary);
    const std::array<HalfTile, 4> initial{sentinel, sentinel, sentinel, sentinel};
    DeviceArray<HalfTile, 2> x_gpu(device), l_gpu(device), r_gpu(device);
    DeviceArray<HalfTile, 4> y_gpu(device), u_gpu(device), s_gpu(device);
    DeviceArray<TileMixJob, 3> jobs_gpu(device);
    DeviceArray<uint32_t, 5> offsets_gpu(device);
    DeviceArray<TileCrossPair, 3> pairs_gpu(device);
    DeviceArray<TileMixCount, 1> candidate(device), mix_count(device), cross_count(device);
    DeviceArray<uint32_t, 1> mix_status(device), cross_status(device);
    x_gpu.upload(x, stream);
    l_gpu.upload(l, stream);
    r_gpu.upload(r, stream);
    const matrix::TileMixBanks mix_banks{x_gpu.read(), l_gpu.read(), r_gpu.read()};
    const matrix::TileCrossBanks cross_banks{x_gpu.read(), r_gpu.read()};
    const matrix::TileMixList jobs{jobs_gpu.read()};
    const matrix::TileCrossList groups{offsets_gpu.read(), pairs_gpu.read()};

    for (unsigned mode = 0; mode < 5; ++mode) {
        y_gpu.upload(initial, stream);
        u_gpu.upload(initial, stream);
        s_gpu.upload(initial, stream);
        produce_lists<<<1, 1, 0, stream.get()>>>(jobs_gpu.data(), offsets_gpu.data(), pairs_gpu.data(),
            candidate.data(), mode);
        gpu::check(cudaPeekAtLastError(), "produce live worklists on device");
        gpu::check(matrix::publish_tile_mix_count(mix_banks, jobs, candidate.data(), mix_count.write(),
            mix_status.write(), stream.get()), "publish live mixer count");
        gpu::check(matrix::publish_tile_cross_count(cross_banks, groups, candidate.data(), cross_count.write(),
            cross_status.write(), stream.get()), "publish live cross counts");
        const bool save = mode == 0;
        if (save) {
            gpu::check(matrix::enqueue_tile_mix_save_live(mix_banks, jobs, mix_count.data(), y_gpu.write(),
                u_gpu.write(), stream.get(), Relu{}), "enqueue live saved mixer");
        } else {
            gpu::check(matrix::enqueue_tile_mix_live(mix_banks, jobs, mix_count.data(), y_gpu.write(),
                stream.get()), "enqueue live mixer");
        }
        gpu::check(matrix::enqueue_tile_cross_products_live(cross_banks, groups, cross_count.data(),
            s_gpu.write(), stream.get()), "enqueue live cross groups");
        const auto y = y_gpu.download(stream), u = u_gpu.download(stream), s = s_gpu.download(stream);
        const bool valid_mix = mode != 1 && mode != 4;
        const bool valid_cross = mode != 2 && mode != 3 && mode != 4;
        const auto status = [](bool valid) {
            return uint32_t(valid ? matrix::TileWorklistStatus::valid : matrix::TileWorklistStatus::invalid_device_worklist);
        };
        require(mix_status.download(stream)[0] == status(valid_mix), "live mixer validation status");
        require(cross_status.download(stream)[0] == status(valid_cross), "live cross validation status");
        require(mix_count.download(stream)[0].jobs == (valid_mix ? 2u : 0u), "published mixer count");
        const auto counts = cross_count.download(stream)[0];
        require(counts.groups == (valid_cross ? 3u : 0u) && counts.pairs == (valid_cross ? 2u : 0u),
            "published cross counts");

        const TileCrossPair expected_pairs[2]{{0, 1}, {1, 0}};
        const uint32_t expected_offsets[4]{0, 1, 1, 2};
        for (unsigned i = 0; i < initial.size(); ++i) {
            const bool active_job = valid_mix && i < 2;
            const HalfTile preactivation = active_job ? reference_product(x[i], r[i]) : sentinel;
            HalfTile h = preactivation;
            if (active_job && save)
                for (unsigned j = 0; j < elements; ++j) h.data()[j] = Relu{}(h.data()[j]);
            const HalfTile output = active_job ? reference_product(l[1 - i], h) : sentinel;
            const HalfTile group = valid_cross && i < 3
                ? reference_cross(x.data(), r.data(), expected_pairs, expected_offsets[i], expected_offsets[i + 1])
                : sentinel;
            check_tile(u[i], save ? preactivation : sentinel, "live preactivation and inactive tail");
            check_tile(y[i], output, "live mixer and inactive tail");
            check_tile(s[i], group, "live cross-product and inactive tail");
        }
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
    test_mixer(device, stream);
    test_mixer_rounding(device, stream);
    test_fp32_within_dot(device, stream);
    test_cross_and_compose(device, stream);
    test_operand_access(device, stream);
    test_live(device, stream);
} catch (const std::exception &error) {
    std::fprintf(stderr, "tile mix forward test: %s\n", error.what());
    return 1;
}

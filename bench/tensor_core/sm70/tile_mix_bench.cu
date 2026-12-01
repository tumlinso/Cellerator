#include <Cellerator/ops/matrix/tile_mix_cuda.cuh>
#include <Cellerator/ops/matrix/tile_mix_worklist.cuh>
#include <mma.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {

namespace matrix = cellerator::ops::matrix;
namespace memory = cellerator::memory;
namespace wmma = nvcuda::wmma;
using matrix::MixHalfTile;
using matrix::TileMixJob;

constexpr unsigned extent = MixHalfTile::rows;
constexpr unsigned warp_size = 32, warps_per_block = 4;
constexpr unsigned weight_count = 32;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
struct DeviceArray {
    T* data = nullptr;
    size_t count;

    explicit DeviceArray(size_t count) : count(count) {
        check(cudaMalloc(&data, count*sizeof(T)));
    }
    ~DeviceArray() { cudaFree(data); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    void upload(const T* host) {
        check(cudaMemcpy(data, host, count*sizeof(T), cudaMemcpyHostToDevice));
    }
    void download(T* host) {
        check(cudaMemcpy(host, data, count*sizeof(T), cudaMemcpyDeviceToHost));
    }
    memory::array_view<T> view(memory::placement where) { return {data, count, where}; }
};

struct Stream {
    cudaStream_t value{};
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
};

struct Event {
    cudaEvent_t value{};
    Event() { check(cudaEventCreate(&value)); }
    ~Event() { cudaEventDestroy(value); }
};

template<bool first>
__global__ void materialized_product(const MixHalfTile* left, const MixHalfTile* right,
    const TileMixJob* jobs, unsigned count, MixHalfTile* output) {
    const unsigned i = blockIdx.x*warps_per_block + threadIdx.x/warp_size;
    if (i >= count) return;
    const TileMixJob job = jobs[i];
    wmma::fragment<wmma::matrix_a, extent, extent, extent, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, extent, extent, extent, __half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, extent, extent, extent, float> sum;
    wmma::fragment<wmma::accumulator, extent, extent, extent, __half> d;
    wmma::load_matrix_sync(a, left[first ? job.x : job.l].data(), extent);
    wmma::load_matrix_sync(b, right[first ? job.r : i].data(), extent);
    wmma::fill_fragment(sum, 0.0f);
    wmma::mma_sync(d, a, b, sum);
    wmma::store_matrix_sync(output[i].data(), d, extent, wmma::mem_row_major);
}

void generate(std::vector<MixHalfTile>& tiles, unsigned& state) {
    for (auto& tile : tiles)
        for (unsigned i = 0; i < extent*extent; ++i) {
            state = 1664525u*state + 1013904223u;
            tile.data()[i] = __float2half(float(int((state >> 24)%17) - 8)/16);
        }
}

MixHalfTile reference_product(const MixHalfTile& a, const MixHalfTile& b) {
    MixHalfTile out;
    for (unsigned i = 0; i < extent; ++i)
        for (unsigned j = 0; j < extent; ++j) {
            double sum = 0;
            for (unsigned k = 0; k < extent; ++k)
                sum += double(__half2float(a.data()[i*extent + k]))*
                    double(__half2float(b.data()[k*extent + j]));
            out.data()[i*extent + j] = __double2half(sum);
        }
    return out;
}

void require_equal(const MixHalfTile& actual, const MixHalfTile& expected) {
    for (unsigned i = 0; i < extent*extent; ++i)
        if (__half2float(actual.data()[i]) != __half2float(expected.data()[i]))
            throw std::runtime_error("tile mixer output disagrees with reference");
}

template<class Launch>
double time_batch(Launch launch, cudaStream_t stream, const Event& begin, const Event& end,
    unsigned iterations) {
    check(cudaEventRecord(begin.value, stream));
    for (unsigned i = 0; i < iterations; ++i) launch();
    check(cudaEventRecord(end.value, stream));
    check(cudaEventSynchronize(end.value));
    float ms;
    check(cudaEventElapsedTime(&ms, begin.value, end.value));
    return double(ms)*1000/iterations;
}

void print_samples(const char* name, std::vector<double> samples) {
    std::printf("  \"%s_samples_us\": [", name);
    for (size_t i = 0; i < samples.size(); ++i)
        std::printf("%s%.6f", i ? ", " : "", samples[i]);
    std::sort(samples.begin(), samples.end());
    const size_t m = samples.size()/2;
    const double median = samples.size()%2 ? samples[m] : (samples[m - 1] + samples[m])/2;
    std::printf("],\n  \"%s_median_us\": %.6f", name, median);
}

unsigned parse(const char* argument, unsigned limit) {
    char* end = nullptr;
    errno = 0;
    const unsigned long value = std::strtoul(argument, &end, 10);
    if (errno || end == argument || *end || value == 0 || value > limit)
        throw std::runtime_error("argument is outside the supported range");
    return unsigned(value);
}

int run(unsigned count, unsigned iterations, unsigned samples, unsigned warmup) {
    int visible = 0;
    const cudaError_t status = cudaGetDeviceCount(&visible);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) return 77;
    check(status);
    cudaDeviceProp info{};
    int device = 0;
    for (; device < visible; ++device) {
        check(cudaGetDeviceProperties(&info, device));
        if (info.major == 7 && info.minor == 0) break;
    }
    if (device == visible) return 77;
    check(cudaSetDevice(device));
    const memory::placement where{memory::domain::device, int16_t(device)};
    int runtime, driver;
    check(cudaRuntimeGetVersion(&runtime));
    check(cudaDriverGetVersion(&driver));

    std::vector<MixHalfTile> x(count), l(weight_count), r(weight_count);
    std::vector<TileMixJob> jobs(count);
    unsigned state = 48271;
    generate(x, state);
    generate(l, state);
    generate(r, state);
    for (unsigned i = 0; i < count; ++i)
        jobs[i] = {count - 1 - i, (5*i + 3)%weight_count, (11*i + 1)%weight_count};

    Stream stream;
    Event begin, end;
    DeviceArray<MixHalfTile> dx(count), dl(weight_count), dr(weight_count),
        intermediate(count), fused_output(count), materialized_output(count);
    DeviceArray<TileMixJob> djobs(count);
    DeviceArray<matrix::TileMixCount> candidate(1), published(1);
    DeviceArray<uint32_t> publication_status(1);
    dx.upload(x.data());
    dl.upload(l.data());
    dr.upload(r.data());
    djobs.upload(jobs.data());
    const matrix::TileMixBanks banks{memory::as_const(dx.view(where)),
        memory::as_const(dl.view(where)), memory::as_const(dr.view(where))};
    const matrix::TileMixList list{memory::as_const(djobs.view(where))};
    check(matrix::validate_tile_mix_list(banks, {{jobs.data(), jobs.size(), {}}}));
    const matrix::TileMixCount active{count, 0, 0};
    candidate.upload(&active);
    const auto publish = [&] {
        check(matrix::publish_tile_mix_count(banks, list, candidate.data, published.view(where),
            publication_status.view(where), stream.value));
    };
    const auto check_publication = [&] {
        uint32_t published_status;
        publication_status.download(&published_status);
        if (published_status != uint32_t(matrix::TileWorklistStatus::valid))
            throw std::runtime_error("live tile mixer worklist publication failed");
    };
    publish();
    check(cudaStreamSynchronize(stream.value));
    check_publication();
    const auto fused = [&] {
        check(matrix::enqueue_tile_mix(banks, list, fused_output.view(where), stream.value));
    };
    const auto live = [&] {
        check(matrix::enqueue_tile_mix_live(banks, list, published.data,
            fused_output.view(where), stream.value));
    };
    const auto publish_and_launch = [&] {
        publish();
        live();
    };
    const auto materialized = [&] {
        const unsigned blocks = (count + warps_per_block - 1)/warps_per_block;
        constexpr unsigned threads = warp_size*warps_per_block;
        materialized_product<true><<<blocks, threads, 0, stream.value>>>(
            dx.data, dr.data, djobs.data, count, intermediate.data);
        check(cudaPeekAtLastError());
        materialized_product<false><<<blocks, threads, 0, stream.value>>>(
            dl.data, intermediate.data, djobs.data, count, materialized_output.data);
        check(cudaPeekAtLastError());
    };
    check(cudaMemsetAsync(fused_output.data, 0xff, count*sizeof(MixHalfTile), stream.value));
    check(cudaMemsetAsync(materialized_output.data, 0xff, count*sizeof(MixHalfTile), stream.value));
    for (unsigned i = 0; i < warmup; ++i) {
        fused();
        materialized();
    }
    check(cudaStreamSynchronize(stream.value));

    std::vector<MixHalfTile> actual(count), baseline(count);
    materialized_output.download(baseline.data());
    const auto check_against_materialized = [&] {
        fused_output.download(actual.data());
        for (unsigned i = 0; i < count; ++i) require_equal(actual[i], baseline[i]);
    };
    check_against_materialized();
    const unsigned reference_count = std::min(count, 32u);
    for (unsigned i = 0; i < reference_count; ++i) {
        const unsigned index = unsigned(size_t(i)*count/reference_count);
        const TileMixJob job = jobs[index];
        require_equal(actual[index], reference_product(l[job.l], reference_product(x[job.x], r[job.r])));
    }
    check(cudaMemsetAsync(fused_output.data, 0xff, count*sizeof(MixHalfTile), stream.value));
    for (unsigned i = 0; i < warmup; ++i) live();
    check(cudaStreamSynchronize(stream.value));
    check_against_materialized();

    std::vector<double> fused_samples(samples), materialized_samples(samples);
    for (unsigned i = 0; i < samples; ++i) {
        if (i%2 == 0) {
            fused_samples[i] = time_batch(fused, stream.value, begin, end, iterations);
            materialized_samples[i] = time_batch(materialized, stream.value, begin, end, iterations);
        } else {
            materialized_samples[i] = time_batch(materialized, stream.value, begin, end, iterations);
            fused_samples[i] = time_batch(fused, stream.value, begin, end, iterations);
        }
    }
    for (unsigned i = 0; i < warmup; ++i) publish_and_launch();
    check(cudaStreamSynchronize(stream.value));
    check_publication();
    std::vector<double> live_samples(samples), publish_samples(samples);
    for (unsigned i = 0; i < samples; ++i) {
        if (i%2 == 0)
            live_samples[i] = time_batch(live, stream.value, begin, end, iterations);
        check(cudaMemsetAsync(publication_status.data, 0xff, sizeof(uint32_t), stream.value));
        check(cudaMemsetAsync(fused_output.data, 0xff, count*sizeof(MixHalfTile), stream.value));
        publish_samples[i] = time_batch(publish_and_launch, stream.value, begin, end, iterations);
        check_publication();
        check_against_materialized();
        if (i%2 != 0)
            live_samples[i] = time_batch(live, stream.value, begin, end, iterations);
    }
    std::printf("{\n  \"device\": \"%s\",\n  \"device_uuid_hex\": \"", info.name);
    for (const char byte : info.uuid.bytes) std::printf("%02x", unsigned(static_cast<unsigned char>(byte)));
    std::printf("\",\n  \"sm\": 70,\n  \"cuda_runtime\": %d,\n"
        "  \"cuda_driver\": %d,\n  \"jobs\": %u,\n  \"weight_slots_per_bank\": %u,\n"
        "  \"warmup_per_path\": %u,\n  \"iterations_per_sample\": %u,\n"
        "  \"exact_path_agreement_tiles\": %u,\n  \"independent_reference_tiles\": %u,\n"
        "  \"intermediate_bytes_materialized\": %zu,\n"
        "  \"live_published_scope\": \"mixer launch using already-published metadata\",\n"
        "  \"live_publish_and_mix_scope\": \"validate and publish resident metadata, then launch mixer\",\n"
        "  \"excluded\": \"candidate generation, packing, upload, and result verification\",\n",
        runtime, driver, count, weight_count, warmup, iterations, count, reference_count,
        count*sizeof(MixHalfTile));
    print_samples("fused", fused_samples);
    std::printf(",\n");
    print_samples("materialized", materialized_samples);
    std::printf(",\n");
    print_samples("live_published", live_samples);
    std::printf(",\n");
    print_samples("live_publish_and_mix", publish_samples);
    std::printf("\n}\n");
    return 0;
}

} // namespace

int main(int argc, char** argv) try {
    if (argc > 5) throw std::runtime_error("usage: tile_mix_bench [jobs [iterations [samples [warmup]]]]");
    return run(argc > 1 ? parse(argv[1], 131072) : 8192,
        argc > 2 ? parse(argv[2], 1024) : 128,
        argc > 3 ? parse(argv[3], 31) : 11,
        argc > 4 ? parse(argv[4], 128) : 32);
} catch (const std::exception& error) {
    std::fprintf(stderr, "tile mixer benchmark: %s\n", error.what());
    return 1;
}

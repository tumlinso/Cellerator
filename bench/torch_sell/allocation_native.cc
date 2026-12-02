// Native allocation control for the late-growth SELL fixture.
#include <Cellerator/memory/striped/StripedBuffer.hh>
#include <Cellerator/ops/matrix/sparse/sliced_ell.cuh>

#include <cuda_profiler_api.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace mem = cellerator::memory;
namespace gpu = mem::cuda;
namespace sell = cellerator::tensor::base::device;
namespace sparse = cellerator::ops::matrix::sparse;
using Clock = std::chrono::steady_clock;

namespace {
constexpr unsigned outputs = 256, features = 8192, slice_rows = 16, max_rows = 5120;
constexpr unsigned count = 48, spike = 24, max_width = 176;
constexpr std::array packet_rows{2048u, 4096u, 1024u, 5120u};
constexpr std::array<size_t,4> packed_bytes{1975840, 3951648, 987936, 4939552};
constexpr size_t initial_bytes = 2*packed_bytes[0], final_bytes = 2*packed_bytes[3];
constexpr mem::placement device_placement{mem::domain::device, 0};
constexpr std::array arms{"native_fixed", "native_growing", "native_slots"};

void require(bool condition, const char *description) {
    if (!condition) throw std::runtime_error(description);
}
void require(mem::status status, const char *description) {
    require(status == mem::status::success, description);
}

// Same numerical fixture as variable_staging.cc. Map packed rows to their
// reverse logical order and pad each slice to its declared width.
unsigned width(unsigned physical) { return physical/slice_rows % 2 ? max_width : 144; }
unsigned entries(unsigned physical) { return width(physical) - (physical % 11)*2; }
unsigned column(unsigned logical, unsigned j, unsigned id) {
    return (logical*37 + id*131) % (features-(max_width-1)*13) + j*13;
}
float element(unsigned logical, unsigned j, unsigned id) { return float(int((logical + 5*j + 3*id) % 19)-9)/128; }
float weight(unsigned k, unsigned f) { return float(int((k*7 + f*11) % 17)-8)/32; }
float upstream(unsigned r, unsigned f) { return float(int((r*3 + f*7) % 13)-6)/32; }

struct Packet {
    sell::SlicedEllLayout layout;
    gpu::PinnedBuffer host;
    unsigned id;

    static sell::SlicedEllLayout prepare(unsigned rows) {
        unsigned nnz = 0;
        size_t slots = 0;
        for (unsigned r = 0; r < rows; ++r) {
            nnz += entries(r);
            slots += width(r);
        }
        sell::SlicedEllLayout layout;
        require(sell::SlicedEllLayout::prepare_typed<uint16_t,float>(
                    {rows,features,nnz,rows/slice_rows,slice_rows,slots}, &layout), "size packed SELL");
        return layout;
    }

    explicit Packet(unsigned id) : layout(prepare(packet_rows[id])), host(layout.bytes()+rows()*sizeof(uint32_t)), id(id) {
        require(host.bytes() == packed_bytes[id], "expected original padded packet size");
        std::memset(host.data(), 0, host.bytes());
        sell::SlicedEllArrays<uint16_t,float> arrays;
        require(layout.bind_arrays(host.data(),host.bytes(),&arrays), "bind host SELL");
        auto *map = reinterpret_cast<uint32_t *>(static_cast<unsigned char *>(host.data())+layout.bytes());
        unsigned slot = 0;
        for (unsigned r = 0; r < rows(); ++r) {
            const unsigned logical = map[r] = rows()-1-r;
            if (r%slice_rows == 0) {
                const unsigned slice = r/slice_rows;
                arrays.slice_row_offsets[slice] = r;
                arrays.slice_slot_offsets[slice] = slot;
                arrays.slice_widths[slice] = width(r);
            }
            for (unsigned j = 0; j < entries(r); ++j) {
                arrays.col_idx[slot+j] = column(logical,j,id);
                arrays.val[slot+j] = element(logical,j,id);
            }
            for (unsigned j = entries(r); j < width(r); ++j) arrays.col_idx[slot+j] = UINT16_MAX;
            slot += width(r);
        }
        arrays.slice_row_offsets[rows()/slice_rows] = rows();
        require(slot == layout.shape().slots, "packed SELL slot count");
    }

    unsigned rows() const { return layout.shape().rows; }
    sell::SlicedEllComputeView bind(const void *packed_device) const {
        sell::SlicedEllComputeView result;
        require(layout.bind_compute(packed_device,layout.bytes(),&result), "bind staged SELL");
        result.physical_to_logical = reinterpret_cast<const uint32_t *>(
            static_cast<const unsigned char *>(packed_device)+layout.bytes());
        return result;
    }
};

using Packets = std::array<Packet,4>;
const Packet &packet_at(const Packets &packets, unsigned i) {
    return packets[i < spike ? i%3 : i == spike ? 3 : (i-spike-1)%3];
}

struct Range {
    explicit Range(bool trace, const char *name) : active(trace) { if (active) nvtxRangePushA(name); }
    ~Range() { if (active) nvtxRangePop(); }
    bool active;
};

double us_since(Clock::time_point time) {
    return std::chrono::duration<double,std::micro>(Clock::now()-time).count();
}

struct Stats {
    size_t peak_bytes = 0, h2d_bytes = 0;
    unsigned allocations = 0, frees = 0;
    double allocation_us = 0, growth_allocation_us = 0, reader_drain_us = 0, free_us = 0;
    double wall_ms = 0, spike_handoff_us = 0;
};

struct Workspace {
    const Packets &packets;
    gpu::Stream copy, compute;
    gpu::DeviceBuffer w{size_t(features)*outputs*sizeof(float)};
    gpu::DeviceBuffer dy{size_t(max_rows)*outputs*sizeof(float)};
    gpu::DeviceBuffer y{dy.bytes()}, dw{w.bytes()};

    explicit Workspace(const Packets &packets) : packets(packets) {
        gpu::PinnedBuffer source(w.bytes());
        auto *values = static_cast<float *>(source.data());
        for (unsigned k = 0; k < features; ++k)
            for (unsigned f = 0; f < outputs; ++f) values[k*outputs+f] = weight(k,f);
        w.upload_async(source.data(),w.bytes(),copy);
        copy.synchronize();
        for (unsigned r = 0; r < max_rows; ++r)
            for (unsigned f = 0; f < outputs; ++f) values[r*outputs+f] = upstream(r,f);
        dy.upload_async(source.data(),dy.bytes(),copy);
        copy.synchronize();
    }

    void multiply(const Packet &packet, const void *device, void *forward, void *gradient) {
        const auto matrix = packet.bind(device);
        const mem::const_matrix_view<void> rhs{w.data(),features,outputs,outputs,device_placement};
        const mem::const_matrix_view<void> g{dy.data(),packet.rows(),outputs,outputs,device_placement};
        const mem::matrix_view<void> out{forward,packet.rows(),outputs,outputs,device_placement};
        const mem::matrix_view<void> grad{gradient,features,outputs,outputs,device_placement};
        gpu::check(sparse::sliced_ell_mm(matrix,rhs,out,sparse::SlicedEllScalar::f32,compute.get()), "SELL forward");
        gpu::check(sparse::sliced_ell_mm_transpose(matrix,g,grad,sparse::SlicedEllScalar::f32,
                                                   nullptr,0,compute.get()), "SELL weight gradient");
    }
};

// Capture four results without perturbing the copy dependencies. The copies
// to the CPU happen after the validation pass has drained.
struct Verification {
    static constexpr std::array indices{0u, spike-1, spike, spike+1};
    static constexpr size_t forward_items = size_t(max_rows)*outputs;
    static constexpr size_t gradient_items = size_t(features)*outputs;
    gpu::DeviceBuffer forward{indices.size()*forward_items*sizeof(float)};
    gpu::DeviceBuffer gradient{indices.size()*gradient_items*sizeof(float)};

    void verify(const Packets &packets) {
        std::vector<float> y(indices.size()*forward_items), dw(indices.size()*gradient_items);
        gpu::check(cudaMemcpy(y.data(),forward.data(),forward.bytes(),cudaMemcpyDeviceToHost), "copy validation forward");
        gpu::check(cudaMemcpy(dw.data(),gradient.data(),gradient.bytes(),cudaMemcpyDeviceToHost), "copy validation gradient");
        std::vector<double> expected(features);
        for (unsigned sample = 0; sample < indices.size(); ++sample) {
            const auto &packet = packet_at(packets,indices[sample]);
            for (const unsigned f : {0u,outputs/2,outputs-1}) {
                std::fill(expected.begin(),expected.end(),0.0);
                for (unsigned r = 0; r < packet.rows(); ++r) {
                    double sum = 0;
                    for (unsigned j = 0; j < entries(packet.rows()-1-r); ++j) {
                        const unsigned k = column(r,j,packet.id);
                        const double value = element(r,j,packet.id);
                        sum += value*weight(k,f);
                        expected[k] += value*upstream(r,f);
                    }
                    require(std::abs(y[sample*forward_items+r*outputs+f]-sum) <= 1e-5,
                            "validation forward differs from sparse CPU sum");
                }
                for (unsigned k = 0; k < features; ++k)
                    require(std::abs(dw[sample*gradient_items+k*outputs+f]-expected[k]) <= 1e-5,
                            "validation gradient differs from sparse CPU sum");
            }
        }
    }
};

struct Trial {
    Workspace &work;
    unsigned arm;
    bool trace;
    std::array<size_t,2> slots{};
    std::unique_ptr<mem::StripedBuffer> arena;
    std::vector<gpu::Event> ready, complete;
    gpu::Event spike_start{0,true}, previous_end{0,true};

    Trial(Workspace &workspace, unsigned arm, bool trace) : work(workspace), arm(arm), trace(trace) {
        ready.reserve(count);
        complete.reserve(count);
        for (unsigned i = 0; i < count; ++i) {
            ready.emplace_back();
            complete.emplace_back();
        }
        for (unsigned i = 0; i < count; ++i)
            slots[i%2] = std::max(slots[i%2],packet_at(work.packets,i).host.bytes());
    }

    size_t offset(unsigned i) const { return arm == 2 && i%2 ? slots[0] : 0; }

    void allocate(size_t bytes, unsigned packet, Stats &stats) {
        const auto start = Clock::now();
        char label[80];
        std::snprintf(label,sizeof(label),"allocation/input_alloc/%u",packet);
        const Range range(trace,label);
        arena = std::make_unique<mem::StripedBuffer>(bytes);
        const auto duration = us_since(start);
        stats.allocation_us += duration;
        if (packet) stats.growth_allocation_us += duration;
        stats.peak_bytes = std::max(stats.peak_bytes,bytes);
        ++stats.allocations;
    }

    void grow(unsigned i, size_t required, Stats &stats) {
        char label[80];
        {
            std::snprintf(label,sizeof(label),"allocation/reader_drain/%u",i);
            const Range range(trace,label);
            const auto start = Clock::now();
            complete[i-1].synchronize();
            stats.reader_drain_us += us_since(start);
        }
        {
            std::snprintf(label,sizeof(label),"allocation/input_free/%u",i);
            const Range range(trace,label);
            const auto start = Clock::now();
            arena.reset();
            stats.free_us += us_since(start);
            ++stats.frees;
        }
        allocate(2*required,i,stats);
    }

    void upload(unsigned i, Stats &stats) {
        const auto &packet = packet_at(work.packets,i);
        arena->upload_async(packet.host.data(),packet.host.bytes(),work.copy,offset(i));
        ready[i].record(work.copy);
        stats.h2d_bytes += packet.host.bytes();
    }

    Stats run(const char *phase, Verification *validation = nullptr) {
        char label[96];
        std::snprintf(label,sizeof(label),"allocation/%s/late/%s",arms[arm],phase);
        const Range range(trace,label);
        Stats stats;
        const auto start = Clock::now();
        if (!arena) allocate(arm == 0 ? final_bytes : arm == 1 ? initial_bytes : slots[0]+slots[1],0,stats);
        stats.peak_bytes = arena->bytes();
        if (arm == 2) upload(0,stats);
        for (unsigned i = 0; i < count; ++i) {
            const auto &packet = packet_at(work.packets,i);
            if (arm != 2) {
                if (packet.host.bytes() > arena->bytes()) grow(i,packet.host.bytes(),stats);
                if (i) work.copy.wait(complete[i-1]);
                upload(i,stats);
            }
            work.compute.wait(ready[i]);
            if (i == spike) spike_start.record(work.compute);
            void *y = work.y.data(), *dw = work.dw.data();
            if (validation) {
                for (unsigned j = 0; j < Verification::indices.size(); ++j) {
                    if (i != Verification::indices[j]) continue;
                    y = static_cast<float *>(validation->forward.data())+j*Verification::forward_items;
                    dw = static_cast<float *>(validation->gradient.data())+j*Verification::gradient_items;
                }
            }
            work.multiply(packet,static_cast<unsigned char *>(arena->view().data)+offset(i),y,dw);
            if (i == spike-1) previous_end.record(work.compute);
            complete[i].record(work.compute);
            if (arm == 2 && i+1 < count) {
                if (i) work.copy.wait(complete[i-1]);
                upload(i+1,stats);
            }
        }
        work.compute.synchronize();
        stats.wall_ms = us_since(start)/1000;
        stats.spike_handoff_us = previous_end.elapsed_ms(spike_start)*1000;
        return stats;
    }
};

void print(const Stats &s, unsigned arm, unsigned repeat, const char *phase) {
    std::printf("{\"kind\":\"sample\",\"arm\":\"%s\",\"fixture\":\"late\",\"phase\":\"%s\",\"repeat\":%u,"
                "\"packets\":%u,\"wall_ms\":%.5f,\"spike_handoff_us\":%.3f,\"allocations\":%u,\"frees\":%u,"
                "\"allocation_us\":%.3f,\"growth_allocation_us\":%.3f,\"reader_drain_us\":%.3f,\"free_us\":%.3f,"
                "\"peak_input_bytes\":%zu,\"h2d_bytes\":%zu}\n",
                arms[arm],phase,repeat,count,s.wall_ms,s.spike_handoff_us,s.allocations,s.frees,s.allocation_us,
                s.growth_allocation_us,s.reader_drain_us,s.free_us,s.peak_bytes,s.h2d_bytes);
    std::fflush(stdout);
}

void verify_device() {
    cudaDeviceProp device{};
    gpu::check(cudaGetDeviceProperties(&device,0), "selected CUDA device");
    char uuid[41] = "GPU-";
    unsigned cursor = 4;
    for (unsigned i = 0; i < sizeof(device.uuid.bytes); ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) uuid[cursor++] = '-';
        std::snprintf(uuid+cursor,sizeof(uuid)-cursor,"%02x",static_cast<unsigned char>(device.uuid.bytes[i]));
        cursor += 2;
    }
    const char *expected = std::getenv("CELLERATOR_BENCH_GPU_UUID");
    require(expected && std::string_view(uuid) == expected, "visible GPU differs from the benchmark selection");
    std::printf("{\"kind\":\"fixture\",\"gpu_uuid\":\"%s\",\"count\":%u,\"outputs\":%u,"
                "\"initial_bytes\":%zu,\"final_bytes\":%zu,\"spike\":%u,\"packet_bytes\":[%zu,%zu,%zu,%zu]}\n",
                uuid,count,outputs,initial_bytes,final_bytes,spike,packed_bytes[0],packed_bytes[1],packed_bytes[2],packed_bytes[3]);
}

} // namespace

int main(int argc, char **argv) try {
    require(argc == 2 || argc == 3, "usage: allocation_native <repeats> [trace]");
    const unsigned repeats = std::atoi(argv[1]);
    const bool trace = argc == 3 && std::string_view(argv[2]) == "trace";
    require(repeats > 0 && repeats <= 18 && (argc == 2 || (trace && repeats == 1)), "argument range");
    verify_device();
    const Packets packets{Packet(0),Packet(1),Packet(2),Packet(3)};
    Workspace work(packets);
    size_t expected_bytes = 0;
    for (unsigned i = 0; i < count; ++i) expected_bytes += packet_at(packets,i).host.bytes();
    for (unsigned arm = 0; arm < arms.size(); ++arm) {
        Verification validation;
        Trial trial(work,arm,false);
        trial.run("validation",&validation);
        validation.verify(packets);
    }
    std::puts("{\"kind\":\"check\",\"validated_packets_per_arm\":4,\"sampled_outputs\":3}");
    if (trace) gpu::check(cudaProfilerStart(), "start trace");
    for (unsigned repeat = 0; repeat < repeats; ++repeat) {
        for (unsigned position = 0; position < arms.size(); ++position) {
            const unsigned arm = (repeat+position)%arms.size();
            Trial trial(work,arm,trace);
            const auto cold = trial.run("cold");
            const auto warm = trial.run("warm");
            require(cold.allocations == (arm == 1 ? 2 : 1) && cold.frees == (arm == 1 ? 1 : 0) &&
                    warm.allocations == 0 && warm.frees == 0, "unexpected arena allocation count");
            require(cold.h2d_bytes == expected_bytes && warm.h2d_bytes == expected_bytes &&
                    cold.peak_bytes == warm.peak_bytes && cold.peak_bytes <= final_bytes,
                    "timed passes must transfer identical bytes within capacity");
            print(cold,arm,repeat,"cold");
            print(warm,arm,repeat,"warm");
        }
    }
    if (trace) gpu::check(cudaProfilerStop(), "stop trace");
} catch (const std::exception &error) {
    std::fprintf(stderr,"native SELL allocation: %s\n",error.what());
    return 1;
}

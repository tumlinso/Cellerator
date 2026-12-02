// A fixed-trace experiment. The scheduling policies here are benchmark fixtures.
#include <Cellerator/execution/streaming/cuda_staging.cuh>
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
#include <stdexcept>
#include <string_view>
#include <vector>

namespace mem = cellerator::memory;
namespace gpu = mem::cuda;
namespace sell = cellerator::tensor::base::device;
namespace sparse = cellerator::ops::matrix::sparse;
using namespace cellerator::execution::streaming;
using Clock = std::chrono::steady_clock;

namespace {

constexpr size_t arena_bytes = 8u << 20;
constexpr unsigned features = 8192, slice_rows = 16;
constexpr size_t alignment = sell::SlicedEllLayout::alignment;
constexpr unsigned max_rows = 5120;
constexpr unsigned seed_rows[] = {2048, 4096, 1024, 5120};
constexpr mem::placement device_placement{mem::domain::device, 0};
constexpr std::array arms{"cuda_staging", "one_successor", "lookahead"};

void require(bool condition, const char *description) {
    if (!condition) throw std::runtime_error(description);
}
void require(mem::status status, const char *description) {
    require(status == mem::status::success, description);
}

constexpr unsigned max_width = 176;
unsigned width(unsigned slice) { return slice % 2 ? max_width : 144; }
unsigned entries(unsigned physical) { return width(physical/slice_rows) - (physical % 11)*2; }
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
            slots += width(r/slice_rows);
        }
        sell::SlicedEllLayout layout;
        require(layout.prepare_typed<uint16_t, float>({rows, features, nnz, rows/slice_rows, slice_rows, slots},
                                                     &layout), "size packed SELL");
        return layout;
    }

    explicit Packet(unsigned id) : layout(prepare(seed_rows[id % 4])), host(layout.bytes() + rows()*sizeof(uint32_t)), id(id) {
        std::memset(host.data(), 0, host.bytes());
        sell::SlicedEllArrays<uint16_t, float> arrays;
        require(layout.bind_arrays(host.data(), host.bytes(), &arrays), "bind host SELL");
        auto *map = reinterpret_cast<uint32_t *>(static_cast<unsigned char *>(host.data()) + layout.bytes());
        unsigned slot = 0;
        for (unsigned slice = 0; slice < rows()/slice_rows; ++slice) {
            arrays.slice_row_offsets[slice] = slice*slice_rows;
            arrays.slice_slot_offsets[slice] = slot;
            const unsigned stride = arrays.slice_widths[slice] = width(slice);
            for (unsigned r = slice*slice_rows; r < (slice+1)*slice_rows; ++r) {
                const unsigned logical = map[r] = rows()-1-r;
                const unsigned valid = entries(r);
                for (unsigned j = 0; j < valid; ++j) {
                    arrays.col_idx[slot+j] = column(logical, j, id);
                    arrays.val[slot+j] = element(logical, j, id);
                }
                for (unsigned j = valid; j < stride; ++j) arrays.col_idx[slot+j] = UINT16_MAX;
                slot += stride;
            }
        }
        arrays.slice_row_offsets[rows()/slice_rows] = rows();
        require(slot == layout.shape().slots && host.bytes()%alignment == 0, "packed SELL extent");
    }

    unsigned rows() const { return layout.shape().rows; }
    sell::SlicedEllComputeView bind(const void *packed_device) const {
        sell::SlicedEllComputeView result;
        require(layout.bind_compute(packed_device, layout.bytes(), &result), "bind staged SELL");
        result.physical_to_logical = reinterpret_cast<const uint32_t *>(
            static_cast<const unsigned char *>(packed_device) + layout.bytes());
        return result;
    }
};

struct Segment {
    size_t packet, offset, bytes;
};

struct Schedule {
    std::vector<size_t> positions;
    // Epoch 0 precedes compute. Epoch i+1 follows the final reader of packet i.
    std::vector<std::vector<Segment>> epochs;
};

using Packets = std::array<Packet, 8>;
const Packet &packet_at(const Packets &packets, size_t i) { return packets[i%packets.size()]; }

Schedule make_schedule(const Packets &packets, size_t count, bool lookahead) {
    Schedule plan{std::vector<size_t>(count), std::vector<std::vector<Segment>>(count)};
    for (size_t i = 0; i < count; ++i) {
        const size_t size = packet_at(packets,i).host.bytes();
        if (!lookahead) {
            plan.positions[i] = i%2 ? arena_bytes-size : 0;
            plan.epochs[i ? i-1 : 0].push_back({i, 0, size});
            continue;
        }
        const size_t group = i/4, first = group*4, phase = i%4;
        const size_t free_beside_group = arena_bytes - packet_at(packets,first+1).host.bytes()
                                                    - packet_at(packets,first+2).host.bytes();
        const size_t low = phase == 1 ? free_beside_group : phase == 2 ? arena_bytes-size : 0;
        plan.positions[i] = group%2 ? arena_bytes-low-size : low;
        if (phase == 3) {
            require(free_beside_group < size, "fixture should split D beside B and C");
            const size_t deferred = size-free_beside_group;
            const size_t early_offset = group%2 ? deferred : 0;
            const size_t tail_offset = group%2 ? 0 : free_beside_group;
            plan.epochs[first+1].push_back({i, early_offset, free_beside_group});
            plan.epochs[first+2].push_back({i, tail_offset, deferred});
        } else {
            // Mirror each group. Its A fits beside the preceding D, and may
            // start copying after the preceding C's last reader.
            const size_t epoch = phase == 0 && first ? first-1 : first;
            plan.epochs[epoch].push_back({i, 0, size});
        }
    }
    // Check span coverage, complete-before-read, and every prior lifetime.
    std::vector<std::vector<Segment>> coverage(count);
    for (size_t epoch = 0; epoch < count; ++epoch) {
        for (const auto seg : plan.epochs[epoch]) {
            const size_t size = packet_at(packets,seg.packet).host.bytes();
            const size_t position = plan.positions[seg.packet];
            require(epoch <= seg.packet && position%alignment == 0 && position+size <= arena_bytes &&
                    seg.bytes && seg.offset+seg.bytes <= size, "invalid scheduled segment");
            for (size_t other = epoch; other < seg.packet; ++other) {
                const auto lo = plan.positions[other], hi = lo + packet_at(packets,other).host.bytes();
                require(position+seg.offset >= hi || position+seg.offset+seg.bytes <= lo,
                        "segment would overwrite a prior unread packet");
            }
            coverage[seg.packet].push_back(seg);
        }
    }
    for (size_t i = 0; i < count; ++i) {
        std::sort(coverage[i].begin(), coverage[i].end(),
                  [](const auto x, const auto y) { return x.offset < y.offset; });
        size_t offset = 0;
        for (const auto segment : coverage[i]) {
            require(segment.offset == offset, "missing or repeated packet bytes");
            offset += segment.bytes;
        }
        require(offset == packet_at(packets,i).host.bytes(), "incomplete scheduled packet");
    }
    return plan;
}

std::vector<gpu::Event> events(size_t count, bool timed) {
    std::vector<gpu::Event> result;
    result.reserve(count);
    for (size_t i = 0; i < count; ++i) result.emplace_back(0, timed);
    return result;
}

struct ResultBuffers {
    gpu::DeviceBuffer forward, gradient;
    unsigned width;
    ResultBuffers(unsigned width, size_t count = 1)
        : forward(count*max_rows*width*sizeof(float)), gradient(count*features*width*sizeof(float)), width(width) {}
    void *y(size_t i) { return static_cast<float *>(forward.data())+i*max_rows*width; }
    void *dw(size_t i) { return static_cast<float *>(gradient.data())+i*features*width; }
};

struct Benchmark {
    const Packets &packets;
    unsigned outputs;
    mem::StripedBuffer arena{arena_bytes};
    gpu::Stream copy, compute;
    ResultBuffers result;
    gpu::DeviceBuffer weights, dy;

    Benchmark(const Packets &packets, unsigned outputs)
        : packets(packets), outputs(outputs), result(outputs),
          weights(size_t(features)*outputs*sizeof(float)), dy(size_t(max_rows)*outputs*sizeof(float)) {
        gpu::PinnedBuffer host(std::max(weights.bytes(),dy.bytes()));
        auto *values = static_cast<float *>(host.data());
        for (unsigned r = 0; r < features; ++r)
            for (unsigned c = 0; c < outputs; ++c) values[r*outputs+c] = weight(r,c);
        weights.upload_async(values, weights.bytes(), copy);
        copy.synchronize();
        for (unsigned r = 0; r < max_rows; ++r)
            for (unsigned c = 0; c < outputs; ++c) values[r*outputs+c] = upstream(r,c);
        dy.upload_async(values, dy.bytes(), copy);
        copy.synchronize();
    }

    void multiply(const Packet &packet, const void *at, ResultBuffers &out, size_t index) {
        const auto matrix = packet.bind(at);
        const mem::const_matrix_view<void> rhs{weights.data(), features, outputs, outputs, device_placement};
        const mem::const_matrix_view<void> upstream_view{dy.data(), packet.rows(), outputs, outputs, device_placement};
        const mem::matrix_view<void> y{out.y(index), packet.rows(), outputs, outputs, device_placement};
        const mem::matrix_view<void> dw{out.dw(index), features, outputs, outputs, device_placement};
        gpu::check(sparse::sliced_ell_mm(matrix, rhs, y, sparse::SlicedEllScalar::f32, compute.get()), "SELL forward");
        gpu::check(sparse::sliced_ell_mm_transpose(matrix, upstream_view, dw, sparse::SlicedEllScalar::f32,
                                                   nullptr, 0, compute.get()), "SELL weight gradient");
    }

    struct Times { double wall_ms, wall_steady_ms, gpu_ms, fill_ms, gap_ms, compute_ms; };

    Times run(size_t count, const Schedule *schedule, ResultBuffers *validation = nullptr) {
        const auto base = static_cast<unsigned char *>(arena.view().data);
        gpu::Event origin(0,true);
        auto start = events(count,true), end = events(count,true), ready = events(schedule ? count : 0,false);
        std::vector<size_t> submitted(schedule ? count : 0);
        gpu::Event current_ready[2], last[2];
        const StageEvents slots[]{{&current_ready[0],&last[0]},{&current_ready[1],&last[1]}};
        CudaStaging staging;
        if (!schedule) require(staging.prepare(arena,copy,slots,alignment), "prepare CudaStaging");

        const auto submit_epoch = [&](size_t i) {
            const auto &segments = schedule->epochs[i];
            if (i && !segments.empty()) copy.wait(end[i-1]);
            for (const auto seg : segments) {
                const auto &pkt = packet_at(packets,seg.packet);
                arena.upload_async(static_cast<const unsigned char *>(pkt.host.data())+seg.offset,
                                   seg.bytes, copy, schedule->positions[seg.packet]+seg.offset);
                submitted[seg.packet] += seg.bytes;
                if (submitted[seg.packet] == pkt.host.bytes()) ready[seg.packet].record(copy);
            }
        };
        const auto stage = [&](size_t i, DeviceTicket *ticket) {
            const auto &p = packet_at(packets,i);
            require(staging.stage(PreparedHostPacket{p.host.data(),p.host.bytes()},ticket), "stage prepared packet");
        };
        const auto host_start = Clock::now();
        DeviceTicket ticket;
        origin.record(copy);
        if (schedule) submit_epoch(0);
        else stage(0,&ticket);

        for (size_t i = 0; i < count; ++i) {
            const void *pointer = nullptr;
            if (schedule) {
                require(submitted[i] == packet_at(packets,i).host.bytes(), "compute before packet ready was queued");
                compute.wait(ready[i]);
                pointer = base+schedule->positions[i];
            } else {
                const auto report = staging.poll_prepared(ticket);
                require(report.state == FetchState::ready, "expected a submitted ready event");
                require(staging.wait_reader(ticket,compute), "order CudaStaging reader");
                pointer = report.batch.bytes.data;
            }
            start[i].record(compute);
            multiply(packet_at(packets,i), pointer, validation ? *validation : result, validation ? i : 0);
            end[i].record(compute);
            if (schedule) {
                if (i+1 < count) submit_epoch(i+1);
            } else {
                require(staging.note_reader(ticket,compute), "record last CudaStaging reader");
                DeviceTicket next;
                if (i+1 < count) {
                    // Enqueue current compute before waiting for a retired slot.
                    require(staging.reclaim(), "reclaim previous CudaStaging slot");
                    stage(i+1,&next);
                }
                require(staging.release(ticket,nullptr), "retire CudaStaging packet");
                ticket = next;
            }
        }
        if (!schedule) require(staging.drain(), "drain CudaStaging");
        compute.synchronize();
        const double wall = std::chrono::duration<double,std::milli>(Clock::now()-host_start).count();
        const double gpu = origin.elapsed_ms(end.back()), fill = origin.elapsed_ms(start[0]);
        double gaps = 0, busy = 0;
        for (size_t i = 0; i < count; ++i) {
            busy += start[i].elapsed_ms(end[i]);
            if (i) gaps += end[i-1].elapsed_ms(start[i]);
        }
        return {wall, wall-fill, gpu, fill, gaps, busy};
    }

    void verify(const Schedule *schedule, size_t count) {
        ResultBuffers reference(outputs,count);
        run(count,schedule,&reference);
        gpu::PinnedBuffer host((max_rows+features)*size_t(outputs)*sizeof(float));
        auto *y = static_cast<float *>(host.data());
        auto *dw = y+max_rows*outputs;
        std::vector<double> expected(features);
        const unsigned sampled_cols[]{0, outputs/2, outputs-1};
        for (size_t i = 0; i < count; ++i) {
            const auto &packet = packet_at(packets,i);
            gpu::check(cudaMemcpyAsync(y,reference.y(i),size_t(packet.rows())*outputs*sizeof(float),
                                       cudaMemcpyDeviceToHost,compute.get()), "copy validation forward");
            gpu::check(cudaMemcpyAsync(dw,reference.dw(i),size_t(features)*outputs*sizeof(float),
                                       cudaMemcpyDeviceToHost,compute.get()), "copy validation gradient");
            compute.synchronize();
            for (const unsigned f : sampled_cols) {
                std::fill(expected.begin(),expected.end(),0.0);
                for (unsigned r = 0; r < packet.rows(); ++r) {
                    // Independent sparse sums over logical rows, ignoring the prepared layout.
                    double sum = 0;
                    for (unsigned j = 0; j < entries(packet.rows()-1-r); ++j) {
                        const unsigned k = column(r,j,packet.id);
                        const double v = element(r,j,packet.id);
                        sum += v*weight(k,f);
                        expected[k] += v*upstream(r,f);
                    }
                    require(std::abs(y[r*outputs+f]-sum) <= 1e-5, "forward disagrees with logical CPU sums");
                }
                for (unsigned k = 0; k < features; ++k)
                    require(std::abs(dw[k*outputs+f]-expected[k]) <= 1e-5, "gradient disagrees with logical CPU sums");
            }
        }
    }
};

void print_fixture(const Packets &packets, unsigned count, int driver, const char *uuid) {
    size_t pinned = 0;
    for (const auto &packet : packets) pinned += packet.host.bytes();
    std::printf("{\"kind\":\"fixture\",\"count\":%u,\"arena_bytes\":%zu,\"pinned_bytes\":%zu,\"driver\":%d,"
                "\"gpu_uuid\":\"%s\",\"packets\":[", count, arena_bytes, pinned, driver, uuid);
    for (size_t i = 0; i < packets.size(); ++i) {
        const auto &p = packets[i];
        std::printf("%s{\"rows\":%u,\"slots\":%zu,\"nnz\":%u,\"bytes\":%zu}", i ? "," : "",
                    p.rows(), p.layout.shape().slots, p.layout.shape().nnz, p.host.bytes());
    }
    std::puts("]}");
}

void run_width(const Packets &packets, unsigned size, unsigned count, unsigned repeats, bool trace) {
    Benchmark benchmark(packets,size);
    constexpr size_t validation_count = 12;
    const Schedule validation_pair = make_schedule(packets,validation_count,false);
    const Schedule validation_look = make_schedule(packets,validation_count,true);
    benchmark.verify(nullptr,validation_count);
    benchmark.verify(&validation_pair,validation_count);
    benchmark.verify(&validation_look,validation_count);
    const auto plan_start = Clock::now();
    const Schedule pair = make_schedule(packets,count,false), look = make_schedule(packets,count,true);
    const double preparation_ms = std::chrono::duration<double,std::milli>(Clock::now()-plan_start).count();
    std::printf("{\"kind\":\"check\",\"outputs\":%u,\"verified_per_arm\":%zu,\"plan_construction_ms\":%.5f}\n",
                size, validation_count, preparation_ms);
    const Schedule *plans[] = {nullptr, &pair, &look};
    for (const auto *plan : plans) benchmark.run(count,plan);
    if (trace) gpu::check(cudaProfilerStart(), "start trace");
    for (unsigned r = 0; r < repeats; ++r) {
        for (unsigned j = 0; j < arms.size(); ++j) {
            const unsigned id = (j+r)%arms.size();
            char label[80];
            std::snprintf(label,sizeof(label),"variable-sell/%s/%u",arms[id],size);
            if (trace) nvtxRangePushA(label);
            const auto run = benchmark.run(count,plans[id]);
            if (trace) nvtxRangePop();
            std::printf("{\"kind\":\"sample\",\"arm\":\"%s\",\"outputs\":%u,\"repeat\":%u,\"packets\":%u,"
                        "\"wall_ms\":%.5f,\"wall_minus_fill_ms\":%.5f,\"gpu_ms\":%.5f,\"fill_ms\":%.5f,"
                        "\"inter_packet_ms\":%.5f,\"gpu_compute_ms\":%.5f}\n",
                        arms[id],size,r,count,run.wall_ms,run.wall_steady_ms,run.gpu_ms,run.fill_ms,run.gap_ms,run.compute_ms);
            std::fflush(stdout);
        }
    }
    if (trace) gpu::check(cudaProfilerStop(), "stop trace");
}

} // namespace

int main(int argc, char **argv) try {
    require(argc == 4 || argc == 5, "usage: variable_staging <outputs> <packet-count> <repeats> [trace]");
    const unsigned outputs = std::atoi(argv[1]), count = std::atoi(argv[2]), repeats = std::atoi(argv[3]);
    const bool trace = argc == 5 && std::string_view(argv[4]) == "trace";
    require(outputs >= 3 && outputs <= 512 && count >= 12 && count <= 96 && repeats >= 1 && repeats <= 18 &&
            (argc == 4 || (trace && repeats == 1)), "argument range");
    int driver = 0;
    gpu::check(cudaDriverGetVersion(&driver), "driver version");
    cudaDeviceProp device{};
    gpu::check(cudaGetDeviceProperties(&device, 0), "selected device");
    char uuid[41] = "GPU-";
    unsigned cursor = 4;
    for (unsigned i = 0; i < sizeof(device.uuid.bytes); ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) uuid[cursor++] = '-';
        std::snprintf(uuid+cursor, sizeof(uuid)-cursor, "%02x", static_cast<unsigned char>(device.uuid.bytes[i]));
        cursor += 2;
    }
    const char *expected = std::getenv("CELLERATOR_BENCH_GPU_UUID");
    require(expected && std::string_view(uuid) == expected, "visible GPU differs from the benchmark selection");
    const auto prep = Clock::now();
    const Packets packets{Packet(0), Packet(1), Packet(2), Packet(3), Packet(4), Packet(5), Packet(6), Packet(7)};
    print_fixture(packets,count,driver,uuid);
    std::printf("{\"kind\":\"preparation\",\"pinned_pack_ms\":%.5f}\n",
                std::chrono::duration<double,std::milli>(Clock::now()-prep).count());
    run_width(packets,outputs,count,repeats,trace);
} catch (const std::exception &error) {
    std::fprintf(stderr,"variable SELL staging: %s\n",error.what());
    return 1;
}

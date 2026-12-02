#include <Cellerator/memory/cuda/resources.hh>
#include <Cellerator/ops/matrix/sparse/sliced_ell.cuh>
#include <Cellerator/tensor/torch_sell.hh>

#include <ATen/ops/empty.h>
#include <ATen/ops/full.h>
#include <cuda_fp16.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {

namespace memory = cellerator::memory;
namespace cuda = memory::cuda;
namespace tensor = cellerator::tensor;
namespace sell = cellerator::tensor::base::device;
namespace sparse = cellerator::ops::matrix::sparse;

constexpr unsigned rows = 1024, features = 4096, width = 64, outputs = 32;
constexpr unsigned slice_rows = 16, slices = rows / slice_rows;

template<class Multiply>
void measure_route(const char* dtype, const char* route, int warmup, int launches, int repeats,
                   const cuda::Stream &stream, Multiply mm) {
    for (int i = 0; i < warmup; ++i) mm();
    stream.synchronize();
    cuda::Event begin(0, true), end(0, true);
    for (int repeat = 0; repeat < repeats; ++repeat) {
        begin.record(stream);
        const auto host_start = std::chrono::steady_clock::now();
        for (int i = 0; i < launches; ++i) mm();
        const auto host_end = std::chrono::steady_clock::now();
        end.record(stream);
        end.synchronize();
        const auto host_us = std::chrono::duration<double, std::micro>(host_end - host_start).count();
        std::printf("{\"dtype\":\"%s\",\"route\":\"%s\",\"host_us\":%.6f,\"stream_us\":%.6f}\n",
            dtype, route, host_us / launches, 1000.0 * begin.elapsed_ms(end) / launches);
    }
}

template<class Value>
void measure(sparse::SlicedEllScalar scalar, at::ScalarType torch_dtype, const char* dtype,
             int warmup, int launches, int repeats) {
    const sell::SlicedEllShape shape{rows, features, rows * width, slices, slice_rows, rows * width};
    sell::SlicedEllLayout layout;
    if (layout.prepare_typed<uint16_t, Value>(shape, &layout) != memory::status::success) std::exit(2);
    cuda::PinnedBuffer packet(layout.bytes());
    sell::SlicedEllArrays<uint16_t, Value> arrays{};
    if (layout.bind_arrays(packet.data(), packet.bytes(), &arrays) != memory::status::success) std::exit(2);
    for (unsigned slice = 0; slice < slices; ++slice) {
        arrays.slice_row_offsets[slice] = slice * slice_rows;
        arrays.slice_widths[slice] = width;
        arrays.slice_slot_offsets[slice] = slice * slice_rows * width;
    }
    arrays.slice_row_offsets[slices] = rows;
    for (unsigned row = 0; row < rows; ++row) {
        for (unsigned entry = 0; entry < width; ++entry) {
            const unsigned slot = row * width + entry;
            arrays.col_idx[slot] = (row * 37) % (features - width * 13 + 1) + entry * 13;
            arrays.val[slot] = Value(float(int((row + entry) % 17) - 8) * (1.0f / 128));
        }
    }
    cuda::DeviceBuffer resident(packet.bytes());
    cuda::DeviceBuffer rhs(features * outputs * sizeof(Value));
    cuda::DeviceBuffer result(rows * outputs * sizeof(Value));
    cuda::PinnedBuffer host_rhs(rhs.bytes());
    for (unsigned i = 0; i < features * outputs; ++i)
        static_cast<Value*>(host_rhs.data())[i] = Value(0.125f);
    cuda::Stream stream;
    resident.upload_async(packet.data(), packet.bytes(), stream);
    rhs.upload_async(host_rhs.data(), host_rhs.bytes(), stream);
    sell::SlicedEllComputeView matrix{};
    if (layout.bind_compute(resident.data(), resident.bytes(), &matrix) != memory::status::success) std::exit(2);
    const memory::placement location{memory::domain::device, 0};
    const memory::const_matrix_view<void> rhs_view{rhs.data(), features, outputs, outputs, location};
    const memory::matrix_view<void> output_view{result.data(), rows, outputs, outputs, location};
    const auto mm = [&] {
        cuda::check(sparse::sliced_ell_mm(matrix, rhs_view, output_view, scalar, stream.get()), "direct SELL mm");
    };
    measure_route(dtype, "native_preallocated", warmup, launches, repeats, stream, mm);

    auto host = at::empty({int64_t(packet.bytes())}, at::TensorOptions().dtype(at::kByte));
    __builtin_memcpy(host.mutable_data_ptr(), packet.data(), packet.bytes());
    const auto prepared = tensor::prepare_sell(host, shape, torch_dtype, at::kUInt16);
    const at::Device device(at::kCUDA, 0);
    const auto torch_matrix = tensor::sparse_sell_tensor(prepared, device);
    const auto torch_rhs = at::full({features, outputs}, 0.125, at::TensorOptions().dtype(torch_dtype).device(device));
    const auto torch_stream = cuda::Stream::borrow(c10::cuda::getCurrentCUDAStream(0).stream(), 0);
    const auto torch_mm = [&] { (void)torch_matrix.mm(torch_rhs); };
    measure_route(dtype, "cpp_allocating", warmup, launches, repeats, torch_stream, torch_mm);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    const int warmup = std::atoi(argv[1]);
    const int launches = std::atoi(argv[2]);
    const int repeats = std::atoi(argv[3]);
    if (warmup < 1 || launches < 1 || repeats < 1) return 2;
    measure<cellerator::real::f16_t>(sparse::SlicedEllScalar::f16, at::kHalf, "f16", warmup, launches, repeats);
    measure<float>(sparse::SlicedEllScalar::f32, at::kFloat, "f32", warmup, launches, repeats);
}

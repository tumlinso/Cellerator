#include <Cellerator/memory/cuda/resources.hh>
#include <Cellerator/ops/matrix/sparse/sliced_ell.cuh>

#include <cstdio>
#include <cstdlib>

namespace memory = cellerator::memory;
namespace gpu = memory::cuda;
namespace sell = cellerator::tensor::base::device;
namespace sparse = cellerator::ops::matrix::sparse;
using cellerator::real::f16_t;

namespace {

void require(bool ok, const char *label) {
    if (ok) return;
    std::fprintf(stderr, "SELL multiply: %s\n", label);
    std::exit(1);
}

template<class Value>
Value quantize(float v) {
    if constexpr (__is_same(Value, f16_t)) return cellerator::real::store_f16_storage(v);
    else return v;
}

template<class Value>
float read(Value v) {
    if constexpr (__is_same(Value, f16_t)) return cellerator::real::load_f16_storage(v);
    else return v;
}

template<class Column, class Value>
void test() {
    constexpr unsigned m = 4, k = 6, n = 3, total = 64;
    constexpr uint32_t base = sizeof(Column) == 2 ? 2 : 0;
    constexpr auto type = __is_same(Value, f16_t) ? sparse::SlicedEllScalar::f16 : sparse::SlicedEllScalar::f32;
    constexpr double tolerance = __is_same(Value, f16_t) ? 0.001 : 1e-6;
    sell::SlicedEllLayout layout;
    require(sell::SlicedEllLayout::prepare_typed<Column, Value>({m, k, 5, 3, 0, 7}, &layout)
        == memory::status::success, "prepare packet");
    gpu::PinnedBuffer packet(layout.bytes());
    sell::SlicedEllArrays<Column, Value> arrays;
    require(layout.bind_arrays(packet.data(), packet.bytes(), &arrays) == memory::status::success,
        "bind typed host packet");
    const unsigned row_offsets[]{0, 2, 3, 4};
    const unsigned widths[]{3, 1, 0};
    const unsigned slot_offsets[]{0, 6, 7};
    for (unsigned i = 0; i < 4; ++i) arrays.slice_row_offsets[i] = row_offsets[i];
    for (unsigned i = 0; i < 3; ++i) {
        arrays.slice_widths[i] = widths[i];
        arrays.slice_slot_offsets[i] = slot_offsets[i];
    }
    const unsigned codes[]{3, 3, 4, 2, UINT32_MAX, UINT32_MAX, 5};
    const float values[]{1.5f, 2.0f, 0.0f, -0.5f, 90.0f, 90.0f, 1.0003f};
    for (unsigned i = 0; i < 7; ++i) {
        arrays.col_idx[i] = codes[i] == UINT32_MAX ? Column(-1) : Column(codes[i]-base);
        arrays.val[i] = quantize<Value>(values[i]);
    }
    const uint32_t row_map[]{2, 0, 3, 1};
    double matrix[m][k]{};
    matrix[0][2] = read(quantize<Value>(-0.5f));
    matrix[2][3] = read(quantize<Value>(1.5f)) + read(quantize<Value>(2.0f));
    matrix[3][5] = read(quantize<Value>(1.0003f));
    if constexpr (__is_same(Value, float)) {
        sell::SlicedEllView old;
        require(layout.bind(packet.data(), packet.bytes(), &old) == memory::status::invalid_state,
            "FP32 never binds as legacy FP16");
    }

    Value rhs[total]{}, upstream[total]{}, initial[total]{}, fwd[total]{}, bwd[total]{}, dense[total]{};
    // Transposed and gapped RHS. Upstream broadcasts its rows and strides features.
    for (unsigned i = 0; i < k; ++i)
        for (unsigned j = 0; j < n; ++j)
            rhs[i + j*(k+2)] = quantize<Value>(float(int(2*i+j)-3)/4.0f);
    for (unsigned j = 0; j < n; ++j)
        upstream[j*2] = quantize<Value>(float(j+1)/2.0f);
    for (auto &v : initial) v = quantize<Value>(77.0f);

    gpu::Stream stream;
    gpu::DeviceBuffer device_packet(packet.bytes()), map(sizeof(row_map)), b(sizeof(rhs)),
        g(sizeof(upstream)), y(sizeof(fwd)), dw(sizeof(bwd)), material(sizeof(dense)),
        scratch(k*n*sizeof(float));
    device_packet.upload_async(packet.data(), packet.bytes(), stream);
    map.upload_async(row_map, sizeof(row_map), stream);
    b.upload_async(rhs, sizeof(rhs), stream);
    g.upload_async(upstream, sizeof(upstream), stream);
    y.upload_async(initial, sizeof(initial), stream);
    dw.upload_async(initial, sizeof(initial), stream);
    sell::SlicedEllComputeView a;
    require(layout.bind_compute(device_packet.data(), device_packet.bytes(), &a) == memory::status::success,
        "bind prepared device view");
    a.column_base = base;
    a.physical_to_logical = static_cast<const uint32_t *>(map.data());
    auto *work = static_cast<float *>(scratch.data());
    const memory::const_matrix_view<void> rhs_view{b.data(), k, n, 1, {}, k+2};
    const memory::const_matrix_view<void> upstream_view{g.data(), m, n, 0, {}, 2};
    const memory::matrix_view<void> y_view{y.data(), m, n, 2, {}, 2*m+1};
    const memory::matrix_view<void> dw_view{dw.data(), k, n, 2, {}, 2*k+1};

    gpu::check(sparse::sliced_ell_mm(a, rhs_view, y_view, type, stream.get()), "forward");
    gpu::check(sparse::sliced_ell_mm_transpose(a, upstream_view, dw_view, type, work, k*n, stream.get()),
        "transpose multiply");
    gpu::check(sparse::sliced_ell_to_dense(a, {material.data(), m, k, k}, type, stream.get()), "materialize");
    if constexpr (__is_same(Value, f16_t))
        require(sparse::sliced_ell_mm_transpose(a, upstream_view, dw_view, type, work, k*n-1, stream.get())
            == cudaErrorInvalidValue, "FP16 transpose requires full FP32 scratch");
    y.download_async(fwd, sizeof(fwd), stream);
    dw.download_async(bwd, sizeof(bwd), stream);
    material.download_async(dense, sizeof(dense), stream);
    stream.synchronize();
    require(read(fwd[1]) == 77.0f && read(bwd[1]) == 77.0f, "strided output gaps preserved");
    for (unsigned i = 0; i < m; ++i) {
        for (unsigned j = 0; j < n; ++j) {
            double want = 0;
            for (unsigned p = 0; p < k; ++p) want += matrix[i][p]*read(rhs[p + j*(k+2)]);
            require(__builtin_fabs(read(fwd[i*2 + j*(2*m+1)]) - read(quantize<Value>(float(want)))) <= tolerance,
                "forward dense oracle");
        }
        for (unsigned p = 0; p < k; ++p)
            require(__builtin_fabs(read(dense[i*k+p]) - read(quantize<Value>(float(matrix[i][p])))) <= tolerance,
                "materialized dense oracle");
    }
    for (unsigned i = 0; i < k; ++i)
        for (unsigned j = 0; j < n; ++j) {
            double want = 0;
            for (unsigned p = 0; p < m; ++p) want += matrix[p][i]*read(upstream[j*2]);
            require(__builtin_fabs(read(bwd[i*2 + j*(2*k+1)]) - read(quantize<Value>(float(want)))) <= tolerance,
                "transpose dense oracle");
        }
}

void empty_inner_dimension() {
    sell::SlicedEllLayout layout;
    require(sell::SlicedEllLayout::prepare_typed<uint32_t, float>({2, 0, 0, 0, 0, 0}, &layout)
        == memory::status::success, "empty packet");
    gpu::DeviceBuffer packet(layout.bytes()), result(4*sizeof(float));
    sell::SlicedEllComputeView a;
    require(layout.bind_compute(packet.data(), packet.bytes(), &a) == memory::status::success, "empty view");
    gpu::Stream stream;
    gpu::check(sparse::sliced_ell_mm(a, {nullptr, 0, 2, 2}, {result.data(), 2, 2, 2},
        sparse::SlicedEllScalar::f32, stream.get()), "empty product");
    float actual[]{1, 1, 1, 1};
    result.download_async(actual, sizeof(actual), stream);
    stream.synchronize();
    for (auto v : actual) require(v == 0, "empty dot product is zero");
}

void stored_zero_with_nonfinite_gradient() {
    sell::SlicedEllLayout layout;
    require(sell::SlicedEllLayout::prepare({1, 1, 1, 1, 1, 1}, &layout) == memory::status::success,
        "prepare legacy zero packet");
    gpu::PinnedBuffer host(layout.bytes());
    sell::SlicedEllView source;
    require(layout.bind(host.data(), host.bytes(), &source) == memory::status::success, "bind legacy zero packet");
    source.slice_row_offsets[0] = 0;
    source.slice_row_offsets[1] = 1;
    source.slice_widths[0] = 1;
    source.slice_slot_offsets[0] = 0;
    source.col_idx[0] = 0;
    source.val[0] = quantize<f16_t>(0.0f);

    gpu::Stream stream;
    gpu::DeviceBuffer packet(host.bytes()), grad(sizeof(float)), result(2*sizeof(float));
    const float infinity = __builtin_inff();
    packet.upload_async(host.data(), host.bytes(), stream);
    grad.upload_async(&infinity, sizeof(infinity), stream);
    sell::SlicedEllView legacy;
    sell::SlicedEllComputeView typed;
    require(layout.bind(packet.data(), packet.bytes(), &legacy) == memory::status::success &&
        layout.bind_compute(packet.data(), packet.bytes(), &typed) == memory::status::success, "bind zero on device");
    const memory::const_matrix_view<void> rhs{grad.data(), 1, 1, 1};
    auto *y = static_cast<float *>(result.data());
    gpu::check(sparse::sliced_ell_mm_transpose(legacy, rhs, {y, 1, 1, 1}, stream.get()), "legacy zero gradient");
    gpu::check(sparse::sliced_ell_mm_transpose(typed, rhs, {y + 1, 1, 1, 1},
        sparse::SlicedEllScalar::f32, nullptr, 0, stream.get()), "typed zero gradient");
    float actual[2]{};
    result.download_async(actual, sizeof(actual), stream);
    stream.synchronize();
    require(actual[0] == 0.0f, "legacy gradient skips explicitly stored zero");
    require(__builtin_isnan(actual[1]), "typed gradient multiplies explicitly stored zero");
}

} // namespace

int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    test<uint16_t, f16_t>();
    test<uint32_t, f16_t>();
    test<uint16_t, float>();
    test<uint32_t, float>();
    empty_inner_dimension();
    stored_zero_with_nonfinite_gradient();
} catch (const std::exception &error) {
    std::fprintf(stderr, "SELL multiply: %s\n", error.what());
    return 1;
}

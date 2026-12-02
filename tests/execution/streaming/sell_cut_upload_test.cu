#include <Cellerator/execution/planning/packet_upload_cut.hh>
#include <Cellerator/execution/streaming/cuda_uploads.cuh>
#include <Cellerator/layout/sliced_ell_pack.hh>
#include <Cellerator/layout/sliced_ell_partition.hh>
#include <Cellerator/ops/matrix/sparse/sliced_ell.cuh>

#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace mem = cellerator::memory;
namespace gpu = mem::cuda;
namespace layout = cellerator::layout;
namespace plan = cellerator::execution::planning;
namespace sched = cellerator::execution::streaming;
namespace sell = cellerator::tensor::base::device;
namespace ops = cellerator::ops::matrix::sparse;

namespace {

constexpr unsigned rows = 6, cols = 128, outputs = 2, slices = 3;
constexpr unsigned lengths[rows]{7, 12, 3, 5, 85, 100};
constexpr size_t weight_count = cols*outputs;
constexpr float step = 0.125f;
constexpr auto dense_type = ops::SlicedEllScalar::f32;
constexpr mem::placement device{mem::domain::device, 0};

void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}
void require(mem::status result, const char *why) { require(result == mem::status::success, why); }

unsigned column(unsigned r, unsigned j) { return (5*r+j) % cols; }
float value(unsigned r, unsigned j) { return float(int((r+j)%9)-4)/64; }
float initial(size_t k) { return float(int(k%11)-5)/32; }

struct ParentPacket {
    sell::SlicedEllLayout layout;
    sell::SlicedEllComputeView view;
    layout::SlicedEllPartition partition;
    gpu::PinnedBuffer storage;
    uint8_t boundaries[slices+1];

    ParentPacket() {
        unsigned order[rows];
        layout::SlicedEllSlice cuts[slices];
        layout::SlicedEllPackPlan pack;
        require(layout::plan_sliced_ell(lengths, rows, cols, {2, 2, true, false},
                                        order, rows, cuts, slices, &pack), "derive SELL widths from row lengths");
        require(layout.prepare_typed<uint16_t, float>(pack.shape, &layout), "size parent");
        size_t bytes;
        require(layout.packet_bytes(true, &bytes), "size aligned parent with row map");
        storage = gpu::PinnedBuffer(bytes);
        __builtin_memset(storage.data(), 0, bytes);
        sell::SlicedEllArrays<uint16_t, float> arrays;
        require(layout.bind_arrays(storage.data(), bytes, &arrays), "bind parent");
        auto *map = reinterpret_cast<uint32_t *>(static_cast<unsigned char *>(storage.data()) + layout.bytes());
        for (unsigned s = 0; s < slices; ++s) {
            const auto part = cuts[s];
            arrays.slice_row_offsets[s] = part.row_offset;
            arrays.slice_slot_offsets[s] = part.slot_offset;
            arrays.slice_widths[s] = part.width;
            for (unsigned r = 0; r < 2; ++r) {
                const unsigned logical = order[part.row_offset+r];
                map[part.row_offset+r] = logical;
                for (unsigned j = 0; j < part.width; ++j) {
                    const size_t k = part.slot_offset + r*part.width + j;
                    arrays.col_idx[k] = j < lengths[logical] ? column(logical,j) : UINT16_MAX;
                    arrays.val[k] = j < lengths[logical] ? value(logical,j) : 0;
                }
            }
        }
        arrays.slice_row_offsets[slices] = rows;
        require(layout.bind_compute(storage.data(), bytes, &view), "bind parent view");
        view.physical_to_logical = map;
        require(layout::prepare_sliced_ell_partition(view, boundaries, slices+1, &partition), "partition prepared SELL");
    }

    sell::SlicedEllComputeView bind(const gpu::ConstDeviceView &span) const {
        sell::SlicedEllComputeView out;
        require(layout.bind_compute(span.data, span.bytes, &out), "bind staged parent");
        out.physical_to_logical = reinterpret_cast<const uint32_t *>(
            static_cast<const unsigned char *>(span.data) + layout.bytes());
        return out;
    }
};

__global__ void loss_derivative(const float *y, float *dy, unsigned count) {
    const unsigned i = threadIdx.x;
    if (i < count) dy[i] = y[i]/(rows*outputs);
}

__global__ void sgd_once(const float *partials, unsigned pieces, float *dw, float *w) {
    const unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= weight_count) return;
    float grad = partials[i];
    if (pieces == 2) grad += partials[weight_count+i];
    dw[i] = grad;
    w[i] -= step*grad;
}

void check_result(const float *y, const float *dw, const float *w) {
    double expected_dw[weight_count]{};
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned c = 0; c < outputs; ++c) {
            double expected_y = 0;
            for (unsigned j = 0; j < lengths[r]; ++j)
                expected_y += double(value(r,j))*initial(column(r,j)*outputs+c);
            require(std::fabs(y[r*outputs+c]-expected_y) < 1e-6, "logical row output differs");
            for (unsigned j = 0; j < lengths[r]; ++j)
                expected_dw[column(r,j)*outputs+c] += value(r,j)*expected_y/(rows*outputs);
        }
    }
    for (size_t i = 0; i < weight_count; ++i) {
        require(std::fabs(dw[i]-expected_dw[i]) < 1e-6, "full-batch gradient differs");
        require(std::fabs(w[i]-(initial(i)-step*expected_dw[i])) < 1e-6, "one full-batch update differs");
    }
}

void execute(const ParentPacket &parent, plan::PacketUploadPlan &plan, size_t count,
             size_t budget, layout::SlicedEllShard *parts) {
    const unsigned pieces = unsigned(count-1);
    gpu::PinnedBuffer source[2];
    for (unsigned i = 0; parts && i < pieces; ++i) {
        auto &shard = parts[i];
        source[i] = gpu::PinnedBuffer(shard.bytes);
        sell::SlicedEllComputeView host;
        require(layout::pack_sliced_ell_shard(parent.partition, shard, source[i].data(), source[i].bytes(), &host),
                "materialize selected whole-slice shard in a pinned slot");
    }
    gpu::PinnedBuffer host((rows*outputs+2*weight_count)*sizeof(float));
    auto *y = static_cast<float *>(host.data());
    float *dw = y+rows*outputs, *w = dw+weight_count;
    for (size_t i = 0; i < weight_count; ++i) w[i] = initial(i);
    gpu::DeviceBuffer dev(host.bytes()), dy(rows*outputs*sizeof(float)), partials(pieces*weight_count*sizeof(float));
    auto *gy = static_cast<float *>(dev.data());
    float *gdw = gy+rows*outputs, *gw = gdw+weight_count;

    mem::StripedBuffer arena(budget);
    gpu::Stream copy, compute;
    gpu::Event ready[3], retired[3];
    sched::UploadSlot slots[3];
    for (size_t i = 0; i < count; ++i) {
        const auto &h = !i || !parts ? parent.storage : source[i-1];
        slots[i] = {{h.data(), h.bytes()}, ready+i, retired+i};
    }
    sched::CudaUploads staging;
    require(staging.prepare(arena, copy, plan, slots, count), "prepare fixed-budget schedule");
    try {
        dev.upload_async(w, weight_count*sizeof(float), compute, (rows*outputs+weight_count)*sizeof(float));
        require(staging.submit(), "submit startup group");
        const mem::const_matrix_view<void> rhs{gw, cols, outputs, outputs, device};
        for (size_t i = 0; i < count; ++i) {
            gpu::ConstDeviceView span;
            require(staging.wait_reader(i, compute, &span), "wait for complete packet");
            sell::SlicedEllComputeView view;
            unsigned first = 0;
            if (i && parts) {
                const auto &part = parts[i-1];
                require(layout::bind_sliced_ell_shard(part, span.data, span.bytes, &view), "bind staged shard");
                first = part.first_row;
            } else view = parent.bind(span);
            const unsigned n = view.shape.rows;
            const mem::matrix_view<void> out{gy+first*outputs, n, outputs, outputs, device};
            gpu::check(ops::sliced_ell_mm(view, rhs, out, dense_type, compute.get()), "forward");
            if (i) {
                loss_derivative<<<1,rows*outputs,0,compute.get()>>>(gy+first*outputs, static_cast<float *>(dy.data()), n*outputs);
                gpu::check(cudaGetLastError(), "mean loss derivative");
                const mem::const_matrix_view<void> upstream{dy.data(), n, outputs, outputs, device};
                const mem::matrix_view<void> grad{static_cast<float *>(partials.data())+(i-1)*weight_count,
                                                  cols, outputs, outputs, device};
                gpu::check(ops::sliced_ell_mm_transpose(view, upstream, grad, dense_type, nullptr, 0, compute.get()),
                           "weight derivative");
            }
            require(staging.note_reader(i, compute), "record the actual last SELL reader");
            require(staging.retire(i), "advance the schedule");
        }
        sgd_once<<<(weight_count+127)/128,128,0,compute.get()>>>(static_cast<const float *>(partials.data()), pieces, gdw, gw);
        gpu::check(cudaGetLastError(), "one optimizer step for the logical batch");
        dev.download_async(host.data(), host.bytes(), compute);
        compute.synchronize();
        require(staging.drain(), "drain schedule");
        check_result(y, dw, w);
    } catch (...) {
        staging.drain();
        throw;
    }
}

void test() {
    const ParentPacket parent;
    layout::SlicedEllShard a, b;
    require(layout::size_sliced_ell_shard(parent.partition, 0, 1, &a), "size first prefix");
    require(layout::size_sliced_ell_shard(parent.partition, 1, slices, &b), "size first suffix");
    const size_t bytes[2]{parent.storage.bytes(), parent.storage.bytes()};
    const size_t budget = bytes[0]+a.bytes;
    const plan::PacketUploadOptions options{budget, 32, 2};
    plan::PacketSpan spans[3];
    size_t epochs[4], work_bytes[3];
    double work_costs[3];
    plan::PacketTransfer segments[15];
    plan::PacketUploadPlan schedule{spans, epochs, segments, 15};
    plan::PacketUploadCutSelection selection;
    require(plan::choose_packet_upload_cut(bytes, 2, 1, nullptr, 0, options, {}, &schedule, &selection),
            "plan with the logical step indivisible");
    require(selection.packet_count == 2 && !selection.cut.left_slices, "cut without operation permission");
    const double unsplit_start = selection.score.next_start;
    execute(parent, schedule, selection.packet_count, budget, nullptr);

    plan::PacketUploadCut candidates[2]{{{1, a.bytes, b.bytes}, double(a.bytes+64), double(b.bytes+64)}};
    require(layout::size_sliced_ell_shard(parent.partition, 0, 2, &a), "size second prefix");
    require(layout::size_sliced_ell_shard(parent.partition, 2, slices, &b), "size second suffix");
    candidates[1] = {{2, a.bytes, b.bytes}, double(a.bytes+64), double(b.bytes+64)};
    require(plan::choose_packet_upload_cut(bytes, 2, 1, candidates, 2, options, {work_bytes, work_costs, 3},
                                         &schedule, &selection), "choose a cut and its upload group together");
    require(selection.packet_count == 3 && selection.cut.left_slices == 1 &&
            selection.score.next_start < unsplit_start, "earlier runnable prefix was missed");
    layout::SlicedEllShard parts[2];
    require(layout::size_sliced_ell_shard(parent.partition, 0, selection.cut.left_slices, parts), "selected prefix");
    require(layout::size_sliced_ell_shard(parent.partition, selection.cut.left_slices, slices, parts+1), "selected suffix");
    execute(parent, schedule, selection.packet_count, budget, parts);
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    try {
        test();
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}

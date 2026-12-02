#include <Cellerator/tensor/torch_batches.hh>
#include <Cellerator/tensor/torch_sell.hh>
#include <Cellerator/memory/striped/StripedBuffer.hh>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAFunctions.h>

#include <chrono>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <utility>

#ifdef CELLERATOR_TORCH_SELL_TEST_HOOKS
#include "../../src/interop/torch/batches_test_access.hh"
#include <atomic>
#include <exception>
#include <semaphore>
#endif

namespace ct = cellerator::tensor;

namespace {

struct Components {
    at::Tensor rows = at::tensor({0, 2, 3, 4}, at::kLong);
    at::Tensor widths = at::tensor({3, 0, 2}, at::kInt);
    at::Tensor offsets = at::tensor({0, 6, 6}, at::kInt);
    at::Tensor map = at::tensor({2, 0, 3, 1}, at::kLong);
    at::Tensor columns;
    at::Tensor values;
    int64_t column_base;

    Components(at::ScalarType dtype, bool compact, float scale = 1)
        : columns(compact ? at::tensor({3, 0, 65535, 1, 1, 0, 2, 0}, at::kInt).to(at::kUInt16)
                          : at::tensor({4, 1, -1, 2, 2, 1, 3, 1}, at::kInt)),
          values(at::tensor({2.f, -1.f, 37.f, 3.f, -1.f, 1.f, 4.f, 0.f}).mul(scale).to(dtype)),
          column_base(compact ? 1 : 0) {}

    ct::SellPacket packet() const {
        return ct::prepare_sell(rows, widths, offsets, columns, values, {4, 5}, 7,
                                map, column_base);
    }
};

at::Tensor expected_matrix(at::ScalarType dtype, at::Device device = at::kCPU) {
    // Independent logical matrix. Two row-0 entries sum into column 2. Row 1
    // includes a stored zero, row 2 has a nonzero padding value, and row 3 is empty.
    return at::tensor({0.f, 1.f, 2.f, 0.f, 0.f,
                       0.f, 0.f, 0.f, 4.f, 0.f,
                       0.f, -1.f, 0.f, 0.f, 2.f,
                       0.f, 0.f, 0.f, 0.f, 0.f}).view({4, 5}).to(device, dtype);
}

void check_close(const at::Tensor &actual, const at::Tensor &expected) {
    TORCH_CHECK(actual.sizes() == expected.sizes());
    TORCH_CHECK(actual.scalar_type() == expected.scalar_type());
    TORCH_CHECK(actual.device() == expected.device());
    TORCH_CHECK(at::equal(actual, expected), "SELL result differs from the dense reference");
}

template<class Function>
void expect_rejection(Function function) {
    try {
        function();
    } catch (const std::exception &) {
        return;
    }
    TORCH_CHECK(false, "expected SELL operation to reject invalid input");
}

void prepare_and_inspect() {
    for (const auto dtype : {at::kHalf, at::kFloat}) {
        for (const bool compact : {false, true}) {
            Components fixture(dtype, compact);
            const auto matrix = ct::sparse_sell_tensor(
                fixture.rows, fixture.widths, fixture.offsets, fixture.columns, fixture.values,
                {4, 5}, 7, fixture.map, fixture.column_base);
            TORCH_CHECK(matrix.size(0) == 4 && matrix.size(-1) == 5 && matrix.device().is_cpu());
            TORCH_CHECK(matrix.scalar_type() == dtype && !matrix.requires_grad());
            TORCH_CHECK(matrix.nnz() == 7 && matrix.slots() == 8);
            check_close(matrix.slice_row_offsets().to(at::kLong), fixture.rows);
            check_close(matrix.slice_widths().to(at::kInt), fixture.widths);
            check_close(matrix.slice_slot_offsets().to(at::kInt), fixture.offsets);
            check_close(matrix.row_map().to(at::kLong), fixture.map);
            TORCH_CHECK(matrix.column_slots().numel() == 8 && matrix.value_slots().numel() == 8);
            fixture.values.fill_(99);
            fixture.map.fill_(0);
            matrix.value_slots().fill_(-7);
            check_close(matrix.to_dense(), expected_matrix(dtype));
            check_close(matrix.t().to_dense(), expected_matrix(dtype).t());
            check_close(ct::sparse_sell_tensor(matrix.packet()).to_dense(), expected_matrix(dtype));
        }
    }

    Components fixture(at::kFloat, true);
    auto packet = fixture.packet();
    auto raw = at::from_blob(const_cast<void *>(packet.data()), {int64_t(packet.bytes())}, at::kByte).clone();
    const void *address = raw.const_data_ptr();
    const auto bound = ct::prepare_sell(raw, {4, 5, 7, 3, 0, 8}, at::kFloat, at::kUInt16, true, 1);
    TORCH_CHECK(bound.data() == address && bound.bytes() == packet.bytes());
    raw.reset();
    packet = {};
    check_close(ct::sparse_sell_tensor(bound).to_dense(), expected_matrix(at::kFloat));

    const auto copied = [&] {
        alignas(32) unsigned char storage[512];
        TORCH_CHECK(bound.bytes() <= sizeof(storage));
        std::memcpy(storage, bound.data(), bound.bytes());
        auto borrowed = at::from_blob(storage, {int64_t(bound.bytes())}, at::kByte);
        auto snapshot = ct::prepare_sell(borrowed, {4, 5, 7, 3, 0, 8}, at::kFloat, at::kUInt16, true, 1);
        TORCH_CHECK(snapshot.data() != storage, "SELL kept a pointer into borrowed CPU storage");
        borrowed.zero_();
        return snapshot;
    }();
    check_close(ct::sparse_sell_tensor(copied).to_dense(), expected_matrix(at::kFloat));

    expect_rejection([&] {
        ct::prepare_sell(fixture.rows, fixture.widths, fixture.offsets, fixture.columns, fixture.values,
                         {4, 5}, 6, fixture.map, fixture.column_base);
    });
    fixture.map.select(0, 2).fill_(2);
    expect_rejection([&] { fixture.packet(); });

    const auto empty_int = at::empty({0}, at::kInt);
    const auto empty = ct::sparse_sell_tensor(at::tensor({0}, at::kInt), empty_int,
        empty_int, empty_int, at::empty({0}, at::kFloat), {0, 5}, 0);
    check_close(empty.to_dense(), at::empty({0, 5}, at::kFloat));
}

at::Tensor strided_cuda_component(const at::Tensor &component, at::Device device) {
    const auto backing = at::empty({component.numel(), 2}, component.options().device(device));
    const auto view = backing.select(1, 0);
    view.copy_(component.to(device));
    TORCH_CHECK(!view.is_contiguous());
    return view;
}

void prepare_cuda_components(at::Device device) {
    const auto stream = c10::cuda::getStreamFromPool(false, device.index());
    const c10::cuda::CUDAStreamGuard guard(stream);
    for (const auto dtype : {at::kHalf, at::kFloat}) {
        for (const bool compact : {false, true}) {
            Components fixture(dtype, compact);
            fixture.rows = fixture.rows.to(device);
            fixture.widths = fixture.widths.to(device);
            fixture.offsets = fixture.offsets.to(device);
            fixture.map = strided_cuda_component(fixture.map, device);
            if (!compact) fixture.columns = fixture.columns.to(at::kUInt32);
            fixture.columns = strided_cuda_component(fixture.columns, device);
            fixture.values = strided_cuda_component(fixture.values, device);
            const auto packet = fixture.packet();
            TORCH_CHECK(packet.device() == device);
            const auto A = ct::sparse_sell_tensor(packet);
            TORCH_CHECK(A.packet().data() == packet.data() && A.device() == device);
            fixture.values.fill_(99);
            check_close(A.to_dense(), expected_matrix(dtype, device));
        }
    }

    const auto indices = at::TensorOptions().device(device).dtype(at::kLong);
    const auto rows = at::tensor({0, 2, 3, 4}, at::kLong).to(device);
    const auto widths = at::tensor({3, 0, 2}, at::kLong).to(device);
    const auto offsets = at::tensor({0, 6, 6}, at::kLong).to(device);
    const auto row_map = at::tensor({2, 0, 3, 1}, at::kLong).to(device);
    const auto columns = at::tensor({3, 0, -1, 1, 1, 0, 2, 0}, at::kShort).to(device);
    const auto values = Components(at::kFloat, true).values.to(device);
    const auto construct = [&](const at::Tensor &slice_widths, const at::Tensor &slice_offsets,
                               const at::Tensor &permutation, int64_t entries) {
        return ct::prepare_sell(rows, slice_widths, slice_offsets, columns, values,
                                {4, 5}, entries, permutation, 1);
    };
    const auto signed_padding = construct(widths, offsets, row_map, 7);
    check_close(ct::sparse_sell_tensor(signed_padding).to_dense(), expected_matrix(at::kFloat, device));
    expect_rejection([&] { construct(at::full({3}, -1, indices), offsets, row_map, 7); });
    expect_rejection([&] { construct(at::full({3}, int64_t(1) << 32, indices), offsets, row_map, 7); });
    expect_rejection([&] { construct(widths, at::tensor({0, 5, 6}, at::kLong).to(device), row_map, 7); });
    expect_rejection([&] { construct(widths, offsets, at::tensor({2, 0, 3, 3}, at::kLong).to(device), 7); });
    expect_rejection([&] { construct(widths, offsets, at::tensor({2, 0, 3, 4}, at::kLong).to(device), 7); });
    expect_rejection([&] { construct(widths, offsets, row_map, 6); });

    const auto host = Components(at::kFloat, true).packet();
    const auto raw = at::from_blob(const_cast<void *>(host.data()), {int64_t(host.bytes())}, at::kByte).to(device);
    const auto bound = ct::prepare_sell(raw, {4, 5, 7, 3, 0, 8}, at::kFloat, at::kUInt16, true, 1);
    TORCH_CHECK(bound.data() == raw.const_data_ptr() && bound.device() == device);
    check_close(ct::sparse_sell_tensor(bound).to_dense(), expected_matrix(at::kFloat, device));
    expect_rejection([&] { ct::prepare_sell(raw, {4, 5, 6, 3, 0, 8}, at::kFloat, at::kUInt16, true, 1); });
}

void multiply_and_train(at::Device device) {
    for (const auto dtype : {at::kHalf, at::kFloat}) {
        const auto options = at::TensorOptions().device(device).dtype(dtype);
        const auto dense = expected_matrix(dtype, device);
        for (const bool compact : {false, true}) {
            const auto matrix = ct::sparse_sell_tensor(Components(dtype, compact).packet(), device);
            for (const bool transposed : {false, true}) {
                const auto storage = at::arange(15, options);
                const auto weight = transposed ? storage.view({3, 5}).t() : storage.view({5, 3});
                weight.set_requires_grad(true);
                const auto upstream = at::arange(12, options).view({3, 4}).t();
                const auto output = matrix.mm(weight);
                TORCH_CHECK(!upstream.is_contiguous());
                check_close(output, dense.mm(weight.detach()));
                output.backward(upstream);
                check_close(weight.grad(), dense.t().mm(upstream));
                TORCH_CHECK(weight.grad().strides() == weight.strides());
            }
            check_close(matrix.t().mm(dense), dense.t().mm(dense));
            expect_rejection([&] { matrix.mm(at::ones({4, 3}, options)); });
        }
    }
}

void bind_external_striped_buffer(at::Device device) {
    namespace memory = cellerator::memory;
    const auto host = Components(at::kFloat, true).packet();
    memory::cuda::PinnedBuffer upload(host.bytes());
    std::memcpy(upload.data(), host.data(), host.bytes());
    memory::cuda::Stream copy(device.index());
    const auto reader = c10::cuda::getStreamFromPool(false, device.index());
    const c10::cuda::CUDAStreamGuard reader_guard(reader);
    const auto W = at::ones({5, 2}, at::TensorOptions().device(device).dtype(at::kFloat));
    const auto expected = expected_matrix(at::kFloat, device).mm(W);
    constexpr size_t offset = 32;
    const void *address = nullptr;
    const auto A = [&] {
        memory::StripedBuffer storage(host.bytes() + offset, device.index());
        address = storage.view().subview(offset, host.bytes()).data;
        C10_CUDA_CHECK(cudaLaunchHostFunc(copy.get(), [](void *) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }, nullptr));
        storage.upload_async(upload.data(), upload.bytes(), copy, offset);
        const auto packet = ct::prepare_sell(std::move(storage), offset, {4, 5, 7, 3, 0, 8},
                                             at::kFloat, at::kUInt16, copy, true, 1);
        TORCH_CHECK(packet.data() == address && storage.bytes() == 0);
        return ct::sparse_sell_tensor(packet, device);
    }();
    TORCH_CHECK(A.packet().data() == address);
    check_close(A.mm(W), expected);
}

void stage_and_reuse(at::Device device) {
    const ct::SellPacket packets[] = {
        Components(at::kFloat, true, 1).packet(), Components(at::kFloat, true, 2).packet(),
        Components(at::kFloat, true, 3).packet(), Components(at::kFloat, true, 4).packet(),
    };
    const auto options = at::TensorOptions().device(device).dtype(at::kFloat);
    const auto weight = at::ones({5, 3}, options);
    weight.set_requires_grad(true);
    const auto dense = expected_matrix(at::kFloat, device);
    const auto expected = dense.mm(weight.detach());
    const auto default_stream = c10::cuda::getCurrentCUDAStream(device.index());
    const auto first_reader = c10::cuda::getStreamFromPool(false, device.index());
    const auto second_reader = c10::cuda::getStreamFromPool(false, device.index());
    at::cuda::CUDAEvent prepared, first_done, second_done;
    prepared.record(default_stream);
    prepared.block(first_reader);
    prepared.block(second_reader);

    at::Tensor first_output, repeated, later_outputs[3];
    auto batch_stream = ct::batches(packets, device, packets[0].bytes() + 32);
    auto first = [&] {
        auto cursor = batch_stream.begin();
        auto matrix = *cursor;
        {
            const c10::cuda::CUDAStreamGuard guard(first_reader);
            first_output = matrix.mm(weight);
            first_done.record(first_reader);
        }
        {
            const c10::cuda::CUDAStreamGuard guard(second_reader);
            repeated = matrix.mm(weight);
            second_done.record(second_reader);
        }
        unsigned count = 0;
        for (++cursor; cursor != batch_stream.end(); ++cursor) {
            TORCH_CHECK(count < 3);
            later_outputs[count++] = (*cursor).mm(weight);
        }
        TORCH_CHECK(count == 3);
        return matrix;
    }();
    batch_stream.close();
    first_done.block(default_stream);
    second_done.block(default_stream);
    check_close(first_output, expected);
    check_close(repeated, expected);
    for (unsigned index = 0; index < 3; ++index)
        check_close(later_outputs[index], expected.mul(index + 2));
    check_close(first.to_dense(), dense);
    const auto upstream = at::ones_like(first_output);
    first_output.backward(upstream);
    check_close(weight.grad(), dense.t().mm(upstream));

    unsigned counter = 0;
    auto producer = [&](ct::SellPacket &output) {
        if (counter++) throw std::runtime_error("prepared packet producer failed");
        output = packets[0];
        return true;
    };
    auto faulty = ct::batches(producer, device);
    expect_rejection([&] { for (const auto &matrix : faulty) (void)matrix; });
    faulty.close();

    auto undersized = ct::batches(packets, device, 32);
    expect_rejection([&] { for (const auto &matrix : undersized) (void)matrix; });
    undersized.close();

    auto stopped = ct::batches(packets, device);
    const auto saved = *stopped.begin();
    stopped.close();
    check_close(saved.mm(weight), expected);
}

#ifdef CELLERATOR_TORCH_SELL_TEST_HOOKS
void pageable_prefetch_releases_reader_lock(at::Device device) {
    using namespace std::chrono_literals;
    struct CopyGate {
        std::binary_semaphore entered{0};
        std::binary_semaphore resume{0};
        std::atomic<bool> timed_out{false};
    } gate;
    const auto first = Components(at::kFloat, true).packet();
    const auto successor = Components(at::kFloat, true, 2).packet();
    TORCH_CHECK(!first.is_pinned() && !successor.is_pinned());
    const auto weight = at::ones({5, 3}, at::TensorOptions().device(device).dtype(at::kFloat));
    const auto expected = expected_matrix(at::kFloat, device).mm(weight);
    const auto stream = c10::cuda::getCurrentCUDAStream(device.index());
    ct::SellBatches staging(device, first.bytes() + 32);
    auto active = staging.bind(first);
    ct::detail::SellBatchTestAccess::before_host_copy(staging, [](void *context) {
        auto &copy = *static_cast<CopyGate *>(context);
        copy.entered.release();
        copy.timed_out = !copy.resume.try_acquire_for(10s);
    }, &gate);
    staging.prefetch(successor);
    const auto prefetch_started = gate.entered.try_acquire_for(5s);
    if (!prefetch_started) {
        gate.resume.release();
        staging.close();
        TORCH_CHECK(false, "background worker did not reserve the pageable successor");
    }

    std::binary_semaphore enqueued{0};
    at::Tensor output;
    std::exception_ptr error;
    std::thread reader([&] {
        try {
            const c10::cuda::CUDAStreamGuard guard(stream);
            output = active.mm(weight);
        } catch (...) {
            error = std::current_exception();
        }
        enqueued.release();
    });
    const bool independent = enqueued.try_acquire_for(5s);
    gate.resume.release();
    reader.join();
    if (error) std::rethrow_exception(error);
    TORCH_CHECK(independent && !gate.timed_out, "current SELL multiply could not enqueue during pageable lookahead");
    check_close(output, expected);
    check_close(staging.bind(successor).mm(weight), expected.mul(2));
    staging.close();
}
#endif

} // namespace

int main(int argc, char **argv) {
    const bool cuda = argc == 2 && std::strcmp(argv[1], "--cuda") == 0;
    TORCH_CHECK(argc == 1 || cuda, "expected no arguments or --cuda");
    if (!cuda) {
        prepare_and_inspect();
        return 0;
    }
    if (c10::cuda::device_count() == 0) return 77;
    const at::Device device(at::kCUDA, 0);
    prepare_cuda_components(device);
    multiply_and_train(device);
    bind_external_striped_buffer(device);
    stage_and_reuse(device);
#ifdef CELLERATOR_TORCH_SELL_TEST_HOOKS
    pageable_prefetch_releases_reader_lock(device);
#endif
}

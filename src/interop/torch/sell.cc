#include "sell_packet.hh"

#include <Cellerator/ops/matrix/sparse/sliced_ell.cuh>

#include <ATen/Context.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/from_blob.h>
#include <ATen/ops/zeros.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/autograd/custom_function.h>

namespace cellerator::tensor {
namespace {

namespace sparse = ops::matrix::sparse;
using base::device::SlicedEllComputeView;
using detail::SellPacketStorage;

at::Device normalize_device(at::Device device) {
    TORCH_CHECK(device.is_cpu() || device.is_cuda(), "SELL supports CPU and CUDA");
    if (device.is_cpu()) return at::Device(at::kCPU);
    return device.has_index() ? device : at::Device(at::kCUDA, c10::cuda::current_device());
}

class PacketRead {
public:
    PacketRead(SellPacketStorage &storage, SellResidency *residency, c10::cuda::CUDAStream reader)
        : storage_(storage), residency_(residency), reader_(reader) {
        if (residency_) {
            storage_.check_immutable();
            data_ = residency_->acquire(reader_);
        } else {
            storage_.wait(reader_);
            data_ = storage_.payload.const_data_ptr();
        }
    }

    ~PacketRead() {
        if (residency_) residency_->release(reader_);
    }
    PacketRead(const PacketRead &) = delete;
    PacketRead &operator=(const PacketRead &) = delete;

    SlicedEllComputeView view() const { return storage_.bind(data_); }

private:
    SellPacketStorage &storage_;
    SellResidency *residency_;
    c10::cuda::CUDAStream reader_;
    const void *data_ = nullptr;
};

memory::const_matrix_view<void> matrix_view(const at::Tensor &tensor, bool transpose) {
    const int row = transpose, column = !transpose;
    return {tensor.const_data_ptr(), size_t(tensor.size(row)), size_t(tensor.size(column)),
            size_t(tensor.stride(row)), {memory::domain::device, int16_t(tensor.get_device())},
            size_t(tensor.stride(column))};
}

memory::matrix_view<void> output_view(at::Tensor &tensor, bool transpose) {
    const auto view = matrix_view(tensor, transpose);
    return {tensor.mutable_data_ptr(), view.rows, view.columns, view.row_stride, view.where, view.column_stride};
}

at::Tensor materialize_host(const SlicedEllComputeView &a, bool transpose) {
    const auto m = a.shape.rows, k = a.shape.cols;
    const bool half = a.value_bytes == sizeof(real::f16_t);
    const auto s = transpose ? m : k;
    auto dense = at::zeros({transpose ? k : m, s}, at::TensorOptions().dtype(at::kFloat));
    auto *values = static_cast<float *>(dense.mutable_data_ptr());
    const auto padding = a.column_bytes == sizeof(uint16_t) ? uint32_t(UINT16_MAX) : UINT32_MAX;
    for (unsigned i = 0; i < a.shape.slice_count; ++i) {
        const unsigned begin = a.slice_row_offsets[i], width = a.slice_widths[i];
        for (unsigned physical = begin; physical < a.slice_row_offsets[i + 1]; ++physical) {
            const unsigned row = a.physical_to_logical ? a.physical_to_logical[physical] : physical;
            const size_t start = a.slice_slot_offsets[i] + size_t(physical - begin)*width;
            for (size_t j = start; j < start + width; ++j) {
                uint32_t column = a.column_bytes == sizeof(uint16_t)
                    ? static_cast<const uint16_t *>(a.col_idx)[j]
                    : static_cast<const uint32_t *>(a.col_idx)[j];
                if (column == padding) continue;
                column += a.column_base;
                const float v = half ? float(static_cast<const at::Half *>(a.val)[j])
                                     : static_cast<const float *>(a.val)[j];
                values[transpose ? size_t(column)*s + row : size_t(row)*s + column] += v;
            }
        }
    }
    return half ? dense.to(at::kHalf) : dense;
}

struct SellAutogradState final : ::torch::CustomClassHolder {
    explicit SellAutogradState(const SellTensor &left) : left(left) {}
    SellTensor left;
};

class SellMm final : public ::torch::autograd::Function<SellMm> {
public:
    static at::Tensor forward(::torch::autograd::AutogradContext *context,
                              const at::Tensor &right, const SellTensor &left) {
        auto out = left.mm_dispatch(right, true);
        context->saved_data["sell"] = c10::IValue::make_capsule(c10::make_intrusive<SellAutogradState>(left));
        context->saved_data["column_major"] = right.stride(0) == 1 && right.stride(1) == right.size(0);
        return out;
    }

    static ::torch::autograd::variable_list backward(::torch::autograd::AutogradContext *context,
                                                    ::torch::autograd::variable_list gradients) {
        TORCH_CHECK(!at::GradMode::is_enabled(), "C++ SELL mm supports first-order autograd");
        const auto owner = context->saved_data.at("sell").toCapsule();
        const auto &left = static_cast<SellAutogradState *>(owner.get())->left;
        const auto output = context->saved_data.at("column_major").toBool()
            ? left.mm_dispatch(gradients[0].t(), false).t()
            : left.t().mm_dispatch(gradients[0], true);
        return {output, at::Tensor{}};
    }
};

} // namespace

SellTensor::SellTensor(const SellPacket &packet, at::Device device,
                       c10::intrusive_ptr<SellResidency> residency)
    : packet_(packet), residency_(static_cast<c10::intrusive_ptr<SellResidency> &&>(residency)),
      device_(device) {
    const auto shape = packet_.storage_->layout.shape();
    sizes_[0] = shape.rows;
    sizes_[1] = shape.cols;
}

int64_t SellTensor::size(int64_t dim) const {
    TORCH_CHECK_INDEX(dim >= -2 && dim < 2, "SELL dimension ", dim, " is out of range");
    return sizes_[dim < 0 ? dim + 2 : dim];
}

int64_t SellTensor::nnz() const noexcept {
    return defined() ? packet_.storage_->layout.shape().nnz : 0;
}
int64_t SellTensor::slots() const noexcept {
    return defined() ? int64_t(packet_.storage_->layout.shape().slots) : 0;
}
int64_t SellTensor::column_base() const noexcept {
    return defined() ? packet_.storage_->column_base : 0;
}
at::ScalarType SellTensor::scalar_type() const noexcept {
    if (!defined()) return at::ScalarType::Undefined;
    return packet_.storage_->layout.value_bytes() == sizeof(real::f16_t) ? at::kHalf : at::kFloat;
}

SellTensor SellTensor::t() const {
    TORCH_CHECK(defined(), "undefined SELL tensor");
    auto out = *this;
    out.transposed_ = !transposed_;
    out.sizes_[0] = sizes_[1];
    out.sizes_[1] = sizes_[0];
    return out;
}

SellTensor SellTensor::to(at::Device target, bool non_blocking, bool copy) const {
    TORCH_CHECK(defined(), "undefined SELL tensor");
    target = normalize_device(target);
    if (!copy && target == device_) return *this;
    const auto packet = packet_.to(target, non_blocking, copy);
    SellTensor out(packet, target);
    return transposed_ ? out.t() : out;
}

at::Tensor SellTensor::mm(const at::Tensor &other) const {
    if (!at::GradMode::is_enabled() || !other.requires_grad()) return mm_dispatch(other, true);
    return SellMm::apply(other, *this);
}

at::Tensor SellTensor::mm_dispatch(const at::Tensor &other, bool sell_first) const {
    TORCH_CHECK(defined(), "undefined SELL tensor");
    TORCH_CHECK(other.defined() && other.layout() == at::kStrided && other.dim() == 2 &&
                !other.is_conj() && !other.is_neg(), "SELL mm requires a strided dense matrix");
    TORCH_CHECK(device_.is_cuda() && other.device() == device_, "SELL mm operands must share a CUDA device");
    TORCH_CHECK(other.scalar_type() == scalar_type(), "SELL mm operands must share a dtype");
    TORCH_CHECK(other.size(sell_first ? 0 : 1) == sizes_[sell_first ? 1 : 0],
                "SELL mm inner dimensions do not match");
    const c10::cuda::CUDAGuard guard(device_);
    const auto stream = c10::cuda::getCurrentCUDAStream(device_.index());
    const bool transpose = sell_first ? transposed_ : !transposed_;
    const bool half = scalar_type() == at::kHalf;
    const auto type = half ? sparse::SlicedEllScalar::f16 : sparse::SlicedEllScalar::f32;
    auto out = at::empty({sell_first ? sizes_[0] : other.size(0),
                          sell_first ? other.size(1) : sizes_[1]}, other.options());
    if (!out.numel()) return out;
    at::Tensor scratch;
    if (transpose) {
        if (nnz()) at::globalContext().alertNotDeterministic("cellerator::SELL transpose mm");
        if (half) scratch = at::empty({out.numel()}, out.options().dtype(at::kFloat));
    }
    const auto input = matrix_view(other, !sell_first);
    const auto output = output_view(out, !sell_first);
    const PacketRead read(*packet_.storage_, residency_.get(), stream);
    const auto view = read.view();
    if (transpose) {
        C10_CUDA_CHECK(sparse::sliced_ell_mm_transpose(view, input, output, type,
                       scratch.defined() ? static_cast<float *>(scratch.mutable_data_ptr()) : nullptr,
                       scratch.defined() ? size_t(scratch.numel()) : 0, stream.stream()));
    } else {
        C10_CUDA_CHECK(sparse::sliced_ell_mm(view, input, output, type, stream.stream()));
    }
    return out;
}

at::Tensor SellTensor::to_dense() const {
    TORCH_CHECK(defined(), "undefined SELL tensor");
    if (device_.is_cpu()) {
        packet_.storage_->check_immutable();
        return materialize_host(packet_.storage_->bind(packet_.data()), transposed_);
    }
    const c10::cuda::CUDAGuard guard(device_);
    const auto stream = c10::cuda::getCurrentCUDAStream(device_.index());
    const auto type = scalar_type() == at::kHalf ? sparse::SlicedEllScalar::f16
                                                : sparse::SlicedEllScalar::f32;
    auto out = at::empty(sizes(), at::TensorOptions().device(device_).dtype(scalar_type()));
    if (!out.numel()) return out;
    if (nnz()) at::globalContext().alertNotDeterministic("cellerator::SELL to_dense");
    const PacketRead read(*packet_.storage_, residency_.get(), stream);
    C10_CUDA_CHECK(sparse::sliced_ell_to_dense(read.view(), output_view(out, transposed_), type, stream.stream()));
    return out;
}

at::Tensor SellTensor::component(Component component) const {
    TORCH_CHECK(defined(), "undefined SELL tensor");
    auto &storage = *packet_.storage_;
    storage.check_immutable();
    if (storage.payload.is_cuda())
        storage.wait(c10::cuda::getCurrentCUDAStream(storage.payload.get_device()));
    const auto view = storage.bind(packet_.data());
    const void *data = nullptr;
    int64_t size = 0;
    auto dtype = at::kUInt32;
    switch (component) {
    case Component::rows:
        data = view.slice_row_offsets; size = int64_t(view.shape.slice_count) + 1; break;
    case Component::widths:
        data = view.slice_widths; size = view.shape.slice_count; break;
    case Component::offsets:
        data = view.slice_slot_offsets; size = view.shape.slice_count; break;
    case Component::columns:
        data = view.col_idx; size = int64_t(view.shape.slots);
        dtype = view.column_bytes == sizeof(uint16_t) ? at::kUInt16 : at::kUInt32;
        break;
    case Component::values:
        data = view.val; size = int64_t(view.shape.slots); dtype = scalar_type(); break;
    case Component::permutation:
        if (!view.physical_to_logical) return {};
        data = view.physical_to_logical; size = view.shape.rows; break;
    }
    const auto options = at::TensorOptions().device(packet_.device()).dtype(dtype);
    if (!size) return at::empty({0}, options.device(device_));
    return at::from_blob(const_cast<void *>(data), {size}, options)
        .to(device_, dtype, false, true);
}

at::Tensor SellTensor::slice_row_offsets() const { return component(Component::rows); }
at::Tensor SellTensor::slice_widths() const { return component(Component::widths); }
at::Tensor SellTensor::slice_slot_offsets() const { return component(Component::offsets); }
at::Tensor SellTensor::column_slots() const { return component(Component::columns); }
at::Tensor SellTensor::value_slots() const { return component(Component::values); }
at::Tensor SellTensor::row_map() const { return component(Component::permutation); }

SellTensor sparse_sell_tensor(const SellPacket &packet) {
    return sparse_sell_tensor(packet, packet.device());
}

SellTensor sparse_sell_tensor(const SellPacket &packet, at::Device device) {
    device = normalize_device(device);
    return SellTensor(packet.to(device, true), device);
}

SellTensor sparse_sell_tensor(const SellPacket &packet, at::Device device,
                              c10::intrusive_ptr<SellResidency> residency) {
    TORCH_CHECK(packet.defined(), "undefined SELL packet");
    device = normalize_device(device);
    TORCH_CHECK(residency && device.is_cuda() && packet.device().is_cpu(),
                "staged SELL requires a CUDA device and immutable CPU packet");
    return SellTensor(packet, device, static_cast<c10::intrusive_ptr<SellResidency> &&>(residency));
}

SellTensor sparse_sell_tensor(const at::Tensor &rows, const at::Tensor &widths,
                              const at::Tensor &offsets, const at::Tensor &columns,
                              const at::Tensor &values, at::IntArrayRef size, int64_t nnz,
                              const at::Tensor &row_map, int64_t column_base) {
    return sparse_sell_tensor(prepare_sell(rows, widths, offsets, columns, values, size, nnz,
                                           row_map, column_base));
}

SellTensor sparse_sell_tensor(const at::Tensor &rows, const at::Tensor &widths,
                              const at::Tensor &offsets, const at::Tensor &columns,
                              const at::Tensor &values, at::IntArrayRef size, int64_t nnz,
                              at::Device device, const at::Tensor &row_map, int64_t column_base) {
    return sparse_sell_tensor(prepare_sell(rows, widths, offsets, columns, values, size, nnz,
                                           row_map, column_base), device);
}

} // namespace cellerator::tensor

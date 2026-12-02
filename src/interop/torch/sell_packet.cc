#include "sell_packet.hh"
#include "sell_packet_validation.hh"

#include <Cellerator/memory/striped/StripedBuffer.hh>

#include <ATen/ops/empty.h>
#include <ATen/ops/from_blob.h>
#include <ATen/ops/zeros.h>
#include <ATen/cuda/CachingHostAllocator.h>
#include <c10/core/CPUAllocator.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

namespace cellerator::tensor {
namespace {

using base::device::SlicedEllComputeView;
using base::device::SlicedEllLayout;
using base::device::SlicedEllShape;
using detail::SellPacketStorage;
using detail::SellIndexArray;
using detail::SellIndexType;
using detail::SellPacketComponents;
using detail::SellPacketValidation;

unsigned u32(int64_t value, const char *name) {
    TORCH_CHECK(value >= 0 && uint64_t(value) <= UINT32_MAX,
                "SELL ", name, " must fit uint32");
    return unsigned(value);
}

SlicedEllLayout prepare_layout(SlicedEllShape shape, at::ScalarType values, at::ScalarType columns) {
    TORCH_CHECK(values == at::kHalf || values == at::kFloat, "SELL values must use float16 or float32");
    TORCH_CHECK(columns == at::kUInt16 || columns == at::kUInt32, "SELL column storage must use uint16 or uint32");
    const bool narrow = columns == at::kUInt16;
    SlicedEllLayout layout;
    const auto status = values == at::kHalf
        ? (narrow ? SlicedEllLayout::prepare_typed<uint16_t, real::f16_t>(shape, &layout)
                  : SlicedEllLayout::prepare_typed<uint32_t, real::f16_t>(shape, &layout))
        : (narrow ? SlicedEllLayout::prepare_typed<uint16_t, float>(shape, &layout)
                  : SlicedEllLayout::prepare_typed<uint32_t, float>(shape, &layout));
    TORCH_CHECK(status == memory::status::success, "invalid or oversized SELL layout");
    return layout;
}

size_t payload_bytes(const SlicedEllLayout &layout, bool row_map) {
    size_t bytes;
    TORCH_CHECK(layout.packet_bytes(row_map, &bytes) == memory::status::success, "SELL packet byte count overflow");
    TORCH_CHECK(bytes <= size_t(INT64_MAX), "SELL packet byte count must fit int64");
    return bytes;
}

SlicedEllComputeView bind_view(const SlicedEllLayout &layout, const void *data, size_t bytes,
                               bool row_map, uint32_t column_base) {
    SlicedEllComputeView view;
    TORCH_CHECK(bytes >= payload_bytes(layout, row_map) &&
                layout.bind_compute(data, bytes, &view) == memory::status::success,
                "SELL packet storage is too short or misaligned");
    TORCH_CHECK(view.column_bytes == sizeof(uint16_t) || !column_base,
                "SELL column_base requires uint16 column slots");
    view.column_base = column_base;
    if (row_map)
        view.physical_to_logical = reinterpret_cast<const uint32_t *>(
            static_cast<const unsigned char *>(data) + layout.bytes());
    return view;
}

SellPacketValidation check_host(const SlicedEllComputeView &view) {
    const auto s = view.shape;
    auto result = SellPacketValidation{0, detail::sell_check_coverage(view), detail::sell_slice_rows(view)};
    for (unsigned i = 0; i < s.slice_count; ++i)
        result.issues |= detail::sell_check_slice(view, i, result.slice_rows);
    for (size_t i = 0; i < s.slots; ++i)
        result.issues |= detail::sell_check_column(view, i, result.entries);
    if (view.physical_to_logical && s.rows) {
        auto seen = at::zeros({s.rows}, at::TensorOptions().dtype(at::kByte));
        auto *flags = static_cast<uint8_t *>(seen.mutable_data_ptr());
        for (unsigned i = 0; i < s.rows; ++i) {
            const unsigned row = view.physical_to_logical[i];
            if (row >= s.rows || flags[row]) {
                result.issues |= detail::sell_bad_permutation;
                break;
            }
            flags[row] = 1;
        }
    }
    return result;
}

unsigned validate_result(SellPacketValidation result, unsigned nnz) {
    using namespace detail;
    TORCH_CHECK(!(result.issues & sell_bad_index), "SELL index is out of range");
    TORCH_CHECK(!(result.issues & sell_bad_coverage), "SELL slices must cover the physical rows");
    TORCH_CHECK(!(result.issues & sell_bad_offsets), "invalid SELL slice offsets");
    TORCH_CHECK(!(result.issues & sell_bad_slice_rows), "SELL slice row count does not describe the supplied slices");
    TORCH_CHECK(!(result.issues & sell_bad_slot_extent), "SELL slices do not cover the supplied slots");
    TORCH_CHECK(!(result.issues & sell_bad_column), "SELL column slot is out of bounds");
    TORCH_CHECK(result.entries == nnz, "SELL nnz does not match the stored entries");
    TORCH_CHECK(!(result.issues & sell_bad_permutation), "SELL row_map must be a permutation");
    return result.issues & sell_irregular_slices ? 0u : result.slice_rows;
}

SellPacketValidation check_cuda(SlicedEllComputeView view, at::Device device,
                                const SellPacketComponents *components = nullptr) {
    const c10::cuda::CUDAGuard guard(device);
    const auto stream = c10::cuda::getCurrentCUDAStream(device.index());
    const size_t seen = view.physical_to_logical ? size_t(view.shape.rows)*sizeof(uint32_t) : 0;
    auto workspace = at::empty({int64_t(sizeof(SellPacketValidation) + seen)},
                               at::TensorOptions().device(device).dtype(at::kByte));
    SellPacketValidation result;
    C10_CUDA_CHECK(detail::validate_sell_cuda(view, components,
                  static_cast<SellPacketValidation *>(workspace.mutable_data_ptr()), &result, stream.stream()));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
    return result;
}

void require_array(const at::Tensor &a, at::Device device, const char *name) {
    TORCH_CHECK(a.defined() && a.layout() == at::kStrided && a.dim() == 1 &&
                a.device() == device && !a.requires_grad() && !a.is_neg() && !a.is_conj(),
                "SELL ", name, " must be a rank-one strided tensor on ", device,
                " with fixed values");
}

SellIndexArray indices(const at::Tensor &src) {
    if (!src.defined()) return {};
    SellIndexType type;
    switch (src.scalar_type()) {
    case at::kLong: type = SellIndexType::i64; break;
    case at::kInt: type = SellIndexType::i32; break;
    case at::kUInt32: type = SellIndexType::u32; break;
    case at::kShort: type = SellIndexType::i16; break;
    case at::kUInt16: type = SellIndexType::u16; break;
    default: TORCH_CHECK(false, "SELL indices must use int16, uint16, int32, uint32 or int64");
    }
    return {src.const_data_ptr(), size_t(src.stride(0)), type};
}

template<class Index>
void pack_indices(SellIndexArray src, const void *out, size_t count, bool column = false) {
    for (size_t i = 0; i < count; ++i)
        TORCH_CHECK(!detail::pack_sell_index<Index>(src, out, i, column), "SELL index is out of range");
}

void pack_host(const SlicedEllComputeView &a, const SellPacketComponents &src) {
    const auto s = a.shape;
    pack_indices<uint32_t>(src.row_offsets, a.slice_row_offsets, size_t(s.slice_count) + 1);
    pack_indices<uint32_t>(src.widths, a.slice_widths, s.slice_count);
    pack_indices<uint32_t>(src.slot_offsets, a.slice_slot_offsets, s.slice_count);
    if (a.column_bytes == sizeof(uint16_t)) pack_indices<uint16_t>(src.columns, a.col_idx, s.slots, true);
    else pack_indices<uint32_t>(src.columns, a.col_idx, s.slots, true);
    if (s.slots) {
        auto *out = static_cast<unsigned char *>(const_cast<void *>(a.val));
        const auto *values = static_cast<const unsigned char *>(src.values);
        const size_t bytes = a.value_bytes;
        if (src.value_stride == 1) __builtin_memcpy(out, values, s.slots*bytes);
        else for (size_t i = 0; i < s.slots; ++i)
            __builtin_memcpy(out + i*bytes, values + i*src.value_stride*bytes, bytes);
    }
    if (a.physical_to_logical) pack_indices<uint32_t>(src.row_map, a.physical_to_logical, s.rows);
}

} // namespace

SellPacketStorage::SellPacketStorage(SlicedEllLayout layout, at::Tensor payload,
                                     bool row_map, uint32_t column_base)
    : layout(layout), payload(static_cast<at::Tensor &&>(payload)),
      resident(bind_view(layout, this->payload.const_data_ptr(), size_t(this->payload.numel()),
                         row_map, column_base)),
      column_base(column_base), version(this->payload.is_inference() ? 0 : this->payload._version()),
      row_map(row_map), torch_cuda_allocation(this->payload.is_cuda() &&
          this->payload.storage().allocator() == c10::cuda::CUDACachingAllocator::get()) {}

SlicedEllComputeView SellPacketStorage::bind(const void *data) const {
    if (data == resident.slice_row_offsets) return resident;
    return bind_view(layout, data, size_t(payload.numel()), row_map, column_base);
}

void SellPacketStorage::mark_ready(c10::cuda::CUDAStream stream) {
    ready.record(stream);
    writer = stream.stream();
}

void SellPacketStorage::wait(c10::cuda::CUDAStream reader) {
    check_immutable();
    if (ready.isCreated() && reader.stream() != writer) ready.block(reader);
    if (torch_cuda_allocation)
        c10::cuda::CUDACachingAllocator::recordStream(payload.storage().data_ptr(), reader);
}

void SellPacketStorage::check_immutable() const {
    TORCH_CHECK(payload.is_inference() || payload._version() == version,
                "prepared SELL packet storage was modified");
}

SellPacket::SellPacket() noexcept = default;
SellPacket::~SellPacket() = default;
SellPacket::SellPacket(const SellPacket &) = default;
SellPacket::SellPacket(SellPacket &&) noexcept = default;
SellPacket &SellPacket::operator=(const SellPacket &) = default;
SellPacket &SellPacket::operator=(SellPacket &&) noexcept = default;
SellPacket::SellPacket(c10::intrusive_ptr<SellPacketStorage> storage)
    : storage_(static_cast<c10::intrusive_ptr<SellPacketStorage> &&>(storage)) {}

bool SellPacket::defined() const noexcept { return bool(storage_); }
const void *SellPacket::data() const noexcept {
    return storage_ ? storage_->payload.const_data_ptr() : nullptr;
}
size_t SellPacket::bytes() const noexcept {
    return storage_ ? size_t(storage_->payload.numel()) : 0;
}
bool SellPacket::is_pinned() const {
    return storage_ && storage_->payload.device().is_cpu() && storage_->payload.is_pinned();
}
at::Device SellPacket::device() const {
    TORCH_CHECK(storage_, "undefined SELL packet");
    return storage_->payload.device();
}

SellPacket SellPacket::pin_memory() const {
    TORCH_CHECK(storage_ && device().is_cpu(), "only CPU SELL packets can be pinned");
    storage_->check_immutable();
    if (is_pinned()) return *this;
    const auto &source = storage_->payload;
    auto out = at::empty(source.sizes(), source.options().pinned_memory(true));
    out.copy_(source);
    return SellPacket(c10::make_intrusive<SellPacketStorage>(storage_->layout, static_cast<at::Tensor &&>(out),
                                                            storage_->row_map, storage_->column_base));
}

SellPacket SellPacket::to(at::Device target, bool non_blocking, bool copy) const {
    TORCH_CHECK(storage_, "undefined SELL packet");
    TORCH_CHECK(target.is_cpu() || target.is_cuda(), "SELL supports CPU and CUDA storage");
    if (target.is_cuda() && !target.has_index()) target = at::Device(at::kCUDA, c10::cuda::current_device());
    if (target.is_cpu()) target = at::Device(at::kCPU);
    storage_->check_immutable();
    if (!copy && target == device()) return *this;

    auto source = storage_->payload;
    if (source.is_cuda()) storage_->wait(c10::cuda::getCurrentCUDAStream(source.get_device()));
    if (non_blocking && target.is_cuda() && source.device().is_cpu() &&
        source.storage().allocator() != at::cuda::getCachingHostAllocator()) {
        auto pinned = at::empty(source.sizes(), source.options().pinned_memory(true));
        pinned.copy_(source);
        source = static_cast<at::Tensor &&>(pinned);
    }
    const auto out = source.to(target, at::kByte, non_blocking && target.is_cuda(), copy);
    auto owner = c10::make_intrusive<SellPacketStorage>(storage_->layout, out,
                                                       storage_->row_map, storage_->column_base);
    if (out.is_cuda()) owner->mark_ready(c10::cuda::getCurrentCUDAStream(out.get_device()));
    return SellPacket(owner);
}

SellPacket prepare_sell(const at::Tensor &input, SlicedEllShape shape, at::ScalarType values,
                        at::ScalarType columns, bool row_map, int64_t column_base) {
    TORCH_CHECK(input.defined() && (input.device().is_cpu() || input.is_cuda()),
                "SELL packet storage must be on CPU or CUDA");
    require_array(input, input.device(), "packet storage");
    TORCH_CHECK(input.scalar_type() == at::kByte && input.is_contiguous(),
                "SELL packet storage must be contiguous uint8");
    if (input.is_cuda())
        TORCH_CHECK(input.storage().allocator() == c10::cuda::CUDACachingAllocator::get(),
                    "resident CUDA SELL packet storage must be owned by Torch");
    const auto layout = prepare_layout(shape, values, columns);
    const auto base = u32(column_base, "column_base");
    const size_t bytes = payload_bytes(layout, row_map);
    TORCH_CHECK(size_t(input.numel()) >= bytes, "SELL packet storage is too short");
    auto payload = input.narrow(0, 0, int64_t(bytes));
    if (!payload.is_cuda()) {
        const auto *allocator = payload.storage().allocator();
        if (allocator != c10::GetCPUAllocator() && allocator != at::cuda::getCachingHostAllocator())
            payload = payload.clone();
    }
    const auto view = bind_view(layout, payload.const_data_ptr(), bytes, row_map, base);
    validate_result(payload.is_cuda() ? check_cuda(view, payload.device()) : check_host(view), shape.nnz);
    return SellPacket(c10::make_intrusive<SellPacketStorage>(layout, payload, row_map, base));
}

SellPacket prepare_sell(memory::StripedBuffer &&buffer, size_t offset, SlicedEllShape shape,
                        at::ScalarType values, at::ScalarType columns,
                        const memory::cuda::Stream &producer, bool row_map, int64_t column_base) {
    TORCH_CHECK(buffer.device() == producer.device(), "SELL packet producer must use its CUDA device");
    const auto layout = prepare_layout(shape, values, columns);
    const auto base = u32(column_base, "column_base");
    const size_t bytes = payload_bytes(layout, row_map);
    TORCH_CHECK(offset <= buffer.bytes() && bytes <= buffer.bytes() - offset,
                "SELL packet exceeds StripedBuffer capacity");
    const auto view = buffer.view().subview(offset, bytes);
    bind_view(layout, view.data, bytes, row_map, base);
    struct Allocation final : c10::intrusive_ptr_target {
        explicit Allocation(memory::StripedBuffer &&buffer)
            : buffer(static_cast<memory::StripedBuffer &&>(buffer)) {}
        memory::StripedBuffer buffer;
    };
    auto allocation = c10::make_intrusive<Allocation>(static_cast<memory::StripedBuffer &&>(buffer));
    const auto device = at::Device(at::kCUDA, c10::DeviceIndex(view.device));
    // The native cudaMalloc owner releases through cudaFree after its last alias.
    const auto payload = at::from_blob(view.data, {int64_t(bytes)}, [allocation](void *) { (void)allocation; },
                                       at::TensorOptions().device(device).dtype(at::kByte));
    auto storage = c10::make_intrusive<SellPacketStorage>(layout, payload, row_map, base);
    storage->mark_ready(c10::cuda::getStreamFromExternal(producer.get(), device.index()));
    return SellPacket(storage);
}

SellPacket prepare_sell(const at::Tensor &rows, const at::Tensor &widths, const at::Tensor &offsets,
                        const at::Tensor &columns, const at::Tensor &values, at::IntArrayRef size,
                        int64_t nnz, const at::Tensor &row_map, int64_t column_base) {
    TORCH_CHECK(values.defined() && (values.device().is_cpu() || values.is_cuda()),
                "SELL values must be on CPU or CUDA");
    TORCH_CHECK(size.size() == 2, "SELL size must specify rows and columns");
    const auto device = values.device();
    require_array(rows, device, "slice_row_offsets");
    require_array(widths, device, "slice_widths");
    require_array(offsets, device, "slice_slot_offsets");
    require_array(columns, device, "column_slots");
    require_array(values, device, "value_slots");
    if (row_map.defined()) require_array(row_map, device, "row_map");
    const auto base = u32(column_base, "column_base");
    const unsigned m = u32(size[0], "rows"), k = u32(size[1], "columns");
    const unsigned n = u32(widths.numel(), "slice count");
    TORCH_CHECK(rows.numel() == int64_t(n) + 1 && offsets.numel() == n &&
                columns.numel() == values.numel() &&
                (!row_map.defined() || row_map.numel() == m), "SELL component lengths do not match");
    SlicedEllShape shape{m, k, u32(nnz, "nnz"), n, 0, size_t(values.numel())};
    const auto column_type = columns.scalar_type() == at::kUInt16 || columns.scalar_type() == at::kShort
        ? at::kUInt16 : at::kUInt32;
    auto layout = prepare_layout(shape, values.scalar_type(), column_type);
    const SellPacketComponents input{indices(rows), indices(widths), indices(offsets), indices(columns),
                                     indices(row_map), values.const_data_ptr(), size_t(values.stride(0))};
    const bool has_map = row_map.defined();
    const auto bytes = payload_bytes(layout, has_map);
    auto payload = at::zeros({int64_t(bytes)}, at::TensorOptions().device(device).dtype(at::kByte));
    const auto view = bind_view(layout, payload.mutable_data_ptr(), bytes, has_map, base);
    SellPacketValidation result;
    if (device.is_cuda()) result = check_cuda(view, device, &input);
    else {
        pack_host(view, input);
        result = check_host(view);
    }
    shape.slice_rows = validate_result(result, shape.nnz);
    if (shape.slice_rows) layout = prepare_layout(shape, values.scalar_type(), column_type);
    return SellPacket(c10::make_intrusive<SellPacketStorage>(layout, payload, has_map, base));
}

} // namespace cellerator::tensor

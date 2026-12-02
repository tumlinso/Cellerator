#pragma once

#include <Cellerator/tensor/base/sliced_ell_binding.cuh>

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>

namespace cellerator::memory {
class StripedBuffer;
namespace cuda { class Stream; }
}

namespace cellerator::tensor {

namespace detail {
struct SellPacketStorage;
}

class SellPacket final {
public:
    SellPacket() noexcept;
    ~SellPacket();
    SellPacket(const SellPacket &);
    SellPacket(SellPacket &&) noexcept;
    SellPacket &operator=(const SellPacket &);
    SellPacket &operator=(SellPacket &&) noexcept;

    bool defined() const noexcept;
    const void *data() const noexcept;
    size_t bytes() const noexcept;
    bool is_pinned() const;
    at::Device device() const;
    SellPacket pin_memory() const;
    SellPacket to(at::Device device, bool non_blocking = false, bool copy = false) const;

private:
    explicit SellPacket(c10::intrusive_ptr<detail::SellPacketStorage> storage);
    c10::intrusive_ptr<detail::SellPacketStorage> storage_;

    friend class SellTensor;
    friend SellPacket prepare_sell(const at::Tensor &, base::device::SlicedEllShape,
                                   at::ScalarType, at::ScalarType, bool, int64_t);
    friend SellPacket prepare_sell(memory::StripedBuffer &&, size_t, base::device::SlicedEllShape,
                                   at::ScalarType, at::ScalarType, const memory::cuda::Stream &,
                                   bool, int64_t);
    friend SellPacket prepare_sell(const at::Tensor &, const at::Tensor &, const at::Tensor &,
                                   const at::Tensor &, const at::Tensor &, at::IntArrayRef,
                                   int64_t, const at::Tensor &, int64_t);
};

// For staged tensors, acquire returns the complete packet in device memory and
// orders it before reader. Release orders recycling after work already enqueued
// on reader. Every successful acquire is matched by release on the same thread.
class SellResidency : public c10::intrusive_ptr_target {
public:
    virtual const void *acquire(c10::cuda::CUDAStream reader) = 0;
    virtual void release(c10::cuda::CUDAStream reader) noexcept = 0;
};

class SellTensor final {
public:
    SellTensor() noexcept = default;
    bool defined() const noexcept { return packet_.defined(); }
    at::IntArrayRef sizes() const noexcept { return {sizes_, 2}; }
    int64_t size(int64_t dim) const;
    int64_t nnz() const noexcept;
    int64_t slots() const noexcept;
    int64_t column_base() const noexcept;
    at::ScalarType scalar_type() const noexcept;
    at::Device device() const noexcept { return device_; }
    bool requires_grad() const noexcept { return false; }
    SellPacket packet() const { return packet_; }
    SellTensor t() const;
    SellTensor to(at::Device device, bool non_blocking = false, bool copy = false) const;

    at::Tensor mm(const at::Tensor &other) const;
    at::Tensor to_dense() const;

    // Physical components in packet order, including for a transposed alias.
    // Each returned tensor owns independent storage.
    at::Tensor slice_row_offsets() const;
    at::Tensor slice_widths() const;
    at::Tensor slice_slot_offsets() const;
    at::Tensor column_slots() const;
    at::Tensor value_slots() const;
    at::Tensor row_map() const;

    // Dispatcher entry used when ATen already owns the autograd frame.
    at::Tensor mm_dispatch(const at::Tensor &other, bool sell_first) const;

private:
    enum class Component { rows, widths, offsets, columns, values, permutation };
    SellTensor(const SellPacket &packet, at::Device device,
               c10::intrusive_ptr<SellResidency> residency = {});
    at::Tensor component(Component component) const;

    SellPacket packet_;
    c10::intrusive_ptr<SellResidency> residency_;
    at::Device device_{at::kCPU};
    int64_t sizes_[2]{};
    bool transposed_ = false;

    friend SellTensor sparse_sell_tensor(const SellPacket &packet, at::Device device);
    friend SellTensor sparse_sell_tensor(const SellPacket &packet, at::Device device,
                                         c10::intrusive_ptr<SellResidency> residency);
};

// Validate already packed bytes in their placement. Keep aliases of owned
// storage immutable and order initialization before construction. CPU bytes
// with an unrecognized owner are copied to aligned storage. CUDA validation
// waits for a compact status result on the current stream.
// The uint32 physical-to-logical row map, when present, begins immediately
// after the aligned SELL component span. Pad the complete payload span to
// SlicedEllLayout alignment.
SellPacket prepare_sell(const at::Tensor &payload, base::device::SlicedEllShape shape,
                        at::ScalarType value_dtype, at::ScalarType column_dtype,
                        bool row_map = false, int64_t column_base = 0);

// Take ownership of a device allocation containing a valid prepared packet.
// The producer stream must order all initial writes before this call. The
// packet retains the buffer at its original address. Prior write aliases must
// remain immutable for the packet lifetime. Retain any asynchronous transfer
// source until the producer's transfer completes.
SellPacket prepare_sell(memory::StripedBuffer &&buffer, size_t offset,
                        base::device::SlicedEllShape shape,
                        at::ScalarType value_dtype, at::ScalarType column_dtype,
                        const memory::cuda::Stream &producer,
                        bool row_map = false, int64_t column_base = 0);

// Combine component arrays into an owned packed allocation on their device.
// Column slots use -1 or the largest unsigned column code as padding.
// CUDA preparation waits for a compact validation result on the current stream.
SellPacket prepare_sell(const at::Tensor &slice_row_offsets, const at::Tensor &slice_widths,
                        const at::Tensor &slice_slot_offsets, const at::Tensor &column_slots,
                        const at::Tensor &value_slots, at::IntArrayRef size, int64_t nnz,
                        const at::Tensor &row_map = {}, int64_t column_base = 0);

SellTensor sparse_sell_tensor(const SellPacket &packet);
SellTensor sparse_sell_tensor(const SellPacket &packet, at::Device device);
SellTensor sparse_sell_tensor(const SellPacket &packet, at::Device device,
                              c10::intrusive_ptr<SellResidency> residency);
SellTensor sparse_sell_tensor(const at::Tensor &slice_row_offsets, const at::Tensor &slice_widths,
                              const at::Tensor &slice_slot_offsets, const at::Tensor &column_slots,
                              const at::Tensor &value_slots, at::IntArrayRef size, int64_t nnz,
                              const at::Tensor &row_map = {}, int64_t column_base = 0);
SellTensor sparse_sell_tensor(const at::Tensor &slice_row_offsets, const at::Tensor &slice_widths,
                              const at::Tensor &slice_slot_offsets, const at::Tensor &column_slots,
                              const at::Tensor &value_slots, at::IntArrayRef size, int64_t nnz,
                              at::Device device, const at::Tensor &row_map = {},
                              int64_t column_base = 0);

} // namespace cellerator::tensor

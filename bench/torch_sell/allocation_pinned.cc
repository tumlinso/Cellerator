// Benchmark-only bridge for preparing a pinned copy of an existing SELL packet.
#include <Cellerator/tensor/torch_sell.hh>
#include <ATen/ops/empty.h>
#include <torch/csrc/utils/pybind.h>

namespace ct = cellerator::tensor;
namespace py = pybind11;

PYBIND11_MODULE(_allocation_pinned, module) {
    module.def("pin", [](const ct::SellPacket &packet, unsigned rows, unsigned columns,
                          unsigned entries, unsigned slice_rows, size_t slots) {
        TORCH_CHECK(packet.device().is_cpu() && slice_rows && rows%slice_rows == 0,
                    "expected an existing CPU SELL packet made of whole slices");
        auto bytes = at::empty({int64_t(packet.bytes())}, at::TensorOptions().device(at::kCPU)
                              .dtype(at::kByte).pinned_memory(true));
        __builtin_memcpy(bytes.mutable_data_ptr(), packet.data(), packet.bytes());
        auto pinned = ct::prepare_sell(bytes, {rows, columns, entries, rows/slice_rows, slice_rows, slots},
                                       at::kFloat, at::kUInt16, true);
        TORCH_CHECK(pinned.is_pinned() && pinned.bytes() == packet.bytes(),
                    "pinned SELL copy has different storage requirements");
        return pinned;
    });
}

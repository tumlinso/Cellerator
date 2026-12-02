#include <Cellerator/tensor/torch_batches.hh>
#include <Cellerator/tensor/torch_planned_batches.hh>
#include <Cellerator/tensor/torch_sell.hh>

#include <torch/csrc/utils/pybind.h>

namespace py = pybind11;
namespace ct = cellerator::tensor;

namespace {

struct PacketArguments {
    ct::SellPacket *data;
    explicit PacketArguments(size_t count) : data(count ? new ct::SellPacket[count] : nullptr) {}
    ~PacketArguments() { delete[] data; }
    PacketArguments(const PacketArguments &) = delete;
    PacketArguments &operator=(const PacketArguments &) = delete;
};

} // namespace

PYBIND11_MODULE(_torch_sell, m) {
    m.doc() = "Torch bindings for prepared Cellerator tensors";

    py::class_<ct::SellPacket>(m, "SellPacket")
        .def("bytes", &ct::SellPacket::bytes)
        .def("is_pinned", &ct::SellPacket::is_pinned)
        .def("pin_memory", &ct::SellPacket::pin_memory, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("device", &ct::SellPacket::device)
        .def("to", [](const ct::SellPacket &packet, py::handle device,
                      bool non_blocking, bool copy) {
            const auto target = py::module_::import("torch").attr("device")(device).cast<at::Device>();
            const py::gil_scoped_release release;
            return packet.to(target, non_blocking, copy);
        }, py::arg("device"), py::arg("non_blocking") = false, py::arg("copy") = false);

    py::class_<ct::SellTensor>(m, "_SellHandle")
        .def("sizes", &ct::SellTensor::sizes)
        .def("dtype", &ct::SellTensor::scalar_type)
        .def("device", &ct::SellTensor::device)
        .def("nnz", &ct::SellTensor::nnz)
        .def("slots", &ct::SellTensor::slots)
        .def("column_base", &ct::SellTensor::column_base)
        .def("packet", &ct::SellTensor::packet, py::return_value_policy::copy)
        .def("t", &ct::SellTensor::t)
        .def("to", &ct::SellTensor::to, py::call_guard<py::gil_scoped_release>())
        .def("mm_dispatch", &ct::SellTensor::mm_dispatch)
        .def("to_dense", &ct::SellTensor::to_dense, py::call_guard<py::gil_scoped_release>())
        .def("slice_row_offsets", &ct::SellTensor::slice_row_offsets)
        .def("slice_widths", &ct::SellTensor::slice_widths)
        .def("slice_slot_offsets", &ct::SellTensor::slice_slot_offsets)
        .def("column_slots", &ct::SellTensor::column_slots)
        .def("value_slots", &ct::SellTensor::value_slots)
        .def("row_map", &ct::SellTensor::row_map);

    m.def("prepare_sell", [](const at::Tensor &rows, const at::Tensor &widths,
              const at::Tensor &offsets, const at::Tensor &columns, const at::Tensor &values,
              at::IntArrayRef size, int64_t nnz, py::handle row_map, int64_t column_base) {
        const auto order = row_map.is_none() ? at::Tensor{} : row_map.cast<at::Tensor>();
        const py::gil_scoped_release release;
        return ct::prepare_sell(rows, widths, offsets, columns, values, size, nnz, order, column_base);
    });
    m.def("from_packet", [](const ct::SellPacket &packet, py::handle device) {
        const auto target = device.is_none() ? packet.device() : device.cast<at::Device>();
        const py::gil_scoped_release release;
        return ct::sparse_sell_tensor(packet, target);
    });

    py::class_<ct::SellBatches>(m, "SellBatches")
        .def(py::init<at::Device, size_t>())
        .def("prefetch", &ct::SellBatches::prefetch, py::call_guard<py::gil_scoped_release>())
        .def("bind", &ct::SellBatches::bind, py::call_guard<py::gil_scoped_release>())
        .def("close", &ct::SellBatches::close, py::call_guard<py::gil_scoped_release>());

    py::class_<ct::SellPlannedBatches>(m, "_SellPlannedBatches")
        .def(py::init([](at::Device device, size_t arena_bytes, size_t lookahead, py::object packets) {
            if (!PySequence_Check(packets.ptr()))
                throw py::type_error("scheduled SELL batches require a finite sequence of prepared packets");
            const auto sequence = py::reinterpret_borrow<py::sequence>(packets);
            const size_t count = sequence.size();
            PacketArguments args(count);
            for (size_t i = 0; i < count; ++i) args.data[i] = sequence[i].cast<ct::SellPacket>();
            const py::gil_scoped_release release;
            return new ct::SellPlannedBatches(device, arena_bytes, lookahead, args.data, count);
        }))
        .def("next", [](ct::SellPlannedBatches &batches) -> py::object {
            ct::SellTensor tensor;
            {
                const py::gil_scoped_release release;
                tensor = batches.next();
            }
            return tensor.defined() ? py::cast(static_cast<ct::SellTensor &&>(tensor)) : py::none();
        })
        .def("close", &ct::SellPlannedBatches::close, py::call_guard<py::gil_scoped_release>());
}

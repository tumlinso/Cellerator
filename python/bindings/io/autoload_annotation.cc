#include <Cellerator/io/autoload.hh>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace io = cellerator::io;
namespace autoload = io::autoload;

void check_autoload_status(io::Status, const char *);
py::dtype autoload_dtype(io::ScalarType);

namespace {

py::ssize_t extent(size_t n) {
    if (n > size_t(PTRDIFF_MAX)) check_autoload_status(io::Status::capacity, "annotation size");
    return py::ssize_t(n);
}

py::object string_from_utf8(const char *text, size_t n) {
    auto *obj = PyUnicode_DecodeUTF8(n ? text : "", extent(n), "surrogateescape");
    if (!obj) throw py::error_already_set();
    return py::reinterpret_steal<py::object>(obj);
}

} // namespace

py::list autoload_annotation_names(autoload::Dataset &ds, size_t source, io::Axis axis,
                                   autoload::Snapshot snapshot) {
    io::AxisRequirements sizes;
    io::Status status;
    {
        py::gil_scoped_release release;
        status = ds.annotation_schema(source, axis, {}, &sizes, snapshot);
    }
    check_autoload_status(status, "size annotation schema");
    if (sizes.rows >= size_t(PTRDIFF_MAX) || sizes.fields >= size_t(PTRDIFF_MAX))
        check_autoload_status(io::Status::capacity, "annotation schema offsets");
    py::array_t<uint64_t> rows(extent(sizes.rows+1)), fields(extent(sizes.fields+1));
    py::array_t<char> bytes(extent(sizes.text_bytes));
    auto *r = rows.mutable_data(), *f = fields.mutable_data();
    auto *p = bytes.mutable_data();
    io::AxisBuffers buffers{r, sizes.rows+1, f, sizes.fields+1, p, sizes.text_bytes};
    {
        py::gil_scoped_release release;
        status = ds.annotation_schema(source, axis, buffers, &sizes, snapshot);
    }
    check_autoload_status(status, "read annotation schema");
    py::list result;
    for (size_t i = 0; i < sizes.fields; ++i) result.append(string_from_utf8(p+f[i], f[i+1]-f[i]));
    return result;
}

py::dict autoload_annotation(autoload::Dataset &ds, size_t source, io::Axis axis,
                             const char *name, io::Range range, autoload::Snapshot snapshot) {
    using namespace py::literals;
    io::AnnotationRequirements sizes;
    io::Status status;
    {
        py::gil_scoped_release release;
        status = ds.annotation(source, axis, name, range, {}, &sizes, snapshot);
    }
    check_autoload_status(status, "size annotation column");
    if (sizes.rows >= size_t(PTRDIFF_MAX)) check_autoload_status(io::Status::capacity, "annotation offsets");
    py::array_t<uint8_t> validity(extent(sizes.rows));
    py::array_t<uint64_t> offsets;
    py::array values;
    const bool text = sizes.kind == io::AnnotationKind::text;
    if (text) {
        offsets = py::array_t<uint64_t>(extent(sizes.rows+1));
        values = py::array_t<char>(extent(sizes.value_bytes));
    } else {
        values = py::array(autoload_dtype(sizes.value), extent(sizes.rows));
    }
    auto *offset_data = text ? offsets.mutable_data() : nullptr;
    auto *valid = validity.mutable_data();
    auto *p = static_cast<char *>(values.mutable_data());
    const io::AnnotationBuffers buffers{p, sizes.value_bytes, offset_data, text ? sizes.rows+1 : 0,
                                        valid, sizes.rows};
    {
        py::gil_scoped_release release;
        status = ds.annotation(source, axis, name, range, buffers, &sizes, snapshot);
    }
    check_autoload_status(status, "read annotation column");
    py::object result = values;
    if (text) {
        py::list strings;
        for (size_t i = 0; i < sizes.rows; ++i) {
            if (valid[i]) strings.append(string_from_utf8(p+offset_data[i], offset_data[i+1]-offset_data[i]));
            else strings.append(py::none());
        }
        result = strings;
    }
    return py::dict("values"_a=result, "validity"_a=validity, "categorical"_a=sizes.categorical,
                    "ordered"_a=sizes.ordered, "missing_is_nan"_a=sizes.missing_is_nan);
}

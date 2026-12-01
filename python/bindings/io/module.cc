#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include <Cellerator/io/buffers.hh>
#ifdef CELLERATOR_IO_PYTHON_PREPROCESS
#include <Cellerator/tensor/detail/native_views.hh>
#include <pybind11/numpy.h>
#endif
#include <pybind11/pybind11.h>

import cellerator.io;
#ifdef CELLERATOR_IO_PYTHON_PREPROCESS
import cellerator.preprocess;
#endif

namespace py = pybind11;
namespace io = cellerator::io;

#ifdef CELLERATOR_IO_PYTHON_AUTOLOAD
void bind_autoload(py::module_ &);
#ifdef CELLERATOR_IO_PYTHON_NATIVE
void bind_open_collection(py::module_ &);
#endif
#endif

namespace {

[[noreturn]] void raise(PyObject *type, const char *message) {
    py::gil_scoped_acquire acquire;
    PyErr_SetString(type, message);
    throw py::error_already_set();
}

void check(io::Status status, const char *action) {
    const char *message;
    PyObject *type = PyExc_ValueError;
    switch (status) {
    case io::Status::ok: return;
    case io::Status::invalid_argument: message = "invalid argument"; break;
    case io::Status::unsupported: message = "unsupported format or selection"; break;
    case io::Status::capacity: type = PyExc_MemoryError; message = "insufficient capacity"; break;
    case io::Status::not_ready: type = PyExc_RuntimeError; message = "source is not ready"; break;
    case io::Status::end: type = PyExc_OSError; message = "unexpected end of source"; break;
    case io::Status::stale: message = "the source or its index is stale"; break;
    case io::Status::invalid_data: message = "invalid data or index"; break;
    case io::Status::io_error: type = PyExc_OSError; message = "I/O error"; break;
    default: type = PyExc_RuntimeError; message = "unknown I/O status"; break;
    }
    py::gil_scoped_acquire acquire;
    PyErr_Format(type, "%s: %s", action, message);
    throw py::error_already_set();
}

const char *text(py::handle bytes) {
    if (bytes.is_none()) return nullptr;
    char *str;
    if (PyBytes_AsStringAndSize(bytes.ptr(), &str, nullptr) < 0) throw py::error_already_set();
    return str;
}

#ifdef CELLERATOR_IO_PYTHON_PREPROCESS
constexpr size_t batch_byte_target = 64u*1024u*1024u;

struct HostStorage {
    unsigned char *data = nullptr;
    size_t bytes = 0;

    HostStorage() = default;
    ~HostStorage() { clear(); }
    HostStorage(const HostStorage &) = delete;
    HostStorage &operator=(const HostStorage &) = delete;

    void clear() noexcept {
        free(data);
        data = nullptr;
        bytes = 0;
    }

    void reserve(size_t capacity) {
        if (capacity <= bytes) return;
        clear();
        data = static_cast<unsigned char *>(malloc(capacity));
        if (!data) raise(PyExc_MemoryError, "could not provision native workspace");
        bytes = capacity;
    }
};
#endif

// The open selection has a stable address. The optional consumer owns one
// serial worker and keeps its largest workspace across calls.
class BackedMatrix {
public:
    BackedMatrix(py::bytes path, py::object index_path, py::object array) {
        const char *filename = text(path);
        const io::OpenOptions opt{.array = text(array), .index_path = text(index_path)};
        py::gil_scoped_release release;
        check(io::open_matrix(filename, opt, &file_), "open_matrix");
    }

    bool closed() const noexcept { return !file_.info().generation; }

    io::MatrixInfo info() const {
        if (closed()) raise(PyExc_RuntimeError, "backed matrix is closed");
        return file_.info();
    }

    void close() {
#ifdef CELLERATOR_IO_PYTHON_PREPROCESS
        if (busy_) raise(PyExc_RuntimeError, "backed matrix is in use");
        worker_.close();
        input_.clear();
        features_.clear();
#endif
        file_.close();
    }

#ifdef CELLERATOR_IO_PYTHON_PREPROCESS
    // Called with the GIL. Keep the file and worker live across a released-GIL
    // scan and reject a concurrent scan or close on this handle.
    class Use {
    public:
        explicit Use(BackedMatrix &matrix) : matrix_(matrix) {
            if (matrix_.busy_) raise(PyExc_RuntimeError, "backed matrix is in use");
            matrix_.busy_ = true;
        }
        ~Use() { matrix_.busy_ = false; }
        Use(const Use &) = delete;
        Use &operator=(const Use &) = delete;

    private:
        BackedMatrix &matrix_;
    };

    io::Source source() {
        auto s = worker_.source();
        if (!s.context) {
            check(worker_.prepare(file_), "prepare matrix reader");
            s = worker_.source();
        }
        if (!s.prepare || !s.read_into)
            raise(PyExc_ValueError, "preliminary preprocessing requires a seekable matrix");
        return s;
    }

    io::Destination provision(const io::ReadPlan &plan, size_t bytes) {
        if (bytes > input_.bytes) {
            const size_t growth = input_.bytes < batch_byte_target/2 ? 2*input_.bytes : batch_byte_target;
            input_.reserve(growth > bytes ? growth : bytes);
        }
        auto *indices = input_.data + plan.value_bytes;
        return {{input_.data, indices, indices + plan.index_bytes,
                 plan.value_bytes, plan.index_bytes, plan.offset_bytes}};
    }

    unsigned char *provision_features(size_t bytes) {
        features_.reserve(bytes);
        return features_.data;
    }
#endif

private:
    io::Matrix file_;
#ifdef CELLERATOR_IO_PYTHON_PREPROCESS
    io::ReadContext worker_;
    HostStorage input_, features_;
    bool busy_ = false;
#endif
};

const char *layout(const BackedMatrix &matrix) {
    switch (matrix.info().layout) {
    case io::Layout::dense: return "dense";
    case io::Layout::csr: return "csr";
    case io::Layout::csc: return "csc";
    }
    return "unknown";
}

#ifdef CELLERATOR_IO_PYTHON_PREPROCESS
namespace pp = cellerator::preprocess;
using cellerator::tensor::base::CompressedAxis;
using CellBlock = cellerator::tensor::base::CompressedView<int32_t, const double, int32_t>;

struct Axes {
    size_t cells, features;
    bool row_major;
};

Axes admit(const BackedMatrix &matrix, uint64_t batch_cells) {
    const auto m = matrix.info();
    const bool row = m.layout == io::Layout::csr;
    const auto major = row ? m.row_axis.role : m.column_axis.role;
    const auto minor = row ? m.column_axis.role : m.row_axis.role;
    if (!batch_cells) throw py::value_error("batch_cells must be positive");
    if ((!row && m.layout != io::Layout::csc) || major != io::AxisRole::cells ||
        minor != io::AxisRole::features || m.value != io::ScalarType::f64 ||
        m.index != io::ScalarType::i32 || m.offset != io::ScalarType::i32)
        throw py::value_error("preliminary preprocessing requires cell-major sparse float64 values and int32 indices and offsets");
    if (m.rows > uint64_t(PY_SSIZE_T_MAX) || m.columns > uint64_t(PY_SSIZE_T_MAX))
        throw py::value_error("matrix extents exceed the supported Python array size");
    return {size_t(row ? m.rows : m.columns), size_t(row ? m.columns : m.rows), row};
}

void check_numeric(pp::QcStatus status, const char *operation, size_t first) {
    if (status) return;
    const char *reason = status.code == pp::QcCode::invalid_value ? "invalid matrix value" :
        status.code == pp::QcCode::invalid_structure ? "noncanonical sparse structure" :
        "native preprocessing rejected the batch";
    py::gil_scoped_acquire acquire;
    PyErr_Format(PyExc_ValueError, "%s: %s in batch starting at cell %zu", operation, reason, first);
    throw py::error_already_set();
}

template<class Consume>
void scan(BackedMatrix &matrix, Axes axes, uint64_t batch_cells, Consume consume) {
    if (!axes.cells) return;
    const auto source = matrix.source();
    unsigned batches = 0;
    for (size_t first = 0; first < axes.cells;) {
        size_t count = batch_cells < axes.cells-first ? size_t(batch_cells) : axes.cells-first;
        io::ReadPlan plan;
        size_t bytes;
        for (;;) {
            const io::Range cells{first, count}, features{0, axes.features};
            const io::Block block = axes.row_major ? io::Block{cells, features} : io::Block{features, cells};
            check(source.prepare(source.context, block, &plan, nullptr), "size cell batch");
            if (__builtin_add_overflow(plan.value_bytes, plan.index_bytes, &bytes) ||
                __builtin_add_overflow(bytes, plan.offset_bytes, &bytes) || bytes > PTRDIFF_MAX)
                raise(PyExc_MemoryError, "cell batch exceeds host addressable storage");
            if (bytes <= batch_byte_target || count == 1) break;
            count /= 2;
        }

        const auto dest = matrix.provision(plan, bytes);
        io::MatrixView view;
        check(source.read_into(source.context, plan, dest, &view, nullptr), "read cell batch");
        CellBlock batch;
        if (!io::bind_compressed(view, &batch))
            raise(PyExc_RuntimeError, "native reader returned an incompatible sparse block");
        // A feature-by-cell CSC block has the same arrays as its cell-by-feature
        // CSR view. Give the numerical consumer cell rows without copying.
        if (!axes.row_major) {
            batch.structure.rows = count;
            batch.structure.cols = axes.features;
            batch.structure.axis = CompressedAxis::row;
        }
        consume(batch, first, count);
        first += count;
        if (++batches == 16) {
            py::gil_scoped_acquire acquire;
            if (PyErr_CheckSignals() < 0) throw py::error_already_set();
            batches = 0;
        }
    }
}

py::tuple qc(BackedMatrix &matrix, uint64_t batch_cells) {
    const auto axes = admit(matrix, batch_cells);
    const BackedMatrix::Use use(matrix);
    py::array_t<double> cell_total{py::ssize_t(axes.cells)}, gene_total{py::ssize_t(axes.features)};
    py::array_t<uint64_t> cell_detected{py::ssize_t(axes.cells)}, gene_detected{py::ssize_t(axes.features)};
    const pp::QcBuffers outputs{cell_total.mutable_data(), cell_detected.mutable_data(), axes.cells,
                               gene_total.mutable_data(), gene_detected.mutable_data(), axes.features};
    {
        py::gil_scoped_release release;
        pp::qc_zero(axes.cells, axes.features, 0, outputs);
        scan(matrix, axes, batch_cells, [&](CellBlock batch, size_t first, size_t count) {
            auto block = outputs;
            block.cell_total += first;
            block.cell_detected += first;
            block.cells_capacity = count;
            check_numeric(pp::qc_accumulate(batch, 0, count, {}, block, nullptr, 0), "qc", first);
        });
    }
    return py::make_tuple(cell_total, cell_detected, gene_total, gene_detected);
}

py::tuple mean_variance(BackedMatrix &matrix, uint64_t batch_cells) {
    const auto axes = admit(matrix, batch_cells);
    const BackedMatrix::Use use(matrix);
    py::array_t<double> mean{py::ssize_t(axes.features)}, variance{py::ssize_t(axes.features)};
    auto *var = variance.mutable_data();
    pp::StatsPartial total{0, axes.features, mean.mutable_data(), var, axes.features};
    {
        py::gil_scoped_release release;
        size_t bytes;
        const size_t active_features = axes.cells ? axes.features : 0;
        if (__builtin_mul_overflow(active_features, 2*sizeof(double) + sizeof(uint64_t), &bytes) ||
            bytes > PTRDIFF_MAX) raise(PyExc_MemoryError, "feature statistics scratch is too large");
        auto *m = reinterpret_cast<double *>(matrix.provision_features(bytes));
        auto *m2 = m ? m + axes.features : nullptr;
        auto *counts = m ? reinterpret_cast<uint64_t *>(m2 + axes.features) : nullptr;
        pp::StatsPartial partial{0, axes.features, m, m2, axes.features};
        scan(matrix, axes, batch_cells, [&](CellBlock batch, size_t first, size_t count) {
            check_numeric(pp::stats_partial(batch, 0, count, nullptr, partial, counts, axes.features),
                          "mean_variance", first);
            check_numeric(pp::stats_merge(total, partial), "mean_variance", first);
        });
        check_numeric(pp::stats_finish(total, var, axes.features), "mean_variance", 0);
    }
    return py::make_tuple(mean, variance);
}
#endif

} // namespace

PYBIND11_MODULE(_io, m) {
    m.doc() = "Native Cellerator backed matrix I/O";
#ifdef CELLERATOR_IO_PYTHON_AUTOLOAD
    bind_autoload(m);
#ifdef CELLERATOR_IO_PYTHON_NATIVE
    bind_open_collection(m);
#endif
#endif
    py::class_<BackedMatrix>(m, "Matrix", "An open native matrix selection")
        .def_property_readonly("shape", [](const BackedMatrix &a) {
            const auto info = a.info();
            return py::make_tuple(info.rows, info.columns);
        })
        .def_property_readonly("layout", layout)
        .def_property_readonly("closed", &BackedMatrix::closed)
        .def("close", &BackedMatrix::close)
        .def("__enter__", [](BackedMatrix &a) -> BackedMatrix & { a.info(); return a; },
             py::return_value_policy::reference)
        .def("__exit__", [](BackedMatrix &a, py::handle, py::handle, py::handle) { a.close(); });
    m.def("_open_matrix", [](py::bytes path, py::object index, py::object array) {
        return new BackedMatrix(path, index, array);
    }, py::return_value_policy::take_ownership);
#ifdef CELLERATOR_IO_PYTHON_PREPROCESS
    m.def("_qc", qc, "Preliminary native cell and gene QC");
    m.def("_mean_variance", mean_variance, "Preliminary native per-gene mean and sample variance");
#endif
}

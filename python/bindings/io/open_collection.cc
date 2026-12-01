#include <Cellerator/io/native.hh>

#include <stdlib.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace io = cellerator::io;
namespace native = io::native;

void check_autoload_status(io::Status, const char *);

namespace {

struct Workspace {
    native::ManifestEntry *entries = nullptr;
    native::CollectionSource *sources = nullptr;

    Workspace() = default;
    Workspace(const Workspace &) = delete;
    Workspace &operator=(const Workspace &) = delete;
    ~Workspace() { free(entries); free(sources); }
};

py::tuple collection_sources(py::bytes path, size_t workspace_bytes) {
    char *filename;
    if (PyBytes_AsStringAndSize(path.ptr(), &filename, nullptr) < 0) throw py::error_already_set();
    native::CollectionRequirements shape;
    io::Status status;
    {
        py::gil_scoped_release release;
        status = native::collection_requirements(filename, &shape);
    }
    check_autoload_status(status, "open_collection manifest");
    size_t entries_bytes = 0, sources_bytes = 0;
    if (__builtin_mul_overflow(shape.parts, sizeof(native::ManifestEntry), &entries_bytes) ||
        __builtin_mul_overflow(shape.source_capacity, sizeof(native::CollectionSource), &sources_bytes) ||
        entries_bytes > workspace_bytes || sources_bytes > workspace_bytes-entries_bytes)
        check_autoload_status(io::Status::capacity, "open_collection workspace");

    Workspace work;
    if (entries_bytes) work.entries = static_cast<native::ManifestEntry *>(malloc(entries_bytes));
    if (sources_bytes) work.sources = static_cast<native::CollectionSource *>(malloc(sources_bytes));
    if ((entries_bytes && !work.entries) || (sources_bytes && !work.sources))
        check_autoload_status(io::Status::capacity, "open_collection workspace");
    size_t count = 0;
    {
        py::gil_scoped_release release;
        status = native::read_collection(filename, shape, work.entries, shape.parts,
                                         work.sources, shape.source_capacity, &count);
    }
    check_autoload_status(status, "open_collection sources");
    if (!count) check_autoload_status(io::Status::not_ready, "open_collection sources");
    py::tuple selections(count);
    for (size_t i = 0; i < count; ++i) {
        const auto &source = work.sources[i];
        selections[i] = py::make_tuple(source.selection, source.canonical);
    }
    return py::make_tuple(shape.revision, selections);
}

} // namespace

void bind_open_collection(py::module_ &m) {
    m.def("_collection_sources", collection_sources);
}

#include <Cellerator/io/collection_read.hh>

#include <stdlib.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace io = cellerator::io;
namespace al = io::autoload;

void check_autoload_status(io::Status, const char *);

namespace {

struct Workspace {
    al::CellRun *cells = nullptr;
    al::CollectionRun *plans = nullptr;
    void *scratch = nullptr;
    uint64_t *map = nullptr;

    Workspace() = default;
    Workspace(const Workspace &) = delete;
    Workspace &operator=(const Workspace &) = delete;
    ~Workspace() { free(cells); free(plans); free(scratch); free(map); }
};

} // namespace

py::dict read_collection_cells(al::Dataset &dataset, py::sequence requested, size_t features,
                               bool verified, al::Snapshot snapshot) {
    Workspace work;
    const size_t count = requested.size();
    work.cells = static_cast<al::CellRun *>(calloc(count, sizeof(al::CellRun)));
    work.plans = static_cast<al::CollectionRun *>(calloc(count, sizeof(al::CollectionRun)));
    if (count && (!work.cells || !work.plans)) check_autoload_status(io::Status::capacity, "read_cells plan");
    py::tuple provenance(count);
    for (size_t i = 0; i < count; ++i) {
        const auto item = py::cast<py::sequence>(requested[i]);
        if (item.size() != 3) throw py::value_error("cell runs must contain (source, first, count)");
        auto &run = work.cells[i];
        run = {py::cast<size_t>(item[0]), {py::cast<uint64_t>(item[1]), py::cast<uint64_t>(item[2])}};
        provenance[i] = py::make_tuple(run.source, run.cells.first, run.cells.count);
    }

    al::CollectionRead plan;
    io::Status status;
    {
        py::gil_scoped_release release;
        status = al::prepare_cells(dataset, snapshot, features, verified, work.cells, count,
                                   work.plans, count, &plan);
    }
    check_autoload_status(status, "read_cells preparation");
    if (plan.scratch_bytes && posix_memalign(&work.scratch, 32, plan.scratch_bytes))
        check_autoload_status(io::Status::capacity, "read_cells scratch");
    if (plan.map_entries) {
        work.map = static_cast<uint64_t *>(calloc(plan.map_entries, sizeof(uint64_t)));
        if (!work.map) check_autoload_status(io::Status::capacity, "read_cells feature map");
    }
    py::array values(py::dtype("float16"), py::ssize_t(plan.plan.entries));
    py::array_t<uint32_t> indices(py::ssize_t(plan.plan.entries));
    py::array_t<uint64_t> offsets(py::ssize_t(plan.info.rows+1));
    io::Destination dest{{values.mutable_data(), indices.mutable_data(), offsets.mutable_data(),
                          plan.plan.value_bytes, plan.plan.index_bytes, plan.plan.offset_bytes}};
    io::MatrixView view;
    {
        py::gil_scoped_release release;
        status = al::read_cells(dataset, plan, dest, work.scratch, plan.scratch_bytes, work.map,
                                plan.map_entries, &view);
    }
    check_autoload_status(status, "read_cells transfer");
    py::dict out;
    out["layout"] = "csr";
    out["shape"] = py::make_tuple(plan.info.rows, plan.info.columns);
    out["values"] = values;
    out["indices"] = indices;
    out["offsets"] = offsets;
    out["runs"] = provenance;
    out["feature_source"] = features;
    out["generation"] = plan.snapshot.generation;
    out["revision"] = plan.snapshot.revision;
    out["validation"] = view.validation == io::Validation::source_verified ? "source_verified" : "slice_verified";
    return out;
}

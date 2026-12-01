#include <Cellerator/io/buffers.hh>
#include <Cellerator/io/autoload_providers.hh>
#include <filesystem>
#include <stdio.h>
#include <stdlib.h>

import cellerator.io;
import cellerator.io.anndata;

namespace io = cellerator::io;
namespace ad = anndatapp;
using io::Status;

namespace {

ad::AnnData fixture() {
    static constexpr float dense[]{0, 1, 2, 3, 4, 5}, csr[]{0, 2, 3, 4};
    static constexpr int32_t csr_indices[]{1, 1, 0, 1}, csc_offsets[]{0, 1, 3};
    static constexpr int64_t csr_offsets[]{0, 3, 3, 4}, csc_indices[]{1, 0, 0};
    static constexpr double csc[]{1, 4, 6};
    auto data = ad::AnnData::empty(3, 2);
    data.set_x(ad::Array::borrow_dense(dense, {3, 2}, {2, 1}));
    data.set_layer("X", ad::Array::borrow_sparse(ad::Layout::csr, 3, 2, 4, csr, csr_indices, csr_offsets));
    data.set_layer("csc", ad::Array::borrow_sparse(ad::Layout::csc, 3, 2, 3, csc, csc_indices, csc_offsets));
    return data;
}

bool verify(const char *path) {
    io::Matrix matrix;
    io::ReadContext worker;
    io::OpenOptions options{.allow_provisional = true, .column_axis = {27, io::AxisRole::features}};
    if (io::open_matrix(path, options, &matrix) != Status::ok ||
        worker.prepare(matrix, {.scratch_bytes=0}) != Status::invalid_argument ||
        worker.prepare(matrix, {.scratch_bytes=2u*1024u*1024u}) != Status::ok)
        return false;
    auto source = worker.source();
    if (source.info.rows != 3 || source.info.columns != 2 ||
        source.info.row_axis.role != io::AxisRole::cells || source.info.column_axis.id != 27 ||
        source.capabilities.retained_scratch_bytes < 2u*1024u*1024u)
        return false;
    io::ReadPlan plan;
    io::ReadCounters counters;
    if (source.prepare(source.context, {{1, 2}, {0, 2}}, &plan, &counters) != Status::ok ||
        counters.valid != (io::backend_reads_valid | io::backend_bytes_valid) || counters.backend_reads)
        return false;
    float values[4]{};
    io::MatrixView view;
    const io::Destination reversed{{values + 2}, -ptrdiff_t(2 * sizeof(float)), sizeof(float),
        {values, sizeof(values), alignof(float), {cellerator::memory::domain::host}}};
    if (source.read_into(source.context, plan, reversed, &view, &counters) != Status::ok ||
        view.row_stride_bytes != -ptrdiff_t(2 * sizeof(float)) || counters.backend_bytes != sizeof(values) ||
        values[0] != 4 || values[1] != 5 || values[2] != 2 || values[3] != 3)
        return false;

    worker.close();
    options.array = "X";
    if (io::open_matrix(path, options, &matrix) != Status::ok || worker.prepare(matrix) != Status::ok)
        return false;
    source = worker.source();
    if (source.read_into(source.context, plan, reversed, &view, nullptr) != Status::stale || view.values)
        return false;
    if (source.info.layout != io::Layout::csr || source.info.index != io::ScalarType::i32 ||
        source.info.offset != io::ScalarType::i64 || !source.info.stored_entries_known || source.info.stored_entries != 4)
        return false;
    io::ReadPlan tail;
    if (source.prepare(source.context, {{0, 2}, {0, 2}}, &plan, &counters) != Status::ok ||
        plan.entries != 3 || counters.backend_reads != 2 || counters.backend_bytes != 2 * sizeof(int64_t) ||
        source.prepare(source.context, {{2, 1}, {0, 2}}, &tail, nullptr) != Status::ok)
        return false;
    int32_t indices[4]{};
    int64_t offsets[3]{};
    const io::Destination compressed{{values, indices, offsets, sizeof(values), sizeof(indices), sizeof(offsets)}};
    if (source.read_into(source.context, plan, compressed, &view, &counters) != Status::ok ||
        counters.backend_reads != 3 || counters.backend_bytes != 3 * (sizeof(float) + sizeof(int32_t) + sizeof(int64_t)) ||
        values[0] != 0 || values[1] != 2 || values[2] != 3 ||
        indices[0] != 1 || indices[1] != 1 || indices[2] != 0 || offsets[1] != 3 || offsets[2] != 3 ||
        source.read_into(source.context, tail, compressed, &view, nullptr) != Status::ok ||
        view.entries != 1 || values[0] != 4 || indices[0] != 1 || offsets[1] != 1 ||
        source.prepare(source.context, {{0, 1}, {0, 1}}, &plan, nullptr) != Status::unsupported)
        return false;

    worker.close();
    options.array = "csc";
    if (io::open_matrix(path, options, &matrix) != Status::ok || worker.prepare(matrix) != Status::ok)
        return false;
    source = worker.source();
    double cv[2]{};
    int64_t ci[2]{};
    int32_t co[2]{};
    const io::Destination column{{cv, ci, co, sizeof(cv), sizeof(ci), sizeof(co)}};
    return source.info.layout == io::Layout::csc && source.info.index == io::ScalarType::i64 &&
        source.info.offset == io::ScalarType::i32 &&
        source.prepare(source.context, {{0, 3}, {1, 1}}, &plan, nullptr) == Status::ok &&
        source.read_into(source.context, plan, column, &view, nullptr) == Status::ok &&
        cv[0] == 4 && cv[1] == 6 && ci[0] == 0 && ci[1] == 0 && co[0] == 0 && co[1] == 2;
}

bool verify_autoload(const char *path) {
    const auto &provider = io::autoload::anndata_provider();
    io::OpenOptions options{.array = "csc"};
    io::Source source;
    void *owner = nullptr;
    if (!provider.matches(path, options) ||
        provider.open(path, options, nullptr, 2u * 1024u * 1024u, 991, &owner, &source) != Status::ok)
        return false;
    io::ReadPlan plan;
    double values[2]{};
    int64_t indices[2]{};
    int32_t offsets[3]{};
    io::MatrixView view;
    const io::Destination destination{{values, indices, offsets, sizeof(values), sizeof(indices), sizeof(offsets)}};
    const auto prepared = source.prepare(source.context, {{0, 1}, {0, 2}}, &plan, nullptr);
    const auto read = prepared == Status::ok ? source.read_into(source.context, plan, destination, &view, nullptr) : prepared;
    bool passed = prepared == Status::ok && plan.entries == 2 && read == Status::ok &&
        values[0] == 4 && values[1] == 6 && indices[0] == 0 && indices[1] == 0 &&
        offsets[0] == 0 && offsets[1] == 0 && offsets[2] == 2;
    if (!passed) fprintf(stderr, "%s: CSC read returned prepare=%u read=%u entries=%lu\n", path,
                         unsigned(prepared), unsigned(read), (unsigned long)plan.entries);
    io::AxisRequirements required;
    passed &= source.axis_requirements && source.read_axis_into &&
        source.axis_requirements(source.context, io::Axis::row, {1, 1}, &required, nullptr) == Status::ok &&
        required.rows == 1 && required.fields == 1 && required.text_bytes <= 16;
    uint64_t row_offsets[2]{}, field_offsets[2]{};
    char text[16]{};
    if (passed)
        passed &= source.read_axis_into(source.context, io::Axis::row, {1, 1},
            {row_offsets, 2, field_offsets, 2, text, sizeof(text)}, &required, nullptr) == Status::ok &&
            row_offsets[1] == 1 && field_offsets[1] == required.text_bytes;
    if (!passed) fprintf(stderr, "%s: axis selection returned rows=%zu fields=%zu bytes=%zu\n",
                         path, required.rows, required.fields, required.text_bytes);
    if (passed && std::filesystem::is_directory(path)) {
        const auto marker = std::filesystem::path(path) / "layers/csc/.change";
        FILE *file = fopen(marker.c_str(), "w");
        if (file) fclose(file);
        passed &= file && source.prepare(source.context, {{0, 1}, {0, 2}}, &plan, nullptr) == Status::stale;
    }
    provider.close(owner);
    return passed;
}

} // namespace

int main() {
    char temporary[] = "/tmp/cellerator-io-ann-XXXXXX";
    if (!mkdtemp(temporary)) return 1;
    const std::filesystem::path directory{temporary};
    auto data = fixture();
    bool passed = true;
#if ANNDATAPP_HAS_HDF5
    const auto h5ad = (directory / "data.h5ad").string();
    ad::write_h5ad(h5ad, data);
    passed &= verify(h5ad.c_str());
    passed &= verify_autoload(h5ad.c_str());
#endif
#if ANNDATAPP_HAS_ZARR
    const auto zarr = (directory / "data.zarr").string();
    ad::write_zarr(zarr, data);
    passed &= verify(zarr.c_str());
    passed &= verify_autoload(zarr.c_str());
#endif
    std::filesystem::remove_all(directory);
    return passed ? 0 : 1;
}

#include "csh5.hh"
#include "bundle.hh"

#include <CellShard/io/csh5/archive_source.hh>
#include <Cellerator/common/real/fp16.hh>
#include "../../../packages/CellShard/tests/serve_archive_fixture.hh"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>
#include <unistd.h>

namespace {

using namespace cellerator::io;
namespace fixture = cellshard::serve;

void require(bool ok, const char *description) {
    if (!ok) { std::fprintf(stderr, "%s\n", description); std::exit(1); }
}

struct TempArchive {
    char root[32] = "/tmp/cellerator-csh5-XXXXXX";
    std::string file;

    TempArchive() {
        require(mkdtemp(root) != nullptr, "temporary directory");
        file = std::string(root) + "/matrix.csh5";
        require(fixture::write_serve_archive_fixture(file.c_str()), "write real CellShard fixture");
    }
    ~TempArchive() {
        unlink(file.c_str());
        rmdir(root);
    }
};

void test() {
    TempArchive archive;
    {
        const auto target = std::string(archive.root) + "/archive-data";
        const auto link = std::string(archive.root) + "/archive.csh5";
        require(rename(archive.file.c_str(), target.c_str()) == 0 && symlink(target.c_str(), link.c_str()) == 0,
                "give extensionless archive a native symlink");
        char canonical[4096];
        detail::File opened;
        require(detail::resolve_native(link.c_str(), canonical, sizeof(canonical)) == Status::ok &&
            detail::open_native_file(canonical, detail::native_file(canonical), {}, 18, &opened) == Status::ok &&
            opened.info.rows == fixture::serve_fixture_rows, "detect verified archive through its canonical path");
        opened.ops->close_file(opened.state);
        require(unlink(link.c_str()) == 0 && rename(target.c_str(), archive.file.c_str()) == 0,
                "restore fixture filename for direct archive tests");
    }
    {
        fixture::ArchiveSource legacy;
        require(legacy.open(archive.file.c_str()) && legacy.read_metadata(), "existing extent server catalog");
        require(legacy.metadata().dataset_ids.count == 2 && legacy.load_partition(0, nullptr),
                "existing extent server partition decoder");
        fixture::ArchiveRow row;
        require(legacy.row(0, &row) && row.slots && row.indices[0] == 0, "existing extent server row view");
    }
    detail::File file;
    require(detail::open_csh5(archive.file.c_str(), {}, 19, &file) == Status::ok, "open optimized archive");
    require(file.info.rows == fixture::serve_fixture_rows && file.info.columns == fixture::serve_fixture_cols,
            "archive dimensions");
    require(file.info.layout == Layout::csr && file.info.value == ScalarType::f16 &&
            file.info.index == ScalarType::u32 && file.info.offset == ScalarType::u64, "archive numeric types");

    void *worker = nullptr;
    Source source;
    require(file.ops->open_worker(file.state, {}, &worker, &source) == Status::ok, "prepare worker");
    const Range rows{fixture::serve_fixture_partition_boundary - 7, 10};
    const Block block{rows, {0, file.info.columns}};
    ReadPlan plan;
    ReadCounters accounting;
    require(source.prepare(source.context, block, &plan, &accounting) == Status::ok, "prepare crossing read");
    require(accounting.backend_reads == 2, "crossing read visits both source partitions");
    std::vector<uint64_t> offsets(rows.count + 1), lengths(rows.count);
    std::vector<uint32_t> indices(plan.entries);
    std::vector<uint16_t> values(plan.entries);
    Destination output{{values.data(), indices.data(), offsets.data(), plan.value_bytes, plan.index_bytes,
                        plan.offset_bytes}};
    MatrixView view;
    require(source.read_into(source.context, plan, output, &view, nullptr) == Status::ok, "read across boundary");
    require(view.validation == Validation::slice_verified && view.entries == plan.entries, "read validation");
    require(source.major_lengths(source.context, rows, lengths.data(), lengths.size(), nullptr) == Status::ok,
            "row lengths");
    uint64_t cursor = 0;
    require(offsets[0] == 0, "initial CSR offset");
    for (uint64_t i = 0; i < rows.count; ++i) {
        const uint64_t row = rows.first + i;
        for (uint32_t c = 0; c < file.info.columns; ++c) {
            float value = fixture::serve_fixture_value(uint32_t(row), c);
            const bool explicit_zero = c == 2 && row % 11 == 4;
            if (!value && !explicit_zero) continue;
            require(cursor < plan.entries && indices[cursor] == c, "canonical row order and feature index");
            const uint16_t bits = cellerator::real::round_f16(explicit_zero ? -0.0f : value);
            require(values[cursor++] == bits, "archived FP16 bits, including explicit signed zero");
        }
        require(offsets[i+1] == cursor && lengths[i] == offsets[i+1] - offsets[i], "CSR row boundary");
    }
    require(cursor == plan.entries, "prepared entry count");

    AxisRequirements required;
    const Range label{rows.first, 1};
    require(source.axis_requirements(source.context, Axis::row, label, &required, nullptr) == Status::ok,
            "barcode axis bound");
    uint64_t text_rows[2], fields[2];
    char text[64];
    AxisBuffers axis{text_rows, 2, fields, 2, text, sizeof(text)};
    require(source.read_axis_into(source.context, Axis::row, label, axis, &required, nullptr) == Status::ok &&
            std::string(text, required.text_bytes) == "cell" + std::to_string(rows.first), "canonical barcode");
    require(source.read_axis_into(source.context, Axis::column, {1, 1}, axis, &required, nullptr) == Status::ok &&
            std::string(text, required.text_bytes) == "feature1", "feature identifier");

    require(detail::verify_csh5(file.state, worker, nullptr) == Status::ok, "verify all archived partitions");
    require(source.read_into(source.context, plan, output, &view, nullptr) == Status::ok &&
            view.validation == Validation::source_verified, "archive-wide certification reaches later reads");

    ReadPlan bad = plan;
    --bad.entries; bad.value_bytes -= 2; bad.index_bytes -= 4;
    require(source.read_into(source.context, bad, output, &view, nullptr) == Status::invalid_data,
            "undersized fabricated plan rejected");
    void *small_worker = nullptr;
    Source small;
    require(file.ops->open_worker(file.state, {64}, &small_worker, &small) == Status::ok &&
            small.prepare(small.context, block, &plan, nullptr) == Status::capacity, "bounded worker workspace");
    file.ops->close_worker(small_worker);

    const auto changed = std::filesystem::last_write_time(archive.file) - std::chrono::seconds(1);
    std::filesystem::last_write_time(archive.file, changed);
    require(source.prepare(source.context, block, &plan, nullptr) == Status::stale, "source stamp invalidation");
    file.ops->close_worker(worker);
    file.ops->close_file(file.state);
}

} // namespace

int main() { test(); }

#include "bundle.hh"
#include <Cellerator/io/autoload_catalog.hh>
#include <Cellerator/io/native.hh>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <initializer_list>
#include <unistd.h>

namespace {

using namespace cellerator::io;
using namespace cellerator::io::native;

void require(bool v, const char *why) {
    if (!v) { std::fprintf(stderr, "%s\n", why); std::exit(1); }
}

PartInfo write(const char *path, PartLayout model, uint64_t row_begin, uint64_t revision) {
    constexpr uint64_t ptr[]{0, 1, 4};
    constexpr uint32_t cols[]{2, 1, 1, 2};
    constexpr uint16_t data[]{0x8000, 0x3c00, 0, 0x4030};
    MatrixView view{{{row_begin,2},{0,4}}, Layout::csr, ScalarType::f16, ScalarType::u32,
        ScalarType::u64, Validation::source_verified, data, cols, ptr, 0, 0, 4};
    PartInfo info{0,99,0,{row_begin,2},4,14,21,0,Validation::source_verified,model};
    PackRequirements requirements;
    const cellerator::layout::SlicedEllPackOptions options{1, 2, true, true};
    require(pack_requirements(view, model, options, &requirements) == Status::ok, "size part");
    alignas(part_alignment) unsigned char packed[512], scratch[512];
    require(requirements.payload_bytes <= sizeof(packed) && requirements.workspace_bytes <= sizeof(scratch), "test size");
    require(pack(view, &info, options, scratch, sizeof(scratch), packed, sizeof(packed)) == Status::ok, "pack");
    if (model == PartLayout::sliced_ell) {
        cellerator::tensor::base::device::SlicedEllView sell;
        const uint32_t *order = nullptr;
        require(bind_sell(info, packed, sizeof(packed), &sell, &order) == Status::ok &&
            order[0] == 1 && order[1] == 0 && sell.slice_slot_offsets[1] == 3, "bind original Cellerator slice layout");
    }
    require(seal_part(&info, packed, sizeof(packed), revision) == Status::ok, "seal private revision");
    require(write_part(path, info, packed, info.bytes) == Status::ok, "write native part");
    require(write_part(path, info, packed, info.bytes) == Status::stale, "immutable part");
    PartInfo loaded;
    require(read_part_info(path, &loaded) == Status::ok && loaded.revision == revision && loaded.bytes == info.bytes,
        "read cold part descriptor");
    require(read_part(path, &loaded, packed, sizeof(packed)) == Status::ok, "read native payload");
    ReadPlan small;
    require(read_rows_requirements(path, loaded, {row_begin+1,1}, &small) == Status::ok &&
        small.entries == 3 && small.block.rows.first == row_begin+1,
        "read only row offset requirements from disk");
    uint64_t offsets[3]; uint32_t indices[4]; uint16_t values[4];
    Buffers output{values, indices, offsets, sizeof(values), sizeof(indices), sizeof(offsets)};
    MatrixView logical;
    require(read_rows(info, packed, sizeof(packed), info.rows, output, &logical) == Status::ok &&
        logical.validation == Validation::source_verified && logical.block.rows.first == row_begin &&
        !std::memcmp(data, values, sizeof(data)) && !std::memcmp(cols, indices, sizeof(cols)) &&
        !std::memcmp(ptr, offsets, sizeof(ptr)), "round trip exact values, row order, duplicate and explicit zeros");
    return info;
}

void check_empty_and_overflow() {
    uint64_t offsets[2]{0,1};
    uint32_t indices[]{0};
    double values[]{65536};
    MatrixView view{{{0,1},{0,1}},Layout::csr,ScalarType::f64,ScalarType::u32,ScalarType::u64,
        Validation::source_verified,values,indices,offsets,0,0,1};
    alignas(part_alignment) unsigned char packed[512], scratch[512];
    for (const auto model : {PartLayout::csr,PartLayout::sliced_ell}) {
        PartInfo part{0,1,1,{0,1},1,1,2,0,Validation::source_verified,model};
        const cellerator::layout::SlicedEllPackOptions opts{16,256,false,true};
        require(pack(view,&part,opts,scratch,sizeof(scratch),packed,sizeof(packed)) == Status::capacity,
            "finite overflow rejects both FP16 layouts");
        require(part.entries == 0 && part.bytes == 0, "failed pack cannot publish");

        auto empty = view;
        empty.block.rows = {0,0}; empty.entries = 0;
        part.rows = {0,0};
        require(pack(empty,&part,opts,scratch,sizeof(scratch),packed,sizeof(packed)) == Status::ok,
            "empty source descriptor can still be packed");
        ReadPlan plan;
        require(read_rows_requirements(part,packed,part.bytes,{0,0},&plan) == Status::ok &&
            plan.entries == 0 && plan.offset_bytes == 8, "empty part requirements");
    }
}

void save_catalog(const char *path) {
    using namespace cellerator::io::autoload;
    Source source{};
    source.info.rows = 4;
    source.axis_requirements = [](void *, Axis axis, Range range, AxisRequirements *out,
                                  ReadCounters *) noexcept {
        if (axis != Axis::row || range.first || range.count != 4) return Status::invalid_argument;
        *out = {4,4,4};
        return Status::ok;
    };
    source.read_axis_into = [](void *, Axis, Range, AxisBuffers b, AxisRequirements *out,
                               ReadCounters *) noexcept {
        for (size_t i = 0; i <= 4; ++i) b.row_offsets[i] = b.field_offsets[i] = i;
        std::memcpy(b.text, "ABCD", 4);
        *out = {4,4,4};
        return Status::ok;
    };
    AxisTable table;
    require(table.load(source, Axis::row, 99, 4096) == Status::ok, "read axis for companion catalog");
    Catalog catalog;
    require(catalog.reserve(1, 8192) == Status::ok &&
        catalog.publish(0, AxisRole::cells, "capture", &table, 2) == Status::ok &&
        catalog.save(path, 3) == Status::ok, "publish companion catalog");
}

} // namespace

int main() {
    check_empty_and_overflow();
    char dir[] = "/tmp/cell-native-parts-XXXXXX";
    require(::mkdtemp(dir), "test directory");
    char a[192], b[192], m[192], c[192], catalog[192];
    std::snprintf(a, sizeof(a), "%s/a.cspack", dir);
    std::snprintf(b, sizeof(b), "%s/b.cspack", dir);
    std::snprintf(c, sizeof(c), "%s/copied.cspack", dir);
    std::snprintf(m, sizeof(m), "%s/collection.csbundle", dir);
    std::snprintf(catalog, sizeof(catalog), "%s/catalog.ceio", dir);
    const auto csr = write(a, PartLayout::csr, 0, 1);
    const auto sell = write(b, PartLayout::sliced_ell, 2, 2);
    require(copy_part(b, c) == Status::ok, "bounded portable copy");
    ManifestEntry entries[]{ {sell,"b.cspack"},{csr,"a.cspack"} };
    save_catalog(catalog);
    require(append_manifest(m, 1, entries[1], 0) == Status::ok &&
        append_manifest(m, 2, entries[0], 1) == Status::ok, "incremental manifest commit");
    require(append_manifest(m, 3, entries[0], 1) == Status::stale, "reject stale append");
    const int interrupted = ::open(m, O_RDWR);
    constexpr char damaged = '\0';
    require(interrupted >= 0 && ::pwrite(interrupted, &damaged, 1, 4096) == 1 &&
        ::close(interrupted) == 0, "simulate a torn commit");
    size_t count = 0;
    uint64_t revision = 0;
    require(read_manifest(m, &revision, nullptr, 0, &count) == Status::ok && revision == 1 && count == 1,
        "reopen previous committed prefix after a torn commit slot");
    require(append_manifest(m, 2, entries[0], 1) == Status::ok, "retry interrupted append");
    require(write_manifest(m, 3, entries, 2) == Status::ok, "publish re-ordered collection");
    require(read_manifest(m, &revision, nullptr, 0, &count) == Status::ok && revision == 3 && count == 2,
        "manifest description");
    cellerator::io::detail::File file;
    require(cellerator::io::detail::open_manifest(m, {}, 7, &file) == Status::ok &&
        file.info.rows == 4 && file.info.columns == 4, "open manifest generation");
    Source source;
    void *worker;
    require(file.ops->open_worker(file.state, {}, &worker, &source) == Status::ok, "new read worker");
    AxisRequirements required;
    uint64_t row_fields[3], field_bytes[3];
    char names[2];
    require(source.capture_id && !std::strcmp(source.capture_id, "capture") && source.read_axis_into &&
        source.read_axis_into(source.context, Axis::row, {1,2},
            {row_fields,3,field_bytes,3,names,2}, &required, nullptr) == Status::ok &&
        required.rows == 2 && required.fields == 2 && required.text_bytes == 2 &&
        !std::memcmp(names, "BC", 2), "reopen bounded axis read and capture provenance");
    const Block block{{1,2},{0,4}};
    ReadPlan plan;
    require(source.prepare(source.context, block, &plan, nullptr) == Status::ok && plan.entries == 4,
        "size reads crossing physical bundles");
    uint64_t offsets[3]; uint32_t indices[4]; uint16_t values[4];
    Buffers output{values,indices,offsets,sizeof(values),sizeof(indices),sizeof(offsets)};
    MatrixView view;
    require(source.read_into(source.context, plan, {output}, &view, nullptr) == Status::ok &&
        offsets[1] == 3 && offsets[2] == 4 && values[0] == 0x3c00 && values[1] == 0 &&
        values[2] == 0x4030 && values[3] == 0x8000 && indices[0] == 1 && indices[1] == 1,
        "logical order survives directory permutation");
    file.ops->close_worker(worker);
    file.ops->close_file(file.state);

    const int fd = ::open(c, O_RDWR);
    require(fd >= 0, "capture copied part");
    const auto last = ::lseek(fd, -1, SEEK_END);
    unsigned char bad;
    require(last > 0 && ::pread(fd, &bad, 1, last) == 1, "read byte to corrupt");
    bad ^= 0x80;
    require(::pwrite(fd, &bad, 1, last) == 1 && ::close(fd) == 0, "corrupt payload");
    alignas(part_alignment) unsigned char payload[512];
    PartInfo info;
    require(read_part(c, &info, payload, sizeof(payload)) == Status::invalid_data,
        "payload digest rejects corrupt part");
    ::unlink(a); ::unlink(b); ::unlink(c); ::unlink(m); ::unlink(catalog); ::rmdir(dir);
}

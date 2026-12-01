#include "../bundle_repack.hh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

namespace {

namespace io = cellerator::io;
namespace native = io::native;
namespace detail = io::autoload::detail;
using io::Status;

constexpr uint64_t offsets[]{0,0,4,5,9,10,13,13,16};
constexpr uint32_t cols[]{2,2,1,3,4,0,2,3,4,5,0,1,2,2,5,5};
constexpr uint16_t values[]{0x8000,0,0x3c00,0x7e02,0xc000,0x4080,0x4000,0x4400,
                           0x4800,0x3c00,0x8000,0x44c0,0xbc00,0x3c00,0x8000,0x4000};
constexpr uint64_t row_begin = 103;

void require(bool valid, const char *why) {
    if (!valid) { std::fprintf(stderr, "%s\n", why); std::exit(1); }
}

void write_input(const char *path, uint64_t first, uint64_t revision, io::Validation validation,
                 native::PartInfo *info) {
    constexpr uint64_t rows = 4;
    const uint64_t begin = offsets[first], count = offsets[first+rows]-begin;
    uint64_t ptr[rows+1];
    for (size_t i = 0; i <= rows; ++i) ptr[i] = offsets[first+i]-begin;
    const io::MatrixView view{{{row_begin+first, rows},{0,6}}, io::Layout::csr, io::ScalarType::f16,
        io::ScalarType::u32, io::ScalarType::u64, validation, values+begin, cols+begin, ptr, 0, 0, count};
    *info = {5,44,revision,view.block.rows,6,16,22,0,validation,native::PartLayout::sliced_ell};
    alignas(native::part_alignment) unsigned char packed[512], scratch[512];
    require(native::pack(view, info, {2,4,false,false}, scratch, sizeof(scratch), packed, sizeof(packed)) ==
        Status::ok, "pack initial logical-order part");
    require(native::write_part(path, *info, packed, info->bytes) == Status::ok, "persist initial part");
}

bool matches(const io::MatrixView &view) {
    return view.block.rows.first == row_begin && view.block.rows.count == 8
        && view.block.columns.count == 6 && view.entries == 16 && view.validation == io::Validation::slice_verified
        && !std::memcmp(view.values, values, sizeof(values)) && !std::memcmp(view.indices, cols, sizeof(cols))
        && !std::memcmp(view.offsets, offsets, sizeof(offsets));
}

} // namespace

int main() {
    char directory[] = "/tmp/cell-autoload-bundle-repack-XXXXXX";
    require(::mkdtemp(directory), "create fixture directory");
    char first[128], last[128], replacement[128];
    std::snprintf(first, sizeof(first), "%s/first.cspack", directory);
    std::snprintf(last, sizeof(last), "%s/last.cspack", directory);
    std::snprintf(replacement, sizeof(replacement), "%s/replacement.cspack", directory);
    native::ManifestEntry entries[]{{{},"first.cspack"}, {{},"last.cspack"}};
    write_input(first, 0, 11, io::Validation::source_verified, &entries[0].part);
    write_input(last, 4, 13, io::Validation::slice_verified, &entries[1].part);

    detail::BundleRepackPlan plan;
    require(detail::plan_bundle_repack(entries, 2, 13, &plan) == Status::invalid_argument, "revision must advance");
    require(detail::plan_bundle_repack(entries, 2, 15, &plan) == Status::ok, "plan adjacent immutable parts");
    ++entries[1].part.row_axis;
    detail::BundleRepackPlan ignored;
    require(detail::plan_bundle_repack(entries, 2, 15, &ignored) == Status::invalid_argument, "reject different axes");
    --entries[1].part.row_axis;
    ++entries[1].part.rows.first;
    require(detail::plan_bundle_repack(entries, 2, 15, &ignored) == Status::invalid_argument, "reject a gap");
    --entries[1].part.rows.first;
    require(plan.part.source == 5 && plan.part.source_generation == 44 && plan.part.column_axis == 22 &&
        plan.input_payload_bytes == entries[0].part.bytes+entries[1].part.bytes, "charge both immutable inputs");

    alignas(native::part_alignment) unsigned char scratch[2048], packed[640];
    io::MatrixView combined;
    require(detail::read_bundle_repack(directory, entries, 2, plan, scratch, plan.workspace_bytes-1, &combined) ==
        Status::capacity, "reject too little caller storage");
    require(detail::read_bundle_repack(directory, entries, 2, plan, scratch, sizeof(scratch), &combined) == Status::ok &&
        matches(combined), "assemble exact CSR values, duplicates, zero bits, and row order");

    auto info = plan.part;
    require(native::pack(combined, &info, {2,8,true,false}, scratch+plan.staging_offset,
        sizeof(scratch)-plan.staging_offset, packed, sizeof(packed)) == Status::ok, "pack one larger window");
    require(info.slots == 16 && info.slots < entries[0].part.slots+entries[1].part.slots, "cross-part packing reduces slots");
    cellerator::tensor::base::device::SlicedEllView sell;
    const uint32_t *order = nullptr;
    require(native::bind_sell(info, packed, sizeof(packed), &sell, &order) == Status::ok &&
        order[0] == 1 && order[1] == 3 && order[2] == 5 && order[3] == 7 &&
        order[4] == 2 && order[5] == 4 && order[6] == 0 && order[7] == 6, "physical sorting crosses old boundaries");
    require(native::write_part(replacement, info, packed, info.bytes) == Status::ok, "publish separate immutable part");

    uint64_t dst_offsets[9];
    uint32_t dst_cols[16];
    uint16_t dst_values[16];
    const io::Buffers dst{dst_values, dst_cols, dst_offsets, sizeof(dst_values), sizeof(dst_cols), sizeof(dst_offsets)};
    require(native::read_part(replacement, &info, packed, sizeof(packed)) == Status::ok && info.revision == 15 &&
        native::read_rows(info, packed, sizeof(packed), info.rows, dst, &combined) == Status::ok && matches(combined),
        "independent reopen restores exact logical order");
    require(detail::read_bundle_repack(directory, entries, 2, plan, scratch, sizeof(scratch), &combined) == Status::ok &&
        matches(combined), "older parts remain readable after publishing replacement");
    ++entries[0].part.revision;
    require(detail::read_bundle_repack(directory, entries, 2, plan, scratch, sizeof(scratch), &combined) == Status::stale,
        "reject file content from a different declared revision");

    require(!::unlink(first) && !::unlink(last) && !::unlink(replacement) && !::rmdir(directory), "remove test fixture");
}

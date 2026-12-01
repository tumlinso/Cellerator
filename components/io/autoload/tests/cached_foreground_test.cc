#include <Cellerator/io/autoload.hh>
#include <Cellerator/io/buffers.hh>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fcntl.h>
#include <semaphore>
#include <string>
#include <thread>
#include <unistd.h>

#ifdef CELLERATOR_TEST_CATALOG_SYNC
#include <atomic>
#include <cerrno>
#include <limits.h>
#include <string_view>

namespace {

std::atomic<bool> block_catalog_sync{false};
std::atomic<bool> fail_manifest_sync{false};
std::binary_semaphore catalog_sync_entered{0}, catalog_sync_resume{0};

} // namespace

extern "C" int __real_fsync(int);

extern "C" int __wrap_fsync(int fd) {
    if (block_catalog_sync.load() || fail_manifest_sync.load()) {
        char fd_path[64], path[PATH_MAX];
        std::snprintf(fd_path,sizeof(fd_path),"/proc/self/fd/%d",fd);
        const auto n = ::readlink(fd_path,path,sizeof(path));
        const auto name = std::string_view(path,n > 0 ? size_t(n) : 0);
        if (name.find("/collection.csbundle.") != std::string_view::npos && fail_manifest_sync.exchange(false)) {
            errno = EIO;
            return -1;
        }
        if (name.find("/catalog.ceio.") != std::string_view::npos &&
            block_catalog_sync.exchange(false)) {
            catalog_sync_entered.release();
            catalog_sync_resume.acquire();
        }
    }
    return __real_fsync(fd);
}
#endif

namespace {

namespace io = cellerator::io;
namespace al = io::autoload;
using io::Status;
using namespace std::chrono_literals;

constexpr uint64_t cells = 1024, features = 8;
constexpr float source_value = 1.0001f;
constexpr uint16_t packed_value = 0x3c00;
constexpr int64_t first_count = 9007199254740993;

struct TestDirectory {
    char name[64] = "/tmp/cell-autoload-foreground-XXXXXX";
    TestDirectory() { if (!::mkdtemp(name)) std::exit(1); }
    ~TestDirectory() { std::error_code status; std::filesystem::remove_all(name,status); }
};

struct Fixture {
    io::MatrixInfo info{};
    uint64_t tail = cells;
    std::binary_semaphore entered{0}, resume{0};
    bool exact_csc = false;
} fixture;

void require(bool valid, const char *why) {
    if (!valid) { std::fprintf(stderr,"%s\n",why); std::exit(1); }
}

Status prepare(void *context, io::Block block, io::ReadPlan *out, io::ReadCounters *) noexcept {
    const auto &item = *static_cast<Fixture *>(context);
    return io::plan_block(item.info,block,item.exact_csc ? block.columns.count : block.rows.count,out);
}

Status read(void *context, const io::ReadPlan &plan, io::Destination dst,
            io::MatrixView *out, io::ReadCounters *) noexcept {
    auto &item = *static_cast<Fixture *>(context);
    const auto status = io::check_destination(item.info,plan,dst);
    if (status != Status::ok) return status;
    const auto cells = item.exact_csc ? plan.block.columns : plan.block.rows;
    if (cells.first == item.tail) {
        item.entered.release();
        item.resume.acquire();
    }
    if (item.exact_csc) {
        auto *offsets = static_cast<int32_t *>(dst.buffers.offsets);
        auto *indices = static_cast<int16_t *>(dst.buffers.indices);
        auto *values = static_cast<int64_t *>(dst.buffers.values);
        offsets[0] = 0;
        for (uint64_t row = 0; row < cells.count; ++row) {
            indices[row] = int16_t((cells.first+row)%features);
            values[row] = first_count+int64_t(cells.first+row);
            offsets[row+1] = int32_t(row+1);
        }
    } else {
        auto *offsets = static_cast<uint64_t *>(dst.buffers.offsets);
        auto *indices = static_cast<uint32_t *>(dst.buffers.indices);
        auto *values = static_cast<float *>(dst.buffers.values);
        offsets[0] = 0;
        for (uint64_t row = 0; row < cells.count; ++row) {
            indices[row] = uint32_t((cells.first+row)%features);
            values[row] = source_value;
            offsets[row+1] = row+1;
        }
    }
    *out = io::make_view(item.info,plan,dst);
    return Status::ok;
}

Status axis_requirements(void *, io::Axis axis, io::Range rows, io::AxisRequirements *out,
                         io::ReadCounters *) noexcept {
    const auto observations = fixture.exact_csc ? io::Axis::column : io::Axis::row;
    if (axis == io::Axis::unspecified || !io::range_fits(rows,axis == observations ? cells : features))
        return Status::invalid_argument;
    *out = {size_t(rows.count),size_t(rows.count),4*size_t(rows.count)};
    return Status::ok;
}

Status read_axis(void *context, io::Axis axis, io::Range rows, io::AxisBuffers dst,
                 io::AxisRequirements *out, io::ReadCounters *counts) noexcept {
    auto status = axis_requirements(context,axis,rows,out,counts);
    if (status != Status::ok) return status;
    status = io::check_axis_buffers(*out,dst);
    if (status != Status::ok) return status;
    dst.row_offsets[0] = dst.field_offsets[0] = 0;
    for (uint64_t r = 0; r < rows.count; ++r) {
        uint64_t label = rows.first+r;
        for (size_t j = 4; j; --j, label /= 10)
            dst.text[4*r+j-1] = '0'+char(label%10);
        dst.row_offsets[r+1] = r+1;
        dst.field_offsets[r+1] = 4*(r+1);
    }
    return Status::ok;
}

Status open_source(const char *, io::OpenOptions, const char *, size_t, uint64_t generation,
                   void **owner, io::Source *source) noexcept {
    fixture.info = fixture.exact_csc
        ? io::MatrixInfo{features,cells,generation,{19,io::AxisRole::features},{17,io::AxisRole::cells},
            io::Layout::csc,io::ScalarType::i64,io::ScalarType::i16,io::ScalarType::i32}
        : io::MatrixInfo{cells,features,generation,{17,io::AxisRole::cells},{19,io::AxisRole::features},
            io::Layout::csr,io::ScalarType::f32,io::ScalarType::u32,io::ScalarType::u64};
    *owner = &fixture;
    source->context = &fixture;
    source->info = fixture.info;
    source->prepare = prepare;
    source->read_into = read;
    source->axis_requirements = axis_requirements;
    source->read_axis_into = read_axis;
    return Status::ok;
}

void check_cached(al::Dataset &ds, al::ReadOptions options, const char *damage = nullptr) {
    constexpr io::Range rows{13,3};
    al::PreparedRead prep;
    require(ds.prepare(0,rows,options,&prep) == Status::ok && prep.part && prep.plan.entries == rows.count,
        "prepare cached range while the source worker is blocked");
    void *scratch = nullptr;
    require(::posix_memalign(&scratch,32,prep.scratch_bytes) == 0,"allocate cached read workspace");
    uint16_t values[rows.count]{};
    uint32_t indices[rows.count]{};
    uint64_t offsets[rows.count+1]{};
    const io::Destination dst{{values,indices,offsets,sizeof(values),sizeof(indices),sizeof(offsets)}};
    io::MatrixView view;
    io::ReadCounters counts;
    if (damage) {
        const int fd = ::open(damage,O_RDWR);
        unsigned char byte = 0;
        const auto last = fd < 0 ? -1 : ::lseek(fd,-1,SEEK_END);
        require(last > 0 && ::pread(fd,&byte,1,last) == 1,"locate the verified pack payload");
        byte ^= 0x80;
        require(::pwrite(fd,&byte,1,last) == 1 && ::close(fd) == 0,"change the verified pack after preparing a read");
    }
    const auto status = ds.read(prep,dst,scratch,prep.scratch_bytes,&view,&counts);
    std::free(scratch);
    if (damage) {
        require(status == Status::cache_invalidated && !view.values,
            "invalidate an altered pack without publishing a prepared view");
        return;
    }
    require(status == Status::ok && view.value == io::ScalarType::f16 &&
        view.validation == io::Validation::source_verified && view.entries == rows.count &&
        (counts.valid & io::backend_reads_valid) && counts.backend_reads,
        "read the authenticated cached part while the source worker is blocked");
    require(offsets[0] == 0,"first cached offset");
    for (uint64_t j = 0; j < rows.count; ++j)
        require(values[j] == packed_value && indices[j] == (rows.first+j)%features &&
            offsets[j+1] == j+1,"cached logical row contents");
}

void check_exact_reopen(const al::Input &input, al::Options options) {
    options.workers = 0;
    options.packing = al::Packing::sliced_ell;
    options.allow_fp16_conversion = false;
    fixture.tail = cells;
    fixture.exact_csc = true;
    al::Dataset ds;
    require(ds.open(&input,1,options) == Status::ok,"open to build exact integer parts");
    for (unsigned j = 0; j < 8 && ds.status().parts < 2; ++j)
        require(ds.step() == Status::ok,"build two exact parts");
    al::Part first, next;
    require(ds.next_part(0,0,&first) == Status::ok && ds.next_part(first.sequence,0,&next) == Status::ok &&
        first.packing == al::Packing::csr && first.value == io::ScalarType::i64 &&
        next.packing == al::Packing::csr && next.value == first.value &&
        next.rows.first == first.rows.count,"use CSR to preserve the stored scalar type");
    ds.close();

    require(ds.open(&input,1,options) == Status::ok && ds.status().parts >= 2 &&
        ds.step() == Status::ok,"restore exact parts and reopen source");
    const io::Range rows{next.rows.first-1,2};
    for (const bool source_precision : {true,false}) {
        al::PreparedRead prep;
        require(ds.prepare(0,rows,{.require_source_verified=true,.source_precision=source_precision},&prep)
            == Status::ok && prep.part && prep.info.value == io::ScalarType::i64,
            "prepare a range spanning restored exact parts");
        void *scratch = nullptr;
        require(::posix_memalign(&scratch,32,prep.scratch_bytes) == 0,"allocate exact read workspace");
        int64_t values[2]{};
        int16_t narrow_indices[2]{};
        int32_t narrow_offsets[3]{};
        uint32_t indices[2]{};
        uint64_t offsets[3]{};
        const io::Destination dst = source_precision
            ? io::Destination{{values,narrow_indices,narrow_offsets,
                sizeof(values),sizeof(narrow_indices),sizeof(narrow_offsets)}}
            : io::Destination{{values,indices,offsets,sizeof(values),sizeof(indices),sizeof(offsets)}};
        io::MatrixView view;
        io::ReadCounters counts;
        const auto status = ds.read(prep,dst,scratch,prep.scratch_bytes,&view,&counts);
        std::free(scratch);
        require(status == Status::ok && (counts.valid & io::backend_reads_valid) && counts.backend_reads == 2 &&
            view.value == io::ScalarType::i64 && values[0] == first_count+int64_t(rows.first) &&
            values[1] == values[0]+1,"cache reads preserve exact values and row order");
        if (source_precision)
            require(view.layout == io::Layout::csc && view.block.columns.first == rows.first &&
                view.block.columns.count == rows.count && view.block.rows.count == features &&
                view.index == io::ScalarType::i16 && view.offset == io::ScalarType::i32 &&
                narrow_indices[0] == int16_t(rows.first%features) &&
                narrow_indices[1] == int16_t((rows.first+1)%features) &&
                narrow_offsets[0] == 0 && narrow_offsets[1] == 1 && narrow_offsets[2] == 2,
                "preserve the original CSC layout and ordinal widths");
        else
            require(view.layout == io::Layout::csr && view.block.rows.first == rows.first &&
                view.block.rows.count == rows.count && view.block.columns.count == features &&
                view.index == io::ScalarType::u32 && view.offset == io::ScalarType::u64 &&
                indices[0] == rows.first%features && indices[1] == (rows.first+1)%features &&
                offsets[0] == 0 && offsets[1] == 1 && offsets[2] == 2,"return canonical CSR rows");
    }
}

#ifdef CELLERATOR_TEST_CATALOG_SYNC
void check_catalog_sync(const al::Input &input, al::Options options) {
    options.workers = 1;
    al::Dataset ds;
    block_catalog_sync = true;
    require(ds.open(&input,1,options) == Status::ok,"open cold handle for the catalog sync test");
    require(catalog_sync_entered.try_acquire_for(5s),"worker reached the catalog file sync");

    std::binary_semaphore completed{0};
    std::thread foreground([&] {
        check_cached(ds,{.require_source_verified=true,.source_precision=false});
        al::SourceInfo info;
        require(ds.source_info(0,&info) == Status::ok && info.catalog_complete,
            "in-memory catalog is available during the catalog file sync");
        completed.release();
    });
    const bool ready = completed.try_acquire_for(5s);
    catalog_sync_resume.release();
    foreground.join();
    require(ready,"cached read completes before catalog file sync is released");

    al::Part first, next;
    require(ds.next_part(0,0,&first) == Status::ok && first.rows.first == 0 &&
        ds.next_part(first.sequence,5000,&next) == Status::ok && next.rows.first == first.rows.count,
        "background worker publishes the next part after catalog sync");
}

void check_repair_sync(const al::Input &input, const al::Options &options) {
    al::Dataset ds;
    const auto finish = [&] {
        for (unsigned j = 0; j < 32 && !ds.status().complete; ++j) {
            const auto next = ds.step();
            require(next == Status::ok || next == Status::end,"complete the manual cache session");
        }
        require(ds.status().complete,"manual cache session completed");
    };
    require(ds.open(&input,1,options) == Status::ok,"open to build a cache before interrupting repair");
    finish();
    al::Part bad;
    require(ds.next_part(0,0,&bad) == Status::ok,"locate the original cache part");
    check_cached(ds,{.require_source_verified=true,.source_precision=false},bad.path);
    ds.close();

    fail_manifest_sync = true;
    require(ds.open(&input,1,options) == Status::ok && !fail_manifest_sync,
        "interrupted manifest commit opens the original provider");
    require(!ds.status().manifest_path[0],"do not expose the damaged manifest after an interrupted repair");
    finish();
    const al::ReadOptions working{.require_source_verified=true,.source_precision=false};
    al::PreparedRead plan;
    require(ds.prepare(0,{13,1},working,&plan) == Status::ok && !plan.part,"prepare through the original provider");
    void *scratch = nullptr;
    require(::posix_memalign(&scratch,32,plan.scratch_bytes) == 0,"allocate recovered workspace");
    uint16_t value = 0;
    uint32_t index = 0;
    uint64_t offsets[2]{};
    io::MatrixView view;
    const io::Destination dst{{&value,&index,offsets,sizeof(value),sizeof(index),sizeof(offsets)}};
    const auto status = ds.read(plan,dst,scratch,plan.scratch_bytes,&view);
    std::free(scratch);
    require(status == Status::ok && value == packed_value && index == 13%features && offsets[1] == 1,
        "recover the original value after the interrupted repair");
    ds.close();

    require(ds.open(&input,1,options) == Status::ok,"retry a previously interrupted repair");
    finish();
    al::Part replacement;
    require(ds.next_part(0,0,&replacement) == Status::ok && bad.path != std::string(replacement.path) &&
        std::filesystem::exists(bad.path),"rebuild using a new path and retain the handed-out original path");
}
#endif

} // namespace

int main([[maybe_unused]] int argc, [[maybe_unused]] char **argv) {
    TestDirectory directory;
    const auto path = std::string(directory.name)+"/input";
    FILE *file = std::fopen(path.c_str(),"wb");
    require(file && std::fclose(file) == 0,"create source identity");
    const al::Input input{path.c_str()};
    const al::Provider provider{[](const char *,io::OpenOptions) noexcept { return true; },open_source,
        nullptr,nullptr,[](void *) noexcept {}};
    al::Options options{.providers=&provider,.provider_count=1,.workers=0,
        .workspace_bytes=64u<<20,.cache_bytes=16u<<20,.cache_directory=directory.name,
        .packing=al::Packing::csr,.tune=false};
#ifdef CELLERATOR_TEST_CATALOG_SYNC
    if (argc == 2 && std::string_view(argv[1]) == "catalog-sync") {
        check_catalog_sync(input,options);
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "repair-sync") {
        check_repair_sync(input,options);
        return 0;
    }
#endif
    al::Dataset ds;
    require(ds.open(&input,1,options) == Status::ok,"open to build a single part");
    for (unsigned j = 0; j < 8 && !ds.status().parts; ++j)
        require(ds.step() == Status::ok,"build the initial part");
    al::Part first;
    require(ds.next_part(0,0,&first) == Status::ok && first.rows.first == 0 &&
        first.rows.count && first.rows.count < cells,"initial cache covers a proper prefix");
    const auto old_pin = ds.snapshot();
    check_cached(ds,{.require_source_verified=true,.source_precision=false,.snapshot=old_pin});
    ds.close();

    fixture.tail = first.rows.count;
    options.workers = 1;
    require(ds.open(&input,1,options) == Status::ok,"reopen and resume the partial cache");
    require(fixture.entered.try_acquire_for(5s),"worker reached the uncached tail");
    const al::ReadOptions current{.require_source_verified=true,.source_precision=false};
    const al::ReadOptions pinned{.require_source_verified=true,.source_precision=false,.snapshot=ds.snapshot()};
    std::binary_semaphore start{0};
    std::thread parallel([&] { start.acquire(); check_cached(ds,pinned); });
    start.release();
    check_cached(ds,current);
    parallel.join();
    check_cached(ds,pinned);
    al::PreparedRead prep;
    require(ds.prepare(0,{0,1},{.source_precision=false,.snapshot=old_pin},&prep) == Status::stale,
        "reject a snapshot from the previous session");
    require(ds.prepare(0,{0,1},{},&prep) == Status::not_ready,
        "source-precision read observes the busy provider");
    require(ds.prepare(0,{first.rows.count,1},{.source_precision=false},&prep) == Status::not_ready,
        "uncached read observes the busy provider");

    fixture.resume.release();
    al::Part next;
    require(ds.next_part(first.sequence,5000,&next) == Status::ok && next.rows.first == first.rows.count,
        "background worker publishes the next part after the cached reads");
    require(ds.prepare(0,{0,1},{.wait_ms=5000},&prep) == Status::ok && !prep.part,
        "prepare original precision after the worker resumes");
    float value = 0;
    uint32_t index = 0;
    uint64_t offsets[2]{};
    const io::Destination dst{{&value,&index,offsets,sizeof(value),sizeof(index),sizeof(offsets)}};
    io::MatrixView view;
    require(ds.read(prep,dst,nullptr,0,&view) == Status::ok && view.value == io::ScalarType::f32 &&
        value == source_value && offsets[1] == 1,"original precision stays intact");
    check_cached(ds,{.require_source_verified=true,.source_precision=false},first.path);
    ds.close();
    check_exact_reopen(input,options);
}

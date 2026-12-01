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
#include <limits.h>
#include <string_view>

namespace {

std::atomic<bool> block_catalog_sync{false};
std::binary_semaphore catalog_sync_entered{0}, catalog_sync_resume{0};

} // namespace

extern "C" int __real_fsync(int);

extern "C" int __wrap_fsync(int fd) {
    if (block_catalog_sync.load()) {
        char fd_path[64], path[PATH_MAX];
        std::snprintf(fd_path,sizeof(fd_path),"/proc/self/fd/%d",fd);
        const auto n = ::readlink(fd_path,path,sizeof(path));
        if (n > 0 && std::string_view(path,size_t(n)).find("/catalog.ceio.") != std::string_view::npos &&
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

struct TestDirectory {
    char name[64] = "/tmp/cell-autoload-foreground-XXXXXX";
    TestDirectory() { if (!::mkdtemp(name)) std::exit(1); }
    ~TestDirectory() { std::error_code status; std::filesystem::remove_all(name,status); }
};

struct Fixture {
    io::MatrixInfo info{};
    uint64_t tail = cells;
    std::binary_semaphore entered{0}, resume{0};
} fixture;

void require(bool valid, const char *why) {
    if (!valid) { std::fprintf(stderr,"%s\n",why); std::exit(1); }
}

Status prepare(void *context, io::Block block, io::ReadPlan *out, io::ReadCounters *) noexcept {
    const auto &item = *static_cast<Fixture *>(context);
    return io::plan_block(item.info,block,block.rows.count,out);
}

Status read(void *context, const io::ReadPlan &plan, io::Destination dst,
            io::MatrixView *out, io::ReadCounters *) noexcept {
    auto &item = *static_cast<Fixture *>(context);
    const auto status = io::check_destination(item.info,plan,dst);
    if (status != Status::ok) return status;
    if (plan.block.rows.first == item.tail) {
        item.entered.release();
        item.resume.acquire();
    }
    auto *offsets = static_cast<uint64_t *>(dst.buffers.offsets);
    auto *indices = static_cast<uint32_t *>(dst.buffers.indices);
    auto *values = static_cast<float *>(dst.buffers.values);
    offsets[0] = 0;
    for (uint64_t row = 0; row < plan.block.rows.count; ++row) {
        indices[row] = uint32_t((plan.block.rows.first+row)%features);
        values[row] = source_value;
        offsets[row+1] = row+1;
    }
    *out = io::make_view(item.info,plan,dst);
    return Status::ok;
}

Status axis_requirements(void *, io::Axis axis, io::Range rows, io::AxisRequirements *out,
                         io::ReadCounters *) noexcept {
    if (axis == io::Axis::unspecified || !io::range_fits(rows,axis == io::Axis::row ? cells : features))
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
    fixture.info = {cells,features,generation,{17,io::AxisRole::cells},{19,io::AxisRole::features},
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
        require(status == Status::invalid_data,"reject an altered cached pack after preparing a read");
        return;
    }
    require(status == Status::ok && view.value == io::ScalarType::f16 &&
        view.validation == io::Validation::source_verified && view.entries == rows.count &&
        (counts.valid & io::backend_reads_valid) && counts.backend_reads == 1,
        "read the authenticated cached part while the source worker is blocked");
    require(offsets[0] == 0,"first cached offset");
    for (uint64_t j = 0; j < rows.count; ++j)
        require(values[j] == packed_value && indices[j] == (rows.first+j)%features &&
            offsets[j+1] == j+1,"cached logical row contents");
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
}

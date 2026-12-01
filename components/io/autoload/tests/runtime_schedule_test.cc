#include <Cellerator/io/autoload.hh>
#include <Cellerator/io/buffers.hh>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>

namespace {

namespace io = cellerator::io;
namespace al = io::autoload;
using io::Status;
using namespace std::chrono_literals;

constexpr unsigned sources = 5, probe = sources-1;
constexpr uint64_t cells = 2048, features = 8;
constexpr float probe_value = 1.0001f;

struct TestDirectory {
    char name[64] = "/tmp/cell-autoload-schedule-XXXXXX";
    TestDirectory() { if (!::mkdtemp(name)) std::exit(1); }
    ~TestDirectory() { std::error_code status; std::filesystem::remove_all(name,status); }
};

struct Fixture {
    uint64_t generation = 0;
    unsigned lane = 0;
} fixture[sources];

std::atomic<unsigned> in_replay{0}, peak_replays{0}, source_reads{0};

void require(bool valid, const char *why) {
    if (!valid) { std::fprintf(stderr,"%s\n",why); std::exit(1); }
}

io::MatrixInfo source_info(const Fixture &item) noexcept {
    return {item.lane == probe ? 8u : cells,features,item.generation,
        {17,io::AxisRole::cells},{19,io::AxisRole::features},
        io::Layout::csr,item.lane == probe ? io::ScalarType::f32 : io::ScalarType::f16,
        io::ScalarType::u32,io::ScalarType::u64};
}

Status prepare(void *context, io::Block block, io::ReadPlan *out, io::ReadCounters *) noexcept {
    const auto info = source_info(*static_cast<Fixture *>(context));
    return io::plan_block(info,block,block.rows.count,out);
}

Status read(void *context, const io::ReadPlan &plan, io::Destination dst,
            io::MatrixView *out, io::ReadCounters *) noexcept {
    ++source_reads;
    const auto &item = *static_cast<Fixture *>(context);
    const auto info = source_info(item);
    const auto status = io::check_destination(info,plan,dst);
    if (status != Status::ok) return status;
    // Controlled source latency ensures the test compares real, overlapping
    // reads on distinct sources without depending on the host's IO rate.
    if (plan.block.rows.count == 32 && plan.block.rows.first < 384) {
        const auto concurrent = ++in_replay;
        auto peak = peak_replays.load();
        while (peak < concurrent && !peak_replays.compare_exchange_weak(peak,concurrent)) {}
        std::this_thread::sleep_for(8ms);
        --in_replay;
    }
    auto *offsets = static_cast<uint64_t *>(dst.buffers.offsets);
    auto *indices = static_cast<uint32_t *>(dst.buffers.indices);
    offsets[0] = 0;
    for (uint64_t row = 0; row < plan.block.rows.count; ++row) {
        indices[row] = uint32_t((plan.block.rows.first+row)%features);
        if (item.lane == probe) static_cast<float *>(dst.buffers.values)[row] = probe_value;
        else static_cast<uint16_t *>(dst.buffers.values)[row] = uint16_t(0x3c00+item.lane);
        offsets[row+1] = row+1;
    }
    *out = io::make_view(info,plan,dst);
    return Status::ok;
}

Status open_source(const char *path, io::OpenOptions, const char *, size_t, uint64_t generation,
                   void **owner, io::Source *source) noexcept {
    const unsigned i = unsigned(path[std::char_traits<char>::length(path)-1]-'0');
    if (i >= sources) return Status::invalid_argument;
    auto &item = fixture[i];
    item = {generation,i};
    *owner = &item;
    source->context = &item;
    source->info = source_info(item);
    source->prepare = prepare;
    source->read_into = read;
    return Status::ok;
}

void report_foreground(al::Dataset &ds, uint64_t *epoch, uint8_t *arm) {
    al::PreparedRead prep;
    const auto status = ds.prepare(probe,{0,1},{},&prep);
    if (status == Status::not_ready) return;
    // The FP16 spool cannot serve this original-precision probe.
    require(status == Status::ok && !prep.part && prep.info.value == io::ScalarType::f32,
        "prepare uncached foreground source precision");
    if (!prep.schedule_epoch || (*epoch == prep.schedule_epoch && *arm == prep.schedule_arm)) return;
    *epoch = prep.schedule_epoch;
    *arm = prep.schedule_arm;
    float value = 0;
    uint32_t index = 0;
    uint64_t offsets[2]{};
    const io::Destination d{{&value,&index,offsets,sizeof(value),sizeof(index),sizeof(offsets)}};
    io::MatrixView view;
    require(ds.read(prep,d,nullptr,0,&view) == Status::ok && view.value == io::ScalarType::f32 && value == probe_value &&
        index == 0 && offsets[1] == 1,"verified foreground result during replay");
    // A caller whose completion regresses under the candidate makes a
    // matched observation across the two actual scheduler variants.
    require(ds.observe({prep.generation,prep.revision,prep.source,1,1,
        prep.schedule_arm ? 15000000u : 5000000u,0,prep.schedule_epoch,prep.schedule_arm,true,false,view.validation}) ==
        Status::ok,"report foreground completion");
}

al::Progress run(bool guard) {
    TestDirectory directory;
    al::Input inputs[sources];
    std::string files[sources];
    for (unsigned i = 0; i < sources; ++i) {
        files[i] = std::string(directory.name)+"/input"+std::to_string(i);
        FILE *file = std::fopen(files[i].c_str(),"wb");
        require(file && std::fclose(file) == 0,"create source identity");
        inputs[i].path = files[i].c_str();
    }
    const al::Provider provider{[](const char *,io::OpenOptions) noexcept { return true; },open_source,
        nullptr,nullptr,[](void *) noexcept {}};
    const al::Options options{.providers=&provider,.provider_count=1,.workers=4,
        .workspace_bytes=64u<<20,.cache_bytes=32u<<20,.cache_directory=directory.name,
        .packing=al::Packing::sliced_ell};
    peak_replays = 0;
    al::Dataset ds;
    require(ds.open(inputs,sources,options) == Status::ok,"open progressive collection");
    al::Part first;
    require(ds.next_part(0,2000,&first) == Status::ok && first.rows.count && ds.status().runtime_pairs == 0,
        "first part delivered before schedule trials");

    uint64_t epoch = 0;
    uint8_t arm = 0;
    bool lookahead = false, expanded = false;
    const auto until = std::chrono::steady_clock::now()+15s;
    auto progress = ds.status();
    while (!progress.complete && std::chrono::steady_clock::now() < until) {
        require(progress.active_workers <= options.workers,"limit applied to native workers");
        require(progress.peak_managed_bytes <= options.workspace_bytes,"replay stays inside workspace");
        lookahead |= progress.trial_lookahead > 1;
        if (progress.runtime_workers == 4) expanded = true;
        if (guard) report_foreground(ds,&epoch,&arm);
        std::this_thread::sleep_for(1ms);
        progress = ds.status();
    }
    if (!progress.complete || progress.runtime_pairs < (guard ? 1u : 3u) || peak_replays < 3) {
        std::fprintf(stderr,"complete=%d guard=%d pairs=%llu peak=%u trials=%llu\n",
            progress.complete,guard,static_cast<unsigned long long>(progress.runtime_pairs),peak_replays.load(),
            static_cast<unsigned long long>(progress.runtime_trials));
        require(false,"collection completes after matched parallel trial");
    }
    if (guard) {
        require(progress.matched_completion_pairs && progress.runtime_rejected && !expanded,
            "matched foreground regression vetoes worker growth");
    } else {
        require(progress.runtime_promotions && expanded && lookahead,
            "parallel schedule applied and lookahead explored");
        ds.close();
        source_reads = 0;
        al::Dataset reopened;
        require(reopened.open(inputs,sources,options) == Status::ok,"reopen original collection");
        const auto restored = reopened.status();
        auto warm = restored;
        const auto timeout = std::chrono::steady_clock::now()+5s;
        while (!warm.complete && std::chrono::steady_clock::now() < timeout) {
            std::this_thread::sleep_for(1ms);
            warm = reopened.status();
        }
        require(warm.complete && warm.runtime_workers == progress.runtime_workers &&
            warm.runtime_lookahead == progress.runtime_lookahead,"reuse scoped scheduler winner");
        require(!warm.runtime_trials && !warm.trials && !source_reads &&
            warm.parts == restored.parts && warm.parts &&
            std::string(warm.manifest_path) == progress.manifest_path,
            "fully covered warm cache performs no source replay or repack trials");
    }
    return progress;
}

} // namespace

int main() {
    const auto parallel = run(false);
    const auto guarded = run(true);
    std::printf("accepted %llu, matched pairs %llu, guarded %llu\n",
        static_cast<unsigned long long>(parallel.runtime_promotions),
        static_cast<unsigned long long>(parallel.runtime_pairs),
        static_cast<unsigned long long>(guarded.matched_completion_pairs));
}

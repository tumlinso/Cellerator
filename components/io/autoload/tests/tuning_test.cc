#include <Cellerator/io/autoload_tuning.hh>

#include "../repack.hh"

#if CELLERATOR_TEST_NATIVE_TUNING
#include "../delivery_trial.hh"
#include <Cellerator/io/buffers.hh>
#endif

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

namespace {

using namespace cellerator::io;
using namespace cellerator::io::autoload;
namespace internal = cellerator::io::autoload::detail;

void check(bool result, const char *description) {
    if (result) return;
    fprintf(stderr, "%s\n", description);
    abort();
}

constexpr TuningContext context{1, 2, 3, 64u << 20, 64u << 20, 4, 2};

TuningWindow window(uint64_t work, uint64_t ns, uint64_t latency = 50, uint64_t completion = 0) {
    return {work, 256, 2000, ns, latency, completion, 100, 100, TuningCache::decoded};
}

void workers_and_delivery() {
    Tuner tuner;
    check(tuner.start(context) && tuner.schedule().layout == TuningLayout::csr, "start with CSR");
    TuningCandidate candidate;
    check(tuner.next(&candidate, nullptr, 0, tune_workers) && candidate.schedule.workers == 2, "trial two workers");
    check(tuner.observe(candidate, window(1, 100), window(2, 1)) == TuningDecision::incomparable,
          "different logical work rejected");
    check(tuner.observe(candidate, window(1, 100), window(1, 80)) == TuningDecision::trial, "first paired window");
    check(tuner.observe(candidate, window(1, 100), window(1, 80)) == TuningDecision::incomparable,
          "duplicate sample rejected");
    check(tuner.observe(candidate, window(2, 100), window(2, 130)) == TuningDecision::trial, "outlier sample");
    check(tuner.observe(candidate, window(3, 100), window(3, 80)) == TuningDecision::promoted, "median gain");
    check(tuner.schedule().workers == 2 && tuner.revision() == candidate.revision, "winner active");
    check(tuner.next(&candidate, nullptr, 0, tune_workers) && candidate.schedule.workers == 4, "ramp to four workers");
    for (uint64_t work = 1; work <= 3; ++work) {
        const auto result = tuner.observe(candidate, window(work, 100), window(work, 80, 60));
        check(result == (work == 3 ? TuningDecision::restored : TuningDecision::trial), "latency guard");
    }
    check(tuner.schedule().workers == 2 && tuner.revision() == candidate.base_revision, "restore incumbent");
    check(tuner.next(&candidate, nullptr, 0, tune_batch) && candidate.schedule.batch_bytes > (1u << 20),
          "trial larger batches");
    for (uint64_t work = 1; work <= 3; ++work) {
        const auto result = tuner.observe(candidate, window(work, 100, 50, 180), window(work, 120, 50, 150));
        check(result == (work == 3 ? TuningDecision::promoted : TuningDecision::trial), "caller completion wins");
    }
    check(tuner.next(&candidate, nullptr, 0, tune_bundle), "next candidate");
    auto overflow = window(1, 10);
    overflow.host_bytes = context.host_bytes+1;
    check(tuner.observe(candidate, window(1, 100), overflow) == TuningDecision::over_budget, "host budget guard");
}

void layouts_and_reopen() {
    unsigned lengths[64], order[64];
    cellerator::layout::SlicedEllSlice slices[8];
    for (unsigned i = 0; i < 64; ++i) lengths[i] = i%8 == 0 ? 50 : 2;
    LayoutEstimate layouts[maximum_layout_estimates];
    const size_t count = estimate_layouts(lengths, 64, 80, context.host_bytes, order, 64, slices, 8,
                                          layouts, maximum_layout_estimates);
    check(count == maximum_layout_estimates, "all layout estimates");
    check(layouts[0].bytes > layouts[1].bytes, "row sorting reduces skewed bundle padding");
    LayoutEstimate compact[maximum_layout_estimates];
    check(estimate_layouts(lengths,64,80,context.host_bytes,order,64,slices,8,
          compact,maximum_layout_estimates,true,true) == count,"compact layout estimates");
    const size_t entries = 8*50+56*2;
    check(layouts[count-1].bytes-compact[count-1].bytes == entries*sizeof(uint16_t) &&
          compact[0].bytes < layouts[0].bytes,"charge compact feature indices in both layouts");
    LayoutEstimate row_metadata[maximum_layout_estimates];
    check(estimate_layouts(lengths,64,80,context.host_bytes,order,64,slices,8,
          row_metadata,maximum_layout_estimates,true,true,true,true) == count,
          "row metadata layout estimates");
    constexpr size_t prefix_saved = 65*sizeof(uint64_t)-sizeof(uint32_t)-62*sizeof(uint16_t);
    check(compact[count-1].bytes-row_metadata[count-1].bytes == prefix_saved &&
          compact[0].bytes-row_metadata[0].bytes == prefix_saved+64*8 &&
          compact[1].bytes-row_metadata[1].bytes == prefix_saved+64*6,
          "charge anchored offsets and implicit or narrow row maps");
    const TuningSchedule sell{.layout=TuningLayout::sliced_ell};
    const unsigned seed = compact_sell_seed(sell,layouts,count);
    check(seed == 64, "screen gross padding before committing the first SELL part");
    Tuner bootstrap;
    check(bootstrap.start(context,{.allow_csr=false}) && bootstrap.seed_sorted(seed) &&
          bootstrap.schedule().slice_rows == 16 && bootstrap.schedule().sort_window == seed,
          "bootstrap retains the seed height and selects sorted slices");
    check(!bootstrap.seed_sorted(256), "bootstrap preserves an established geometry");

    Tuner automatic;
    TuningCandidate candidate;
    const LayoutEstimate equal_cost[]{{TuningLayout::csr,0,0,1024},
                                      {TuningLayout::sliced_ell,16,0,1024}};
    check(automatic.start(context) && automatic.next(&candidate,equal_cost,2,tune_layout) &&
          candidate.schedule.layout == TuningLayout::sliced_ell, "trial SELL from default CSR");
    for (uint64_t work = 1; work <= 3; ++work) {
        const auto observation = window(work,100);
        const auto decision = automatic.observe(candidate,observation,observation);
        check(decision == (work == 3 ? TuningDecision::restored : TuningDecision::trial),
              "equally fast SELL retains CSR");
    }

    Tuner tuner;
    check(tuner.start(context,{},sell), "layout context");
    check(tuner.next(&candidate, layouts, count, tune_layout), "measured layout candidate");
    for (uint64_t work = 1; work <= 3; ++work) {
        auto base = window(work,100,0);
        auto trial = window(work,110,0);
        base.estimated_spool_ns = 120;
        trial.estimated_spool_ns = 20;
        const auto result = tuner.observe(candidate,base,trial);
        check(result == (work == 3 ? TuningDecision::promoted : TuningDecision::trial), "layout promotion");
    }
    char directory[] = "/tmp/cellerator-tuner-XXXXXX";
    check(mkdtemp(directory), "record directory");
    char path[128];
    snprintf(path, sizeof(path), "%s/record", directory);
    check(load_tuning_record(path, nullptr) == Status::invalid_argument, "record output required");
    check(save_tuning_record(path, tuner.record()) == Status::ok, "save winner");
    TuningRecord record;
    check(load_tuning_record(path, &record) == Status::ok, "read winner");
    Tuner reopened;
    check(reopened.start(context) && reopened.restore(record), "restore scoped winner");
    check(reopened.schedule().layout == candidate.schedule.layout &&
          reopened.revision() > candidate.revision, "restore fresh revision");
    TuningContext drifted = context;
    ++drifted.workload;
    check(reopened.start(drifted) && !reopened.restore(record), "workload drift requires new tuning");
    const int fd = open(path, O_WRONLY);
    check(fd >= 0 && pwrite(fd, "!", 1, 30) == 1 && close(fd) == 0, "change record byte");
    check(load_tuning_record(path, &record) == Status::invalid_data, "bad checksum rejected");
    check(unlink(path) == 0 && rmdir(directory) == 0, "clear fixture");
}

void assembly_order_and_reuse() {
    native::ManifestEntry entries[4], ordered[4];
    size_t permutation[4];
    for (uint64_t i = 0; i < 4; ++i) {
        entries[i].part.rows = {i*16, 16};
        entries[i].part.slots = size_t((4-i)*16);
        entries[i].part.slice_rows = 16;
    }
    check(internal::order_manifest_entries(entries, 4, nullptr, permutation, ordered), "reorder physical bundles");
    check(ordered[0].part.rows.first == 48 && ordered[3].part.rows.first == 0 &&
          entries[0].part.rows.first == 0, "canonical row identity survives publication");
    const uint64_t demand[4] = {0, 3, 0, 1};
    check(internal::order_manifest_entries(entries, 4, demand, permutation, ordered) &&
          ordered[0].part.rows.first == 16 && ordered[1].part.rows.first == 48, "prioritize measured demand");
    check(!worth_repacking(300, 100, 70, 10) && worth_repacking(300, 100, 70, 11),
          "require full repack cost to amortize");
}

#if CELLERATOR_TEST_NATIVE_TUNING
struct SparseFixture {
    static constexpr unsigned rows = 96, columns = 64;
    uint64_t offsets[rows+1]{};
    uint32_t indices[rows*columns]{};
    uint16_t values[rows*columns]{};

    SparseFixture() {
        size_t used = 0;
        for (unsigned row = 0; row < rows; ++row) {
            const unsigned entries = row%4 == 0 ? 50 : 2;
            for (unsigned entry = 0; entry < entries; ++entry) {
                indices[used] = entry/2;
                values[used++] = entry%2 ? 0x8000 : 0x3c00;
            }
            offsets[row+1] = used;
        }
    }

    MatrixInfo info() const {
        return {rows,columns,11,{1,AxisRole::cells},{2,AxisRole::features},Layout::csr,
            ScalarType::f16,ScalarType::u32,ScalarType::u64,offsets[rows],true};
    }

    static Status prepare(void *context, Block block, ReadPlan *plan, ReadCounters *) noexcept {
        const auto &f = *static_cast<const SparseFixture *>(context);
        if (!block_fits(f.info(),block)) return Status::invalid_argument;
        const uint64_t entries = f.offsets[block.rows.first+block.rows.count]-f.offsets[block.rows.first];
        return plan_block(f.info(),block,entries,plan);
    }

    static Status read(void *context, const ReadPlan &plan, Destination out, MatrixView *view,
                       ReadCounters *) noexcept {
        const auto &f = *static_cast<const SparseFixture *>(context);
        const auto status = check_destination(f.info(),plan,out);
        if (status != Status::ok) return status;
        const auto first = f.offsets[plan.block.rows.first];
        __builtin_memcpy(out.buffers.values,f.values+first,plan.value_bytes);
        __builtin_memcpy(out.buffers.indices,f.indices+first,plan.index_bytes);
        for (uint64_t row = 0; row <= plan.block.rows.count; ++row)
            static_cast<uint64_t *>(out.buffers.offsets)[row] = f.offsets[plan.block.rows.first+row]-first;
        *view = make_view(f.info(),plan,out);
        return Status::ok;
    }

    Source source() { return {this,info(),{},prepare,read}; }
};

void measured_replay_and_repack() {
    SparseFixture fixture;
    const auto source = fixture.source();
    native::PartInfo prototype{1,11,0,{0,fixture.rows},fixture.columns,1,2};
    alignas(native::part_alignment) unsigned char storage[128u << 10];
    TuningSchedule a{.layout=TuningLayout::sliced_ell}, b = a;
    a.coalesce_rows = 16;
    b.coalesce_rows = 48;
    b.sort_window = 64;
    TuningWindow base, trial;
    const auto base_status = internal::replay_delivery_window(source,prototype,a,false,storage,sizeof(storage),&base);
    const auto trial_status = internal::replay_delivery_window(source,prototype,b,false,storage,sizeof(storage),&trial);
    if (base_status != Status::ok || trial_status != Status::ok)
        fprintf(stderr, "replay statuses %u %u\n", unsigned(base_status), unsigned(trial_status));
    check(base_status == Status::ok && trial_status == Status::ok, "real seekable comparison");
    check(base.cells == fixture.rows && base.work == trial.work && base.cells == trial.cells &&
          base.entries == trial.entries && trial.entries == fixture.offsets[fixture.rows] &&
          base.elapsed_ns && trial.elapsed_ns && base.foreground_p95_ns && trial.foreground_p95_ns,
          "replay compares fixed logical work");
    check(trial.spool_bytes < base.spool_bytes, "screened sorted replay reduces actual packed bytes");
    auto info = prototype;
    info.revision = 1;
    alignas(native::part_alignment) unsigned char old_payload[64u << 10], new_payload[64u << 10];
    alignas(native::part_alignment) unsigned char scratch[64u << 10];
    const MatrixView original{{{0,fixture.rows},{0,fixture.columns}},Layout::csr,ScalarType::f16,
        ScalarType::u32,ScalarType::u64,Validation::source_verified,fixture.values,fixture.indices,
        fixture.offsets,0,0,fixture.offsets[fixture.rows]};
    check(native::pack(original,&info,{16,64,true,false},scratch,sizeof(scratch),
                      old_payload,sizeof(old_payload)) == Status::ok,"prepare original SELL bundle");
    uint16_t values[SparseFixture::rows*SparseFixture::columns];
    uint32_t indices[SparseFixture::rows*SparseFixture::columns];
    uint64_t offsets[SparseFixture::rows+1];
    const Buffers csr{values,indices,offsets,sizeof(values),sizeof(indices),sizeof(offsets)};
    b.layout = TuningLayout::csr;
    native::PartInfo replacement;
    check(internal::repack_part(info,old_payload,info.bytes,2,b,csr,scratch,sizeof(scratch),
                              new_payload,sizeof(new_payload),&replacement) == Status::ok,
          "repack from archived FP16 source");
    MatrixView view;
    check(native::read_rows(replacement,new_payload,replacement.bytes,replacement.rows,csr,&view) == Status::ok &&
          replacement.source == info.source && replacement.source_generation == info.source_generation &&
          replacement.revision == 2 && view.entries == original.entries &&
          !__builtin_memcmp(original.offsets,view.offsets,sizeof(offsets)) &&
          !__builtin_memcmp(original.indices,view.indices,view.entries*sizeof(uint32_t)) &&
          !__builtin_memcmp(original.values,view.values,view.entries*sizeof(uint16_t)),
          "repack preserves canonical order, duplicates and exact FP16 bits");
}
#endif

} // namespace

int main() {
    workers_and_delivery();
    layouts_and_reopen();
    assembly_order_and_reuse();
#if CELLERATOR_TEST_NATIVE_TUNING
    measured_replay_and_repack();
#endif
}

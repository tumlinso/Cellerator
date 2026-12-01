#pragma once

#include "cell_sparse.hh"

#include <Cellerator/io/autoload_tuning.hh>
#include <Cellerator/io/native.hh>

#include <time.h>

namespace cellerator::io::autoload::detail {
namespace delivery_trial {

struct Workspace {
    unsigned char *data;
    size_t size, used = 0;
    bool fit = true;

    void *take(size_t bytes, size_t alignment) noexcept {
        if (!bytes) return nullptr;
        const size_t gap = (alignment-used%alignment)%alignment;
        if (!fit || gap > size-used || bytes > size-used-gap) {
            fit = false;
            return nullptr;
        }
        used += gap+bytes;
        return data+used-bytes;
    }

    Buffers buffers(const ReadPlan &p) noexcept {
        return {take(p.value_bytes,8),take(p.index_bytes,8),take(p.offset_bytes,8),
            p.value_bytes,p.index_bytes,p.offset_bytes};
    }
};

inline uint64_t now_ns() noexcept {
    timespec stamp{};
    return clock_gettime(CLOCK_MONOTONIC, &stamp)
        ? 0 : uint64_t(stamp.tv_sec)*1000000000u+uint64_t(stamp.tv_nsec);
}

inline Status pack_block(Source source, native::PartInfo &part,
                         TuningSchedule schedule, layout::SlicedEllPackOptions options,
                         Workspace &workspace, native::IndexPacking indices, native::RowPacking rows) noexcept {
    CellSparsePlan plan;
    auto status = prepare_cell_sparse(source,part.rows,&plan);
    if (status != Status::ok) return status;
    const auto input = workspace.buffers(plan.input);
    const auto output = plan.copy ? workspace.buffers(plan.output) : input;
    if (!workspace.fit || (part.rows.count > 1 && workspace.used > schedule.batch_bytes))
        return Status::capacity;
    MatrixView view;
    status = read_cell_sparse(source,plan,{input},output,&view);
    if (status != Status::ok) return status;
    native::PackRequirements required;
    status = native::pack_requirements(view,part.layout,options,&required,indices,rows);
    if (status != Status::ok) return status;
    auto *scratch = workspace.take(required.workspace_bytes,native::part_alignment);
    auto *bytes = workspace.take(required.payload_bytes,native::part_alignment);
    if (!workspace.fit) return Status::capacity;
    status = native::pack(view,&part,options,scratch,required.workspace_bytes,bytes,required.payload_bytes,indices,rows);
    return status == Status::ok && part.rows.count > 1 && part.bytes > schedule.bundle_bytes
        ? Status::capacity : status;
}

} // namespace delivery_trial

// Replay a seekable range already used by the session. Both schedules start
// with the prepared source, use the same logical rows, and finish each bundle
// in the supplied storage. Timing covers prepare, read, and pack. The latency
// proxy weights each delivered row, independently of physical batch size.
inline Status replay_delivery_window(Source source, native::PartInfo prototype, TuningSchedule schedule,
                                    bool allow_fp16_conversion, void *aligned_storage, size_t capacity,
                                    TuningWindow *out, native::IndexPacking indices = native::IndexPacking::u32,
                                    native::RowPacking rows = {}) noexcept {
    using namespace delivery_trial;
    if (!out || !aligned_storage || uintptr_t(aligned_storage)%native::part_alignment
        || !prototype.rows.count || prototype.rows.first == UINT64_MAX
        || !schedule.coalesce_rows || !schedule.batch_bytes || !schedule.bundle_bytes
        || !source.prepare || !source.read_into || !capacity) return Status::invalid_argument;
    if (prototype.rows.count > UINT64_MAX-prototype.rows.first) return Status::invalid_argument;
    prototype.layout = schedule.layout == TuningLayout::csr ? native::PartLayout::csr : native::PartLayout::sliced_ell;
    const layout::SlicedEllPackOptions options{schedule.slice_rows,schedule.sort_window,
        schedule.sort_window != 0,allow_fp16_conversion};
    const uint64_t total = prototype.rows.count;
    TuningWindow result{prototype.rows.first+1,total,0,0,0,0,0,0,TuningCache::cached_source};
    uint64_t samples[32];
    unsigned sampled = 0;
    const uint64_t start = now_ns();
    if (!start) return Status::io_error;
    for (uint64_t i = 0; i < total;) {
        const uint64_t began = now_ns();
        native::PartInfo part = prototype;
        part.rows.first += i;
        const uint64_t left = total-i;
        part.rows.count = left < schedule.coalesce_rows ? left : schedule.coalesce_rows;
        Workspace workspace{};
        for (;;) {
            workspace = {static_cast<unsigned char *>(aligned_storage),capacity};
            const auto status = pack_block(source,part,schedule,options,workspace,indices,rows);
            if (status == Status::ok) break;
            if (status != Status::capacity || part.rows.count == 1) return status;
            part.rows.count /= 2;
        }
        i += part.rows.count;
        const uint64_t elapsed = now_ns()-began;
        while (sampled < 32 && i > (total/32)*sampled+(total%32)*sampled/32) {
            samples[sampled++] = elapsed ? elapsed : 1;
        }
        if (result.host_bytes < workspace.used) result.host_bytes = workspace.used;
        if (__builtin_add_overflow(result.entries,part.entries,&result.entries)
            || __builtin_add_overflow(result.spool_bytes,part.bytes,&result.spool_bytes)) return Status::capacity;
    }
    result.elapsed_ns = now_ns()-start;
    if (!result.elapsed_ns) result.elapsed_ns = 1;
    for (unsigned i = 1; i < sampled; ++i) {
        const auto value = samples[i];
        unsigned j = i;
        while (j && value < samples[j-1]) { samples[j] = samples[j-1]; --j; }
        samples[j] = value;
    }
    result.foreground_p95_ns = samples[(sampled*95u+99u)/100u-1u];
    *out = result;
    return Status::ok;
}

} // namespace cellerator::io::autoload::detail

#include "../provider.hh"
#include <Cellerator/io/buffers.hh>
#include <sys/stat.h>

import cellerator.io.anndata;

namespace cellerator::io::detail {
namespace {

namespace ad = ::anndatapp;

struct AnnFile {
    ad::BackedAnnData file;
    ad::BackedArray array;
    MatrixInfo info;
    ad::DType dtype, index_dtype, offset_dtype;
    bool parallel_reads;
    uint64_t preferred_major;
};

struct AnnWorker {
    ad::TransferContext transfer;
    MatrixInfo info;
    ad::DType dtype, index_dtype, offset_dtype;
};

ScalarType scalar(ad::DType dtype) noexcept {
    switch (dtype) {
    case ad::DType::boolean: return ScalarType::boolean;
    case ad::DType::int8: return ScalarType::i8;
    case ad::DType::uint8: return ScalarType::u8;
    case ad::DType::int16: return ScalarType::i16;
    case ad::DType::uint16: return ScalarType::u16;
    case ad::DType::int32: return ScalarType::i32;
    case ad::DType::uint32: return ScalarType::u32;
    case ad::DType::int64: return ScalarType::i64;
    case ad::DType::uint64: return ScalarType::u64;
    case ad::DType::float16: return ScalarType::f16;
    case ad::DType::float32: return ScalarType::f32;
    case ad::DType::float64: return ScalarType::f64;
    }
    return ScalarType::invalid;
}

Status status(const ad::Error &error) noexcept {
    switch (error.code()) {
    case ad::ErrorCode::invalid_argument:
    case ad::ErrorCode::out_of_bounds:
    case ad::ErrorCode::dtype_mismatch:
    case ad::ErrorCode::shape_mismatch: return Status::invalid_argument;
    case ad::ErrorCode::unsupported_layout:
    case ad::ErrorCode::unsupported_encoding:
    case ad::ErrorCode::unsupported_version:
    case ad::ErrorCode::unsupported_dtype:
    case ad::ErrorCode::unavailable_filter: return Status::unsupported;
    case ad::ErrorCode::invalid_sparse_structure: return Status::invalid_data;
    default: return Status::io_error;
    }
}

void report(ReadCounters *out, const ad::TransferStats &before, const ad::TransferStats &after) noexcept {
    out->backend_reads = after.read_calls - before.read_calls;
    out->backend_bytes = after.read_bytes - before.read_bytes;
    out->valid = backend_reads_valid | backend_bytes_valid;
}

ad::ReadBlock2D native_block(Block block) noexcept {
    return {{size_t(block.rows.first),size_t(block.columns.first)},
        {size_t(block.rows.count),size_t(block.columns.count)}};
}

Status prepare(void *context, Block block, ReadPlan *out, ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    if (!out) return Status::invalid_argument;
    auto &worker = *static_cast<AnnWorker *>(context);
    ReadPlan plan;
    auto result = plan_block(worker.info,block,0,&plan);
    if (result != Status::ok) return result;
    try {
        const auto before = counters ? worker.transfer.stats() : ad::TransferStats{};
        ad::ReadPlan2D native;
        const auto req = worker.transfer.prepare_2d(native_block(block),native);
        if (counters) report(counters,before,worker.transfer.stats());
        result = plan_block(worker.info,block,req.entries,&plan);
        if (result != Status::ok) return result;
        for (unsigned i=0; i<4; ++i) plan.provider[i] = native.token[i];
        *out = plan;
        return Status::ok;
    } catch (const ad::Error &error) {
        return status(error);
    } catch (...) {
        return Status::io_error;
    }
}

Status read_into(void *context, const ReadPlan &plan, Destination destination,
                 MatrixView *out, ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    if (!out) return Status::invalid_argument;
    *out = {};
    auto &worker = *static_cast<AnnWorker *>(context);
    const auto result = check_destination(worker.info,plan,destination);
    if (result != Status::ok) return result;
    const auto view = make_view(worker.info,plan,destination);
    const auto block = native_block(plan.block);
    const auto &b = destination.buffers;
    ad::ReadPlan2D native;
    for (unsigned i=0; i<4; ++i) native.token[i] = plan.provider[i];
    try {
        const auto before = counters ? worker.transfer.stats() : ad::TransferStats{};
        if (view.layout == Layout::dense) {
            const ptrdiff_t strides[]{view.row_stride_bytes,view.column_stride_bytes};
            worker.transfer.read_2d_into(block,native,ad::DenseBufferView{b.values,worker.dtype,2,block.count,strides});
        } else {
            if (native.token[2] > native.token[3] || native.token[3] - native.token[2] != plan.entries)
                return Status::invalid_argument;
            const size_t majors = view.layout == Layout::csr ? block.count[0] : block.count[1];
            worker.transfer.read_2d_into(block,native,ad::SparseBuffer{b.values,b.indices,b.offsets,
                worker.dtype,worker.index_dtype,worker.offset_dtype,size_t(plan.entries),size_t(plan.entries),majors+1});
        }
        if (counters) report(counters,before,worker.transfer.stats());
        *out = view;
        return Status::ok;
    } catch (const ad::Error &error) {
        return status(error);
    } catch (...) {
        return Status::io_error;
    }
}

void close_file(void *file) noexcept { delete static_cast<AnnFile *>(file); }
void close_worker(void *worker) noexcept { delete static_cast<AnnWorker *>(worker); }

Status open_worker(void *state, WorkerOptions options, void **out, Source *source) noexcept {
    if (!options.scratch_bytes) return Status::invalid_argument;
    auto &file = *static_cast<AnnFile *>(state);
    try {
        auto transfer = file.array.prepare_transfer(options.scratch_bytes);
        const auto stats = transfer.stats();
        auto *worker = new AnnWorker{static_cast<ad::TransferContext &&>(transfer),file.info,
            file.dtype,file.index_dtype,file.offset_dtype};
        const auto reservation = stats.scratch_bytes > options.scratch_bytes ? stats.scratch_bytes : options.scratch_bytes;
        *out = worker;
        *source = {worker,worker->info,{file.parallel_reads,file.preferred_major,reservation},prepare,read_into};
        return Status::ok;
    } catch (const ad::Error &error) {
        return status(error);
    } catch (...) {
        return Status::io_error;
    }
}

constexpr Provider provider{close_file,open_worker,close_worker};

}

Status open_anndata(const char *path, OpenOptions options, uint64_t generation, File *out) noexcept {
    if (!path || !*path || !out || !generation || options.index_path ||
        options.grouped_axis != Axis::unspecified) return Status::invalid_argument;
    struct stat st{};
    if (::stat(path,&st)) return Status::io_error;
    try {
        ad::BackedAnnData file;
        if (S_ISDIR(st.st_mode)) {
#if ANNDATAPP_HAS_ZARR
            file = ad::open_zarr(path);
#else
            return Status::unsupported;
#endif
        } else if (S_ISREG(st.st_mode)) {
#if ANNDATAPP_HAS_HDF5
            file = ad::open_h5ad(path);
#else
            return Status::unsupported;
#endif
        } else return Status::unsupported;
        auto array = options.array ? file.layer(options.array) : file.x();
        const auto g = array.storage_geometry();
        if (g.shape.size() != 2) return Status::unsupported;
        const bool dense = g.layout == ad::Layout::dense;
        const auto layout = dense ? Layout::dense : g.layout == ad::Layout::csr ? Layout::csr : Layout::csc;
        const auto i = dense ? ad::DType::int32 : array.index_dtype();
        const auto o = dense ? ad::DType::int32 : array.offset_dtype();
        auto row = options.row_axis, column = options.column_axis;
        if (row.role == AxisRole::unspecified) row.role = AxisRole::cells;
        if (column.role == AxisRole::unspecified) column.role = AxisRole::features;
        MatrixInfo info{g.shape[0],g.shape[1],generation,row,column,layout,scalar(g.dtype),
            dense ? ScalarType::invalid : scalar(i),dense ? ScalarType::invalid : scalar(o)};
        if (dense) info.stored_entries_known = !__builtin_mul_overflow(info.rows,info.columns,&info.stored_entries);
        else if (g.data.shape.size() == 1) {
            info.stored_entries = g.data.shape[0];
            info.stored_entries_known = true;
        }
        const uint64_t preferred = dense && g.data.chunks.size() == 2 ? g.data.chunks[0] : 0;
        auto *state = new AnnFile{static_cast<ad::BackedAnnData &&>(file),static_cast<ad::BackedArray &&>(array),
            info,g.dtype,i,o,g.parallel_reads,preferred};
        *out = {state,&provider,info};
        return Status::ok;
    } catch (const ad::Error &error) {
        return status(error);
    } catch (...) {
        return Status::io_error;
    }
}

}

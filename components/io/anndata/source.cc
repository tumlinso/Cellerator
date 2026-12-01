#include "../provider.hh"
#include <Cellerator/io/buffers.hh>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

import cellerator.io.anndata;

namespace cellerator::io::detail {
namespace {

namespace ad = ::anndatapp;

constexpr size_t tracked_zarr_nodes = 15;

struct AnnFile {
    ad::BackedAnnData file;
    ad::BackedArray array;
    MatrixInfo info;
    ad::DType dtype, index_dtype, offset_dtype;
    bool parallel_reads;
    uint64_t preferred_major;
    bool autoload;
    char *path = nullptr;
    struct stat stamp{};
    int store_fd = -1;
    char *layer = nullptr;
    struct stat nodes[tracked_zarr_nodes]{};
    bool present[tracked_zarr_nodes]{};

    ~AnnFile() noexcept {
        if (store_fd >= 0) close(store_fd);
        free(path);
        free(layer);
    }
};

struct AnnWorker {
    AnnFile &file;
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

bool same_stamp(const struct stat &was, const struct stat &now) noexcept {
    return now.st_dev == was.st_dev &&
        now.st_ino == was.st_ino && now.st_size == was.st_size &&
        now.st_mtim.tv_sec == was.st_mtim.tv_sec && now.st_mtim.tv_nsec == was.st_mtim.tv_nsec &&
        now.st_ctim.tv_sec == was.st_ctim.tv_sec && now.st_ctim.tv_nsec == was.st_ctim.tv_nsec;
}

// Directory stamps cover atomic chunk additions and replacements. Existing
// chunk bytes must stay immutable while an open tree is borrowed.
bool check_store(const AnnFile &file, AnnFile *save) noexcept {
    if (file.store_fd < 0) return true;
    constexpr const char *suffixes[]{".zattrs", ".zmetadata", "zarr.json", "obs", "var",
        "obs/_index", "var/_index", "", "/.zattrs", "/.zarray", "/zarr.json", "/data",
        "/indptr", "/indices", "/c"};
    static_assert(sizeof(suffixes) / sizeof(*suffixes) == tracked_zarr_nodes);
    for (size_t i = 0; i < tracked_zarr_nodes; ++i) {
        const char *name = suffixes[i];
        char selected[4096];
        if (i >= 7) {
            const int n = file.layer ? snprintf(selected, sizeof(selected), "layers/%s%s", file.layer, name)
                                     : snprintf(selected, sizeof(selected), "X%s", name);
            if (n < 0 || size_t(n) >= sizeof(selected)) return false;
            name = selected;
        }
        struct stat stamp{};
        const bool present = fstatat(file.store_fd, name, &stamp, 0) == 0;
        if (!present && errno != ENOENT && errno != ENOTDIR) return false;
        if (save) {
            save->present[i] = present;
            save->nodes[i] = stamp;
        } else if (present != file.present[i] || (present && !same_stamp(file.nodes[i], stamp))) {
            return false;
        }
    }
    return true;
}

bool same_generation(const AnnFile &file) noexcept {
    if (!file.path) return true;
    struct stat now{};
    return stat(file.path, &now) == 0 && same_stamp(file.stamp, now) && check_store(file, nullptr);
}

bool chunk_fits(const ad::PhysicalArrayGeometry &geometry, ad::DType type, size_t available) noexcept {
    const auto &chunk = geometry.inner_chunks.empty() ? geometry.chunks : geometry.inner_chunks;
    if (chunk.empty()) return true;
    size_t bytes = scalar_bytes(scalar(type));
    for (size_t i = 0; i < chunk.size(); ++i)
        if (__builtin_mul_overflow(bytes,chunk[i],&bytes)) return false;
    return bytes <= available;
}

bool needs_selection(const AnnWorker &worker, Block block) noexcept {
    const auto &info = worker.info;
    return (info.layout == Layout::csr && (block.columns.first || block.columns.count != info.columns)) ||
        (info.layout == Layout::csc && (block.rows.first || block.rows.count != info.rows));
}

ad::range positions(Range range) noexcept {
    return {ptrdiff_t(range.first), ptrdiff_t(range.first + range.count)};
}

ad::PreparedRead selected_block(AnnWorker &worker, Block block) {
    return worker.file.array.select({positions(block.rows), positions(block.columns)}).prepare_read();
}

Status prepare(void *context, Block block, ReadPlan *out, ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    if (!out) return Status::invalid_argument;
    auto &worker = *static_cast<AnnWorker *>(context);
    if (!same_generation(worker.file)) return Status::stale;
    ReadPlan plan;
    auto result = plan_block(worker.info,block,0,&plan,worker.file.autoload);
    if (result != Status::ok) return result;
    try {
        if (needs_selection(worker, block)) {
            if (block.rows.first + block.rows.count > PTRDIFF_MAX ||
                block.columns.first + block.columns.count > PTRDIFF_MAX) return Status::capacity;
            const auto selected = selected_block(worker, block);
            result = plan_block(worker.info, block, selected.requirements_ref().nnz, &plan, true);
            if (result == Status::ok && !same_generation(worker.file)) result = Status::stale;
            if (result == Status::ok) *out = plan;
            return result;
        }
        const auto before = counters ? worker.transfer.stats() : ad::TransferStats{};
        ad::ReadPlan2D native;
        const auto req = worker.transfer.prepare_2d(native_block(block),native);
        if (counters) report(counters,before,worker.transfer.stats());
        result = plan_block(worker.info,block,req.entries,&plan);
        if (result != Status::ok) return result;
        for (unsigned i=0; i<4; ++i) plan.provider[i] = native.token[i];
        if (!same_generation(worker.file)) return Status::stale;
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
    if (!same_generation(worker.file)) return Status::stale;
    const auto result = check_destination(worker.info,plan,destination,worker.file.autoload);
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
            const size_t majors = view.layout == Layout::csr ? block.count[0] : block.count[1];
            const ad::SparseBuffer buffers{b.values,b.indices,b.offsets,
                worker.dtype,worker.index_dtype,worker.offset_dtype,size_t(plan.entries),size_t(plan.entries),majors+1};
            if (needs_selection(worker, plan.block)) {
                if (plan.block.rows.first + plan.block.rows.count > PTRDIFF_MAX ||
                    plan.block.columns.first + plan.block.columns.count > PTRDIFF_MAX) return Status::capacity;
                const auto selected = selected_block(worker, plan.block);
                if (selected.requirements_ref().nnz != plan.entries) return Status::stale;
                selected.read_into(buffers);
            } else {
                if (native.token[2] > native.token[3] || native.token[3] - native.token[2] != plan.entries)
                    return Status::invalid_argument;
                worker.transfer.read_2d_into(block,native,buffers);
            }
        }
        if (counters) report(counters,before,worker.transfer.stats());
        if (!same_generation(worker.file)) return Status::stale;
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

Status axis_names(void *context, Axis axis, Range range, AxisRequirements *out,
                  const AxisBuffers *buffers, ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    if (!out) return Status::invalid_argument;
    auto &worker = *static_cast<AnnWorker *>(context);
    const auto &info = worker.info;
    const uint64_t extent = axis == Axis::row ? info.rows : info.columns;
    if ((axis != Axis::row && axis != Axis::column) || !range_fits(range, extent))
        return Status::invalid_argument;
    if (range.first + range.count > PTRDIFF_MAX) return Status::capacity;
    if (!same_generation(worker.file)) return Status::stale;
    try {
        const auto table = axis == Axis::row ? worker.file.file.obs() : worker.file.file.var();
        const size_t rows = size_t(range.count);
        bool capacity = false;
        if (buffers) {
            const auto checked = check_axis_buffers({rows, rows, buffers->text_capacity}, *buffers);
            if (checked != Status::ok && checked != Status::capacity) return checked;
            capacity = checked == Status::capacity;
        }
        size_t bytes = 0;
        size_t first = 0;
        while (first < rows) {
            const size_t remaining = rows - first;
            const size_t count = remaining < 1024 ? remaining : 1024;
            const auto names = table.select(positions({range.first + first, count})).names();
            if (names.size() != count) return Status::invalid_data;
            for (size_t i = 0; i < count; ++i) {
                const auto &name = names[i];
                size_t next;
                if (__builtin_add_overflow(bytes, name.size(), &next)) return Status::capacity;
                if (buffers && !capacity) {
                    if (next > buffers->text_capacity) capacity = true;
                    else {
                        buffers->row_offsets[first + i] = first + i;
                        buffers->field_offsets[first + i] = bytes;
                        if (name.size()) __builtin_memcpy(buffers->text + bytes, name.data(), name.size());
                    }
                }
                bytes = next;
            }
            first += count;
        }
        if (!same_generation(worker.file)) return Status::stale;
        *out = {rows, rows, bytes};
        if (buffers && !capacity) {
            buffers->row_offsets[rows] = rows;
            buffers->field_offsets[rows] = bytes;
        }
        return capacity ? Status::capacity : Status::ok;
    } catch (const ad::Error &error) {
        return status(error);
    } catch (...) {
        return Status::io_error;
    }
}

Status axis_requirements(void *worker, Axis axis, Range range, AxisRequirements *out,
                         ReadCounters *stats) noexcept {
    return axis_names(worker, axis, range, out, nullptr, stats);
}

Status read_axis_into(void *worker, Axis axis, Range range, AxisBuffers buffers,
                       AxisRequirements *out, ReadCounters *stats) noexcept {
    return axis_names(worker, axis, range, out, &buffers, stats);
}

Status annotation_schema(void *context, Axis axis, AxisBuffers buffers,
                         AxisRequirements *out) noexcept {
    if (!out || (axis != Axis::row && axis != Axis::column)) return Status::invalid_argument;
    auto &file = static_cast<AnnWorker *>(context)->file;
    if (!same_generation(file)) return Status::stale;
    try {
        const auto table = axis == Axis::row ? file.file.obs() : file.file.var();
        const auto names = table.column_names();
        size_t bytes = 0;
        for (size_t i = 0; i < names.size(); ++i)
            if (__builtin_add_overflow(bytes, names[i].size(), &bytes)) return Status::capacity;
        if (!same_generation(file)) return Status::stale;
        *out = {names.size(), names.size(), bytes};
        if (!buffers.row_offsets && !buffers.field_offsets && !buffers.text &&
            !buffers.row_capacity && !buffers.field_capacity && !buffers.text_capacity)
            return Status::ok;
        const auto s = check_axis_buffers(*out, buffers);
        if (s != Status::ok) return s;
        size_t offset = 0;
        for (size_t i = 0; i < names.size(); ++i) {
            buffers.row_offsets[i] = i;
            buffers.field_offsets[i] = offset;
            const auto &name = names[i];
            if (name.size()) __builtin_memcpy(buffers.text+offset, name.data(), name.size());
            offset += name.size();
        }
        buffers.row_offsets[names.size()] = names.size();
        buffers.field_offsets[names.size()] = offset;
        return Status::ok;
    } catch (const ad::Error &error) {
        return status(error);
    } catch (...) {
        return Status::io_error;
    }
}

Status annotation(void *context, Axis axis, const char *name, Range range,
                  AnnotationBuffers buffers, AnnotationRequirements *out) noexcept {
    if (!out || !name || !*name || (axis != Axis::row && axis != Axis::column))
        return Status::invalid_argument;
    auto &worker = *static_cast<AnnWorker *>(context);
    const uint64_t extent = axis == Axis::row ? worker.info.rows : worker.info.columns;
    if (!range_fits(range, extent)) return Status::invalid_argument;
    if (range.first + range.count > PTRDIFF_MAX) return Status::capacity;
    if (!same_generation(worker.file)) return Status::stale;
    const bool sizing = !buffers.values && !buffers.value_capacity && !buffers.offsets &&
        !buffers.offset_capacity && !buffers.validity && !buffers.validity_capacity;
    try {
        const auto table = axis == Axis::row ? worker.file.file.obs() : worker.file.file.var();
        if (!table.contains(name)) return Status::invalid_argument;
        const auto source = table.column(name);
        const auto categorical = source.kind() == ad::ColumnKind::categorical;
        const auto labels = categorical ? source.categories() : source;
        const auto kind = labels.kind();
        if (kind != ad::ColumnKind::numeric && kind != ad::ColumnKind::string) return Status::unsupported;
        AnnotationRequirements req{};
        req.rows = size_t(range.count);
        req.kind = kind == ad::ColumnKind::numeric ? AnnotationKind::numeric : AnnotationKind::text;
        req.categorical = categorical;
        req.ordered = categorical && source.ordered();
        size_t width = 0;
        if (kind == ad::ColumnKind::numeric) {
            req.value = scalar(labels.values().dtype());
            width = scalar_bytes(req.value);
            if (!width || __builtin_mul_overflow(req.rows, width, &req.value_bytes)) return Status::capacity;
            if (sizing) { *out = req; return Status::ok; }
        }
        const auto data = source.select(positions(range)).read();
        const auto column = data.view();
        const auto values = categorical ? column.categories() : column;
        if (column.size() != range.count) return Status::invalid_data;
        const auto row_of = [&](size_t i) noexcept(false) {
            if (!categorical) return values.valid(i) ? i : SIZE_MAX;
            const int64_t j = column.code(i);
            return j >= 0 && values.valid(size_t(j)) ? size_t(j) : SIZE_MAX;
        };
        if (kind == ad::ColumnKind::string) {
            req.missing_is_nan = values.string_missing_value() == ad::StringMissingValue::NaN;
            for (size_t i = 0; i < req.rows; ++i) {
                const size_t j = row_of(i);
                if (j != SIZE_MAX && __builtin_add_overflow(req.value_bytes, values.string(j).size(), &req.value_bytes))
                    return Status::capacity;
            }
        }
        *out = req;
        if (!same_generation(worker.file)) return Status::stale;
        if (sizing) return Status::ok;
        const auto capacity = check_annotation_buffers(req,buffers);
        if (capacity != Status::ok) return capacity;
        auto *dst = static_cast<char *>(buffers.values);
        if (kind == ad::ColumnKind::numeric) {
            const auto bytes = values.source_values().bytes();
            if (bytes.rank() != 1 || bytes.element_size() != width) return Status::invalid_data;
            const auto stride = bytes.stride_bytes(0);
            for (size_t i = 0; i < req.rows; ++i) {
                const size_t j = row_of(i);
                buffers.validity[i] = uint8_t(j != SIZE_MAX);
                if (j == SIZE_MAX) __builtin_memset(dst+i*width, 0, width);
                else __builtin_memcpy(dst+i*width, bytes.data()+ptrdiff_t(values.source_row(j))*stride, width);
            }
        } else {
            size_t offset = 0;
            buffers.offsets[0] = 0;
            for (size_t i = 0; i < req.rows; ++i) {
                const size_t j = row_of(i);
                buffers.validity[i] = uint8_t(j != SIZE_MAX);
                if (j != SIZE_MAX) {
                    const auto value = values.string(j);
                    if (value.size()) __builtin_memcpy(dst+offset, value.data(), value.size());
                    offset += value.size();
                }
                buffers.offsets[i+1] = offset;
            }
        }
        return same_generation(worker.file) ? Status::ok : Status::stale;
    } catch (const ad::Error &error) {
        return status(error);
    } catch (...) {
        return Status::io_error;
    }
}

Status open_worker(void *state, WorkerOptions options, void **out, Source *source) noexcept {
    if (!options.scratch_bytes) return Status::invalid_argument;
    auto &file = *static_cast<AnnFile *>(state);
    try {
        const size_t transfer_bytes = file.autoload ? options.scratch_bytes / 2 : options.scratch_bytes;
        if (!transfer_bytes) return Status::capacity;
        auto transfer = file.array.prepare_transfer(transfer_bytes);
        const auto stats = transfer.stats();
        if (file.autoload && stats.scratch_bytes > transfer_bytes) return Status::capacity;
        auto *worker = new AnnWorker{file,static_cast<ad::TransferContext &&>(transfer),file.info,
            file.dtype,file.index_dtype,file.offset_dtype};
        const auto reservation = stats.scratch_bytes > options.scratch_bytes ? stats.scratch_bytes : options.scratch_bytes;
        *out = worker;
        *source = {worker,worker->info,{file.parallel_reads,file.preferred_major,reservation},prepare,read_into,
            nullptr,nullptr,file.autoload ? axis_requirements : nullptr,file.autoload ? read_axis_into : nullptr,
            file.autoload ? annotation_schema : nullptr,file.autoload ? annotation : nullptr};
        return Status::ok;
    } catch (const ad::Error &error) {
        return status(error);
    } catch (...) {
        return Status::io_error;
    }
}

constexpr Provider provider{close_file,open_worker,close_worker};

}

Status open_anndata_autoload(const char *path, OpenOptions options, uint64_t generation,
                            size_t scratch_bytes, File *out) noexcept {
    if (!path || !*path || !out || !generation || options.index_path ||
        options.grouped_axis != Axis::unspecified) return Status::invalid_argument;
    struct stat st{};
    if (::stat(path,&st)) return Status::io_error;
    try {
        ad::BackedOptions backed{};
        if (scratch_bytes) backed.scratch_bytes = scratch_bytes - scratch_bytes / 2;
        ad::BackedAnnData file;
        if (S_ISDIR(st.st_mode)) {
#if ANNDATAPP_HAS_ZARR
            file = ad::open_zarr(path, backed);
#else
            return Status::unsupported;
#endif
        } else if (S_ISREG(st.st_mode)) {
#if ANNDATAPP_HAS_HDF5
            file = ad::open_h5ad(path, backed);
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
        if (scratch_bytes && S_ISDIR(st.st_mode)) {
            // The pinned Zarr backend reserves one quarter of its scratch
            // budget for a decoded numeric chunk. The other half of the
            // provider allowance belongs to its prepared transfer context.
            const size_t decoded = backed.scratch_bytes/4;
            if (!chunk_fits(g.data,g.dtype,decoded) ||
                (!dense && (!chunk_fits(g.indices,i,decoded) || !chunk_fits(g.offsets,o,decoded))))
                return Status::capacity;
        }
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
            info,g.dtype,i,o,g.parallel_reads,preferred,scratch_bytes != 0};
        if (scratch_bytes) {
            state->stamp = st;
            state->path = realpath(path, nullptr);
            if (state->path && S_ISDIR(st.st_mode)) {
                state->store_fd = open(state->path, O_RDONLY | O_CLOEXEC | O_DIRECTORY);
                if (options.array) {
                    const size_t n = __builtin_strlen(options.array) + 1;
                    state->layer = static_cast<char *>(malloc(n));
                    if (state->layer) __builtin_memcpy(state->layer, options.array, n);
                }
                if (state->store_fd < 0 || (options.array && !state->layer) || !check_store(*state, state)) {
                    delete state;
                    return Status::io_error;
                }
            }
            if (!state->path || !same_generation(*state)) {
                delete state;
                return Status::stale;
            }
        }
        *out = {state,&provider,info};
        return Status::ok;
    } catch (const ad::Error &error) {
        return status(error);
    } catch (...) {
        return Status::io_error;
    }
}

Status open_anndata(const char *path, OpenOptions options, uint64_t generation, File *out) noexcept {
    return open_anndata_autoload(path,options,generation,0,out);
}

}

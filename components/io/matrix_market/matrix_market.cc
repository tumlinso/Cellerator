#include "../provider.hh"
#include "coordinate.hh"
#include "index.hh"
#include "mex.hh"

#include <Cellerator/io/buffers.hh>
#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>

namespace cellerator::io::matrix_market {
namespace {


// The zlib inflate state and history window are reserved when a worker opens.
constexpr size_t inflate_budget = 128*1024;

struct Matrix {
    int fd = -1;
    bool gzip = false, mex = false;
    Stamp stamp{};
    Header header{};
    MatrixInfo info{};
    Index index;
    MexMembers members;
    ~Matrix() noexcept {
        close_mex_members(&members);
        if (fd >= 0) close(fd);
    }
};

struct IndexedInput {
    GzipCursor gzip;
    unsigned char discard[gzip_io_bytes];
};

struct Value {
    uint64_t minor, bits;
};

struct Worker {
    const Matrix &file;
    Text text;
    NumericLocale locale;
    GzipScan *scan = nullptr;
    IndexedInput *indexed = nullptr;
    MexAxisReader *axes = nullptr;
    Value *carry = nullptr;
    size_t group_entries = 0, pending_entries = 0;
    uint64_t next_major = 0, parsed = 0;
    Status terminal = Status::ok;
    bool have_entry = false, eof = false;
    Entry entry{};

    explicit Worker(const Matrix &file) noexcept : file(file) {}
    ~Worker() noexcept {
        delete scan; delete indexed; delete axes;
        free(carry);
    }
};

bool unchanged(const Matrix &file) noexcept {
    Stamp now;
    return file_stamp(file.fd, &now) && same_stamp(now, file.stamp);
}

Range major_range(Block block, Axis axis) noexcept {
    return axis == Axis::row ? block.rows : block.columns;
}

Block major_block(const Header &h, Range major) noexcept {
    return h.axis == Axis::row ? Block{major, {0, h.columns}} : Block{{0, h.rows}, major};
}

// Measure text reads separately from whole zlib input and decoded bytes.
GzipStats gzip_stats(const Worker &worker) noexcept {
    return worker.scan ? worker.scan->stats() : worker.indexed ? worker.indexed->gzip.stats() : GzipStats{};
}

void account(const Worker &worker, uint64_t reads, uint64_t bytes, GzipStats start, ReadCounters *out) noexcept {
    if (!out) return;
    const auto end = gzip_stats(worker);
    if (worker.file.gzip) {
        out->valid = encoded_bytes_valid | decoded_bytes_valid;
        out->encoded_bytes = end.compressed_bytes - start.compressed_bytes;
        out->decoded_bytes = end.decoded_bytes - start.decoded_bytes;
    } else {
        out->valid = backend_reads_valid | backend_bytes_valid;
        out->backend_reads = worker.text.reads() - reads;
        out->backend_bytes = worker.text.bytes_read() - bytes;
    }
}

Status prepare(void *state, Block block, ReadPlan *out, ReadCounters *stats) noexcept {
    if (stats) *stats = {};
    auto &file = static_cast<Worker*>(state)->file;
    if (!out || !block_fits(file.info, block)) return Status::invalid_argument;
    const auto range = major_range(block, file.header.axis);
    const auto *groups = file.index.groups;
    return plan_block(file.info, block, groups[range.first+range.count].entries - groups[range.first].entries, out);
}

Status major_lengths(void *state, Range range, uint64_t *out, size_t capacity, ReadCounters *stats) noexcept {
    if (stats) *stats = {};
    const auto &file = static_cast<Worker*>(state)->file;
    if (!range_fits(range, major_count(file.header)) || (range.count && !out)) return Status::invalid_argument;
    if (range.count > capacity) return Status::capacity;
    const auto *groups = file.index.groups + range.first;
    for (uint64_t j = 0; j < range.count; ++j) out[j] = groups[j+1].entries - groups[j].entries;
    return Status::ok;
}

const GzipCheckpoint &checkpoint(const Index &index, uint64_t first) noexcept {
    size_t low = 0, high = index.point_count;
    while (high-low > 1) {
        const size_t mid = low + (high-low)/2;
        if (index.points[mid].decoded <= first) low = mid;
        else high = mid;
    }
    return index.points[low];
}

template<class I, class O, bool pattern>
struct Output {
    char *values;
    I *indices;
    O *offsets;
    void put(size_t at, uint64_t minor, uint64_t bits) noexcept {
        indices[at] = I(minor);
        if constexpr (pattern) values[at] = char(1);
        else __builtin_memcpy(values + at*sizeof(uint64_t), &bits, sizeof(bits));
    }
    Value get(size_t at) const noexcept {
        uint64_t bits = 1;
        if constexpr (!pattern) __builtin_memcpy(&bits, values + at*sizeof(bits), sizeof(bits));
        return {uint64_t(indices[at]), bits};
    }
};

template<class I, class O, class F>
Status dispatch_values(const MatrixInfo &info, Buffers b, F &run) noexcept {
    auto *v = static_cast<char*>(b.values);
    auto *i = static_cast<I*>(b.indices);
    auto *o = static_cast<O*>(b.offsets);
    return info.value == ScalarType::u8 ? run(Output<I,O,true>{v,i,o}) : run(Output<I,O,false>{v,i,o});
}

template<class F>
Status dispatch(const MatrixInfo &info, Buffers b, F run) noexcept {
    if (info.index == ScalarType::i32)
        return info.offset == ScalarType::i32 ? dispatch_values<int32_t,int32_t>(info,b,run) :
                                               dispatch_values<int32_t,int64_t>(info,b,run);
    return info.offset == ScalarType::i32 ? dispatch_values<int64_t,int32_t>(info,b,run) :
                                           dispatch_values<int64_t,int64_t>(info,b,run);
}

Status read_into(void *state, const ReadPlan &plan, Destination dst, MatrixView *out, ReadCounters *stats) noexcept {
    if (stats) *stats = {};
    if (!out) return Status::invalid_argument;
    *out = {};
    auto &worker = *static_cast<Worker*>(state);
    const Matrix &file = worker.file;
    if (plan.generation != file.info.generation) return Status::stale;
    ReadPlan exact;
    auto st = prepare(state, plan.block, &exact, nullptr);
    if (st != Status::ok) return st;
    if (exact.entries != plan.entries || exact.offset_bytes != plan.offset_bytes ||
        exact.value_bytes != plan.value_bytes || exact.index_bytes != plan.index_bytes) return Status::invalid_argument;
    st = check_destination(file.info, exact, dst);
    if (st != Status::ok) return st;

    const Range range = major_range(exact.block, file.header.axis);
    const auto *groups = file.index.groups + range.first;
    const auto gzip = gzip_stats(worker);
    const uint64_t first = groups[0].offset, limit = groups[range.count].offset;
    if (worker.indexed) worker.text.indexed(worker.indexed->gzip, checkpoint(file.index, first), first, limit);
    else worker.text.plain(file.fd, first, limit);
    st = dispatch(file.info, dst.buffers, [&](auto data) noexcept {
        const uint64_t base = groups[0].entries;
        for (uint64_t j = 0; j <= range.count; ++j) data.offsets[j] = groups[j].entries-base;
        for (uint64_t j = 0; j < range.count; ++j) {
            for (uint64_t k = groups[j].entries; k < groups[j+1].entries; ++k) {
                Entry e;
                const auto rc = next_entry(worker.text, file.header, worker.locale.value, &e);
                if (rc != Status::ok) return rc == Status::end ? Status::invalid_data : rc;
                if (e.major != range.first+j) return Status::invalid_data;
                data.put(size_t(k-base), e.minor, e.value_bits);
            }
        }
        return Status::ok;
    });
    account(worker, 0, 0, gzip, stats);
    if (!unchanged(file)) return Status::stale;
    if (st == Status::ok) *out = make_view(file.info, exact, dst);
    return st;
}

Status advance(Worker &worker) noexcept {
    const Matrix &file = worker.file;
    const auto previous = worker.entry.major;
    worker.have_entry = false;
    auto st = next_entry(worker.text, file.header, worker.locale.value, &worker.entry);
    if (st == Status::ok) {
        if (worker.parsed == file.header.entries || (worker.parsed && worker.entry.major < previous))
            return worker.terminal = Status::invalid_data;
        ++worker.parsed;
        worker.have_entry = true;
    } else if (st == Status::end) {
        if (worker.parsed != file.header.entries) return worker.terminal = Status::invalid_data;
        if (!unchanged(file)) return worker.terminal = Status::stale;
        worker.eof = true;
    } else return worker.terminal = st;
    return Status::ok;
}

Status read_next_into(void *state, uint64_t max_major, Destination dst,
                      MatrixView *out, ReadCounters *stats) noexcept {
    if (stats) *stats = {};
    if (!out) return Status::invalid_argument;
    *out = {};
    if (!max_major) return Status::invalid_argument;
    auto &worker = *static_cast<Worker*>(state);
    const auto &file = worker.file;
    const auto &h = file.header;
    const auto &info = file.info;
    if (worker.terminal != Status::ok) return worker.terminal;
    if (!unchanged(file)) return worker.terminal = Status::stale;
    if (worker.next_major == major_count(h)) {
        const auto gzip = gzip_stats(worker);
        const auto reads = worker.text.reads(), bytes = worker.text.bytes_read();
        const auto st = worker.eof ? Status::ok : advance(worker);
        account(worker, reads, bytes, gzip, stats);
        if (st != Status::ok) return st;
        out->validation = Validation::source_verified;
        return Status::end;
    }

    const uint64_t first = worker.next_major;
    uint64_t groups = major_count(h) - first;
    if (max_major < groups) groups = max_major;
    const size_t offsets = dst.buffers.offset_bytes/scalar_bytes(info.offset);
    if (offsets < 2) {
        out->block = major_block(h, {first,1});
        return Status::capacity;
    }
    if (offsets-1 < groups) groups = offsets-1;
    size_t capacity = dst.buffers.value_bytes/scalar_bytes(info.value);
    const size_t indices = dst.buffers.index_bytes/scalar_bytes(info.index);
    if (indices < capacity) capacity = indices;
    if (h.entries < capacity) capacity = size_t(h.entries);
    ReadPlan usable;
    auto st = plan_block(info, major_block(h, {first,groups}), capacity, &usable);
    if (st != Status::ok) return st;
    st = check_destination(info, usable, dst);
    if (st != Status::ok) return st;

    const auto gzip = gzip_stats(worker);
    const auto reads = worker.text.reads(), bytes = worker.text.bytes_read();
    uint64_t complete = 0;
    size_t used = 0;
    st = dispatch(info, dst.buffers, [&](auto data) noexcept {
        data.offsets[0] = 0;
        if (!worker.have_entry && !worker.eof) {
            const auto rc = advance(worker);
            if (rc != Status::ok) return rc;
        }
        while (complete < groups) {
            const uint64_t j = first+complete;
            const size_t available = capacity-used;
            size_t count = worker.pending_entries;
            bool staged = count != 0;
            if (!count) {
                while (worker.have_entry && worker.entry.major == j) {
                    if (count == worker.group_entries) {
                        out->block = major_block(h, {j,1}); out->entries = count+1;
                        return worker.terminal = Status::capacity;
                    }
                    const auto &e = worker.entry;
                    if (count == available) {
                        // Only the open group's uncommitted suffix moves off the slot.
                        for (size_t k = 0; k < count; ++k) worker.carry[k] = data.get(used+k);
                        staged = true;
                    }
                    if (staged) worker.carry[count] = {e.minor, e.value_bits};
                    else data.put(used+count, e.minor, e.value_bits);
                    ++count;
                    const auto rc = advance(worker);
                    if (rc != Status::ok) return rc;
                }
            }
            if (count > available) {
                worker.pending_entries = count;
                if (complete) break;
                out->block = major_block(h, {j,1}); out->entries = count;
                return Status::capacity;
            }
            if (staged) {
                for (size_t k = 0; k < count; ++k) {
                    const auto &v = worker.carry[k];
                    data.put(used+k, v.minor, v.bits);
                }
            }
            worker.pending_entries = 0;
            used += count;
            data.offsets[++complete] = used;
        }
        return Status::ok;
    });
    account(worker, reads, bytes, gzip, stats);
    if (st != Status::ok) return st;
    if (!unchanged(file)) return worker.terminal = Status::stale;
    ReadPlan actual;
    st = plan_block(info, major_block(h, {first,complete}), used, &actual);
    if (st != Status::ok) return worker.terminal = st;
    worker.next_major += complete;
    *out = make_view(info, actual, dst, worker.eof ? Validation::source_verified : Validation::slice_verified);
    return Status::ok;
}

Status axis_requirements(void *state, Axis axis, Range range, AxisRequirements *out, ReadCounters *stats) noexcept {
    return static_cast<Worker*>(state)->axes->requirements(axis, range, out, stats);
}

Status read_axis_into(void *state, Axis axis, Range range, AxisBuffers dst,
                      AxisRequirements *out, ReadCounters *stats) noexcept {
    return static_cast<Worker*>(state)->axes->read_into(axis, range, dst, out, stats);
}

Status open_worker(void *state, WorkerOptions options, void **out, Source *source) noexcept {
    const auto &file = *static_cast<const Matrix*>(state);
    const bool indexed = file.index.groups;
    size_t bytes = sizeof(Worker);
    if (file.gzip) bytes += inflate_budget + (indexed ? sizeof(IndexedInput) : sizeof(GzipScan));
    if (file.mex) bytes += sizeof(MexAxisReader) +
        (file.members.axes[0].gzip || file.members.axes[1].gzip ? sizeof(GzipScan)+inflate_budget : 0);
    const size_t groups = indexed ? 0 :
        file.header.entries < options.group_entries ? size_t(file.header.entries) : options.group_entries;
    if (bytes > options.scratch_bytes || groups > (options.scratch_bytes-bytes)/sizeof(Value) ||
        (!indexed && !groups && file.header.entries)) return Status::capacity;
    bytes += groups*sizeof(Value);

    Worker *worker = nullptr;
    Status st = Status::io_error;
    try {
        worker = new Worker(file);
        if (!worker->locale.prepare(file.info.value)) goto failed;
        if (file.mex) {
            worker->axes = new MexAxisReader;
            st = worker->axes->prepare(&file.members, file.info.rows, file.info.columns);
            if (st != Status::ok) goto failed;
        }
        st = Status::io_error;
        if (indexed && file.gzip) {
            worker->indexed = new IndexedInput;
            if (!worker->indexed->gzip.initialize(file.fd, worker->indexed->discard)) goto failed;
        } else if (!indexed) {
            if (groups) {
                worker->carry = static_cast<Value*>(malloc(groups*sizeof(Value)));
                if (!worker->carry) goto failed;
            }
            worker->group_entries = groups;
            if (file.gzip) {
                worker->scan = new GzipScan;
                if (!worker->scan->initialize(file.fd, UINT64_MAX, ignore_checkpoint, nullptr)) goto failed;
                worker->text.gzip(*worker->scan);
            } else worker->text.plain(file.fd, 0, file.stamp.bytes);
            Header header;
            st = read_header(worker->text, file.header.axis, &header);
            if (st != Status::ok) goto failed;
            if (header.rows != file.header.rows || header.columns != file.header.columns ||
                header.entries != file.header.entries || header.value != file.header.value) {
                st = Status::stale;
                goto failed;
            }
        }
    } catch (...) {
        st = Status::io_error;
        goto failed;
    }
    if (!unchanged(file)) { st = Status::stale; goto failed; }
    *source = {worker, file.info, {indexed, 0, bytes}, indexed ? prepare : nullptr,
        indexed ? read_into : nullptr, indexed ? nullptr : read_next_into,
        indexed ? major_lengths : nullptr,
        file.mex ? axis_requirements : nullptr, file.mex ? read_axis_into : nullptr};
    *out = worker;
    return Status::ok;

failed:
    delete worker;
    return st;
}

void close_file(void *state) noexcept { delete static_cast<Matrix*>(state); }
void close_worker(void *state) noexcept { delete static_cast<Worker*>(state); }

constexpr io::detail::Provider provider{close_file, open_worker, close_worker};

Status bind(Matrix &file, OpenOptions options, uint64_t generation, io::detail::File *out) noexcept {
    if (file.fd < 0) return Status::io_error;
    if (options.array || (!options.index_path && !options.allow_provisional)) return Status::unsupported;
    auto st = identify(file.fd, &file.stamp, &file.gzip);
    if (st != Status::ok) return st;
    Text text;
    GzipScan scan;
    if (file.gzip) {
        if (!scan.initialize(file.fd, UINT64_MAX, ignore_checkpoint, nullptr)) return Status::io_error;
        text.gzip(scan);
    } else text.plain(file.fd, 0, file.stamp.bytes);
    st = read_header(text, options.grouped_axis, &file.header);
    if (st != Status::ok) return st;
    if (options.index_path) {
        st = file.index.open(options.index_path, file.header, file.stamp, file.gzip);
        if (st != Status::ok) return st;
    }
    if (!unchanged(file)) return Status::stale;
    const auto &h = file.header;
    const auto minor = minor_count(h);
    file.info = {h.rows, h.columns, generation, options.row_axis, options.column_axis,
        h.axis == Axis::row ? Layout::csr : Layout::csc, h.value,
        minor <= uint64_t(INT32_MAX)+1 ? ScalarType::i32 : ScalarType::i64,
        h.entries <= INT32_MAX ? ScalarType::i32 : ScalarType::i64, h.entries, true};
    *out = {&file, &provider, file.info};
    return Status::ok;
}

} // namespace
} // namespace cellerator::io::matrix_market

namespace cellerator::io::detail {

Status open_matrix_market(const char *path, OpenOptions options, uint64_t generation, File *out) noexcept {
    if (!path || !*path || !out) return Status::invalid_argument;
    using namespace matrix_market;
    Matrix *file;
    try { file = new Matrix; } catch (...) { return Status::io_error; }
    file->fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    const auto st = bind(*file, options, generation, out);
    if (st != Status::ok) delete file;
    return st;
}

Status open_mex(const char *directory, OpenOptions options, uint64_t generation, File *out) noexcept {
    if (!directory || !*directory || !out || options.grouped_axis == Axis::row) return Status::invalid_argument;
    using namespace matrix_market;
    Matrix *file;
    try { file = new Matrix; } catch (...) { return Status::io_error; }
    auto st = open_mex_members(directory, &file->members);
    if (st == Status::ok) {
        file->mex = true;
        file->fd = file->members.matrix.fd;
        file->members.matrix.fd = -1;
        options.grouped_axis = Axis::column;
        options.row_axis.role = AxisRole::features;
        options.column_axis.role = AxisRole::cells;
        st = bind(*file, options, generation, out);
    }
    if (st != Status::ok) delete file;
    return st;
}

} // namespace cellerator::io::detail

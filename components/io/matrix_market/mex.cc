#include "mex.hh"

#include <Cellerator/io/buffers.hh>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

namespace cellerator::io::matrix_market {
namespace {

Status open_member(int dir, const char* path, bool gzip, MexMember* member) noexcept {
    int fd = openat(dir, path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) return errno == ENOENT ? Status::ok : Status::io_error;
    struct stat st;
    if (fstat(fd, &st) < 0) {
        close(fd);
        return Status::io_error;
    }
    if (!S_ISREG(st.st_mode) || st.st_size < 0) {
        close(fd);
        return Status::invalid_data;
    }
    *member = {fd, gzip, uint64_t(st.st_size), st};
    return Status::ok;
}

Status open_member_pair(int dir, const char* plain, const char* gzip, MexMember* member) noexcept {
    const auto plain_status = open_member(dir, plain, false, member);
    if (plain_status != Status::ok) return plain_status;
    if (member->fd < 0) return open_member(dir, gzip, true, member);

    MexMember other;
    const auto gzip_status = open_member(dir, gzip, true, &other);
    if (other.fd < 0) return gzip_status;
    close(other.fd);
    return Status::invalid_data;
}

Status check_member(const MexMember& member) noexcept {
    struct stat st;
    if (fstat(member.fd, &st) < 0) return Status::io_error;
    const auto& original = member.stamp;
    return st.st_dev == original.st_dev && st.st_ino == original.st_ino && st.st_size == original.st_size &&
           st.st_mtim.tv_sec == original.st_mtim.tv_sec && st.st_mtim.tv_nsec == original.st_mtim.tv_nsec &&
           st.st_ctim.tv_sec == original.st_ctim.tv_sec && st.st_ctim.tv_nsec == original.st_ctim.tv_nsec
         ? Status::ok : Status::stale;
}

bool accept_checkpoint(void*, const GzipCheckpoint&) noexcept {
    return true;
}

uint64_t add_bytes(uint64_t a, uint64_t b) noexcept {
    return a <= UINT64_MAX-b ? a+b : UINT64_MAX;
}

} // namespace

Status open_mex_members(const char* path, MexMembers* members) noexcept {
    if (!path || !members) return Status::invalid_argument;
    int dir = open(path, O_RDONLY | O_CLOEXEC | O_DIRECTORY);
    if (dir < 0) return Status::io_error;

    MexMembers next;
    auto st = open_member_pair(dir, "matrix.mtx", "matrix.mtx.gz", &next.matrix);
    if (st == Status::ok) {
        st = open_member_pair(dir, "features.tsv", "features.tsv.gz", &next.axes[0]);
        if (st == Status::ok && next.axes[0].fd < 0)
            st = open_member_pair(dir, "genes.tsv", "genes.tsv.gz", &next.axes[0]);
    }
    if (st == Status::ok) st = open_member_pair(dir, "barcodes.tsv", "barcodes.tsv.gz", &next.axes[1]);
    close(dir);
    if (st == Status::ok && (next.matrix.fd < 0 || next.axes[0].fd < 0 || next.axes[1].fd < 0))
        st = Status::invalid_data;
    if (st != Status::ok) {
        close_mex_members(&next);
        return st;
    }
    close_mex_members(members);
    *members = next;
    return Status::ok;
}

void close_mex_members(MexMembers* members) noexcept {
    if (members->matrix.fd >= 0) close(members->matrix.fd);
    for (const auto& axis : members->axes) if (axis.fd >= 0) close(axis.fd);
    *members = {};
}

MexAxisReader::~MexAxisReader() noexcept {
    delete gzip_;
}

Status MexAxisReader::prepare(const MexMembers* files, uint64_t rows, uint64_t columns) noexcept {
    if (!files || files->axes[0].fd < 0 || files->axes[1].fd < 0) return Status::invalid_argument;
    if (files_ == files && extents_[0] == rows && extents_[1] == columns) return Status::ok;

    for (const auto& member : files->axes) {
        if (const auto status = check_member(member); status != Status::ok) return status;
        if (!member.gzip) continue;
        if (!gzip_) {
            try { gzip_ = new GzipScan; }
            catch (...) { return Status::capacity; }
            if (!gzip_->initialize(member.fd, UINT64_MAX, accept_checkpoint, nullptr)) {
                delete gzip_;
                gzip_ = nullptr;
                return Status::io_error;
            }
        } else if (!gzip_->rewind(member.fd)) return Status::io_error;
        // The first output provisions zlib's history window before any query.
        size_t got;
        if (!gzip_->read(nullptr, 1, got)) return Status::invalid_data;
    }
    files_ = files;
    extents_[0] = rows; extents_[1] = columns;
    prepared_[0] = {}; prepared_[1] = {};
    return Status::ok;
}

Status MexAxisReader::requirements(Axis axis, Range range, AxisRequirements* req,
                                   ReadCounters* counters) noexcept {
    return access(axis, range, nullptr, req, counters);
}

Status MexAxisReader::read_into(Axis axis, Range range, AxisBuffers dst, AxisRequirements* req,
                               ReadCounters* counters) noexcept {
    if (counters) *counters = {};
    if (!files_ || !req || (axis != Axis::row && axis != Axis::column)) return Status::invalid_argument;
    auto& p = prepared_[axis == Axis::row ? 0 : 1];
    if (!p.ready || p.range.first != range.first || p.range.count != range.count) {
        const auto status = requirements(axis, range, req, counters);
        if (status != Status::ok) return status;
    }
    *req = p.required;
    if (const auto status = check_axis_buffers(*req, dst); status != Status::ok) return status;
    dst.row_capacity = req->rows+1;
    dst.field_capacity = req->fields+1;
    dst.text_capacity = req->text_bytes;
    ReadCounters read;
    const auto status = access(axis, range, &dst, req, counters ? &read : nullptr);
    if (counters) {
        counters->backend_reads = add_bytes(counters->backend_reads, read.backend_reads);
        counters->backend_bytes = add_bytes(counters->backend_bytes, read.backend_bytes);
        counters->encoded_bytes = add_bytes(counters->encoded_bytes, read.encoded_bytes);
        counters->decoded_bytes = add_bytes(counters->decoded_bytes, read.decoded_bytes);
        counters->valid |= read.valid;
    }
    return status;
}

Status MexAxisReader::access(Axis axis, Range range, const AxisBuffers* dst, AxisRequirements* req,
                            ReadCounters* counters) noexcept {
    if (counters) *counters = {};
    if (!files_ || !req || (axis != Axis::row && axis != Axis::column)) return Status::invalid_argument;
    const unsigned a = axis == Axis::row ? 0 : 1;
    const auto& member = files_->axes[a];
    auto& p = prepared_[a];
    const uint64_t extent = extents_[a];
    if (!range_fits(range, extent)) return Status::invalid_argument;
    if (range.count >= SIZE_MAX) return Status::capacity;
    auto status = check_member(member);
    if (status != Status::ok) return status;

    if (member.gzip) {
        if (!gzip_->rewind(member.fd)) return Status::io_error;
        text_.gzip(*gzip_);
    } else text_.plain(member.fd, 0, member.size);

    // The first access counts every record, including empty records, before it
    // can publish selected fields. Later reads trust the retained file stamp.
    const uint64_t stop = range.first + range.count;
    uint64_t row = 0;
    AxisRequirements need{size_t(range.count), 0, 0};
    bool complete = false;
    bool fits = dst && need.rows < dst->row_capacity && dst->field_capacity;
    while (!p.verified || (range.count && row < stop)) {
        Line line;
        status = text_.next(&line);
        if (status == Status::end) {
            complete = row == extent;
            status = complete ? Status::ok : Status::invalid_data;
            break;
        }
        if (status != Status::ok) break;
        if (row == extent) { status = Status::invalid_data; break; }
        const uint64_t i = row++;
        if (i < range.first || i >= stop) continue;

        size_t tabs = 0;
        for (size_t j = 0; j < line.bytes; ++j) tabs += line.data[j] == '\t';
        const size_t fields = tabs+1, bytes = line.bytes-tabs;
        if (fields >= SIZE_MAX-need.fields || bytes > SIZE_MAX-need.text_bytes) {
            status = Status::capacity;
            break;
        }
        fits = fits && fields < dst->field_capacity-need.fields && bytes <= dst->text_capacity-need.text_bytes;
        if (fits) {
            dst->row_offsets[i-range.first] = need.fields;
            size_t at = need.text_bytes, field = need.fields, start = 0;
            for (size_t end = 0; end <= line.bytes; ++end) {
                if (end < line.bytes && line.data[end] != '\t') continue;
                dst->field_offsets[field++] = at;
                if (end > start) __builtin_memcpy(dst->text+at, line.data+start, end-start);
                at += end-start;
                start = end+1;
            }
        }
        need.fields += fields; need.text_bytes += bytes;
    }
    if (counters) {
        if (member.gzip) {
            const auto stats = gzip_->stats();
            counters->encoded_bytes = stats.compressed_bytes;
            counters->decoded_bytes = stats.decoded_bytes;
            counters->valid = encoded_bytes_valid | decoded_bytes_valid;
        } else {
            counters->backend_reads = text_.reads();
            counters->backend_bytes = text_.bytes_read();
            counters->valid = backend_reads_valid | backend_bytes_valid;
        }
    }
    if (const auto current = check_member(member); current != Status::ok) return current;
    if (status != Status::ok) return status;
    p = {range, need, p.verified || complete, true};
    *req = need;
    if (!dst) return Status::ok;
    if (!fits) return Status::capacity;
    dst->row_offsets[need.rows] = need.fields;
    dst->field_offsets[need.fields] = need.text_bytes;
    return Status::ok;
}

} // namespace cellerator::io::matrix_market

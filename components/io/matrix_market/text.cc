#include "text.hh"

#include <errno.h>
#include <unistd.h>

namespace cellerator::io::matrix_market {

void Text::plain(int fd, uint64_t first, uint64_t end) noexcept {
    fd_ = fd;
    at_ = first; limit_ = end;
    begin_ = end_ = bytes_ = reads_ = 0;
    eof_ = false;
    scan_ = nullptr; cursor_ = nullptr; point_ = nullptr;
}

void Text::gzip(GzipScan& scan) noexcept {
    plain(-1, 0, UINT64_MAX);
    scan_ = &scan;
}

void Text::indexed(GzipCursor& cursor, const GzipCheckpoint& point,
                   uint64_t first, uint64_t end) noexcept {
    plain(-1, first, end);
    cursor_ = &cursor; point_ = &point;
}

Status Text::next(Line *line) noexcept {
    *line = {};
    for (;;) {
        char *start = input_ + begin_;
        const size_t unread = end_ - begin_;
        auto *lf = static_cast<char*>(__builtin_memchr(start, '\n', unread));
        if (lf || eof_) {
            if (!unread) return Status::end;
            size_t length = lf ? size_t(lf-start) : unread;
            if (__builtin_memchr(start, 0, length)) return Status::invalid_data;
            const uint64_t offset = position();
            begin_ += length + bool(lf);
            if (length && start[length-1] == '\r') --length;
            start[length] = 0;
            *line = {start, length, offset};
            return Status::ok;
        }
        if (unread == capacity) return Status::capacity;
        if (begin_ && unread) __builtin_memmove(input_, start, unread);
        begin_ = 0; end_ = unread;
        size_t room = capacity - unread, got = 0;
        if (limit_-at_ < room) room = size_t(limit_-at_);
        if (room) {
            if (scan_) {
                if (!scan_->read(input_+unread, room, got)) return Status::invalid_data;
            } else if (cursor_) {
                if (!cursor_->read_at(*point_, at_, input_+unread, room)) return Status::invalid_data;
                got = room;
            } else {
                ssize_t n;
                do { n = ::pread(fd_, input_+unread, room, off_t(at_)); } while (n < 0 && errno == EINTR);
                if (n <= 0) return Status::io_error;
                got = size_t(n);
            }
            ++reads_;
        }
        end_ += got; at_ += got; bytes_ += got;
        eof_ = at_ == limit_ || (scan_ && got < room);
    }
}

} // namespace cellerator::io::matrix_market

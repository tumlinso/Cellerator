#pragma once

#include <Cellerator/io/source.hh>
#include "../gzip_seek.hh"

namespace cellerator::io::matrix_market {

struct Line {
    char *data;
    size_t bytes;
    uint64_t offset;
};

// Visible input size and cursor state. Lines borrow the buffer until next().
// After CellShard's ingest buffered scanner (1843c8e, Apache-2.0).
class Text {
public:
    void plain(int fd, uint64_t first, uint64_t end) noexcept;
    void gzip(GzipScan&) noexcept;
    void indexed(GzipCursor&, const GzipCheckpoint&,
                 uint64_t first, uint64_t end) noexcept;
    Status next(Line*) noexcept;
    uint64_t bytes_read() const noexcept { return bytes_; }
    uint64_t reads() const noexcept { return reads_; }
    uint64_t position() const noexcept { return at_ - (end_ - begin_); }

private:
    static constexpr size_t capacity = 64*1024;
    int fd_ = -1;
    uint64_t at_ = 0, limit_ = 0, bytes_ = 0, reads_ = 0;
    size_t begin_ = 0, end_ = 0;
    bool eof_ = false;
    GzipScan *scan_ = nullptr;
    GzipCursor *cursor_ = nullptr;
    const GzipCheckpoint *point_ = nullptr;
    char input_[capacity+1];
};

} // namespace cellerator::io::matrix_market

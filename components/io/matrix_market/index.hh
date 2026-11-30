#pragma once

#include "coordinate.hh"

namespace cellerator::io::matrix_market {

// One prefix and line position per major, followed by the terminal pair.
struct Group {
    uint64_t offset, entries;
};

class Index {
public:
    Index() noexcept = default;
    ~Index() noexcept;
    Index(const Index&) = delete;
    Index& operator=(const Index&) = delete;

    Status open(const char *path, const Header&, const Stamp&, bool gzip) noexcept;

    const Group *groups = nullptr;
    const GzipCheckpoint *points = nullptr;
    size_t point_count = 0;

private:
    void *mapping_ = nullptr;
    size_t mapping_bytes_ = 0;
};

} // namespace cellerator::io::matrix_market

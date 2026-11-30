#pragma once

#include "text.hh"
#include <Cellerator/io/source.hh>
#include <sys/stat.h>

namespace cellerator::io::matrix_market {

struct MexMember {
    int fd = -1;
    bool gzip = false;
    uint64_t size = 0;
    struct stat stamp{};
};

struct MexMembers {
    MexMember matrix;
    MexMember axes[2];  // Feature rows, then barcode columns.
};

// The directory is opened once so all three lookups use the same directory.
Status open_mex_members(const char*, MexMembers*) noexcept;
void close_mex_members(MexMembers*) noexcept;

class MexAxisReader {
public:
    ~MexAxisReader() noexcept;
    MexAxisReader() noexcept = default;
    MexAxisReader(const MexAxisReader&) = delete;
    MexAxisReader& operator=(const MexAxisReader&) = delete;

    // The matrix owner retains the files. Storage is provisioned here once.
    Status prepare(const MexMembers*, uint64_t rows, uint64_t columns) noexcept;
    Status requirements(Axis, Range, AxisRequirements*, ReadCounters*) noexcept;
    Status read_into(Axis, Range, AxisBuffers, AxisRequirements*, ReadCounters*) noexcept;

private:
    struct PreparedAxis {
        Range range{};
        AxisRequirements required{};
        bool verified = false;
        bool ready = false;
    };
    Status access(Axis, Range, const AxisBuffers*, AxisRequirements*, ReadCounters*) noexcept;
    const MexMembers* files_ = nullptr;
    uint64_t extents_[2]{};
    PreparedAxis prepared_[2];
    Text text_;
    GzipScan* gzip_ = nullptr;
};

} // namespace cellerator::io::matrix_market

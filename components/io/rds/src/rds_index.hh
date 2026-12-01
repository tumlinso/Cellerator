#pragma once

#include "../../gzip_seek.hh"
#include "dgcmatrix_rds.hh"

namespace cellerator::io::rds::detail {

enum class IndexStatus {
    ok, invalid_argument, io_error, unsupported, invalid_format, invalid_index, stale_index,
    not_ready, cancelled
};

struct FileIdentity {
    uint64_t device, inode, bytes, modified_sec, modified_nsec, changed_sec, changed_nsec;
};

struct IndexHeader {
    uint64_t tag, version, index_bytes;
    FileIdentity source;
    uint64_t decoded, checkpoint_count, offsets_at, names_at;
    uint64_t row_indices, values, rows, columns, entries, name_count[2];
    uint64_t checksum;
};

struct IndexedFile {
    int fd;
    const IndexHeader *header;
    const GzipCheckpoint *checkpoints;
    const int32_t *offsets;
    const uint64_t *names[2];
};

struct LiveIndex;
using ScanGate = bool (*)(void*) noexcept;

struct LiveSnapshot {
    DgcMatrixLayout layout{};
    uint64_t decoded = 0, source_bytes = 0, index_bytes = 0;
    uint64_t checkpoints = 0, offsets = 0, names[2]{};
    uint64_t name_start[2]{};
    const GzipCheckpoint *initial_checkpoint = nullptr;
    int source_fd = -1, checkpoint_fd = -1, offsets_fd = -1, names_fd = -1;
    bool complete = false, replay = false;
};

IndexStatus create_index(const char *source, const char *path, uint64_t checkpoint_spacing_bytes, GzipStats&) noexcept;
IndexStatus open_index(const char *source, const char *path, IndexedFile *&) noexcept;
void close_index(IndexedFile *) noexcept;
const GzipCheckpoint& checkpoint_at(const IndexedFile&, uint64_t decoded) noexcept;
IndexStatus open_live_index(const char* source, LiveIndex*&) noexcept;
void close_live_index(LiveIndex*) noexcept;
IndexStatus scan_live_index(LiveIndex&, const char* path, uint64_t spacing, uint64_t index_budget, GzipStats&,
                           ScanGate, void*) noexcept;
IndexStatus live_snapshot(const LiveIndex&, LiveSnapshot&) noexcept;
GzipStats live_scan_stats(const LiveIndex&) noexcept;
bool read_live_offsets(LiveIndex&, const LiveSnapshot&, uint32_t first, int32_t* out, size_t count) noexcept;
bool read_live_name_start(const LiveSnapshot&, unsigned axis, uint32_t ordinal, uint64_t&, uint32_t&) noexcept;
bool read_live_checkpoint(const LiveSnapshot&, uint64_t at, GzipCheckpoint&) noexcept;
void request_live_capture(LiveIndex&, uint64_t at, size_t count) noexcept;
bool read_live_capture(const LiveIndex&, uint64_t at, void* out, size_t count) noexcept;

} // namespace cellerator::io::rds::detail

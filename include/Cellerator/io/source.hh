#pragma once

#include <Cellerator/common/scalar_type.hh>
#include <Cellerator/memory/allocation.hh>
#include <stddef.h>
#include <stdint.h>

namespace cellerator::io {

enum class Status : uint8_t {
    ok, invalid_argument, unsupported, capacity, not_ready, end, stale,
    invalid_data, io_error, value_out_of_range, cache_invalidated
};
enum class Layout : uint8_t { dense, csr, csc };
enum class Axis : uint8_t { unspecified, row, column };
enum class AxisRole : uint8_t { unspecified, cells, features };
enum class Validation : uint8_t { slice_verified, source_verified };
using numeric::ScalarType;
using numeric::scalar_bytes;

struct Range {
    uint64_t first = 0, count = 0;
};

struct Block {
    Range rows{}, columns{};
};

struct AxisInfo {
    uint64_t id = 0;
    AxisRole role{};
};

struct MatrixInfo {
    uint64_t rows = 0, columns = 0, generation = 0;
    AxisInfo row_axis{}, column_axis{};
    Layout layout{};
    ScalarType value{}, index{}, offset{};
    uint64_t stored_entries = 0;
    bool stored_entries_known = false;
};

struct ReadCapabilities {
    bool independent_workers = false;
    uint64_t preferred_major_count = 0;
    size_t retained_scratch_bytes = 0;
};

struct Buffers {
    void *values = nullptr, *indices = nullptr, *offsets = nullptr;
    size_t value_bytes = 0, index_bytes = 0, offset_bytes = 0;
};

// Both zero strides request a packed row-major dense destination. When
// specifying strides, the allocation must span every addressed byte.
struct Destination {
    Buffers buffers{};
    ptrdiff_t row_stride_bytes = 0, column_stride_bytes = 0;
    memory::allocation backing{};
};

struct ReadPlan {
    Block block{};
    uint64_t generation = 0, entries = 0;
    size_t value_bytes = 0, index_bytes = 0, offset_bytes = 0;
    uint64_t provider[4]{};
};

// Extents and source positions are given by block. The caller owns all bytes.
struct MatrixView {
    Block block{};
    Layout layout{};
    ScalarType value{}, index{}, offset{};
    Validation validation{};
    const void *values = nullptr, *indices = nullptr, *offsets = nullptr;
    ptrdiff_t row_stride_bytes = 0, column_stride_bytes = 0;
    uint64_t entries = 0;
};

enum Counter : uint32_t {
    backend_reads_valid = 1u << 0, backend_bytes_valid = 1u << 1,
    encoded_bytes_valid = 1u << 2, decoded_bytes_valid = 1u << 3,
    wire_bytes_valid = 1u << 4, provider_ns_valid = 1u << 5
};

// Counters are per call. Encoded bytes and backend logical bytes measure
// different work. Zero without its validity bit means unavailable.
struct ReadCounters {
    uint64_t backend_reads = 0, backend_bytes = 0, encoded_bytes = 0, decoded_bytes = 0;
    uint64_t wire_bytes = 0, provider_ns = 0;
    uint32_t valid = 0;
};

struct AxisRequirements {
    size_t rows = 0, fields = 0, text_bytes = 0;
};

// Offset arrays include their terminal element. Text has no added terminators.
// A present empty field occupies an ordinal and has equal adjacent offsets.
struct AxisBuffers {
    uint64_t *row_offsets = nullptr;
    size_t row_capacity = 0;
    uint64_t *field_offsets = nullptr;
    size_t field_capacity = 0;
    char *text = nullptr;
    size_t text_capacity = 0;
};

enum class AnnotationKind : uint8_t { numeric, text };

struct AnnotationRequirements {
    size_t rows = 0, value_bytes = 0;
    ScalarType value{};
    AnnotationKind kind{};
    bool categorical = false, ordered = false, missing_is_nan = false;
};

// For numeric values, no offsets are needed. For text, provision rows+1
// offsets and value_bytes of UTF-8 bytes. Validity is one byte per row.
// An all-empty descriptor requests only the requirements.
struct AnnotationBuffers {
    void *values = nullptr;
    size_t value_capacity = 0;
    uint64_t *offsets = nullptr;
    size_t offset_capacity = 0;
    uint8_t *validity = nullptr;
    size_t validity_capacity = 0;
};

// The context is borrowed and stable. Calls through one context are serial.
// A null callback indicates an unsupported access mode.
struct Source {
    void *context = nullptr;
    MatrixInfo info{};
    ReadCapabilities capabilities{};
    Status (*prepare)(void *, Block, ReadPlan *, ReadCounters *) noexcept = nullptr;
    Status (*read_into)(void *, const ReadPlan &, Destination, MatrixView *, ReadCounters *) noexcept = nullptr;
    Status (*read_next_into)(void *, uint64_t, Destination, MatrixView *, ReadCounters *) noexcept = nullptr;
    Status (*major_lengths)(void *, Range, uint64_t *, size_t, ReadCounters *) noexcept = nullptr;
    Status (*axis_requirements)(void *, Axis, Range, AxisRequirements *, ReadCounters *) noexcept = nullptr;
    Status (*read_axis_into)(void *, Axis, Range, AxisBuffers, AxisRequirements *, ReadCounters *) noexcept = nullptr;
    // Schema is a sequence of names, one field per annotation column.
    Status (*annotation_schema)(void *, Axis, AxisBuffers, AxisRequirements *) noexcept = nullptr;
    Status (*annotation)(void *, Axis, const char *, Range, AnnotationBuffers,
                         AnnotationRequirements *) noexcept = nullptr;
    const char *capture_id = nullptr;
};

enum class Format : uint8_t { automatic, anndata, rds, matrix_market, native };

struct OpenOptions {
    Format format{};
    const char *array = nullptr; // AnnData X by default, or the layer key.
    const char *index_path = nullptr;
    Axis grouped_axis{};
    bool allow_provisional = false;
    AxisInfo row_axis{}, column_axis{};
    uint64_t index_budget_bytes = UINT64_MAX; // Maximum temporary and final generated index bytes.
};

struct WorkerOptions {
    size_t scratch_bytes = 8u * 1024u * 1024u;
    size_t group_entries = 65536;
};

struct IndexOptions {
    Axis grouped_axis{};
    uint64_t checkpoint_spacing_bytes = 8u * 1024u * 1024u;
    uint64_t maximum_disk_bytes = UINT64_MAX;
    void *stop_context = nullptr;
    bool (*should_stop)(void *) noexcept = nullptr;
};

constexpr bool range_fits(Range range, uint64_t extent) noexcept {
    return range.first <= extent && range.count <= extent - range.first;
}

constexpr bool block_fits(const MatrixInfo &info, Block block) noexcept {
    return range_fits(block.rows, info.rows) && range_fits(block.columns, info.columns);
}

constexpr Axis major_axis(Layout layout) noexcept {
    return layout == Layout::csr ? Axis::row : layout == Layout::csc ? Axis::column : Axis::unspecified;
}

} // namespace cellerator::io

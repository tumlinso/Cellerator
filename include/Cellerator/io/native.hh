#pragma once

#include <Cellerator/io/source.hh>
#include <Cellerator/layout/sliced_ell_pack.hh>

namespace cellerator::io::native {

enum class PartLayout : uint8_t { csr, sliced_ell };

struct PartInfo {
    uint64_t source = 0, source_generation = 0, revision = 0;
    Range rows{};
    uint64_t columns = 0, row_axis = 0, column_axis = 0, entries = 0;
    Validation validation = Validation::slice_verified;
    PartLayout layout = PartLayout::sliced_ell;
    unsigned slice_rows = 0, slice_count = 0;
    size_t slots = 0, bytes = 0;
};

inline constexpr size_t part_alignment = 32;
inline constexpr size_t manifest_path_capacity = 256;

struct PackRequirements {
    size_t workspace_bytes = 0, payload_bytes = 0;
};

struct ManifestEntry {
    PartInfo part;
    char path[manifest_path_capacity]{};
};

// The sparse major axis is cells. For dense input the rows are cells.
// Sizing reads the supplied view synchronously and never retains it.
[[nodiscard]] Status pack_requirements(const MatrixView &, PartLayout,
    layout::SlicedEllPackOptions, PackRequirements *) noexcept;
// The caller sets source, source generation, revision, row range, axes and
// layout. The source and both buffers are disjoint. Both output buffers are
// aligned to part_alignment and host-visible.
// Packed bytes and the updated descriptor are published only on success.
[[nodiscard]] Status pack(const MatrixView &, PartInfo *, layout::SlicedEllPackOptions,
    void *workspace, size_t workspace_bytes, void *payload, size_t payload_bytes) noexcept;
// Set the final publication revision after producing a private payload.
[[nodiscard]] Status seal_part(PartInfo *, void *, size_t capacity, uint64_t revision) noexcept;

// Bound for the single-image CellShard file and reserve for envelope scratch.
[[nodiscard]] size_t part_file_budget(size_t payload_bytes) noexcept;
[[nodiscard]] Status write_part(const char *, const PartInfo &, const void *, size_t) noexcept;
[[nodiscard]] Status read_part_info(const char *, PartInfo *) noexcept;
[[nodiscard]] Status read_part(const char *, PartInfo *, void *, size_t) noexcept;
[[nodiscard]] Status copy_part(const char *source, const char *destination) noexcept;

// The view and optional physical-to-logical map borrow the aligned payload.
// Map values are relative to PartInfo::rows.first.
[[nodiscard]] Status bind_sell(const PartInfo &, void *, size_t,
    tensor::base::device::SlicedEllView *, const uint32_t **physical_to_logical = nullptr) noexcept;
[[nodiscard]] Status read_rows_requirements(const PartInfo &, const void *, size_t,
    Range, ReadPlan *) noexcept;
// Read the packed part's checked metadata and two logical row offsets.
// The numeric payload is verified when it is read.
[[nodiscard]] Status read_rows_requirements(const char *, const PartInfo &, Range,
    ReadPlan *) noexcept;
[[nodiscard]] Status read_rows(const PartInfo &, const void *, size_t,
    Range, Buffers, MatrixView *) noexcept;

// Part names are relative to the manifest directory. The supplied entry order
// is the physical scheduling order. Overlapping ranges in one source are invalid.
// Use a null entries pointer with capacity zero to query the entry count.
// The optional flag becomes true when a commit is visible, even if its final
// synchronization returns an error. Preserve referenced files in that case.
[[nodiscard]] Status write_manifest(const char *, uint64_t revision,
    const ManifestEntry *, size_t count, bool *published = nullptr) noexcept;
// Append one committed entry. Serialize writes to one path and supply the
// previous entry count. Readers can continue through either valid commit slot.
[[nodiscard]] Status append_manifest(const char *, uint64_t revision,
    const ManifestEntry &, size_t expected_count, bool *published = nullptr) noexcept;
[[nodiscard]] size_t manifest_file_budget(size_t entry_count) noexcept;
[[nodiscard]] Status read_manifest(const char *, uint64_t *revision, ManifestEntry *,
    size_t capacity, size_t *count) noexcept;

struct CollectionRequirements {
    uint64_t revision = 0;
    size_t parts = 0, source_capacity = 0;
    bool has_source_table = false;
};

struct CollectionSource {
    uint64_t selection = 0, canonical = 0, source_generation = 0;
    uint64_t rows = 0, columns = 0, row_axis = 0, column_axis = 0, entries = 0;
    size_t maximum_payload_bytes = 0;
    bool contiguous = false, source_verified = false;
};

// Metadata only, with no payload reads. A directory selects collection.csbundle.
// Supply the requested part workspace and source capacity to read_collection.
// The output starts with *count descriptors in selector order. Selection is the
// decimal OpenOptions::array key. Suffix it with @revision to pin the manifest.
// Discard output on a status other than ok.
[[nodiscard]] Status collection_requirements(const char *, CollectionRequirements *) noexcept;
[[nodiscard]] Status read_collection(const char *, CollectionRequirements,
    ManifestEntry *workspace, size_t workspace_parts, CollectionSource *sources,
    size_t source_capacity, size_t *count) noexcept;

// Persist original input ordinals without redundant annotated matrix payloads.
// Canonical selections map to themselves. Publish before the final manifest
// with the same revision, into a new materialization directory.
[[nodiscard]] Status write_collection_sources(const char *manifest, uint64_t revision,
    const size_t *canonical, size_t count) noexcept;

} // namespace cellerator::io::native

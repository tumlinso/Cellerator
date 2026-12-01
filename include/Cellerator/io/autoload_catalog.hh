#pragma once

#include <Cellerator/io/autoload.hh>

namespace cellerator::io::autoload {

// First fields are source identifiers. Remaining fields retain provider order.
// A row without fields or with an empty first field has no usable identifier.
class AxisTable {
public:
    AxisTable() noexcept = default;
    ~AxisTable() noexcept;
    AxisTable(const AxisTable &) = delete;
    AxisTable &operator=(const AxisTable &) = delete;

    [[nodiscard]] Status load(Source &, Axis, uint64_t source_generation, size_t max_bytes) noexcept;
    size_t bytes() const noexcept { return bytes_; }
    uint64_t generation() const noexcept { return generation_; }

private:
    friend class Catalog;
    [[nodiscard]] Status provision(AxisRequirements, size_t max_bytes) noexcept;
    [[nodiscard]] Status seal(uint64_t source_generation) noexcept;
    [[nodiscard]] Status requirements(Range, AxisRequirements *) const noexcept;
    [[nodiscard]] Status read(Range, AxisBuffers, AxisRequirements *) const noexcept;
    uint64_t find(const char *, size_t) const noexcept;
    const char *key(size_t row, size_t *length) const noexcept;
    void transfer(AxisTable *) noexcept;
    void reset() noexcept;

    void *base_ = nullptr;
    uint64_t *rows_ = nullptr, *fields_ = nullptr, *slots_ = nullptr;
    char *text_ = nullptr;
    AxisRequirements shape_{};
    size_t bytes_ = 0, slot_count_ = 0;
    uint64_t generation_ = 0, revision_ = 0;
    bool duplicate_ = false;
};

// The session serializes publication and queries. Save and sizing can run
// alongside queries while further publications are excluded. Tables are
// immutable once published. Revision zero selects the latest published state.
class Catalog {
public:
    Catalog() noexcept = default;
    ~Catalog() noexcept;
    Catalog(const Catalog &) = delete;
    Catalog &operator=(const Catalog &) = delete;

    [[nodiscard]] Status reserve(size_t source_count, size_t max_bytes) noexcept;
    [[nodiscard]] Status publish(size_t source, AxisRole, const char *capture, AxisTable *,
                                 uint64_t revision) noexcept;
    [[nodiscard]] Status requirements(size_t source, AxisRole, Range, AxisRequirements *,
                                      uint64_t revision_limit = 0) const noexcept;
    [[nodiscard]] Status read_axis(size_t source, AxisRole, Range, AxisBuffers, AxisRequirements *,
                                   uint64_t revision_limit = 0) const noexcept;
    // Missing partners are UINT64_MAX. Corroboration requires a shared capture
    // identifier for cells. Feature keys express label equality only.
    [[nodiscard]] Status alignment(size_t left, size_t right, AxisRole, bool require_corroboration,
                                   Alignment *, uint64_t *right_rows = nullptr, size_t capacity = 0,
                                   uint64_t revision_limit = 0) const noexcept;
    [[nodiscard]] Status alignment_range(size_t left, size_t right, AxisRole, bool require_corroboration,
                                         Range left_rows, Alignment *, uint64_t *right_rows, size_t capacity,
                                         uint64_t revision_limit = 0) const noexcept;
    // Both sizes include the new file's header. Sizing returns zero for an
    // uninitialized catalog and UINT64_MAX if the serialized size overflows.
    uint64_t serialized_bytes(uint64_t revision_limit = 0) const noexcept;
    [[nodiscard]] Status save(const char *path, uint64_t revision_limit = 0,
                              uint64_t maximum_bytes = UINT64_MAX) const noexcept;
    // When supplied, generations bind the restored axes to the current inputs.
    [[nodiscard]] Status load(const char *path, size_t max_bytes,
                              const uint64_t *expected_generations = nullptr,
                              size_t expected_sources = 0) noexcept;
    uint64_t source_generation(size_t source, AxisRole, uint64_t revision_limit = 0) const noexcept;
    uint64_t latest_revision() const noexcept { return revision_; }
    const char *capture_id(size_t source, uint64_t revision_limit = 0) const noexcept;
    size_t bytes() const noexcept { return bytes_; }
    size_t source_count() const noexcept { return count_; }

private:
    struct Entry;
    const AxisTable *table(size_t source, AxisRole, uint64_t revision = 0) const noexcept;
    [[nodiscard]] Status align(size_t left, size_t right, AxisRole, bool require_corroboration,
                               const Range *, Alignment *, uint64_t *right_rows, size_t capacity,
                               uint64_t revision) const noexcept;
    Entry *entries_ = nullptr;
    size_t count_ = 0, bytes_ = 0, max_bytes_ = 0;
    uint64_t revision_ = 0;
};

} // namespace cellerator::io::autoload

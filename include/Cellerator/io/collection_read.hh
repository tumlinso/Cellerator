#pragma once

#include <Cellerator/io/autoload.hh>

namespace cellerator::io::autoload {

struct CellRun {
    size_t source = 0;
    Range cells{};
};

struct CollectionRun {
    PreparedRead read{};
    bool remap_features = false;
};

// The prepared runs and dataset must remain live and unchanged through read.
// Each output row corresponds to one requested cell occurrence, in input order.
// Zero-row runs validate their source and bounds without contributing a type
// or requiring feature alignment. An all-empty stack uses the anchor's type.
// Feature ordinals refer to feature_source, including for permuted inputs.
// The output uses a common scalar type. If the declared integer ranges
// require both signed and unsigned 64-bit, the plan uses 64-bit storage and
// the returned view determines signedness from the values actually read.
// Mixed floating stacks reject integer values they cannot preserve exactly.
struct CollectionRead {
    Snapshot snapshot{};
    size_t feature_source = 0, count = 0;
    const CollectionRun *runs = nullptr;
    MatrixInfo info{};
    ReadPlan plan{};
    size_t scratch_bytes = 0, map_entries = 0;
    bool mixed_integer_sign = false;
};

[[nodiscard]] Status prepare_cells(Dataset &, Snapshot, size_t feature_source, bool require_verified,
                                   const CellRun *, size_t count, CollectionRun *, size_t capacity,
                                   CollectionRead *, bool source_precision = false) noexcept;

// Supply disjoint host buffers, 32-byte-aligned read scratch, and mapping
// workspace. Only a successful read publishes the output view.
[[nodiscard]] Status read_cells(Dataset &, const CollectionRead &, Destination, void *scratch,
                                size_t scratch_bytes, uint64_t *map, size_t map_entries,
                                MatrixView *) noexcept;

} // namespace cellerator::io::autoload

#pragma once

#include <Cellerator/geometry/packing/predictive_tiles.hh>
#include <Cellerator/tensor/base/compressed.hh>

namespace cellerator::geometry::packing {

struct TileMemberPoolInput {
    tensor::base::CompressedStructureView<uint32_t, uint64_t> postings;
    const uint32_t *cases;
    size_t case_count;
    const uint8_t *eligible = nullptr;
    const ops::routing::TileMembers *current = nullptr;
    const uint32_t *gene_occurrences = nullptr;
    uint32_t max_gene_occurrences = 0;
};

struct TileMemberPoolBudget { uint64_t seed; uint32_t attempts, limit; };
struct TileMemberPoolResult { uint32_t count, attempts; };

// Postings are CSR training-cell rows of visible canonical gene IDs. Pass case
// IDs where a measured alternative could improve the current route, or where
// its decision is uncertain. Prepare the postings with the same canonical
// mask used for routing. Optional eligibility and occurrence arrays index
// canonical genes [0,postings.cols). An optional current tile excludes genes
// already in it. A zero occurrence cap leaves overlap uncapped.
//
// The sampler visits a seeded order of case-list positions. Across rounds
// each position advances through its row from a seeded starting offset. Each
// visit (including an empty or exhausted row) consumes one attempt. Only the
// case positions in the first bounded round need row-bound validation. The
// sampler skips ineligible or out-of-range gene IDs and emits each gene once.
//
// Supply limit output entries, disjoint from inputs and result. A failure
// leaves output and result untouched. A success writes only result.count
// entries. The result can be used directly as a pool for propose_tile_members.
ops::routing::TileRouteStatus sample_tile_member_pool(const TileMemberPoolInput &input,
    TileMemberPoolBudget budget, uint32_t *output, size_t capacity,
    TileMemberPoolResult &result) noexcept;

struct TileMemberProposalInput {
    ops::routing::TileMembers current;
    uint32_t gene_count;
    const uint32_t *pool;
    size_t pool_count;
    uint32_t replaceable_rows = 0xffffu;
    const uint8_t *eligible = nullptr;
    const uint32_t *gene_occurrences = nullptr;
    uint32_t max_gene_occurrences = 0;
};

struct TileMemberProposalBudget {
    uint64_t seed;
    uint32_t single_attempts, pair_attempts;
    uint32_t single_limit, pair_limit;
};

struct TileMemberProposalResult {
    uint32_t count, singles, pairs;
    uint32_t single_attempts, pair_attempts;
};

// The pool is a bounded training-only list of canonical genes, such as the
// union of visible postings from cells where routing left gain unrealized.
// Supply both signal and decoy genes. Pool order can be arbitrary and repeated
// IDs are allowed. An out-of-range pool entry is skipped. The optional eligible
// and occurrence arrays have gene_count entries. Use eligibility to omit held
// out targets, and include the current model in occurrence totals. A zero
// occurrence cap leaves overlap uncapped.
//
// Each set bit in replaceable_rows enables a physical row. Seeded enumeration
// visits distinct row/pool-index combinations until its phase's attempt or
// output limit. Single edits precede pair edits, whose two rows are ascending.
// Each edit introduces fresh distinct genes. The pair phase also tests genes
// that have zero separate predictive value. Duplicate edits are skipped.
//
// Output and result must be disjoint from each other and all inputs. Supply
// single_limit + pair_limit output entries. On failure neither output nor
// result changes. On success only the first result.count edits are written.
ops::routing::TileRouteStatus propose_tile_members(const TileMemberProposalInput &input,
    TileMemberProposalBudget budget, TileMembershipEdit *output, size_t capacity,
    TileMemberProposalResult &result) noexcept;

} // namespace cellerator::geometry::packing

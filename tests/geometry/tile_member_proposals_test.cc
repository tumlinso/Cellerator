#include <Cellerator/geometry/packing/tile_member_proposals.hh>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

using namespace cellerator::geometry::packing;
using cellerator::ops::routing::no_tile_gene;
using cellerator::ops::routing::TileMembers;
using cellerator::ops::routing::TileRouteStatus;

namespace {

void check(bool condition, const char *message) {
    if (condition) return;
    std::fprintf(stderr, "%s\n", message);
    std::abort();
}

using Key = std::array<uint32_t, 5>;

Key key(const TileMembershipEdit &edit) {
    return {edit.count, edit.rows[0].row, edit.rows[0].gene, edit.rows[1].row, edit.rows[1].gene};
}

void check_training_pool() {
    using cellerator::tensor::base::CompressedAxis;
    const uint64_t offsets[] = {0, 5, 4, 7, 7, 11, 13};
    const uint32_t genes[] = {4, 5, 2, 1, 8, 3, 7, 8, 6, 9, UINT32_MAX, 10, 11};
    const uint32_t selected[] = {4, 0, 3};
    const uint8_t allowed[] = {1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1};
    const uint32_t occurrences[] = {0, 0, 0, 0, 1, 0, 2, 0, 0, 0, 0, 0};
    TileMembers current{};
    for (auto &g : current.gene) g = no_tile_gene;
    current.gene[0] = 4;
    TileMemberPoolInput input{{6, 12, std::size(genes), CompressedAxis::row, offsets, genes},
        selected, std::size(selected), allowed, &current, occurrences, 2};

    // Row 1 is malformed, row 5 holds final observations, and row 3 is empty.
    // Only the supplied fit case rows and their visible postings are consulted.
    for (uint64_t seed : {0ULL, 1ULL, 17ULL, 99ULL}) {
        uint32_t pool[] = {0, 0, 0, 0, 123, 123, 123, 123};
        TileMemberPoolResult result{};
        check(sample_tile_member_pool(input, {seed, 100, 8}, pool, std::size(pool), result)
            == TileRouteStatus::ok, "training pool sampling failed");
        check(result.count == 4 && result.attempts == 18 && pool[4] == 123, "training pool counts disagree");
        check(std::set<uint32_t>(pool, pool + result.count) == std::set<uint32_t>{1, 2, 8, 9},
            "training pool includes a hidden, unselected, capped or repeat gene");
        const TileMemberPoolBudget limited{seed, 5, 2};
        uint32_t again[2]{};
        TileMemberPoolResult replay{};
        check(sample_tile_member_pool(input, limited, pool, std::size(pool), result) == TileRouteStatus::ok
            && sample_tile_member_pool(input, limited, again, std::size(again), replay) == TileRouteStatus::ok,
            "capped training pool sampling failed");
        check(result.attempts <= 5 && result.count <= 2 && result.count == replay.count
            && result.attempts == replay.attempts, "pool budgets or replay counts disagree");
        for (uint32_t i = 0; i < result.count; ++i) check(pool[i] == again[i], "pool replay changed order");
    }

    const uint32_t invalid_case = 1;
    input.cases = &invalid_case; input.case_count = 1;
    uint32_t sentinel = 123;
    TileMemberPoolResult result{4, 4};
    check(sample_tile_member_pool(input, {0, 1, 1}, &sentinel, 1, result) == TileRouteStatus::invalid
        && result.count == 4 && result.attempts == 4 && sentinel == 123, "malformed row changed the pool");
    check(sample_tile_member_pool(input, {0, 1, 2}, &sentinel, 1, result) == TileRouteStatus::capacity
        && result.count == 4 && result.attempts == 4 && sentinel == 123, "pool sizing failure changed the output");
}

} // namespace

int main() {
    check_training_pool();
    const uint32_t pool[] = {9, 7, 6, 5, 5, 8, 4, UINT32_MAX, 10};
    const uint8_t allowed[] = {1, 1, 1, 1, 1, 1, 0, 1, 1, 1};
    const uint32_t occurrences[] = {1, 1, 0, 0, 1, 0, 0, 2, 0, 1};
    TileMemberProposalInput input{{}, 10, pool, std::size(pool), 0, allowed, occurrences, 2};
    for (auto &g : input.current.gene) g = no_tile_gene;
    input.current.gene[0] = 0;
    input.current.gene[3] = 4;
    input.current.gene[12] = 9;
    const uint32_t eligible[] = {5, 8};
    const uint64_t seeds[] = {0, 1, 17, 99, UINT64_MAX - 1, UINT64_MAX};
    constexpr TileMembershipEdit sentinel{999, {}};

    // The oracle explicitly crosses eligible genes and physical rows. The
    // proposal permutation should cover this same set under every tested seed.
    for (uint32_t nr = 0; nr <= 16; ++nr) {
        input.replaceable_rows = (1u << nr) - 1;
        std::set<Key> expected;
        for (uint32_t r = 0; r < nr; ++r) for (uint32_t g : eligible) {
            expected.insert({1, r, g, 0, 0});
            for (uint32_t q = r + 1; q < nr; ++q) for (uint32_t h : eligible)
                if (h != g) expected.insert({2, r, g, q, h});
        }
        for (uint64_t seed : seeds) {
            const TileMemberProposalBudget full{seed, 10000, 10000, 500, 500};
            std::vector<TileMembershipEdit> edits(1001, sentinel);
            TileMemberProposalResult result{};
            check(propose_tile_members(input, full, edits.data(), edits.size(), result) == TileRouteStatus::ok,
                "full proposal pass failed");
            const uint32_t row_pairs = nr ? nr*(nr - 1)/2 : 0;
            check(result.count == expected.size() && result.singles == nr*2 && result.pairs == row_pairs*2,
                "incorrect accepted edit counts");
            check(result.single_attempts == nr*std::size(pool)
                && result.pair_attempts == row_pairs*std::size(pool)*(std::size(pool) - 1),
                "incorrect scored candidate space");
            std::set<Key> actual;
            for (uint32_t i = 0; i < result.count; ++i) {
                check(edits[i].count == (i < result.singles ? 1u : 2u), "proposal phases mixed");
                check(actual.insert(key(edits[i])).second, "duplicate edit");
            }
            check(actual == expected && key(edits[result.count]) == key(sentinel),
                "proposal set or untouched output tail disagrees");

            const TileMemberProposalBudget short_pass{seed, 7, 19, 2, 3};
            TileMembershipEdit first[5]{sentinel}, again[5]{};
            const uint32_t prior_count = result.count;
            check(propose_tile_members(input, short_pass, first, 4, result) == TileRouteStatus::capacity
                && result.count == prior_count && key(first[0]) == key(sentinel), "capacity failure changed output");
            TileMemberProposalResult replay{};
            check(propose_tile_members(input, short_pass, first, 5, result) == TileRouteStatus::ok
                && propose_tile_members(input, short_pass, again, 5, replay) == TileRouteStatus::ok,
                "capped proposal pass failed");
            check(result.single_attempts <= 7 && result.pair_attempts <= 19 && result.singles <= 2 && result.pairs <= 3,
                "attempt or result budget exceeded");
            check(result.count == replay.count && result.singles == replay.singles && result.pairs == replay.pairs
                && result.single_attempts == replay.single_attempts && result.pair_attempts == replay.pair_attempts,
                "seed replay changed counters");
            for (uint32_t i = 0; i < result.count; ++i) check(key(first[i]) == key(again[i]), "seed replay changed an edit");
        }
    }

    TileMembershipEdit edits[2]{};
    TileMemberProposalResult result{};
    input.current.gene[2] = input.current.gene[0];
    check(propose_tile_members(input, {0, 1, 1, 1, 1}, edits, 2, result) == TileRouteStatus::invalid,
        "duplicate incumbent row accepted");
    input.current.gene[2] = no_tile_gene;
    input.gene_occurrences = nullptr;
    check(propose_tile_members(input, {0, 1, 1, 1, 1}, edits, 2, result) == TileRouteStatus::invalid,
        "overlap limit accepted without occurrence totals");
    input.max_gene_occurrences = 0;
    input.pool_count = UINT32_MAX;
    check(propose_tile_members(input, {0, 1, 1, 1, 1}, edits, 2, result) == TileRouteStatus::capacity,
        "oversized product accepted");
}

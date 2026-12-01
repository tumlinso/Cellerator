#include <Cellerator/geometry/packing/tile_member_proposals.hh>
#include <Cellerator/geometry/discovery/gene_candidate_hash.cuh>

namespace cellerator::geometry::packing {
namespace {

using ops::routing::TileRouteStatus;
using ops::routing::TileMembers;
using ops::routing::no_tile_gene;
using ops::routing::tile_route_width;
using discovery::gene_candidates::detail::splitmix64_v1;
using discovery::gene_candidates::detail::splitmix_gamma;

uint64_t gcd(uint64_t a, uint64_t b) noexcept {
    while (b) {
        const uint64_t r = a%b;
        a = b; b = r;
    }
    return a;
}

uint64_t traversal_step(uint64_t n, uint64_t seed) noexcept {
    // A coprime stride visits every combination exactly once in a full pass.
    // Try a few seeded strides, then use a unit stride in either direction.
    if (n <= 1) return 0;
    for (unsigned i = 0; i < 8; ++i) {
        seed += splitmix_gamma;
        const uint64_t d = splitmix64_v1(seed)%(n - 1) + 1;
        if (gcd(d, n) == 1) return d;
    }
    return (seed & 1u) ? 1 : n - 1;
}

uint64_t advance(uint64_t index, uint64_t step, uint64_t n) noexcept {
    return index >= n - step ? index - (n - step) : index + step;
}

bool eligible_gene(uint32_t gene, uint32_t genes, const uint8_t *eligible,
    const uint32_t *occurrences, uint32_t max_occurrences, const TileMembers *current) noexcept {
    if (gene >= genes || (eligible && !eligible[gene])
        || (max_occurrences && occurrences[gene] >= max_occurrences))
        return false;
    if (current) for (uint32_t g : current->gene) if (g == gene) return false;
    return true;
}

bool includes(const TileMembershipEdit *out, uint32_t begin, uint32_t end,
              const TileMembershipEdit &edit) noexcept {
    for (uint32_t i = begin; i < end; ++i) {
        const auto &r = out[i].rows;
        if (r[0].row == edit.rows[0].row && r[0].gene == edit.rows[0].gene
            && (edit.count == 1 || (r[1].row == edit.rows[1].row && r[1].gene == edit.rows[1].gene)))
            return true;
    }
    return false;
}

} // namespace

TileRouteStatus sample_tile_member_pool(const TileMemberPoolInput &input,
    TileMemberPoolBudget budget, uint32_t *output, size_t capacity,
    TileMemberPoolResult &result) noexcept {
    const auto &p = input.postings;
    const uint64_t cases = input.case_count;
    if (budget.limit > capacity || uint64_t(budget.limit)*sizeof(*output) > SIZE_MAX
        || cases > SIZE_MAX/sizeof(*input.cases) || p.nnz > SIZE_MAX/sizeof(*p.minor_idx)
        || p.rows >= SIZE_MAX/sizeof(*p.major_ptr))
        return TileRouteStatus::capacity;
    if (p.axis != tensor::base::CompressedAxis::row || p.rows > UINT32_MAX || p.cols > UINT32_MAX
        || (p.rows && !p.major_ptr) || (p.nnz && !p.minor_idx) || (cases && !input.cases)
        || (budget.limit && !output) || (input.max_gene_occurrences && !input.gene_occurrences))
        return TileRouteStatus::invalid;
    if (!cases || !budget.attempts || !budget.limit) {
        result = {};
        return TileRouteStatus::ok;
    }

    const uint64_t start = splitmix64_v1(budget.seed)%cases;
    const uint64_t step = traversal_step(cases, budget.seed);
    uint64_t index = start;
    for (uint64_t i = 0; i < cases && i < budget.attempts; ++i) {
        const uint64_t row = input.cases[index];
        if (row >= p.rows || p.major_ptr[row] > p.major_ptr[row + 1] || p.major_ptr[row + 1] > p.nnz)
            return TileRouteStatus::invalid;
        index = advance(index, step, cases);
    }

    TileMemberPoolResult out{};
    index = start;
    uint64_t round = 0;
    bool active = false;
    while (out.attempts < budget.attempts && out.count < budget.limit) {
        const uint64_t row = input.cases[index];
        const uint64_t begin = p.major_ptr[row], n = p.major_ptr[row + 1] - begin;
        if (round < n) {
            active = true;
            const uint64_t offset = advance(splitmix64_v1(budget.seed + row)%n, round, n);
            const uint32_t gene = p.minor_idx[begin + offset];
            if (eligible_gene(gene, uint32_t(p.cols), input.eligible, input.gene_occurrences,
                              input.max_gene_occurrences, input.current)) {
                uint32_t i = 0;
                while (i < out.count && output[i] != gene) ++i;
                if (i == out.count) output[out.count++] = gene;
            }
        }
        ++out.attempts;
        index = advance(index, step, cases);
        if (index == start) {
            if (!active) break;
            ++round;
            active = false;
        }
    }
    result = out;
    return TileRouteStatus::ok;
}

TileRouteStatus propose_tile_members(const TileMemberProposalInput &input,
    TileMemberProposalBudget budget, TileMembershipEdit *output, size_t capacity,
    TileMemberProposalResult &result) noexcept {
    static_assert(tile_route_width == 16);
    const uint64_t limit = uint64_t(budget.single_limit) + budget.pair_limit;
    if (limit > UINT32_MAX || limit > capacity || limit > SIZE_MAX/sizeof(*output))
        return TileRouteStatus::capacity;
    if ((input.pool_count && !input.pool) || (limit && !output)
        || (input.replaceable_rows >> tile_route_width)
        || (input.max_gene_occurrences && !input.gene_occurrences)) return TileRouteStatus::invalid;
    if (input.pool_count > UINT32_MAX || input.pool_count > SIZE_MAX/sizeof(*input.pool))
        return TileRouteStatus::capacity;

    uint32_t rows[tile_route_width], nr = 0;
    for (uint32_t i = 0; i < tile_route_width; ++i) {
        const uint32_t gene = input.current.gene[i];
        if (gene != no_tile_gene) {
            if (gene >= input.gene_count) return TileRouteStatus::invalid;
            for (uint32_t j = 0; j < i; ++j)
                if (input.current.gene[j] == gene) return TileRouteStatus::invalid;
        }
        if (input.replaceable_rows & (1u << i)) rows[nr++] = i;
    }

    const uint64_t ng = input.pool_count;
    const uint64_t gene_pairs = ng > 1 ? ng*(ng - 1) : 0;
    uint32_t row_pairs[tile_route_width*(tile_route_width - 1)/2][2], np = 0;
    if (budget.pair_limit && budget.pair_attempts && gene_pairs) {
        for (uint32_t i = 0; i < nr; ++i)
            for (uint32_t j = i + 1; j < nr; ++j) {
                row_pairs[np][0] = rows[i]; row_pairs[np++][1] = rows[j];
            }
        if (np && gene_pairs > UINT64_MAX/np) return TileRouteStatus::capacity;
    }

    TileMemberProposalResult out{};
    const auto eligible = [&](uint32_t g) {
        return eligible_gene(g, input.gene_count, input.eligible, input.gene_occurrences,
                             input.max_gene_occurrences, &input.current);
    };
    for (unsigned phase = 0; phase < 2; ++phase) {
        const bool pair = phase == 1;
        const uint64_t n = pair ? np*gene_pairs : nr*ng;
        const uint32_t cap = pair ? budget.pair_limit : budget.single_limit;
        const uint64_t attempts = pair ? budget.pair_attempts : budget.single_attempts;
        if (!n || !cap || !attempts) continue;
        const uint64_t seed = budget.seed + phase*splitmix_gamma;
        uint64_t index = splitmix64_v1(seed)%n;
        const uint64_t step = traversal_step(n, seed);
        const uint32_t begin = out.count;
        uint32_t tried = 0;
        for (; tried < attempts && tried < n && out.count - begin < cap; ++tried) {
            const uint64_t k = index;
            index = advance(index, step, n);
            TileMembershipEdit edit{};
            if (pair) {
                const uint32_t *r = row_pairs[k%np];
                const uint64_t a = (k/np)/(ng - 1), b = (k/np)%(ng - 1);
                const uint32_t x = input.pool[a], y = input.pool[b + (b >= a)];
                if (x == y || !eligible(x) || !eligible(y)) continue;
                edit = {2, {{r[0], x}, {r[1], y}}};
            } else {
                const uint32_t gene = input.pool[k/nr];
                if (!eligible(gene)) continue;
                edit = {1, {{rows[k%nr], gene}, {}}};
            }
            if (!includes(output, begin, out.count, edit)) output[out.count++] = edit;
        }
        if (pair) {
            out.pairs = out.count - begin; out.pair_attempts = tried;
        } else {
            out.singles = out.count - begin; out.single_attempts = tried;
        }
    }
    result = out;
    return TileRouteStatus::ok;
}

} // namespace cellerator::geometry::packing

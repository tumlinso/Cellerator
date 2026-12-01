#include <Cellerator/geometry/packing/predictive_tiles.hh>
#include "tile_membership_rules.hh"
#include <float.h>

namespace cellerator::geometry::packing {
namespace {

using namespace ops::routing;
using namespace tile_membership;
constexpr uint32_t width = tile_route_width, state_size = width*width;

struct Cases {
    TileFitSamples samples;
    uint32_t *rows;
    float *states;
    size_t count = 0;
};

uint32_t column_of(const TilePackingFit &fit, uint32_t destination) noexcept {
    uint32_t col = 0;
    while (col < fit.destination_count && fit.destinations[col] != destination) ++col;
    return col;
}

bool valid_request(const TilePackingFit &fit) noexcept {
    const auto &m = fit.model;
    const auto &o = fit.options;
    if (!m.members || !m.menus || fit.source >= m.tile_count || !fit.reader.read || !fit.destinations
        || !fit.fit.cells || !fit.fit.gain || !fit.selection.cells || !fit.selection.gain
        || (fit.edit_count && !fit.edits)
        || o.fanout > width || !__builtin_isfinite(o.threshold)
        || !(o.min_observed_rows >= 0 && o.min_observed_rows <= width)
        || !__builtin_isfinite(o.occurrence_cost) || o.occurrence_cost < 0
        || !__builtin_isfinite(o.min_improvement) || o.min_improvement < 0) return false;

    const auto &members = m.members[fit.source];
    const auto &menu = m.menus[fit.source];
    if (!valid_members(members, m.gene_count) || !valid_menu(menu, fit.source, m.tile_count, o.fanout)
        || !valid_occurrences(fit, members)) return false;
    for (uint32_t col = 0; col < fit.destination_count; ++col) {
        const uint32_t tile = fit.destinations[col];
        if (tile >= m.tile_count || tile == fit.source || column_of(fit, tile) != col) return false;
    }
    for (uint32_t i = 0; i < menu.count; ++i)
        if (column_of(fit, menu.edges[i].destination) == fit.destination_count) return false;
    for (uint32_t i = 0; i < fit.edit_count; ++i) {
        const auto &edit = fit.edits[i];
        if ((edit.count != 1 && edit.count != 2)
            || (edit.count == 2 && edit.rows[0].row == edit.rows[1].row)) return false;
        for (uint32_t j = 0; j < edit.count; ++j) {
            const auto change = edit.rows[j];
            if (change.row >= width || (change.gene != no_tile_gene && change.gene >= m.gene_count))
                return false;
        }
    }
    return true;
}

bool complete_cases(Cases &cases, uint32_t cols) noexcept {
    const auto &s = cases.samples;
    for (size_t i = 0; i < s.count; ++i) {
        if (i && s.cells[i - 1] >= s.cells[i]) return false;
        bool complete = true;
        for (uint32_t col = 0; col < cols; ++col) {
            const size_t p = i*cols + col;
            if (s.known && !s.known[p]) complete = false;
            else if (!__builtin_isfinite(s.gain[p])) return false;
        }
        if (complete) cases.rows[cases.count++] = uint32_t(i);
    }
    return cases.count != 0;
}

bool disjoint_cells(TileFitSamples a, TileFitSamples b) noexcept {
    size_t i = 0, j = 0;
    while (i < a.count && j < b.count) {
        if (a.cells[i] == b.cells[j]) return false;
        if (a.cells[i] < b.cells[j]) ++i;
        else ++j;
    }
    return true;
}

bool read_states(const TilePackingFit &fit, const TileMembers &members, const Cases &cases,
                 float &observed_rows) noexcept {
    uint32_t assigned = 0;
    for (uint32_t g : members.gene) assigned += g != no_tile_gene;
    uint64_t observed = 0;
    for (size_t i = 0; i < cases.count; ++i) {
        float *state = cases.states + i*state_size;
        uint32_t n = 0;
        if (!fit.reader.read(fit.reader.context, cases.samples.cells[cases.rows[i]], fit.source,
                             members, state, &n) || n > assigned) return false;
        for (uint32_t k = 0; k < state_size; ++k) if (!__builtin_isfinite(state[k])) return false;
        observed += n;
    }
    observed_rows = float(double(observed)/double(cases.count));
    return true;
}

struct CenteredFit {
    double x = 0, a = 0, y = 0;
    double xx = 0, xa = 0, aa = 0, xy = 0, ay = 0;
};

void try_contrast(const Cases &cases, uint32_t col, uint32_t cols, uint32_t i, uint32_t j,
                  uint32_t k, float sign, double &best, TileGate &gate) noexcept {
    CenteredFit s{};
    for (size_t t = 0; t < cases.count; ++t) {
        const float *h = cases.states + t*state_size;
        const float z = h[i*width + k] + (j < width ? sign*h[j*width + k] : 0.0f);
        if (!__builtin_isfinite(z)) return;
        const double x = z, a = __builtin_fabsf(z);
        const double y = cases.samples.gain[size_t(cases.rows[t])*cols + col];
        const double dx = x - s.x, da = a - s.a, dy = y - s.y, w = 1.0/double(t + 1);
        s.x += dx*w; s.a += da*w; s.y += dy*w;
        s.xx += dx*(x - s.x); s.xa += dx*(a - s.a); s.aa += da*(a - s.a);
        s.xy += dx*(y - s.y); s.ay += da*(y - s.y);
    }

    // Fit the signed contrast and its magnitude. With one sign present the
    // two columns coincide, so use the better identifiable single predictor.
    double linear = 0, absolute = 0;
    const double scale = s.xx*s.aa, det = scale - s.xa*s.xa;
    if (det > 1e-12*scale) {
        linear = (s.aa*s.xy - s.xa*s.ay)/det;
        absolute = (s.xx*s.ay - s.xa*s.xy)/det;
    } else {
        const double x_gain = s.xx > 0 ? s.xy*s.xy/s.xx : 0;
        const double a_gain = s.aa > 0 ? s.ay*s.ay/s.aa : 0;
        if (a_gain > x_gain) absolute = s.ay/s.aa;
        else if (x_gain > 0) linear = s.xy/s.xx;
    }
    const double bias = s.y - linear*s.x - absolute*s.a;
    if (__builtin_fabs(bias) > FLT_MAX || __builtin_fabs(linear) > FLT_MAX
        || __builtin_fabs(absolute) > FLT_MAX) return;
    const double improvement = linear*s.xy + absolute*s.ay;
    if (!(improvement > best)) return;

    best = improvement;
    gate = {};
    gate.row[i] = 1;
    if (j < width) gate.row[j] = sign;
    gate.channel[k] = 1;
    gate.bias = float(bias); gate.linear = float(linear); gate.absolute = float(absolute);
}

TileGate fit_gate(const Cases &cases, const TileMembers &members, uint32_t col, uint32_t cols,
                  bool fixed_utility) noexcept {
    double total = 0;
    for (size_t i = 0; i < cases.count; ++i) total += cases.samples.gain[size_t(cases.rows[i])*cols + col];
    TileGate gate{};
    gate.bias = float(total/double(cases.count));
    if (fixed_utility) return gate;
    double best = 0;
    for (uint32_t k = 0; k < width; ++k)
        for (uint32_t i = 0; i < width; ++i) {
            if (members.gene[i] == no_tile_gene) continue;
            try_contrast(cases, col, cols, i, width, k, 0, best, gate);
            for (uint32_t j = i + 1; j < width; ++j) {
                if (members.gene[j] == no_tile_gene) continue;
                try_contrast(cases, col, cols, i, j, k, -1, best, gate);
                try_contrast(cases, col, cols, i, j, k, 1, best, gate);
            }
        }
    return gate;
}

bool wins(const TilePackingFit &fit, uint32_t col, float score, uint32_t chosen,
          float chosen_score) noexcept {
    return __builtin_isfinite(score) && score > fit.options.threshold
        && (chosen == fit.destination_count || score > chosen_score
            || (score == chosen_score && fit.destinations[col] < fit.destinations[chosen]));
}

TileMenu fit_menu(const TilePackingFit &fit, const TileMembers &members, const Cases &cases,
                  TileGate *gates, float *scores, uint32_t *chosen) noexcept {
    if (!fit.options.fanout) return {};
    const uint32_t cols = fit.destination_count;
    for (uint32_t col = 0; col < cols; ++col) {
        gates[col] = fit_gate(cases, members, col, cols, fit.options.fixed_utility);
        for (size_t i = 0; i < cases.count; ++i)
            scores[i*cols + col] = fit.options.fixed_utility ? gates[col].bias
                : tile_gate_score(gates[col], cases.states + i*state_size);
    }
    for (size_t i = 0; i < cases.count; ++i) chosen[i] = cols;

    TileMenu menu{};
    while (menu.count < fit.options.fanout) {
        uint32_t next = cols;
        double best = 0;
        for (uint32_t col = 0; col < cols; ++col) {
            bool used = false;
            for (uint32_t j = 0; j < menu.count; ++j) used |= fit.destinations[col] == menu.edges[j].destination;
            if (used) continue;

            double gain = 0;
            for (size_t i = 0; i < cases.count; ++i) {
                const float *s = scores + i*cols;
                const uint32_t current = chosen[i];
                if (wins(fit, col, s[col], current, current != cols ? s[current] : 0)) {
                    const float *y = cases.samples.gain + size_t(cases.rows[i])*cols;
                    gain += double(y[col]) - (current != cols ? y[current] : 0);
                }
            }
            if (gain > best || (gain == best && next != cols && fit.destinations[col] < fit.destinations[next])) {
                best = gain; next = col;
            }
        }
        if (next == cols) break;
        menu.edges[menu.count++] = {fit.destinations[next], gates[next]};
        for (size_t i = 0; i < cases.count; ++i) {
            const float *s = scores + i*cols;
            const uint32_t current = chosen[i];
            if (wins(fit, next, s[next], current, current != cols ? s[current] : 0)) chosen[i] = next;
        }
    }
    return menu;
}

double evaluate_menu(const TilePackingFit &fit, const TileMenu &menu, const Cases &cases) noexcept {
    const uint32_t cols = fit.destination_count;
    uint32_t columns[width];
    for (uint32_t j = 0; j < menu.count; ++j) columns[j] = column_of(fit, menu.edges[j].destination);
    double total = 0;
    for (size_t i = 0; i < cases.count; ++i) {
        uint32_t chosen = cols;
        float best = 0;
        const float *h = cases.states + i*state_size;
        for (uint32_t j = 0; j < menu.count; ++j) {
            const float score = tile_gate_score(menu.edges[j].gate, h);
            if (wins(fit, columns[j], score, chosen, best)) { best = score; chosen = columns[j]; }
        }
        if (chosen != cols) total += cases.samples.gain[size_t(cases.rows[i])*cols + chosen];
    }
    return total/double(cases.count);
}

} // namespace

ops::routing::TileRouteStatus tile_fit_workspace_size(const TilePackingFit &fit,
    TileFitWorkspaceSize &size) noexcept {
    const size_t n = fit.fit.count, m = fit.selection.count, d = fit.destination_count;
    if (!n || !m || !d || n > UINT32_MAX || m > UINT32_MAX) return TileRouteStatus::invalid;
    constexpr size_t float_limit = SIZE_MAX/sizeof(float), index_limit = SIZE_MAX/sizeof(uint32_t);
    if (d > float_limit - state_size || n > float_limit/(d + state_size) || m > float_limit/d
        || m > (float_limit - n*(d + state_size))/state_size
        || m > index_limit || n > (index_limit - m)/2 || d > SIZE_MAX/sizeof(TileGate))
        return TileRouteStatus::capacity;
    size = {n*(d + state_size) + m*state_size, 2*n + m, d};
    return TileRouteStatus::ok;
}

ops::routing::TileRouteStatus fit_predictive_tile(const TilePackingFit &fit, TileFitWorkspace work,
    TileFitResult &result) noexcept {
    TileFitWorkspaceSize size;
    const auto status = tile_fit_workspace_size(fit, size);
    if (status != TileRouteStatus::ok) return status;
    if (!valid_request(fit)) return TileRouteStatus::invalid;
    if (!work.values || !work.indices || !work.gates || work.value_count < size.values
        || work.index_count < size.indices || work.gate_count < size.gates)
        return TileRouteStatus::capacity;

    Cases train{fit.fit, work.indices, work.values};
    Cases select{fit.selection, train.rows + fit.fit.count, train.states + fit.fit.count*state_size};
    if (!complete_cases(train, fit.destination_count) || !complete_cases(select, fit.destination_count)
        || !disjoint_cells(fit.fit, fit.selection)) return TileRouteStatus::invalid;
    float *scores = select.states + fit.selection.count*state_size;
    uint32_t *chosen = select.rows + fit.selection.count;

    const auto &incumbent = fit.model.members[fit.source];
    const auto &current_menu = fit.model.menus[fit.source];
    TileMenu menu{};
    menu.count = current_menu.count;
    for (uint32_t i = 0; i < menu.count; ++i) menu.edges[i] = current_menu.edges[i];
    float observed;
    if (!read_states(fit, incumbent, select, observed)) return TileRouteStatus::read_failed;
    const double baseline = evaluate_menu(fit, menu, select);
    TileFitResult best{incumbent, menu, baseline, baseline, baseline, baseline,
                       train.count, select.count, observed, false};
    for (uint64_t i = 0; i <= fit.edit_count; ++i) {
        TileMembers members = incumbent;
        double cost = 0;
        if (i != 0) {
            const auto &edit = fit.edits[i - 1];
            for (uint32_t j = 0; j < edit.count; ++j) members.gene[edit.rows[j].row] = edit.rows[j].gene;
            if (!valid_members(members, fit.model.gene_count) || !copy_cost(fit, incumbent, members, cost)) continue;
            if (!read_states(fit, members, select, observed)) return TileRouteStatus::read_failed;
        }
        if (observed < fit.options.min_observed_rows) continue;
        float fit_occupancy;
        if (!fit.options.fixed_utility && fit.options.fanout
            && !read_states(fit, members, train, fit_occupancy)) return TileRouteStatus::read_failed;
        const auto trial = fit_menu(fit, members, train, work.gates, scores, chosen);
        const double gain = evaluate_menu(fit, trial, select), objective = gain - cost;
        if (objective > best.selected_objective && objective - baseline > fit.options.min_improvement)
            best = {members, trial, baseline, gain, baseline, objective, train.count, select.count, observed, true};
    }
    result = best;
    return TileRouteStatus::ok;
}

} // namespace cellerator::geometry::packing

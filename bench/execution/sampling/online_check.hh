#pragma once

#include "progressive_blocks.hh"

#include <cmath>
#include <limits>

namespace atlas_sampling {

inline constexpr double online_target = .10;
inline constexpr size_t online_looks[] = {32, 48, 64, 96, 112, 128, 145};
inline constexpr size_t online_initial_fit = 16;

struct FreshCheck {
    double estimate, audit_estimate, relative_margin;
    size_t fit_hits, audit_hits;
    bool ready;
};

// Values are equal-sized window means in random draw order. The tail is
// known exactly. The newest batch is a fresh sample of the rest conditional
// on the fit. Its variance is an empirical diagnostic for a tentative stop.
inline FreshCheck online_check(const double* x, size_t n, size_t fit_size,
                               size_t N, double tail_weight, double tail) {
    using cellerator::execution::tuning::BlockMoment;
    using cellerator::execution::tuning::observe;
    BlockMoment fit, audit;
    size_t fit_hits = 0, audit_hits = 0;
    for (size_t i = 0; i < fit_size; ++i) {
        observe(fit, x[i]);
        fit_hits += x[i] > 0;
    }
    for (size_t i = fit_size; i < n; ++i) {
        observe(audit, x[i]);
        audit_hits += x[i] > 0;
    }
    const double full_weight = 1 - tail_weight, exact_tail = tail_weight*tail;
    const double estimate = exact_tail + full_weight*(fit.mean*fit_size + audit.mean*audit.count)/n;
    if (n == N) return {estimate, estimate, 0, fit_hits, audit_hits, true};

    const double known_weight = full_weight*fit_size/N;
    const double rest_weight = full_weight - known_weight;
    const double audit_estimate = exact_tail + known_weight*fit.mean + rest_weight*audit.mean;
    const double se = rest_weight*std::sqrt(double(N-n)/double(N-fit_size) *
        audit.m2/(double(audit.count)*double(audit.count-1)));
    const double radius = std::abs(estimate-audit_estimate) + 2*se;
    // Relative to the smaller endpoint, which is the harder case.
    const double relative = estimate > radius ? radius/(estimate-radius) :
                            std::numeric_limits<double>::infinity();
    return {estimate, audit_estimate, relative, fit_hits, audit_hits,
            fit_hits >= 2 && audit_hits >= 2 && relative <= online_target};
}

} // namespace atlas_sampling

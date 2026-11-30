#pragma once

#include <stddef.h>

namespace cellerator::execution::tuning {

struct BlockMoment {
    size_t count = 0;
    double mean = 0, m2 = 0;
};

void observe(BlockMoment&, double) noexcept;

struct BlockInterval {
    double estimate, lower, upper;
};

// Mean of a fixed population with finite values in [0, upper]. Observations
// are a uniform sample without replacement at a fixed sample size. Allocate
// failure in (0, 1) over all reported coordinates and checkpoints at the caller.
// count must be at most population. The empty population has mean zero.
// Coverage refers to the sampling model in exact arithmetic.
BlockInterval block_mean_interval(const BlockMoment&, size_t population,
                                  double upper, double failure) noexcept;

// Unit-range finite population. Pass the uniform without-replacement draw
// prefix in its original random order, even if reads completed in a different
// order. Failure applies across all prefix lengths for one coordinate.
BlockInterval block_mean_confidence_sequence(const double* sample, size_t count,
                                             size_t population, double failure) noexcept;

} // namespace cellerator::execution::tuning

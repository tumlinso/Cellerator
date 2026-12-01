#include "progressive_blocks.hh"

namespace cellerator::execution::tuning {
namespace {

constexpr long double fractions[] = {.125L, .5L, .875L, .999L};
constexpr size_t fraction_count = sizeof(fractions)/sizeof(fractions[0]);

bool rejects_mean(const double* x, size_t n, size_t N, long double total,
                  long double threshold, bool complement) noexcept {
    long double wealth[fraction_count]{};
    if (complement) total = N - total;
    for (size_t i = 0; i < n; ++i) {
        const long double z = complement ? 1 - static_cast<long double>(x[i]) : x[i];
        const long double m = total / (N-i);
        total -= z;
        if (m <= 0) continue;
        for (size_t k = 0; k < fraction_count; ++k)
            wealth[k] += __builtin_log1pl(fractions[k]*(z/m - 1));
    }
    long double sum = 0;
    for (long double log_wealth : wealth) {
        if (log_wealth > threshold) return true;
        sum += __builtin_expl(log_wealth-threshold);
    }
    return sum > 1;
}

} // namespace

void observe(BlockMoment& m, double x) noexcept {
    const double d = x - m.mean;
    m.mean += d/double(++m.count);
    m.m2 += d*(x - m.mean);
}

BlockInterval block_mean_interval(const BlockMoment& m, size_t population,
                                  double upper, double failure) noexcept {
    if (!population) return {0, 0, 0};
    if (!m.count) return {upper/2, 0, upper};
    if (m.count == population) return {m.mean, m.mean, m.mean};

    const double n = double(m.count), N = double(population);
    const double remaining = double(population - m.count)/N;
    const double rho = m.count <= population/2
        ? double(population - m.count + 1)/N : remaining*(1 + 1/n);

    // Bardenet and Maillard (arXiv:1309.4029), Corollary 2.5 and Theorem 4.3.
    // Split the failure budget over both tails and both competing bounds.
    const double h = __builtin_log(4.0) - __builtin_log(failure);
    const double e = __builtin_log(20.0) - __builtin_log(failure);
    const double hoeffding = upper*__builtin_sqrt(rho*h/(2*n));
    const double variance = __builtin_fmax(0.0, m.m2/n);
    const double bernstein = __builtin_sqrt(2*variance*rho*e/n)
        + (7.0/3 + __builtin_sqrt(3.0)/2)*upper*(e/n);
    const double radius = __builtin_fmin(hoeffding, bernstein);

    // The unknown entries contribute between zero and remaining*upper.
    const double observed = (n/N)*m.mean;
    const double lo = __builtin_fmax(observed, m.mean - radius);
    const double hi = __builtin_fmin(observed + remaining*upper, m.mean + radius);
    return {__builtin_fmin(hi, __builtin_fmax(lo, m.mean)), lo, hi};
}

BlockInterval block_mean_confidence_sequence(const double* sample, size_t n,
                                             size_t N, double failure) noexcept {
    if (!N) return {0, 0, 0};
    if (!n) return {.5, 0, 1};
    long double sum = 0;
    for (size_t i = 0; i < n; ++i) sum += sample[i];
    const double estimate = double(sum / n);
    if (n == N) return {estimate, estimate, estimate};

    // Under the candidate population mean, the conditional expectation of
    // the next draw is the candidate remaining mean m. Each capital factor
    // 1 + fraction*(x/m - 1) has expectation one. The complement gives the
    // other tail. Mix four strategies and split failure across the two tails.
    const long double threshold = __builtin_logl(2.0L*fraction_count / failure) + 1e-12L;
    const long double support_lo = sum, support_hi = sum + (N-n);
    long double lo = support_lo, hi = support_hi;
    for (int i = 0; i < 48; ++i) {
        const long double mid = (lo+hi)/2;
        if (rejects_mean(sample, n, N, mid, threshold, false)) lo = mid;
        else hi = mid;
    }
    const long double lower = lo;
    lo = support_lo; hi = support_hi;
    for (int i = 0; i < 48; ++i) {
        const long double mid = (lo+hi)/2;
        if (rejects_mean(sample, n, N, mid, threshold, true)) hi = mid;
        else lo = mid;
    }
    // Keep the outward endpoints. If the two tests disagree over the full
    // support, retain the deterministic support rather than an empty band.
    const double a = __builtin_fmax(0.0, __builtin_nextafter(double((lower <= hi ? lower : support_lo)/N), 0.0));
    const double b = __builtin_fmin(1.0, __builtin_nextafter(double((lower <= hi ? hi : support_hi)/N), 1.0));
    return {__builtin_fmin(b, __builtin_fmax(a, estimate)), a, b};
}

} // namespace cellerator::execution::tuning

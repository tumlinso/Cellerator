#include <Cellerator/ops/reduction/count_statistics.hh>

int main() {
    using namespace cellerator;
    const double values[]{1, 3, 5, 7};
    const memory::const_matrix_view<double> matrix{values, 2, 2, 2};
    double mean[2], variance[2];
    uint64_t scratch[2];
    size_t rows = 0;
    const auto status = ops::reduction::feature_stats(matrix, nullptr, mean,
        variance, 2, scratch, 2, &rows);
    return status && rows == 2 && mean[0] == 3 && mean[1] == 5
        && variance[0] == 8 && variance[1] == 8 ? 0 : 1;
}

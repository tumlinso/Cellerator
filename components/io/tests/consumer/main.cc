import cellerator.io;
#if TEST_ANNDATA
import cellerator.io.anndata;
static_assert(sizeof(cellerator::io::anndata::BufferedMatrix) > 0);
#endif
#if TEST_RDS
import cellerator.io.rds;
#endif

int main() {
#if TEST_RDS
    cellerator::io::rds::RdsFile file;
    if (file.info().columns) return 1;
#endif
    cellerator::io::Matrix matrix;
    return cellerator::io::open_matrix("", {}, &matrix) != cellerator::io::Status::invalid_argument;
}

#if TEST_COMMON
import cellerator.io;
static_assert(cellerator::io::AnnotationKind::numeric != cellerator::io::AnnotationKind::text);
#endif
#if TEST_ANNDATA
import cellerator.io.anndata;
static_assert(sizeof(cellerator::io::anndata::BufferedMatrix) > 0);
#endif
#if TEST_RDS
import cellerator.io.rds;
#endif
#if TEST_MATRIX_MARKET
import cellerator.io.matrix_market;
#endif
#if TEST_NATIVE
import cellerator.io.native;
#endif
#if TEST_AUTOLOAD
import cellerator.io.autoload;
#endif

int main() {
#if TEST_AUTOLOAD
    cellerator::io::autoload::Dataset dataset;
    if (dataset.status().revision) return 1;
#endif
#if TEST_MATRIX_MARKET
    if (!cellerator::io::autoload::matrix_market_provider().open) return 1;
#endif
#if TEST_ANNDATA
    if (!cellerator::io::autoload::anndata_provider().open) return 1;
#endif
#if TEST_NATIVE
    cellerator::io::native::PartInfo part;
    if (cellerator::io::native::read_part_info("", &part) == cellerator::io::Status::ok)
        return 1;
    if (cellerator::io::native::read_collection("", {}, nullptr, 0, nullptr, 0, nullptr) !=
            cellerator::io::Status::invalid_argument)
        return 1;
#endif
#if TEST_RDS
    cellerator::io::rds::RdsFile file;
    if (file.info().columns) return 1;
#endif
#if TEST_COMMON
    cellerator::io::Matrix matrix;
#if TEST_DISPATCH
    return cellerator::io::open_matrix("", {}, &matrix) != cellerator::io::Status::invalid_argument;
#else
    return matrix.info().generation != 0;
#endif
#else
    return 0;
#endif
}

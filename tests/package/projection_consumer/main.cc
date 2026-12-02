#include <Cellerator/layout/projection/bell.hh>
#include <Cellerator/layout/projection/packed_dense_operand.hh>
#include <Cellerator/layout/projection/native_tile_view.hh>

int main() {
    namespace projection = cellerator::layout::projection;
    projection::CsrViewV1 view;
    return projection::build_execution_csr_view_host({}, {}, {}, &view) ? 1 : 0;
}

#pragma once

#include <Cellerator/io/autoload.hh>

namespace cellerator::io::autoload {

const Provider &anndata_provider() noexcept;
const Provider &rds_provider() noexcept;
const Provider &matrix_market_provider() noexcept;
const Provider &native_provider() noexcept;

} // namespace cellerator::io::autoload

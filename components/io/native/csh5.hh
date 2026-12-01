#pragma once

#include "../provider.hh"

namespace cellerator::io::detail {

Status open_csh5(const char *path, OpenOptions, uint64_t generation, File *) noexcept;
Status verify_csh5(void *file, void *worker, const bool *stopping) noexcept;

} // namespace cellerator::io::detail

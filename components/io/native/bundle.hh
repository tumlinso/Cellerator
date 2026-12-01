#pragma once

#include "../provider.hh"

namespace cellerator::io::detail {
Status open_part(const char *, OpenOptions, uint64_t, File *) noexcept;
Status open_manifest(const char *, OpenOptions, uint64_t, File *) noexcept;
Status verify_bundle(void *file, void *worker, const bool *stopping) noexcept;
} // namespace cellerator::io::detail

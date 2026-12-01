#pragma once

#include <Cellerator/io/native.hh>

namespace cellerator::io::native::detail {

// A manifest without a portable source table uses its persisted selectors.
Status collection_source(const char *manifest, uint64_t revision, uint64_t selection,
                         uint64_t *canonical) noexcept;

} // namespace cellerator::io::native::detail

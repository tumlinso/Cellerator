#pragma once

#include <Cellerator/io/native.hh>

namespace cellerator::io::native::detail {

bool has_manifest_magic(int fd) noexcept;

} // namespace cellerator::io::native::detail

#pragma once

#include <Cellerator/io/native.hh>
#include <sys/types.h>

namespace cellerator::io::native::detail {

inline constexpr size_t header_bytes = 128;

uint64_t checksum(const void *, size_t, uint64_t initial = 1469598103934665603ull) noexcept;
bool same_part(const PartInfo &, const PartInfo &) noexcept;
bool encode_header(const PartInfo &, void *) noexcept;
bool decode_header(const void *, PartInfo *) noexcept;
bool payload_valid(const PartInfo &, const void *, size_t) noexcept;
bool prefix_offset(const PartInfo &, size_t *) noexcept;
bool read_exact(int, void *, size_t, off_t) noexcept;
bool write_exact(int, const void *, size_t) noexcept;
bool sync_parent(const char *) noexcept;
bool valid_name(const char *) noexcept;

} // namespace cellerator::io::native::detail

#pragma once

#include "../provider.hh"

namespace cellerator::io::autoload { class AxisTable; }

namespace cellerator::io::detail {
struct BundleSet;
Status open_bundle_set(BundleSet **, size_t max_inputs, size_t bytes) noexcept;
void close_bundle_set(BundleSet *) noexcept;
size_t bundle_set_bytes(const BundleSet *) noexcept;
Status open_bundle_selection(BundleSet *, const char *, OpenOptions, uint64_t, File *) noexcept;
const autoload::AxisTable *bundle_axis(void *file, Axis physical) noexcept;
Status open_part(const char *, OpenOptions, uint64_t, File *) noexcept;
Status open_manifest(const char *, OpenOptions, uint64_t, File *) noexcept;
Status verify_bundle(void *file, void *worker, const bool *stopping) noexcept;

enum class NativeFile : uint8_t { part, manifest, archive };
bool matches_native(const char *) noexcept;
Status resolve_native(const char *, char *, size_t) noexcept;
NativeFile native_file(const char *canonical) noexcept;
Status open_native_file(const char *canonical, NativeFile, OpenOptions, uint64_t, File *) noexcept;
} // namespace cellerator::io::detail

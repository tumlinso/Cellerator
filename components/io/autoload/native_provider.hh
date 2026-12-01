#pragma once

#include "../native/bundle.hh"

namespace cellerator::io::autoload {

using NativeSession = io::detail::BundleSet;

Status open_native_session(NativeSession **, size_t max_inputs, size_t byte_budget) noexcept;
void close_native_session(NativeSession *) noexcept;
size_t native_session_bytes(const NativeSession *) noexcept;
bool native_manifest_path(const char *canonical) noexcept;
Status native_session_open(NativeSession *, const char *resolved, OpenOptions,
                           size_t per_source_scratch, uint64_t generation, void **owner, Source *) noexcept;
const AxisTable *native_session_axis(void *native_worker_owner, Axis physical) noexcept;

} // namespace cellerator::io::autoload

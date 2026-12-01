#pragma once

#include <Cellerator/io/native.hh>

namespace cellerator::io::autoload::detail {

struct BundleRepackPlan {
    native::PartInfo part{};
    size_t workspace_bytes = 0, staging_offset = 0, input_payload_bytes = 0;
};

Status plan_bundle_repack(const native::ManifestEntry *, size_t, uint64_t revision,
                          BundleRepackPlan *) noexcept;
// Keep the source files pinned through this call. The result borrows the
// workspace prefix. Its caller may reuse the staging area at staging_offset.
Status read_bundle_repack(const char *directory, const native::ManifestEntry *, size_t,
                          const BundleRepackPlan &, void *workspace, size_t, MatrixView *) noexcept;

} // namespace cellerator::io::autoload::detail

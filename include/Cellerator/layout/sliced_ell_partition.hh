#pragma once

#include <Cellerator/tensor/base/sliced_ell_binding.cuh>

namespace cellerator::layout {

struct SlicedEllPartition {
    tensor::base::device::SlicedEllComputeView source{};
    const uint8_t *boundaries = nullptr;
};

struct SlicedEllShard {
    unsigned first_slice = 0, end_slice = 0;
    unsigned first_row = 0, rows = 0;
    size_t slots = 0, bytes = 0;
    tensor::base::device::SlicedEllLayout layout{};
    uint32_t column_base = 0;
    bool row_map = false, packed = false;
};

// Inspect already prepared host SELL with a validated permutation if present.
// Supply slice_count+1 flags. A flagged boundary separates logical prefixes
// and suffixes. The partition borrows the arrays and flags. Structure and row
// order must stay fixed while using it. Flag workspace may change on failure.
memory::status prepare_sliced_ell_partition(tensor::base::device::SlicedEllComputeView source,
                                            uint8_t *boundaries, size_t capacity,
                                            SlicedEllPartition *out) noexcept;

// Both ends of [first_slice,end_slice) must be flagged. The operation must
// independently permit the logical batch to execute in separate row ranges.
// Size includes the rebased row map and all alignment padding.
memory::status size_sliced_ell_shard(const SlicedEllPartition &partition, unsigned first_slice,
                                     unsigned end_slice, SlicedEllShard *out) noexcept;

// Copy the selected slices to disjoint aligned host storage, retaining each
// slice width and every slot bit. Logical output starts at shard.first_row in
// the parent batch. The local row map has indices in [0,shard.rows). Success
// publishes the exact stored-entry count in shard.layout.
memory::status pack_sliced_ell_shard(const SlicedEllPartition &partition, SlicedEllShard &shard,
                                     void *destination, size_t capacity,
                                     tensor::base::device::SlicedEllComputeView *out) noexcept;

// Bind a packed shard at any aligned address, including a device destination.
// Binding checks extents without reading bytes.
memory::status bind_sliced_ell_shard(const SlicedEllShard &shard, const void *packet, size_t capacity,
                                     tensor::base::device::SlicedEllComputeView *out) noexcept;

} // namespace cellerator::layout

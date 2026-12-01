#include <Cellerator/ops/matrix/tile_mix_worklist.cuh>
#include "tile_mix_host.hh"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <limits.h>

namespace cellerator::ops::matrix {
namespace {

constexpr unsigned threads = 256;
constexpr size_t scratch_alignment = 256;
constexpr uint64_t no_key = UINT64_MAX;

using tile_mix_host::ByteRange;
using tile_mix_host::bytes;
using tile_mix_host::device_prefix;
using tile_mix_host::device_view;
using tile_mix_host::disjoint;
using tile_mix_host::valid_span;

template<class View>
bool on_host(View view) {
    return view.count == 0 || (valid_span(view.data, view.count)
        && view.where.kind != memory::domain::device);
}

template<size_t N>
bool publication_valid(const TileMixCount *candidate, memory::array_view<TileMixCount> published,
    memory::array_view<uint32_t> status, const ByteRange (&lists)[N], int device) {
    if (!valid_span(candidate, 1) || !device_prefix(published, 1, device)
        || !device_prefix(status, 1, device)) return false;
    const ByteRange writes[] = {bytes(published.data, 1), bytes(status.data, 1)};
    const ByteRange read[] = {bytes(candidate, 1)};
    return disjoint(writes, lists) && disjoint(writes, read);
}

CELLERATOR_HOST_DEVICE bool valid_job(TileMixJob job, TileMixBanks banks) {
    return job.x < banks.x.count && job.l < banks.l.count && job.r < banks.r.count;
}

CELLERATOR_HOST_DEVICE bool valid_pair(TileCrossPair pair, TileCrossBanks banks) {
    return pair.k < banks.k.count && pair.q < banks.q.count;
}

bool cross_capacity_valid(TileCrossList list) {
    return list.offsets.count <= size_t(UINT32_MAX) + 1 && list.pairs.count <= UINT32_MAX;
}

CELLERATOR_HOST_DEVICE bool valid_cross_ends(TileCrossList list, uint32_t groups, uint32_t pairs) {
    if (pairs > list.pairs.count || (groups == 0 && pairs != 0)) return false;
    if (list.offsets.count == 0) return groups == 0;
    return groups < list.offsets.count && list.offsets.data[0] == 0
        && list.offsets.data[groups] == pairs;
}

__global__ void publish_mix(TileMixBanks banks, TileMixList list, const TileMixCount *candidate,
                            TileMixCount *published, uint32_t *status) {
    const uint32_t n = candidate->jobs;
    bool invalid = n > list.jobs.count;
    for (size_t i = threadIdx.x; !invalid && i < n; i += blockDim.x)
        invalid = !valid_job(list.jobs.data[i], banks);

    const bool failed = __syncthreads_or(invalid);
    if (threadIdx.x == 0) {
        *published = failed ? TileMixCount{} : TileMixCount{n, 0, 0};
        *status = uint32_t(failed ? TileWorklistStatus::invalid_device_worklist : TileWorklistStatus::valid);
    }
}

__global__ void publish_cross(TileCrossBanks banks, TileCrossList list, const TileMixCount *candidate,
                              TileMixCount *published, uint32_t *status) {
    const uint32_t groups = candidate->groups, pairs = candidate->pairs;
    bool invalid = !valid_cross_ends(list, groups, pairs);
    for (size_t i = threadIdx.x; !invalid && i < groups; i += blockDim.x)
        invalid = list.offsets.data[i] > list.offsets.data[i + 1];
    for (size_t i = threadIdx.x; !invalid && i < pairs; i += blockDim.x)
        invalid = !valid_pair(list.pairs.data[i], banks);

    const bool failed = __syncthreads_or(invalid);
    if (threadIdx.x == 0) {
        *published = failed ? TileMixCount{} : TileMixCount{0, groups, pairs};
        *status = uint32_t(failed ? TileWorklistStatus::invalid_device_worklist : TileWorklistStatus::valid);
    }
}

// Layout per training prepare: input keys, in-place run prefix, then CUB scratch.
size_t sort_storage_offset(size_t n) {
    const size_t bytes = n*(sizeof(uint64_t) + sizeof(uint32_t));
    return (bytes + scratch_alignment - 1)/scratch_alignment*scratch_alignment;
}

__device__ uint32_t slot_of(TileMixJob job, TileMixRole role) {
    return role == TileMixRole::x ? job.x : role == TileMixRole::l ? job.l : job.r;
}

__device__ uint32_t slot_of(TileCrossPair pair, TileMixRole role) {
    return role == TileMixRole::k ? pair.k : pair.q;
}

template<class Item>
__global__ void make_keys(const Item *items, TileMixRole role, const TileMixCount *live,
                          uint32_t capacity, uint64_t *keys) {
    const uint32_t i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= capacity) return;
    uint32_t n = capacity;
    if (live) {
        if constexpr (__is_same(Item, TileMixJob)) n = live->jobs;
        else n = live->pairs;
    }
    keys[i] = n <= capacity && i < n ? (uint64_t(slot_of(items[i], role)) << 32) | i : no_key;
}

__device__ bool starts_run(const uint64_t *keys, uint32_t i) {
    return i == 0 || (keys[i - 1] >> 32) != (keys[i] >> 32);
}

__global__ void mark_runs(const uint64_t *keys, uint32_t n, uint32_t *prefix) {
    const uint32_t i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) prefix[i] = keys[i] != no_key && starts_run(keys, i);
}

__global__ void emit_runs(TileReverseIndex index, const uint32_t *prefix, uint32_t n) {
    const uint32_t i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i == 0 && (n == 0 || index.keys.data[0] == no_key)) {
        index.count.data[0] = 0;
        index.offsets.data[0] = 0;
        return;
    }
    if (i >= n || index.keys.data[i] == no_key) return;

    const uint32_t run = prefix[i];
    const bool start = starts_run(index.keys.data, i);
    if (start) {
        index.slots.data[run] = uint32_t(index.keys.data[i] >> 32);
        index.offsets.data[run] = i;
    }
    if (i + 1 == n || index.keys.data[i + 1] == no_key) {
        const uint32_t count = run + uint32_t(start);
        index.offsets.data[count] = i + 1;
        index.count.data[0] = count;
    }
}

template<class Item>
cudaError_t prepare_reverse(memory::const_array_view<Item> list,
    memory::const_array_view<uint32_t> offsets, size_t bank_slots,
    TileMixRole role, const TileMixCount *live, TileReverseIndex index,
    memory::array_view<unsigned char> scratch, cudaStream_t stream) {
    int device;
    cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess) return error;
    const size_t n = list.count, count = live ? 1 : 0;
    if (!device_view(list, device) || !device_view(offsets, device)
        || !valid_span(live, count)) return cudaErrorInvalidValue;
    error = validate_tile_reverse_index(index, n, bank_slots, device);
    if (error != cudaSuccess) return error;
    size_t workspace_bytes;
    error = tile_reverse_workspace_bytes(n, &workspace_bytes);
    if (error != cudaSuccess) return error;
    if (!device_prefix(scratch, workspace_bytes, device, scratch_alignment)) return cudaErrorInvalidValue;

    const size_t slots = n < bank_slots ? n : bank_slots;
    const ByteRange writes[] = {bytes(index.slots.data, slots), bytes(index.offsets.data, slots + 1),
        bytes(index.count.data, 1), bytes(index.keys.data, n), bytes(scratch.data, workspace_bytes)};
    const ByteRange reads[] = {bytes(list), bytes(offsets), bytes(live, count)};
    if (!disjoint(writes, reads)) return cudaErrorInvalidValue;

    if (n == 0) {
        emit_runs<<<1, 1, 0, stream>>>(index, nullptr, 0);
        return cudaPeekAtLastError();
    }

    auto *keys = reinterpret_cast<uint64_t *>(scratch.data);
    auto *prefix = reinterpret_cast<uint32_t *>(keys + n);
    const size_t offset = sort_storage_offset(n);
    auto *temp = scratch.data + offset;
    size_t temp_bytes = workspace_bytes - offset;
    const unsigned grid = (uint32_t(n) + threads - 1)/threads;
    make_keys<<<grid, threads, 0, stream>>>(list.data, role, live, uint32_t(n), keys);
    error = cudaPeekAtLastError();
    if (error != cudaSuccess) return error;
    error = cub::DeviceRadixSort::SortKeys(temp, temp_bytes, keys, index.keys.data,
                                         int(n), 0, 64, stream);
    if (error != cudaSuccess) return error;
    mark_runs<<<grid, threads, 0, stream>>>(index.keys.data, uint32_t(n), prefix);
    error = cudaPeekAtLastError();
    if (error != cudaSuccess) return error;
    temp_bytes = workspace_bytes - offset;
    error = cub::DeviceScan::ExclusiveSum(temp, temp_bytes, prefix, prefix, int(n), stream);
    if (error != cudaSuccess) return error;
    emit_runs<<<grid, threads, 0, stream>>>(index, prefix, uint32_t(n));
    return cudaPeekAtLastError();
}

} // namespace

cudaError_t validate_tile_mix_list(TileMixBanks banks, TileMixList list) noexcept {
    if (list.jobs.count > UINT32_MAX || !on_host(list.jobs)) return cudaErrorInvalidValue;
    for (size_t i = 0; i < list.jobs.count; ++i)
        if (!valid_job(list.jobs.data[i], banks)) return cudaErrorInvalidValue;
    return cudaSuccess;
}

cudaError_t validate_tile_cross_list(TileCrossBanks banks, TileCrossList list) noexcept {
    if (!cross_capacity_valid(list) || !on_host(list.offsets) || !on_host(list.pairs))
        return cudaErrorInvalidValue;
    const uint32_t groups = list.offsets.count ? uint32_t(list.offsets.count - 1) : 0;
    if (!valid_cross_ends(list, groups, uint32_t(list.pairs.count))) return cudaErrorInvalidValue;
    for (size_t i = 0; i < groups; ++i)
        if (list.offsets.data[i] > list.offsets.data[i + 1]) return cudaErrorInvalidValue;
    for (size_t i = 0; i < list.pairs.count; ++i)
        if (!valid_pair(list.pairs.data[i], banks)) return cudaErrorInvalidValue;
    return cudaSuccess;
}

cudaError_t publish_tile_mix_count(TileMixBanks banks, TileMixList list,
    const TileMixCount *candidate, memory::array_view<TileMixCount> published,
    memory::array_view<uint32_t> status, cudaStream_t stream) noexcept {
    int device;
    const cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess) return error;
    if (list.jobs.count > UINT32_MAX || !device_view(list.jobs, device))
        return cudaErrorInvalidValue;
    const ByteRange reads[] = {bytes(list.jobs)};
    if (!publication_valid(candidate, published, status, reads, device)) return cudaErrorInvalidValue;
    publish_mix<<<1, threads, 0, stream>>>(banks, list, candidate, published.data, status.data);
    return cudaPeekAtLastError();
}

cudaError_t publish_tile_cross_count(TileCrossBanks banks, TileCrossList list,
    const TileMixCount *candidate, memory::array_view<TileMixCount> published,
    memory::array_view<uint32_t> status, cudaStream_t stream) noexcept {
    int device;
    const cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess) return error;
    if (!cross_capacity_valid(list) || !device_view(list.offsets, device)
        || !device_view(list.pairs, device)) return cudaErrorInvalidValue;
    const ByteRange reads[] = {bytes(list.offsets), bytes(list.pairs)};
    if (!publication_valid(candidate, published, status, reads, device)) return cudaErrorInvalidValue;
    publish_cross<<<1, threads, 0, stream>>>(banks, list, candidate, published.data, status.data);
    return cudaPeekAtLastError();
}

cudaError_t tile_reverse_workspace_bytes(size_t occurrences, size_t *bytes) noexcept {
    if (!bytes) return cudaErrorInvalidValue;
    *bytes = 0;
    if (occurrences == 0) return cudaSuccess;
    if (occurrences > INT_MAX || occurrences > (SIZE_MAX - scratch_alignment + 1)
        /(sizeof(uint64_t) + sizeof(uint32_t))) return cudaErrorInvalidValue;

    size_t sort_bytes = 0, scan_bytes = 0;
    auto *keys = static_cast<uint64_t *>(nullptr);
    auto *prefix = static_cast<uint32_t *>(nullptr);
    cudaError_t error = cub::DeviceRadixSort::SortKeys(nullptr, sort_bytes, keys, keys,
                                                      int(occurrences), 0, 64);
    if (error != cudaSuccess) return error;
    error = cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, prefix, prefix, int(occurrences));
    if (error != cudaSuccess) return error;
    const size_t offset = sort_storage_offset(occurrences);
    const size_t temp = sort_bytes > scan_bytes ? sort_bytes : scan_bytes;
    if (temp > SIZE_MAX - offset) return cudaErrorInvalidValue;
    *bytes = offset + temp;
    return cudaSuccess;
}

cudaError_t validate_tile_reverse_index(TileReverseIndex index, size_t occurrences,
    size_t bank_slots, int device) noexcept {
    if (occurrences > INT_MAX || device < 0) return cudaErrorInvalidValue;
    const size_t slots = occurrences < bank_slots ? occurrences : bank_slots;
    return device_prefix(index.slots, slots, device) && device_prefix(index.offsets, slots + 1, device)
        && device_prefix(index.count, 1, device) && device_prefix(index.keys, occurrences, device)
        ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t prepare_tile_mix_reverse(TileMixBanks banks, TileMixList list,
    TileMixRole role, const TileMixCount *live, TileReverseIndex index,
    memory::array_view<unsigned char> scratch, cudaStream_t stream) noexcept {
    if (role != TileMixRole::x && role != TileMixRole::l && role != TileMixRole::r)
        return cudaErrorInvalidValue;
    const size_t slots = role == TileMixRole::x ? banks.x.count
        : role == TileMixRole::l ? banks.l.count : banks.r.count;
    return prepare_reverse(list.jobs, {}, slots, role, live, index, scratch, stream);
}

cudaError_t prepare_tile_cross_reverse(TileCrossBanks banks, TileCrossList list,
    TileMixRole role, const TileMixCount *live, TileReverseIndex index,
    memory::array_view<unsigned char> scratch, cudaStream_t stream) noexcept {
    if (role != TileMixRole::k && role != TileMixRole::q) return cudaErrorInvalidValue;
    const size_t slots = role == TileMixRole::k ? banks.k.count : banks.q.count;
    return prepare_reverse(list.pairs, list.offsets, slots, role, live, index, scratch, stream);
}

} // namespace cellerator::ops::matrix

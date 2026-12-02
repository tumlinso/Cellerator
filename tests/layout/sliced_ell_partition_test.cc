#include <Cellerator/layout/sliced_ell_partition.hh>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

using cellerator::memory::status;
using namespace cellerator::layout;
using namespace cellerator::tensor::base::device;

void check(bool condition, const char *description) {
    if (condition) return;
    std::fprintf(stderr, "SELL partition check failed: %s\n", description);
    std::abort();
}

void reordered_rows() {
    constexpr unsigned offsets[]{0, 2, 4, 7, 9}, lengths[]{3, 1, 2, 1, 2, 4, 0, 1, 0};
    constexpr unsigned permutation[]{2, 1, 0, 3, 6, 4, 5, 8, 7};
    constexpr unsigned slices = 4, rows = offsets[slices];
    SlicedEllShape shape{rows, 8192, 0, slices, 0, 0};
    unsigned widths[slices]{}, starts[slices];
    uint16_t columns[24];
    float values[24];
    for (unsigned i = 0; i < slices; ++i) {
        starts[i] = unsigned(shape.slots);
        for (unsigned r = offsets[i]; r < offsets[i+1]; ++r) {
            if (lengths[r] > widths[i]) widths[i] = lengths[r];
            shape.nnz += lengths[r];
        }
        for (unsigned r = offsets[i]; r < offsets[i+1]; ++r) {
            for (unsigned j = 0; j < widths[i]; ++j) {
                columns[shape.slots] = j < lengths[r] ? uint16_t(j/2+r) : UINT16_MAX;
                values[shape.slots++] = j == 0 ? -0.0f : float(r+j);
            }
        }
    }
    check(shape.slots == 24 && shape.nnz == 14, "derive slice width from member rows");
    const SlicedEllComputeView source{shape, offsets, widths, starts, columns, values, 2, 4, 4096, permutation};
    uint8_t legal[5]{};
    SlicedEllPartition partition;
    check(prepare_sliced_ell_partition(source, legal, 4, &partition) == status::capacity_exceeded, "short flags");
    check(prepare_sliced_ell_partition(source, legal, sizeof(legal), &partition) == status::success,
          "learn legal boundaries from permutation");
    check(legal[0] && !legal[1] && legal[2] && legal[3] && legal[4], "crossing permutation excludes first cut");
    SlicedEllShard left, right, full;
    check(size_sliced_ell_shard(partition, 0, 1, &left) == status::invalid_argument, "reject crossed prefix");
    check(size_sliced_ell_shard(partition, 1, 3, &left) == status::invalid_argument, "reject crossed suffix");
    check(size_sliced_ell_shard(partition, 0, 0, &left) == status::invalid_argument, "reject empty cut");
    check(size_sliced_ell_shard(partition, 0, 5, &left) == status::invalid_argument, "reject beyond terminal offset");
    check(size_sliced_ell_shard(partition, 0, 2, &left) == status::success &&
          size_sliced_ell_shard(partition, 2, 4, &right) == status::success &&
          size_sliced_ell_shard(partition, 0, 4, &full) == status::success, "size physical prefix, suffix and full");
    check(left.bytes == 160 && right.bytes == 160 && full.bytes == 288 &&
          left.slots == 10 && right.slots == 14 && left.first_row == 0 && right.first_row == 4,
          "aligned sizes include per-shard metadata, slots, row map and tail");
    SlicedEllComputeView decoded, relocated;
    alignas(32) unsigned char destination[224], second[224];
    check(bind_sliced_ell_shard(left, destination, sizeof(destination), &decoded) == status::invalid_state,
          "bind requires packed descriptor");
    check(pack_sliced_ell_shard(partition, left, destination+1, 200, &decoded) == status::invalid_alignment,
          "reject unaligned destination");
    check(pack_sliced_ell_shard(partition, right, destination, right.bytes-1, &decoded) == status::capacity_exceeded,
          "require full row map and tail capacity");

    SlicedEllShard *shards[]{&left, &right};
    for (auto *shard : shards) {
        std::memset(destination, 0xff, sizeof(destination));
        check(pack_sliced_ell_shard(partition, *shard, destination, sizeof(destination), &decoded) == status::success,
              "pack selected shard");
        const auto first_row = shard->first_row, first_slice = shard->first_slice;
        const auto first_slot = starts[first_slice];
        check(decoded.shape.nnz == 7 && decoded.shape.rows == shard->rows && decoded.shape.slots == shard->slots &&
              decoded.shape.slice_count == 2 && decoded.shape.slice_rows == 0 && decoded.column_base == 4096,
              "retain exact nnz, irregular slices, column base and index widths");
        for (unsigned i = 0; i < decoded.shape.slice_count; ++i)
            check(decoded.slice_row_offsets[i] == offsets[first_slice+i]-first_row &&
                  decoded.slice_slot_offsets[i] == starts[first_slice+i]-first_slot &&
                  decoded.slice_widths[i] == widths[first_slice+i], "retain prepared width and rebase slice offsets");
        check(decoded.slice_row_offsets[2] == shard->rows &&
              std::memcmp(decoded.col_idx, columns+first_slot, shard->slots*sizeof(*columns)) == 0 &&
              std::memcmp(decoded.val, values+first_slot, shard->slots*sizeof(*values)) == 0,
              "retain duplicates, explicit signed zeros and every padding slot");
        for (unsigned r = 0; r < shard->rows; ++r)
            check(decoded.physical_to_logical[r]+first_row == permutation[first_row+r], "retain physical row identity");
        for (size_t i = shard->layout.bytes()+shard->rows*sizeof(uint32_t); i < shard->bytes; ++i)
            check(destination[i] == 0, "initialized row-map tail");
        check(destination[shard->bytes] == 0xff, "adjacent bytes untouched");
        std::memcpy(second, destination, shard->bytes);
        check(bind_sliced_ell_shard(*shard, second, shard->bytes, &relocated) == status::success &&
              relocated.shape.nnz == decoded.shape.nnz &&
              relocated.physical_to_logical[0] == decoded.physical_to_logical[0] &&
              relocated.physical_to_logical != decoded.physical_to_logical,
              "relocated packet points to its own bytes");
    }

    unsigned bad_starts[]{0, 5, 10, 22};
    auto bad_source = source;
    bad_source.slice_slot_offsets = bad_starts;
    check(prepare_sliced_ell_partition(bad_source, legal, sizeof(legal), &partition) == status::invalid_argument,
          "inconsistent prepared width and slot extent");
}

void all_padding_and_empty() {
    constexpr unsigned offsets[]{0, 2, 3}, widths[]{1, 0}, starts[]{0, 2};
    constexpr uint32_t columns[]{0, UINT32_MAX};
    const cellerator::real::f16_t values[]{
        __builtin_bit_cast(cellerator::real::f16_t, uint16_t(0x8000)), {}};
    const SlicedEllComputeView source{{3, 5, 1, 2, 2, 2}, offsets, widths, starts, columns, values, 4, 2};
    uint8_t legal[3]{};
    SlicedEllPartition partition;
    SlicedEllShard left, right;
    SlicedEllComputeView decoded;
    alignas(32) unsigned char destination[128];
    check(prepare_sliced_ell_partition(source, legal, sizeof(legal), &partition) == status::success &&
          legal[0] && legal[1] && legal[2], "implicit map permits every boundary");
    check(size_sliced_ell_shard(partition, 1, 2, &right) == status::success &&
          right.bytes == 32 && right.slots == 0, "zero-width shard contains only aligned metadata");
    check(pack_sliced_ell_shard(partition, right, destination, sizeof(destination), &decoded) == status::success &&
          decoded.shape.slice_rows == 2 && decoded.shape.rows == 1 && decoded.shape.nnz == 0 &&
          !decoded.col_idx && !decoded.val && !decoded.physical_to_logical &&
          decoded.slice_row_offsets[1] == 1 && decoded.slice_widths[0] == 0, "preserve short terminal slice");
    check(size_sliced_ell_shard(partition, 0, 1, &left) == status::success &&
          left.bytes == 96 && left.slots == 2, "FP16 and uint32 extent");
    check(pack_sliced_ell_shard(partition, left, destination, sizeof(destination), &decoded) == status::success &&
          decoded.shape.nnz == 1 && decoded.value_bytes == 2 && decoded.column_bytes == 4 &&
          std::memcmp(decoded.val, values, sizeof(values)) == 0, "preserve FP16 bits and no map");

    const SlicedEllComputeView empty{{0, 5, 0, 0, 0, 0}, offsets, nullptr, nullptr, nullptr, nullptr, 4, 2};
    check(prepare_sliced_ell_partition(empty, legal, sizeof(legal), &partition) == status::success &&
          legal[0], "empty packet admits no proper cut");
    check(size_sliced_ell_shard(partition, 0, 0, &left) == status::invalid_argument, "leave empty batches intact");
}

} // namespace

int main() {
    reordered_rows();
    all_padding_and_empty();
}

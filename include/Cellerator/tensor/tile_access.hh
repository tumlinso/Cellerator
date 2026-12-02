#pragma once

#include <Cellerator/common/compiler_annotations.hh>
#include <stddef.h>
#include <stdint.h>

namespace cellerator::tensor {

inline constexpr unsigned tile_width = 16;
inline constexpr unsigned tile_elements = tile_width*tile_width;
inline constexpr unsigned tile_operand_alignment = 32;
inline constexpr uint32_t no_tile_row = UINT32_MAX;

// Relocatable descriptors index caller-owned tables. The indexed form uses
// sixteen entries at row_offset. UINT32_MAX selects first_row + lane.
struct TileOperandRows { uint32_t row_offset, first_row; };
struct TileOperandRequest { uint32_t cell, map, channel_block; };

// The indexed form borrows sixteen ordered canonical row IDs. Repeats retain
// their lane positions. A null array denotes a consecutive range that pads
// on the right at row_count. Retain the indices through all consumers.
struct TileRowMap {
    const uint32_t *rows = nullptr;
    uint32_t first_row = 0;
};

// One cell's borrowed state. Within a channel block the columns are contiguous.
// Strides count elements. Row-major input uses (channel_count, 16).
// Block-major input can use (16, row_count*16). A null observed pointer
// admits every row. Each nonzero observation byte admits its canonical row.
// Keep placement, values, and observation bytes valid through all consumers.
template<class T>
struct TileStateView {
    const T *values = nullptr;
    const uint8_t *observed = nullptr;
    uint32_t row_count = 0;
    uint32_t channel_count = 0;
    size_t row_stride = 0;
    size_t block_stride = 0;
};

namespace tile_access_detail {

template<class T>
CELLERATOR_HOST_DEVICE CELLERATOR_CUDA_FORCEINLINE bool valid_address_span(
    const T *data, size_t count) noexcept {
    const uintptr_t address = uintptr_t(data);
    return !count || (address && address%alignof(T) == 0 &&
        count <= (UINTPTR_MAX - address)/sizeof(T));
}

} // namespace tile_access_detail

CELLERATOR_HOST_DEVICE constexpr unsigned tile_block_channels(uint32_t channel_count,
                                                              unsigned block) noexcept {
    if (!channel_count || block > (channel_count - 1)/tile_width) return 0;
    const unsigned remaining = channel_count - block*tile_width;
    return remaining < tile_width ? remaining : tile_width;
}

// Storage must contain disjoint row-major or block-major ranges. The last
// channel block can stop at the last live column. Empty states need no values.
inline bool tile_state_value_count(uint32_t row_count, uint32_t channel_count, size_t row_stride,
                                   size_t block_stride, size_t *count) noexcept {
    if (!count) return false;
    if (!row_count || !channel_count) {
        *count = 0;
        return true;
    }

    const unsigned last_block = (channel_count - 1)/tile_width;
    const unsigned last_width = tile_block_channels(channel_count, last_block);
    if (last_block && block_stride < tile_width) return false;
    if (row_count > 1 && row_stride < (last_block ? tile_width : last_width))
        return false;

    size_t last_row, row_extent, block_extent, span;
    if (__builtin_mul_overflow(size_t(row_count - 1), row_stride, &last_row) ||
        __builtin_mul_overflow(size_t(last_block), block_stride, &row_extent) ||
        __builtin_add_overflow(row_extent, size_t(last_width), &row_extent) ||
        __builtin_add_overflow(last_row, row_extent, &span)) return false;
    if (row_count > 1 && last_block && row_stride < row_extent) {
        if (__builtin_add_overflow(last_row, size_t(tile_width), &block_extent) ||
            block_stride < block_extent) return false;
    }
    *count = span;
    return true;
}

template<class T>
inline bool valid_tile_state(TileStateView<T> state, size_t value_count,
                             size_t observed_count) noexcept {
    if (state.observed ? observed_count < state.row_count : observed_count != 0) return false;
    if (!tile_access_detail::valid_address_span(state.observed, observed_count)) return false;
    size_t required;
    if (!tile_state_value_count(state.row_count, state.channel_count, state.row_stride,
                                state.block_stride, &required)) return false;
    return required <= value_count && tile_access_detail::valid_address_span(state.values, value_count);
}

// Preparation for host-readable metadata. Raw indexed maps must name all
// sixteen lanes. Padding and repeats are allowed. Preparation borrows the
// original array or uses the implicit form when its order is consecutive.
inline bool validate_tile_rows(TileRowMap map, uint32_t row_count) noexcept {
    if (!map.rows) return map.first_row <= row_count;
    if (!tile_access_detail::valid_address_span(map.rows, tile_width)) return false;
    for (unsigned lane = 0; lane < tile_width; ++lane)
        if (map.rows[lane] != no_tile_row && map.rows[lane] >= row_count) return false;
    return true;
}

inline bool prepare_tile_rows(const uint32_t *rows, size_t count, uint32_t first_row,
                              uint32_t row_count, TileRowMap *out) noexcept {
    if (!out || count != (rows ? tile_width : 0)) return false;
    TileRowMap map{rows, first_row};
    if (!validate_tile_rows(map, row_count)) return false;
    if (rows && rows[0] < row_count && row_count - rows[0] >= tile_width) {
        unsigned lane = 1;
        while (lane < tile_width && rows[lane] == rows[0] + lane) ++lane;
        if (lane == tile_width) map = {nullptr, rows[0]};
    }
    *out = map;
    return true;
}

// Bind one descriptor from metadata readable in the caller's placement.
// Check the index span before offsetting row_slots. Row IDs and the implicit
// first_row can be checked once with validate_tile_maps. Failure leaves out
// unchanged. The bound map borrows the row table until its last consumer.
CELLERATOR_HOST_DEVICE CELLERATOR_CUDA_FORCEINLINE bool bind_tile_rows(
    TileOperandRows record, const uint32_t *row_slots, size_t row_slot_count,
    TileRowMap *out) noexcept {
    if (!out) return false;
    const size_t offset = record.row_offset;
    const uint32_t *rows = nullptr;
    if (record.row_offset != UINT32_MAX) {
        if (offset > row_slot_count || row_slot_count - offset < tile_width ||
            !tile_access_detail::valid_address_span(row_slots, row_slot_count)) return false;
        rows = row_slots + offset;
    }
    *out = {rows, record.first_row};
    return true;
}

// Validate the relocatable tables in host-readable storage before publishing
// them. Descriptors may share or overlap row ranges. Row IDs are canonical and
// an implicit first_row equal to row_count represents an all-padding tile.
inline bool validate_tile_maps(const TileOperandRows *maps, size_t map_count,
                               const uint32_t *row_slots, size_t row_slot_count,
                               uint32_t row_count) noexcept {
    if (!tile_access_detail::valid_address_span(maps, map_count) ||
        !tile_access_detail::valid_address_span(row_slots, row_slot_count)) return false;
    for (size_t i = 0; i < map_count; ++i) {
        TileRowMap map;
        if (!bind_tile_rows(maps[i], row_slots, row_slot_count, &map) ||
            !validate_tile_rows(map, row_count)) return false;
    }
    return true;
}

template<bool Indexed = false>
CELLERATOR_HOST_DEVICE CELLERATOR_CUDA_FORCEINLINE uint32_t tile_row_slot(
    TileRowMap map, unsigned lane, uint32_t row_count) noexcept {
    if (lane >= tile_width) return no_tile_row;
    if (Indexed || map.rows) {
        const uint32_t row = map.rows[lane];
        return row < row_count ? row : no_tile_row;
    }
    if (map.first_row >= row_count || lane >= row_count - map.first_row) return no_tile_row;
    return map.first_row + lane;
}

// This also gives the canonical destination for an operand's input adjoint.
// Sum repeated lane contributions at that destination. Padding and unobserved
// lanes have no destination, and tail columns have no adjoint.
template<class T, bool Indexed = false>
CELLERATOR_HOST_DEVICE CELLERATOR_CUDA_FORCEINLINE uint32_t tile_live_row(
    TileStateView<T> state, TileRowMap map, unsigned lane) noexcept {
    const uint32_t row = tile_row_slot<Indexed>(map, lane, state.row_count);
    if (row != no_tile_row && state.observed && !state.observed[row]) return no_tile_row;
    return row;
}

template<class T>
CELLERATOR_HOST_DEVICE CELLERATOR_CUDA_FORCEINLINE T tile_read_block(
    TileStateView<T> state, TileRowMap map, unsigned block, unsigned lane,
    unsigned column) noexcept {
    if (column >= tile_block_channels(state.channel_count, block)) return T{};
    const uint32_t row = tile_live_row(state, map, lane);
    if (row == no_tile_row) return T{};
    return state.values[row*state.row_stride + block*state.block_stride + column];
}

template<class T>
CELLERATOR_HOST_DEVICE CELLERATOR_CUDA_FORCEINLINE T tile_read(
    TileStateView<T> state, TileRowMap map, unsigned lane, unsigned channel) noexcept {
    return tile_read_block(state, map, channel/tile_width, lane, channel%tile_width);
}

// Borrow a complete, aligned row-major operand from a validated state. A map
// with an observation array always uses masked reads even when every row is
// observed. The caller retains the state through the operand's last use.
template<class T>
CELLERATOR_HOST_DEVICE CELLERATOR_CUDA_FORCEINLINE const T *tile_direct_operand(
    TileStateView<T> state, TileRowMap map, unsigned block) noexcept {
    if (map.rows || state.observed || state.row_stride != tile_width ||
        map.first_row > state.row_count || state.row_count - map.first_row < tile_width ||
        tile_block_channels(state.channel_count, block) != tile_width) return nullptr;
    const T *data = state.values + map.first_row*state.row_stride + block*state.block_stride;
    return uintptr_t(data)%tile_operand_alignment ? nullptr : data;
}

// Materialize one 16x16 operand from a validated state into disjoint caller
// storage. first and step select flat elements for a thread, with step in
// [1, tile_elements]. Cooperative callers synchronize before consuming dst.
// The Indexed specialization requires a non-null ordered row array.
template<class T, bool Indexed = false>
CELLERATOR_HOST_DEVICE CELLERATOR_CUDA_FORCEINLINE void tile_load_operand(
    TileStateView<T> state, TileRowMap map, unsigned block, T *dst,
    unsigned first = 0, unsigned step = 1) noexcept {
    const unsigned width = tile_block_channels(state.channel_count, block);
    for (unsigned i = first; i < tile_elements; i += step) {
        const unsigned column = i%tile_width;
        const uint32_t row = column < width ? tile_live_row<T, Indexed>(state, map, i/tile_width) : no_tile_row;
        dst[i] = row == no_tile_row ? T{}
            : state.values[row*state.row_stride + block*state.block_stride + column];
    }
}

} // namespace cellerator::tensor

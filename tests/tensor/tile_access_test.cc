#include <Cellerator/tensor/tile_access.hh>
#include <stdio.h>
#include <stdlib.h>

namespace tensor = cellerator::tensor;

static void check(bool passed, unsigned line) {
    if (passed) return;
    fprintf(stderr, "tile access check failed at line %u\n", line);
    abort();
}
#define CHECK(condition) check((condition), __LINE__)

static void check_direct() {
    constexpr unsigned width = tensor::tile_width;
    constexpr unsigned rows = 17;
    constexpr unsigned channels = 34;
    constexpr size_t block_stride = rows*width;
    alignas(32) uint16_t blocked[3*block_stride + 1]{};
    uint16_t contiguous[rows*channels]{};
    for (unsigned row = 0; row < rows; ++row) {
        for (unsigned channel = 0; channel < channels; ++channel) {
            const uint16_t value = uint16_t(row*100 + channel);
            blocked[(channel/width)*block_stride + row*width + channel%width] = value;
            contiguous[row*channels + channel] = value;
        }
    }

    tensor::TileStateView<uint16_t> state{
        blocked, nullptr, rows, channels, width, block_stride};
    const tensor::TileStateView<uint16_t> row_major{
        contiguous, nullptr, rows, channels, channels, width};
    const size_t blocked_span = 2*block_stride + (rows - 1)*width + 2;
    size_t required = 1;
    CHECK(tensor::tile_state_value_count(rows, channels, width, block_stride, &required));
    CHECK(required == blocked_span);
    CHECK(tensor::tile_state_value_count(rows, 0, 0, 0, &required) && required == 0);
    CHECK(tensor::valid_tile_state(state, blocked_span, 0));
    CHECK(!tensor::valid_tile_state(state, blocked_span - 1, 0));
    CHECK(tensor::valid_tile_state(row_major, rows*channels, 0));

    uint32_t positions[width];
    for (unsigned lane = 0; lane < width; ++lane) positions[lane] = lane + 1;
    tensor::TileRowMap view;
    CHECK(tensor::prepare_tile_rows(positions, width, 0, rows, &view));
    CHECK(view.rows == nullptr && view.first_row == 1);
    CHECK(!tensor::prepare_tile_rows(positions, width - 1, 0, rows, &view));
    CHECK(view.rows == nullptr && view.first_row == 1);

    for (unsigned block = 0; block < 4; ++block) {
        uint16_t gathered[tensor::tile_elements];
        uint16_t reordered[tensor::tile_elements];
        const uint16_t *direct = tensor::tile_direct_operand(state, view, block);
        CHECK(direct == (block < 2 ? blocked + block*block_stride + width : nullptr));
        CHECK(tensor::tile_direct_operand(row_major, view, block) == nullptr);
        tensor::tile_load_operand(state, view, block, gathered);
        for (unsigned worker = 0; worker < 32; ++worker)
            tensor::tile_load_operand(row_major, {positions, 0}, block, reordered, worker, 32);
        for (unsigned i = 0; i < tensor::tile_elements; ++i) {
            const unsigned channel = block*width + i%width;
            const uint16_t expected = channel < channels ? uint16_t((1 + i/width)*100 + channel) : 0;
            CHECK(gathered[i] == expected && reordered[i] == expected);
            if (direct) CHECK(direct[i] == expected);
        }
    }

    state.values = blocked + 1;
    CHECK(tensor::valid_tile_state(state, blocked_span, 0));
    CHECK(tensor::tile_direct_operand(state, view, 0) == nullptr);
    state.values = blocked;
    state.row_stride = 15;
    CHECK(!tensor::valid_tile_state(state, blocked_span, 0));
    state.row_stride = width;
    state.block_stride = block_stride - 1;
    CHECK(!tensor::valid_tile_state(state, blocked_span, 0));
    state.row_stride = SIZE_MAX;
    CHECK(!tensor::valid_tile_state(state, blocked_span, 0));
}

static void check_overlap() {
    constexpr uint32_t pad = tensor::no_tile_row;
    float values[4*18]{};
    values[0] = 5;
    values[18] = 2;
    values[3*18] = -7;
    constexpr uint8_t observed[]{1, 1, 1, 0};
    const tensor::TileStateView<float> state{values, observed, 4, 18, 18, 16};
    CHECK(tensor::valid_tile_state(state, 4*18, 4));
    CHECK(!tensor::valid_tile_state(state, 4*18, 3));

    const uint32_t rows_a[16]{1, 0, 1, 3, 2, pad, pad, pad, pad, pad, pad, pad, pad, pad, pad, pad};
    const uint32_t rows_b[16]{2, 1, 4, pad, pad, pad, pad, pad, pad, pad, pad, pad, pad, pad, pad, pad};
    tensor::TileRowMap a;
    CHECK(tensor::prepare_tile_rows(rows_a, 16, 0, 4, &a));
    CHECK(a.rows == rows_a);
    CHECK(!tensor::validate_tile_rows({rows_b, 0}, 4));
    CHECK(tensor::tile_row_slot({rows_b, 0}, 2, 4) == pad);
    CHECK(tensor::tile_row_slot({nullptr, 2}, 1, 4) == 3);
    CHECK(tensor::tile_row_slot({nullptr, 2}, 2, 4) == pad);
    CHECK(tensor::tile_row_slot({nullptr, UINT32_MAX}, 1, 4) == pad);
    CHECK(tensor::tile_read(state, a, 0, 0) == 2);
    CHECK(tensor::tile_read(state, a, 1, 0) == 5);
    CHECK(tensor::tile_read(state, a, 3, 0) == 0);
    CHECK(tensor::tile_live_row(state, a, 3) == pad);
    CHECK(tensor::tile_read(state, a, 4, 0) == 0);
    CHECK(tensor::tile_live_row(state, a, 4) == 2);
    CHECK(tensor::tile_read(state, a, 0, UINT32_MAX) == 0);

    float adjoint[4]{};
    float left = 0;
    const float weights_a[]{3, 7, 11, 99, 13, 99};
    const float weights_b[]{17, 19, 99};
    const tensor::TileRowMap maps[]{a, {rows_b, 0}};
    const unsigned counts[]{6, 3};
    const float *weights[]{weights_a, weights_b};
    for (unsigned map = 0; map < 2; ++map) {
        for (unsigned lane = 0; lane < counts[map]; ++lane) {
            const uint32_t row = tensor::tile_live_row(state, maps[map], lane);
            const float coefficient = weights[map][lane];
            left += tensor::tile_read(state, maps[map], lane, 0)*coefficient;
            if (row != pad) adjoint[row] += coefficient;
        }
    }
    CHECK(adjoint[0] == 7 && adjoint[1] == 33 && adjoint[2] == 30 && adjoint[3] == 0);
    float right = 0;
    for (unsigned row = 0; row < 4; ++row) right += values[row*18]*adjoint[row];
    CHECK(left == 101 && left == right);
}

static void check_relocatable_maps() {
    constexpr unsigned width = tensor::tile_width;
    uint32_t rows[width + 1];
    for (uint32_t &row : rows) row = tensor::no_tile_row;
    rows[0] = 2;
    rows[1] = 2;
    rows[width] = 1;
    constexpr tensor::TileOperandRows records[]{{0, 0}, {1, 0}, {0, 0}, {UINT32_MAX, 3}};
    CHECK(tensor::validate_tile_maps(records, 4, rows, width + 1, 3));
    CHECK(!tensor::validate_tile_maps(records, 4, rows, width, 3));
    CHECK(!tensor::validate_tile_maps(records, 4, rows, SIZE_MAX, 3));
    CHECK(!tensor::validate_tile_maps(records, SIZE_MAX, rows, width + 1, 3));
    CHECK(!tensor::validate_tile_maps(nullptr, 1, rows, width + 1, 3));
    CHECK(!tensor::validate_tile_maps(nullptr, 0, nullptr, 1, 3));
    CHECK(tensor::validate_tile_maps(nullptr, 0, nullptr, 0, 0));
    CHECK(tensor::validate_tile_maps(records + 3, 1, nullptr, 0, 3));
    CHECK(!tensor::validate_tile_maps(records + 3, 1, nullptr, 0, 2));
    rows[width] = 3;
    CHECK(!tensor::validate_tile_maps(records, 4, rows, width + 1, 3));
    CHECK(tensor::validate_tile_maps(records, 1, rows, width + 1, 3));

    tensor::TileRowMap bound;
    CHECK(tensor::bind_tile_rows(records[1], rows, width + 1, &bound));
    CHECK(bound.rows == rows + 1 && tensor::tile_row_slot(bound, 0, 3) == 2);
    CHECK(!tensor::bind_tile_rows(records[1], rows, width, &bound));
    CHECK(!tensor::bind_tile_rows(records[1], rows, SIZE_MAX, &bound));
    CHECK(!tensor::bind_tile_rows({UINT32_MAX - 1, 0}, rows, width + 1, &bound));
    CHECK(!tensor::bind_tile_rows(records[1], nullptr, width + 1, &bound));
    CHECK(!tensor::bind_tile_rows(records[1], rows, width + 1, nullptr));
    CHECK(bound.rows == rows + 1);
    CHECK(tensor::bind_tile_rows(records[3], nullptr, 0, &bound));
    CHECK(!bound.rows && tensor::tile_row_slot(bound, 0, 3) == tensor::no_tile_row);
}

int main() {
    check_direct();
    check_overlap();
    check_relocatable_maps();
}

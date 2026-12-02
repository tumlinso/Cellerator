# Accessing feature-by-channel tiles

A cell's logical state has one row per state slot and one column per channel.
An ordered map selects up to sixteen row occurrences for an operation. Two
occurrences can read the same slot while retaining different positions and
therefore different weights. The same layout can serve a coordinate probe, a
two-sided feature/channel mix, and a grouped cross product.

## Bind a view

`tensor::TileStateView<T>` borrows the values for one cell and an optional
byte observation mask indexed by canonical row. Strides count elements. For
logical channel `c` in row `s`, the value offset is

```text
s * row_stride + (c / 16) * block_stride + c % 16
```

Ordinary row-major storage uses `row_stride = channel_count` and
`block_stride = 16`. Channel-block-major storage with padded rows uses
`row_stride = 16` and `block_stride = 16 * row_count`. Check the borrowed
extent at the boundary with `valid_tile_state`.

Use `validate_tile_maps` once for a host-readable table of relocatable map
records and an index array. A record stores either a first row or an offset
into the index array. `bind_tile_rows` resolves that offset against the
current placement. For a single host-readable map, `prepare_tile_rows`
can also recognize consecutive IDs and return a direct range. Indexed maps
contain sixteen ordered slot IDs. `no_tile_row` marks padding. Consecutive
rows can be represented by their first slot alone. A partial final block
reads zero past the logical channel extent. An unobserved row has no input
gradient. An observed row with a numerical value of zero can receive a
gradient. Gate admission is a separate model decision.

For example, the following map table selects rows 32 through 47 for its first
view. Its second view takes three occurrences from the index array. All cells
can reuse these records. The repeated slot 5 is read at lanes 0 and 2.

```cpp
using namespace cellerator::tensor;
constexpr auto pad = no_tile_row;
constexpr uint32_t slots[16] = {5, 2, 5, pad, pad, pad, pad, pad,
                                pad, pad, pad, pad, pad, pad, pad, pad};
constexpr TileOperandRows maps[] = {{UINT32_MAX, 32}, {0, 0}};
const bool valid = validate_tile_maps(maps, 2, slots, 16, 48);
```

## Choose the access the operator needs

- `tile_read` reads one lane and channel. A gate whose declared inputs are
  already available can use this path without assembling a matrix.
- `tile_direct_operand` borrows a complete aligned row-major operand when
  the prepared mapping and strides permit it. `tile_load_operand` fills
  caller storage for indexed, masked, and partial tiles. Cooperative callers
  synchronize before the consumer reads the assembled operand.
- `tile_load_operand_warp` assigns two CUDA lanes to each FP16 row. For a
  full aligned block, each lane transfers eight adjacent half values. The
  same entry handles misalignment and partial channel blocks with scalar
  reads. Both the router and the batch loader use this primitive.
- On CUDA, `enqueue_tile_operands` takes a list of cell, map, and
  channel-block indices and fills the active prefix of a supplied FP16 bank.
  A mixer job can reuse a bank slot with different left and right weights.
  A cross-product pair can name the same bank in either operand role.
  Each occurrence still participates at its declared position. A complete
  bank already in the required layout can be passed directly to either op.
- The CUDA router accepts the same records through `TileRoutePreparedRows`.
  Supply the maps and row slots alongside an input with an empty members
  view. An aligned full-width range without an observation mask can feed
  the mix directly. Routing still uses the caller's seeds, budget and gates.
- `enqueue_tile_operand_adjoint` adds FP32 operand gradients into a supplied
  canonical `[cell][slot][channel]` gradient using the same active prefix,
  mask, and maps. Fresh gradients start at zero. Atomic additions handle
  overlaps and their rounding order may vary. Primal values can be released
  after their last numerical consumer. Retain the forward indices and
  observation mask until their final backward consumer finishes.

For example, views `[B, A, B]` and `[B, C, D]` read four distinct state
slots in six positions. A derivative on B sums three contributions. If those
positions pair with different Q rows in a cross product, all three pairings
contribute to the result. Sharing input storage preserves that multiplicity.

The router owns admission and the mixer owns weights, precision handoffs, and
activation. Selecting channel blocks through this interface supplies operands.
An operation combining several blocks owns the order of its reduction and
activation.

[Native access functions](../../include/Cellerator/tensor/tile_access.hh) ·
[CUDA warp loader](../../include/Cellerator/tensor/tile_access_cuda.cuh) ·
[CUDA operand list](../../include/Cellerator/ops/matrix/tile_mix_types.cuh) ·
[CUDA operations](../../include/Cellerator/ops/matrix/tile_mix_cuda.cuh) ·
[Host checks](../../tests/tensor/tile_access_test.cc)

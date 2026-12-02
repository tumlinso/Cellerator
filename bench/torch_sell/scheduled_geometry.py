"""Check packed byte counts for whole-slice cuts of prepared PBMC3K rows on CPU."""

import argparse
from itertools import accumulate
import json
from pathlib import Path

import h5py
import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h5ad", type=Path)
    parser.add_argument("--module-dir", type=Path, required=True)
    args = parser.parse_args()
    import cellerator.tensor as ct

    ct.__path__.insert(0, str(args.module_dir))
    torch.set_num_threads(1)
    rows, slice_rows = 1024, 16
    with h5py.File(args.h5ad, "r") as source:
        matrix = source["X"]
        row_ptr = matrix["indptr"][:rows+1]
        data = matrix["data"][row_ptr[0]:row_ptr[-1]]
        columns = matrix["indices"][row_ptr[0]:row_ptr[-1]]
        _, nfeatures = matrix.attrs["h5sparse_shape"]
    row_ptr -= row_ptr[0]
    lengths = np.diff(row_ptr)
    widths = lengths.reshape(-1, slice_rows).max(axis=1)
    offsets = tuple(accumulate((int(w)*slice_rows for w in widths), initial=0))
    packed_values = np.zeros(offsets[-1], dtype=np.float32)
    packed_columns = np.full(offsets[-1], 65535, dtype=np.uint16)
    for row in range(rows):
        slice_index, lane = divmod(row, slice_rows)
        lo, hi = row_ptr[row:row+2]
        dst = offsets[slice_index]+lane*widths[slice_index]
        packed_values[dst:dst+hi-lo] = data[lo:hi]
        packed_columns[dst:dst+hi-lo] = columns[lo:hi]

    def packet(first, last):
        nrows = (last-first)*slice_rows
        start, stop = offsets[first], offsets[last]
        return ct.prepare_sell(
            torch.arange(0, nrows+1, slice_rows, dtype=torch.int32),
            torch.tensor(widths[first:last], dtype=torch.int32),
            torch.tensor(offsets[first:last], dtype=torch.int32)-start,
            torch.from_numpy(packed_columns[start:stop]), torch.from_numpy(packed_values[start:stop]),
            size=(nrows, int(nfeatures)), nnz=int(lengths[first*slice_rows:last*slice_rows].sum()),
            row_map=torch.arange(nrows, dtype=torch.int32),
        )

    arena = 8 << 20
    slices = len(widths)
    parent = packet(0, slices)
    midpoint = slices//2
    left = packet(0, midpoint)
    right = packet(midpoint, slices)
    print(json.dumps({
        "source_fixture": args.h5ad.name, "logical_row_range": [0, rows],
        "features": int(nfeatures), "slice_rows": slice_rows, "slice_width_min": int(widths.min()),
        "slice_width_max": int(widths.max()), "actual_nnz": int(lengths.sum()), "padded_slots": offsets[-1],
        "prepared_parent_bytes": parent.bytes(), "cut_at_logical_row": midpoint*slice_rows,
        "prepared_child_bytes": [left.bytes(), right.bytes()],
        "arena_bytes": arena,
        "deferred_bytes_for_second_child": max(0, left.bytes()+right.bytes()-arena),
    }, indent=2))


if __name__ == "__main__":
    main()

"""Model local 16-bit row and slot addresses on measured embryo spool parts."""

import argparse
import json
from pathlib import Path
import struct
import zlib

import numpy as np


SHORT_MAX = 65535
SLICE_ROWS = 16
SORT_WINDOW = 256


def source_offsets(path, index):
    source = path.stat()
    data = index.read_bytes()
    header = struct.unpack_from("<22Q", data)
    if header[:3] != (0x3158444953445243, 1, len(data)):
        raise ValueError(f"unsupported RDS index {index}")
    identity = (source.st_dev, source.st_ino, source.st_size,
                *divmod(source.st_mtime_ns, 10**9), *divmod(source.st_ctime_ns, 10**9))
    if header[3:10] != identity or header[-1] != zlib.crc32(data[176:], zlib.crc32(data[:168])):
        raise ValueError(f"stale or damaged RDS index {index}")
    result = np.frombuffer(data, dtype="<i4", count=header[17]+1, offset=header[12])
    if result[0] != 0 or result[-1] != header[18] or np.any(np.diff(result) < 0):
        raise ValueError(f"invalid cell offsets in {index}")
    return result


def slice_slots(lengths):
    # Sort the whole occurrence window by length, as in plan_sliced_ell.
    ordered = np.concatenate([
        np.sort(lengths[i:i+SORT_WINDOW])[::-1] for i in range(0, len(lengths), SORT_WINDOW)
    ])
    widths = np.maximum.reduceat(ordered, np.arange(0, len(ordered), SLICE_ROWS))
    heights = np.full(len(widths), SLICE_ROWS, dtype=np.int64)
    heights[-1] = (len(ordered)-1) % SLICE_ROWS+1
    return widths*heights


def anchored_bytes(increments, group):
    """Keep local starts, derive start zero and the terminal entry from the header."""
    starts = np.concatenate(([0], np.cumsum(increments, dtype=np.int64)[:-1]))
    bases = starts[::group]
    deltas = starts-np.repeat(bases, group)[:len(starts)]
    wide_bytes = 4 if increments.sum() <= 2**32-1 else 8
    # A rare group overflow can select wide starts for the whole part.
    if deltas.max() > SHORT_MAX:
        return (len(starts)-1)*wide_bytes, False
    return (len(bases)-1)*wide_bytes+(len(starts)-len(bases))*2, True


def analyze(case, offsets):
    sell = case["mode"] == "sorted-sell"
    parts = case["prefix_parts"]
    lengths = [np.diff(offsets[p["source"]][p["first"]:p["first"]+p["count"]+1]) for p in parts]
    entries = [int(a.sum()) for a in lengths]
    assert entries == [p["entries"] for p in parts]
    slices = [slice_slots(a) for a in lengths] if sell else []
    slots = [int(a.sum()) for a in slices] if sell else entries
    assert slots == [p["packed_slots"] for p in parts]
    row_count = sum(map(len, lengths))
    pack_bytes = sum(p["file_bytes"] for p in parts)
    current_prefix = 8*(row_count+len(parts))
    mixed_prefix = sum((len(a)+1)*(2 if n <= SHORT_MAX else 4) for a, n in zip(lengths, entries))
    exact_extent = [0]*len(offsets)
    for p in parts:
        source = p["source"]
        assert p["first"] == exact_extent[source]
        exact_extent[source] += p["count"]
    # Fixed-envelope overhead is measured from the real files and checked
    # against the exact old layout, including each SELL alignment.
    align = lambda n: (n+31)//32*32
    if sell:
        expect = sum(416+align(align(align(4+12*len(s))+4*slots_in_part)+2*slots_in_part)
                     +16*len(a)+8 for a, s, slots_in_part in zip(lengths, slices, slots))
    else:
        expect = 416*len(parts)+6*sum(entries)+current_prefix
    assert expect == pack_bytes
    results = dict(mode=case["mode"], parts=len(parts), rows=row_count, stored_entries=sum(entries),
                   padded_slots=sum(slots), file_bytes=pack_bytes, max_part_rows=max(map(len, lengths)),
                   max_part_entries=max(entries), max_part_slots=max(slots), full_rows=[len(a)-1 for a in offsets],
                   full_entries=[int(a[-1]) for a in offsets],
                   max_source_row_entries=max(int(np.diff(a).max()) for a in offsets),
                   short_entries_parts=sum(n <= SHORT_MAX for n in entries),
                   short_slots_parts=sum(n <= SHORT_MAX for n in slots),
                   prefix_current_bytes=current_prefix, prefix_mixed_bytes=mixed_prefix)
    results["anchored_row_prefix"] = {}
    for group in (8, 16, 32, 64):
        sizes = [anchored_bytes(a, group) for a in lengths]
        # Test every possible origin throughout each assay, including ones
        # beyond the measured prefix. The last interior row is group-1 away.
        upper_deltas = []
        for source in offsets:
            span = min(group-1, len(source)-1)
            upper_deltas.append(int((source[span:]-source[:-span]).max()) if span else 0)
        results["anchored_row_prefix"][group] = dict(bytes=sum(n for n, _ in sizes),
                                                     wide_parts=sum(not fits for _, fits in sizes),
                                                     full_source_max_deltas=upper_deltas)
    if sell:
        # A window-relative permutation has all positions 0 .. window-1
        # available. Both the forward and the inverse maps stay in that window.
        local_map_bytes = 0
        for part in parts:
            maximum_position = min(SORT_WINDOW, part["count"])-1
            width = 1 if maximum_position <= 255 else 2 if maximum_position <= SHORT_MAX else 4
            local_map_bytes += 2*width*part["count"]
        results["row_maps"] = dict(current=8*row_count, short=4*row_count,
                                   window_relative=local_map_bytes)
        results["slice_row_starts"] = dict(current=4*(sum(map(len, slices))+len(slices)), implicit=0)
        results["slot_starts"] = dict(current=4*sum(map(len, slices)),
                                     mixed=sum(len(a)*(2 if n <= SHORT_MAX else 4)
                                               for a, n in zip(slices, slots)))
        results["anchored_slot_starts"] = {}
        for group in (2, 4, 8):
            sizes = [anchored_bytes(a, group) for a in slices]
            results["anchored_slot_starts"][group] = dict(bytes=sum(n for n, _ in sizes),
                                                        wide_parts=sum(not fits for _, fits in sizes))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="embryo.py --part-inventory output, old wheel")
    parser.add_argument("exon_index", type=Path)
    parser.add_argument("intron_index", type=Path)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text())
    offsets = [source_offsets(Path(p), i)
               for p, i in zip(baseline["paths"], (args.exon_index, args.intron_index))]
    result = [analyze(case, offsets) for case in baseline["cases"]
              if case["mode"] in ("csr", "sorted-sell") and case["prefix_parts"]]
    if not result:
        raise ValueError("baseline contains no CSR or sorted Sliced-ELL inventory")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Extract independent sparse and axis references from an embryo dgCMatrix with R."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


EXTRACT = """
args <- commandArgs(trailingOnly = TRUE)
suppressPackageStartupMessages(library(Matrix))
m <- readRDS(args[1])
stopifnot(inherits(m, "dgCMatrix"), isTRUE(validObject(m)))
cells <- min(as.double(args[3]), ncol(m))
out <- function(name) file.path(args[2], name)
writeLines(as.character(c(nrow(m), ncol(m), length(m@x), cells)), out("shape"))
for (axis in c("features", "cells")) {
    keys <- if (axis == "features") rownames(m) else colnames(m)
    stopifnot(length(keys) == if (axis == "features") nrow(m) else ncol(m),
              !anyNA(keys), !any(grepl("[\\r\\n]", keys)))
    writeLines(enc2utf8(keys), out(axis), useBytes = TRUE)
    writeLines(as.character(anyDuplicated(keys)), out(paste0(axis, ".duplicate")))
}
writeBin(m@p[seq_len(cells + 1)], out("offsets"), size = 4, endian = "little")
entries <- as.double(m@p[cells + 1])
indices <- file(out("indices"), "wb")
values <- file(out("values"), "wb")
if (entries > 0) {
    for (start in seq(1, entries, by = 1048576)) {
        segment <- seq(start, min(start + 1048575, entries))
        writeBin(m@i[segment], indices, size = 4, endian = "little")
        writeBin(m@x[segment], values, size = 8, endian = "little")
    }
}
close(indices)
close(values)
"""


def digest(array, dtype):
    return hashlib.sha256(np.asarray(array, dtype=dtype).tobytes()).hexdigest()


def reference(path, limit, batch):
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        subprocess.run(["Rscript", "--vanilla", "-e", EXTRACT, str(path), directory, str(limit)], check=True)
        features, cells, entries, selected = map(int, (temp / "shape").read_text().split())
        axes = {}
        for axis in ("features", "cells"):
            axes[axis] = dict(sha256=hashlib.sha256((temp / axis).read_bytes()).hexdigest(),
                              unique=int((temp / (axis + ".duplicate")).read_text()) == 0)
        offsets = np.fromfile(temp / "offsets", dtype="<i4")
        windows = []
        with (temp / "indices").open("rb") as fi, (temp / "values").open("rb") as fv:
            for first in range(0, selected, batch):
                count = min(batch, selected - first)
                ptr = offsets[first:first + count + 1]
                nnz = int(ptr[-1] - ptr[0])
                indices = np.fromfile(fi, dtype="<i4", count=nnz)
                values = np.fromfile(fv, dtype="<f8", count=nnz)
                if len(indices) != nnz or len(values) != nnz:
                    raise ValueError(f"short R reference at {first}")
                windows.append(dict(first=first, count=count, entries=nnz, values=digest(values, "<f2"),
                                    indices=digest(indices, "<u4"), offsets=digest(ptr - ptr[0], "<u8")))
        return dict(path=str(path), features=features, cells=cells, entries=entries,
                    selected_cells=selected, selected_entries=int(offsets[-1]), axes=axes, windows=windows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--limit", type=int, default=2147483646)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch < 1 or args.limit < 1:
        parser.error("--batch and --limit must be positive")
    args.output.write_text(json.dumps([reference(p, args.limit, args.batch) for p in args.paths]) + "\n")

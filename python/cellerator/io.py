"""Backed matrices for native Cellerator operations."""

import os

from . import _io as _extension
from ._io import Matrix, _open_matrix

__all__ = ["Dataset", "Matrix", "autoload", "open_collection", "open_matrix", "read_part"]
if hasattr(_extension, "Snapshot"):
    ReadBatch = _extension.ReadBatch
    Snapshot = _extension.Snapshot
    __all__ += ["ReadBatch", "Snapshot"]


def open_matrix(path, *, index_path=None, array=None) -> Matrix:
    """Keep a native matrix selection open for repeated operations.

    Supply the existing sidecar path for indexed RDS. For builds with the
    AnnData provider, `array` selects a layer and defaults to `X`.
    """
    return _open_matrix(
        os.fsencode(path),
        None if index_path is None else os.fsencode(index_path),
        None if array is None else array.encode("utf-8"),
    )


def _milliseconds(timeout):
    import math

    if not math.isfinite(timeout) or timeout < 0:
        raise ValueError("timeout must be a finite nonnegative number of seconds")
    return math.ceil(1000 * timeout)


def _input_spec(item):
    if not isinstance(item, dict):
        item = {"path": item}
    unknown = item.keys() - {"path", "array", "index_path", "capture", "grouped_axis", "format"}
    if unknown:
        raise ValueError(f"unknown source options: {', '.join(sorted(unknown))}")
    grouped_axis = item.get("grouped_axis", "auto")
    if grouped_axis not in ("auto", "row", "column"):
        raise ValueError("grouped_axis must be 'auto', 'row', or 'column'")
    format = item.get("format", "auto")
    if format not in ("auto", "anndata", "rds", "matrix_market", "native"):
        raise ValueError("unrecognized input format")
    return (
        os.fsencode(item["path"]),
        None if item.get("array") is None else item["array"].encode("utf-8"),
        None if item.get("index_path") is None else os.fsencode(item["index_path"]),
        None if item.get("capture") is None else item["capture"].encode("utf-8"),
        getattr(_extension._Axis, grouped_axis),
        getattr(_extension._Format, format),
    )


def _axis(axis):
    if axis not in ("row", "column"):
        raise ValueError("axis must be 'row' or 'column'")
    return getattr(_extension._Axis, axis)


class Dataset:
    """An owning session with bounded native workers and reusable published parts."""

    def __init__(self, session, paths, collection=None):
        self._session = session
        self._paths = paths
        self._collection = collection
        self._cursor = 0

    def status(self):
        """Return a progress snapshot, with coverage and errors for each input."""
        result = self._session.status()
        result["inputs"] = [self.source_info(i) for i in range(len(self._paths))]
        return result

    def source_info(self, source, *, snapshot=None):
        """Describe one source by its position in the input list."""
        info = self._session.source_info(source, snapshot)
        info["path"] = self._paths[source]
        if self._collection is not None:
            revision, selections = self._collection
            info["manifest_revision"] = revision
            info["selection"], info["canonical_selection"] = selections[source]
        return info

    def snapshot(self):
        """Pin the current revision for subsequent reads."""
        return self._session.snapshot()

    def read(self, source, first, count, *, source_precision=True, require_source_verified=False,
             timeout=0, snapshot=None):
        """Read a cell range, returning owned NumPy arrays and its validation state.

        ``shape`` and ``layout`` describe the returned arrays. For sparse data,
        ``indices`` and ``offsets`` use the returned CSR or CSC orientation.
        Set ``source_precision=False`` to read FP16 rows from committed parts
        as soon as the cache covers the requested range.
        ``BlockingIOError`` means the requested range is not currently ready.
        """
        return self._session.read(source, first, count, source_precision, require_source_verified,
                                  _milliseconds(timeout), snapshot)

    def read_next(self, source, max_cells, *, max_entries, timeout=0):
        """Consume whole cells from a forward-only source at stored precision.

        Supply a bound for the number of stored entries. A successful batch
        reports its actual cell range. The end of the source returns ``None``.
        """
        return self._session.read_next(source, max_cells, max_entries, _milliseconds(timeout))

    def read_cells(self, runs, *, feature_source=0, require_verified=False, snapshot=None):
        """Read (source, first, count) runs as FP16 CSR in a common feature order."""
        return self._session.read_cells(runs, feature_source, require_verified, snapshot)

    def axis(self, source, axis, first, count, *, snapshot=None):
        """Read the available fields of a physical row or column axis as text."""
        return self._session.read_axis(source, _axis(axis), first, count, snapshot)

    def annotation_names(self, source, axis, *, snapshot=None):
        """List available annotation columns for a physical row or column axis."""
        return self._session.annotation_names(source, _axis(axis), snapshot)

    def read_annotation(self, source, axis, name, first, count, *, snapshot=None):
        """Read a named annotation column and its missing-value information."""
        return self._session.read_annotation(source, _axis(axis), name.encode("utf-8"), first, count, snapshot)

    def alignment(self, left, right, *, require_corroborated=False, rows=False,
                  axis="cells", snapshot=None):
        """Describe pairing evidence, optionally returning right rows for left cells.

        An unmatched observation is represented by -1 in ``right_rows``.
        """
        if axis not in ("cells", "features"):
            raise ValueError("axis must be 'cells' or 'features'")
        result = self._session.alignment(left, right, require_corroborated, rows, axis == "features", snapshot)
        if result["right_rows"] is not None:
            result["right_rows"] = result["right_rows"].view("int64")
        return result

    def read_paired(self, left, right, first, count, *, require_corroborated=False,
                    source_precision=True, require_source_verified=False, timeout=0, snapshot=None):
        """Deliver a left batch and the matching right runs in left-cell order.

        Unmatched rows are represented in ``right_rows`` and omitted from
        ``right_runs``. Each run is a pair of its left batch offset and a batch
        from the right source. The alignment reports dataset-wide evidence and
        maps only the requested left range.
        """
        if first < 0 or count < 0:
            raise ValueError("paired read bounds must be nonnegative")
        snapshot = self.snapshot() if snapshot is None else snapshot
        mapping = self._session.alignment_range(left, right, require_corroborated, first, count, snapshot)
        if mapping["pairing"] == "pending":
            raise BlockingIOError("barcode pairing is pending")
        if mapping["pairing"] not in ("ordered", "permuted", "partial"):
            raise ValueError(f"sources do not have a usable pairing: {mapping['pairing']}")
        if first + count > mapping["left_cells"]:
            raise ValueError("paired read exceeds the left cell axis")
        if require_corroborated and not mapping["corroborated"]:
            raise ValueError("paired read requires a corroborated capture")
        options = dict(source_precision=source_precision, require_source_verified=require_source_verified,
                       timeout=timeout, snapshot=snapshot)
        left_batch = self.read(left, first, count, **options)
        right_rows = mapping["right_rows"].view("int64")
        mapping["right_rows"] = right_rows
        right_runs = []
        i = 0
        while i < count:
            row = int(right_rows[i])
            if row < 0:
                i += 1
                continue
            end = i + 1
            while end < count and int(right_rows[end]) == row + end - i:
                end += 1
            right_runs.append((i, self.read(right, row, end - i, **options)))
            i = end
        return dict(left=left_batch, right_runs=tuple(right_runs), right_rows=right_rows, alignment=mapping)

    def next_part(self, *, after=None, timeout=0):
        """Follow immutable parts. An explicit sequence makes the cursor independent."""
        part = self._session.next_part(self._cursor if after is None else after, _milliseconds(timeout))
        if part is not None and after is None:
            self._cursor = max(self._cursor, part["sequence"])
        return part

    def observe(self, batch, elapsed_ns):
        """Report wall time through the caller's final use of an autoload batch."""
        self._session.observe(batch, elapsed_ns)

    def wait(self, timeout=None):
        """Wait for background completion or timeout, returning per-input progress."""
        import time

        deadline = None if timeout is None else time.monotonic() + _milliseconds(timeout) / 1000
        while True:
            result = self.status()
            if result["complete"] or result["cancelled"]:
                return result
            if deadline is not None and time.monotonic() >= deadline:
                return result
            time.sleep(0.01 if deadline is None else min(0.01, max(0, deadline - time.monotonic())))

    def materialize(self, destination):
        """Write a verified, independently reopenable collection to destination."""
        self._session.materialize(os.fsencode(destination))

    def cancel(self):
        """Request a cooperative stop for native work in this session."""
        self._session.cancel()

    def close(self):
        """Cancel queued work and join the native workers."""
        self._session.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def _default_cache_directory():
    root = os.environ.get("XDG_CACHE_HOME", "")
    if not os.path.isabs(root):
        root = os.path.expanduser("~/.cache")
    if not os.path.isabs(root):
        return None
    path = os.path.join(root, "cellerator", "io")
    try:
        os.makedirs(path, mode=0o700, exist_ok=True)
    except OSError:
        return None
    if os.access(path, os.W_OK | os.X_OK):
        return path
    return None


def _is_collection(path):
    return path.lower().endswith(b".csbundle") or os.path.isfile(os.path.join(path, b"collection.csbundle"))


def _collection_inputs(path, capture, workspace_bytes):
    if not hasattr(_extension, "_collection_sources"):
        raise NotImplementedError("this Cellerator build does not include collection I/O")
    revision, selections = _extension._collection_sources(path, workspace_bytes)
    paths = tuple(dict(path=path, array=f"{canonical}@{revision}", format="native", capture=capture)
                  for _, canonical in selections)
    return (revision, selections), paths


def open_collection(path, *, workers=4, workspace_bytes=512 << 20):
    """Reopen every selection in a CellShard manifest or materialized directory.

    Reads use the published parts in place. Use `source_info` to see the
    original and canonical selection keys.
    """
    collection, paths = _collection_inputs(os.fsencode(path), None, workspace_bytes)
    return _start_autoload(tuple(_input_spec(item) for item in paths), None, "auto", workers,
                           workspace_bytes, 0, False, True, collection)


def _start_autoload(inputs, directory, packing, workers, workspace_bytes, cache_bytes, tune,
                    allow_fp16_conversion, collection=None, slice_rows=16, sort_window=0,
                    adaptive_seed=False, compact_columns=True, compact_row_maps=False,
                    compact_row_offsets=False):
    if workers < 1:
        raise ValueError("workers must be at least one")
    session = _extension._AutoloadSession(inputs, workers, workspace_bytes, cache_bytes, directory,
                                          getattr(_extension._Packing, packing), tune, allow_fp16_conversion,
                                          slice_rows, sort_window, adaptive_seed, compact_columns,
                                          compact_row_maps, compact_row_offsets)
    return Dataset(session, tuple(os.fsdecode(item[0]) for item in inputs), collection)


def autoload(paths, *, cache_directory=None, packing="auto", workers=4,
             workspace_bytes=512 << 20, cache_bytes=4 << 30, tune=True,
             allow_fp16_conversion=True, slice_rows=None, sort_window=None, compact_columns=True,
             compact_row_maps=False, compact_row_offsets=False):
    """Start discovering and reading input files on native workers.

    Each input may also be a dictionary with ``path`` and optional ``array``,
    ``index_path``, ``capture``, ``grouped_axis``, and ``format`` hints. Automatic working
    parts start in FP16 CSR. The tuner can switch to Cellerator Sliced-ELL
    after measuring a faster read schedule. Set ``packing='csr'`` or
    ``packing='sliced_ell'`` to fix the format. For Sliced-ELL,
    ``slice_rows`` and ``sort_window`` set the starting geometry.
    Each new pack uses 16-bit offsets from a gene base when that span fits.
    Set ``compact_columns=False`` to store 32-bit gene indices in every pack.
    ``compact_row_maps`` and ``compact_row_offsets`` opt into narrower on-disk
    Sliced-ELL row maps and logical row offsets, respectively, where they fit.
    The dataset retains its native work across notebook cells. The default cache
    is under ``XDG_CACHE_HOME`` or ``~/.cache``. Pass ``cache_directory=False``
    to use a private temporary directory.
    """
    if not hasattr(_extension, "_AutoloadSession"):
        raise NotImplementedError("this Cellerator build does not include autoload")
    if isinstance(paths, (str, bytes, os.PathLike, dict)):
        paths = (paths,)
    if packing not in ("auto", "sliced_ell", "csr"):
        raise ValueError("packing must be 'auto', 'sliced_ell', or 'csr'")
    adaptive_seed = slice_rows is None and sort_window is None
    slice_rows = 16 if slice_rows is None else slice_rows
    sort_window = 0 if sort_window is None else sort_window
    if not 0 < slice_rows <= 0xffffffff or not 0 <= sort_window <= 0xffffffff:
        raise ValueError("slice_rows must be positive and sort_window must be nonnegative and fit uint32")
    if sort_window and sort_window < slice_rows:
        raise ValueError("sort_window must cover at least one slice")
    inputs = tuple(_input_spec(item) for item in paths)
    if len(inputs) == 1 and hasattr(_extension, "_collection_sources"):
        path, array, index, capture, axis, format = inputs[0]
        if (array is None and index is None and axis == _extension._Axis.auto and
                format in (_extension._Format.auto, _extension._Format.native) and _is_collection(path)):
            capture = None if capture is None else capture.decode("utf-8")
            collection, selections = _collection_inputs(path, capture, workspace_bytes)
            resolved = tuple(_input_spec(item) for item in selections)
            return _start_autoload(resolved, None, packing, workers, workspace_bytes, 0, False,
                                   allow_fp16_conversion, collection, slice_rows, sort_window,
                                   compact_columns=compact_columns, compact_row_maps=compact_row_maps,
                                   compact_row_offsets=compact_row_offsets)
    if cache_directory is None:
        cache_directory = _default_cache_directory()
    directory = None if cache_directory is None or cache_directory is False else os.fsencode(cache_directory)
    return _start_autoload(inputs, directory, packing, workers, workspace_bytes, cache_bytes, tune,
                           allow_fp16_conversion, slice_rows=slice_rows, sort_window=sort_window,
                           adaptive_seed=adaptive_seed, compact_columns=compact_columns,
                           compact_row_maps=compact_row_maps, compact_row_offsets=compact_row_offsets)


def read_part(path):
    """Read one published FP16 part as logical CSR without a live session."""
    if not hasattr(_extension, "_read_part"):
        raise NotImplementedError("this Cellerator build does not include CellShard I/O")
    return _extension._read_part(os.fsencode(path))

"""Preliminary preprocessing over backed Cellerator matrices."""

import operator
from typing import NamedTuple

import numpy as np

from . import _io
from .io import Matrix

__all__ = ["QcResult", "qc", "mean_variance"]


class QcResult(NamedTuple):
    """Preliminary cell and gene totals and detected counts, in source order."""

    cell_total: np.ndarray
    cell_detected: np.ndarray
    gene_total: np.ndarray
    gene_detected: np.ndarray


def _batch_size(batch_cells):
    if isinstance(batch_cells, bool):
        raise TypeError("batch_cells must be an integer")
    n = operator.index(batch_cells)
    if n <= 0:
        raise ValueError("batch_cells must be positive")
    return n


def qc(matrix: Matrix, *, batch_cells: int = 4096) -> QcResult:
    """Preliminary. Stream nonnegative counts and return cell and gene QC."""
    compute = getattr(_io, "_qc", None)
    if compute is None:
        raise RuntimeError("this Cellerator build does not include preliminary preprocessing")
    return QcResult(*compute(matrix, _batch_size(batch_cells)))


def mean_variance(matrix: Matrix, *, batch_cells: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Preliminary. Stream per-gene means and sample variances, including zeros."""
    compute = getattr(_io, "_mean_variance", None)
    if compute is None:
        raise RuntimeError("this Cellerator build does not include preliminary preprocessing")
    return compute(matrix, _batch_size(batch_cells))

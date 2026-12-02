"""Cellerator tensors and prepared in-memory batches."""

from __future__ import annotations

from importlib import import_module

from ._batches import batches

__all__ = ["SellPacket", "SellTensor", "batches", "prepare_sell", "sparse_sell_tensor"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module("._sell", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()).union(__all__))

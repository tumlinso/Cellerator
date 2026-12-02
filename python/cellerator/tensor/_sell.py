"""Eager PyTorch operations on Cellerator's prepared SELL packets."""

from __future__ import annotations

from importlib import import_module
from operator import index

import torch
from torch.utils._python_dispatch import return_and_correct_aliasing

try:
    _native = import_module("._torch_sell", __package__)
except ModuleNotFoundError as exc:
    if exc.name != f"{__package__}._torch_sell":
        raise
    raise ImportError("SELL tensors require a Cellerator build with Torch SELL support") from exc


SellPacket = _native.SellPacket
_aten = torch.ops.aten
_alias_ops = (_aten.alias.default, _aten.detach.default, _aten.t.default,
              _aten.transpose.int, _aten.permute.default)


def _dimension(dim):
    if dim < -2 or dim >= 2:
        raise IndexError(f"dimension out of range for a rank-two SELL tensor: {dim}")
    return dim % 2


class SellTensor(torch.Tensor):
    """A fixed rank-two SELL matrix with logical row order and physical slots."""

    __slots__ = ("_handle",)

    @staticmethod
    def __new__(cls, handle):
        self = torch.Tensor._make_wrapper_subclass(
            cls, handle.sizes(), dtype=handle.dtype(), device=handle.device(),
            requires_grad=False,
        )
        self._handle = handle
        return self

    def __repr__(self):
        return (f"SellTensor(size={tuple(self.shape)}, nnz={self.nnz()}, "
                f"dtype={self.dtype}, device={self.device})")

    def requires_grad_(self, requires_grad=True):
        if requires_grad:
            raise RuntimeError("SELL values are fixed and cannot require gradients")
        return super().requires_grad_(False)

    def nnz(self):
        """Number of stored entries, including explicitly stored zeros."""
        return self._handle.nnz()

    def _nnz(self):
        return self.nnz()

    def slots(self):
        """Number of physical slots, including padding."""
        return self._handle.slots()

    def packet(self):
        """Return the original prepared packet, which can be on the host for streamed tensors."""
        return self._handle.packet()

    def slice_row_offsets(self):
        return self._handle.slice_row_offsets()

    def slice_widths(self):
        return self._handle.slice_widths()

    def slice_slot_offsets(self):
        return self._handle.slice_slot_offsets()

    def column_slots(self):
        """Copy the physical column codes, including the padding sentinel."""
        return self._handle.column_slots()

    def column_base(self):
        return self._handle.column_base()

    def value_slots(self):
        """Copy the physical values, including the padding slots."""
        return self._handle.value_slots()

    def row_map(self):
        """Copy the physical-to-logical row map or return None for identity order."""
        return self._handle.row_map()

    def to_dense(self, dtype=None, *, masked_grad=None):
        """Materialize this matrix in its logical row order."""
        if self.requires_grad:
            raise RuntimeError("SELL values are fixed and cannot require gradients")
        result = self._handle.to_dense()
        return result if dtype is None else result.to(dtype=dtype)

    @classmethod
    def __torch_dispatch__(cls, op, types, args=(), kwargs=None):
        if op is _aten.mm.default:
            if len(args) == 2:
                left, right = args
            else:
                left = args[0] if args else kwargs["self"]
                right = kwargs["mat2"]
            sell_first = isinstance(left, SellTensor)
            sell, dense = (left, right) if sell_first else (right, left)
            if isinstance(dense, SellTensor):
                raise NotImplementedError("matrix multiply requires a dense operand alongside SELL")
            if sell.requires_grad:
                raise RuntimeError("SELL values are fixed and cannot require gradients")
            return sell._handle.mm_dispatch(dense, sell_first)

        kwargs = kwargs or {}
        if op in _alias_ops:
            source = args[0]
            swap = op is _aten.t.default
            if op is _aten.transpose.int:
                swap = _dimension(args[1]) != _dimension(args[2])
            elif op is _aten.permute.default:
                dims = tuple(map(_dimension, args[1]))
                if dims not in ((0, 1), (1, 0)):
                    raise ValueError(f"invalid permutation for a rank-two SELL tensor: {args[1]}")
                swap = dims == (1, 0)
            handle = source._handle.t() if swap else source._handle
            return return_and_correct_aliasing(op, args, kwargs, cls(handle))

        if op is _aten._to_copy.default:
            source = args[0]
            dtype = kwargs.get("dtype")
            if dtype is not None and dtype != source.dtype:
                raise NotImplementedError("SELL dtype conversion requires preparing new values")
            if (kwargs.get("layout") not in (None, torch.strided)
                    or kwargs.get("memory_format") not in (None, torch.preserve_format)
                    or kwargs.get("pin_memory")):
                raise NotImplementedError("SELL retains its prepared layout and pinning on transfer")
            device = kwargs.get("device") or source.device
            return cls(source._handle.to(device, kwargs.get("non_blocking", False), True))

        raise NotImplementedError(f"SELL tensors do not implement {op}")


def prepare_sell(slice_row_offsets, slice_widths, slice_slot_offsets,
                 column_slots, value_slots, *, size, nnz, row_map=None, column_base=0):
    """Validate and pack SELL components into a reusable, owned packet.

    ``row_map``, when supplied, maps each physical row to its logical position.
    ``column_base`` is added to valid compact column codes. Padding occupies
    physical slots and is excluded from ``nnz``. Components share a device.
    """
    return _native.prepare_sell(
        slice_row_offsets, slice_widths, slice_slot_offsets, column_slots, value_slots,
        tuple(map(index, size)), index(nnz), row_map, index(column_base),
    )


def sparse_sell_tensor(slice_row_offsets, slice_widths=None, slice_slot_offsets=None,
                       column_slots=None, value_slots=None, *, size=None, nnz=None,
                       row_map=None, column_base=0, device=None):
    """Construct an eager Torch SELL tensor from a packet or its components."""
    if isinstance(slice_row_offsets, SellPacket):
        if any(arg is not None for arg in (slice_widths, slice_slot_offsets, column_slots,
                                           value_slots, size, nnz, row_map)) or column_base != 0:
            raise TypeError("pass a prepared SELL packet or its individual components")
        packet = slice_row_offsets
    else:
        if any(arg is None for arg in (slice_widths, slice_slot_offsets, column_slots,
                                       value_slots, size, nnz)):
            raise TypeError("SELL components require all five arrays, size, and nnz")
        packet = prepare_sell(slice_row_offsets, slice_widths, slice_slot_offsets,
                              column_slots, value_slots, size=size, nnz=nnz,
                              row_map=row_map, column_base=column_base)
    target = torch.device(device) if device is not None else None
    return SellTensor(_native.from_packet(packet, target))

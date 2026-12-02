"""Iteration over in-memory prepared tensor packets."""

from operator import index


def batches(packets, *, device, arena_bytes=0, lookahead=None):
    """Yield tensors with asynchronous staging of prepared packets.

    By default the producer advances serially in the consuming thread with
    one successor prefetched. ``arena_bytes=0`` selects automatic device
    provisioning. Yielded tensors retain their backing after close.

    A positive ``lookahead`` schedules a finite sequence of pinned CPU
    packets in a fixed arena. Enqueue all device operations on each yielded
    occurrence, including backward, before advancing or closing the iterator.
    Advancing retires that occurrence and closing drains submitted work.
    """
    if lookahead is not None:
        import torch

        from ._sell import SellTensor, _native

        scheduled = _native._SellPlannedBatches(torch.device(device), index(arena_bytes), index(lookahead), packets)
        del packets
        try:
            while (handle := scheduled.next()) is not None:
                yield SellTensor(handle)
        finally:
            scheduled.close()
        return

    source = iter(packets)
    sentinel = object()
    current = next(source, sentinel)
    if current is sentinel:
        return

    import torch

    from ._sell import SellPacket, SellTensor, _native

    if not isinstance(current, SellPacket):
        raise TypeError("batches expects prepared tensor packets from prepare_sell")
    coordinator = _native.SellBatches(torch.device(device), index(arena_bytes))
    try:
        while current is not sentinel:
            coordinator.prefetch(current)
            result = SellTensor(coordinator.bind(current))
            try:
                successor = next(source, sentinel)
                if successor is not sentinel:
                    coordinator.prefetch(successor)
            except Exception:
                yield result
                raise
            yield result
            current = successor
    finally:
        coordinator.close()

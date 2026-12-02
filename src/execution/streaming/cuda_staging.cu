#include <Cellerator/execution/streaming/cuda_staging.cuh>

namespace cellerator::execution::streaming {

using memory::status;
using memory::cuda::Stream;

status CudaStaging::prepare(memory::StripedBuffer &arena, const Stream &copy,
                            const StageEvents (&events)[2], size_t minimum_early_bytes,
                            size_t alignment) noexcept {
    for (const auto &slot : slots_) if (slot.live) return status::invalid_state;
    if (arena.device() != copy.device()) return status::invalid_placement;
    if (!alignment || (alignment & (alignment - 1))) return status::invalid_alignment;
    if (arena.bytes() < alignment) return status::capacity_exceeded;
    if (reinterpret_cast<uintptr_t>(arena.view().data) % alignment) return status::invalid_alignment;
    for (const auto &slot : events) {
        if (!slot.ready || !slot.last_reader || bool(slot.early_begin) != bool(slot.early_end) ||
            bool(slot.deferred_begin) != bool(slot.deferred_end)) return status::invalid_argument;
    }
    const memory::cuda::Event *list[]{
        events[0].ready, events[0].last_reader, events[0].early_begin,
        events[0].early_end, events[0].deferred_begin, events[0].deferred_end,
        events[1].ready, events[1].last_reader, events[1].early_begin,
        events[1].early_end, events[1].deferred_begin, events[1].deferred_end
    };
    for (unsigned i = 0; i < sizeof(list)/sizeof(list[0]); ++i) {
        if (!list[i]) continue;
        if (!list[i]->get()) return status::invalid_argument;
        if (list[i]->device() != copy.device()) return status::invalid_placement;
        for (unsigned j = 0; j < i; ++j)
            if (list[j] && list[i]->get() == list[j]->get()) return status::invalid_argument;
    }
    queue_ = nullptr; arena_ = &arena; copy_ = &copy;
    slots_[0].events = events[0]; slots_[1].events = events[1];
    alignment_ = alignment;
    capacity_ = arena.bytes()/alignment*alignment;
    minimum_early_ = minimum_early_bytes;
    high_next_ = false; failed_ = false;
    return status::success;
}

status CudaStaging::prepare(FetchQueue &queue, memory::StripedBuffer &arena, const Stream &copy,
                            const StageEvents (&events)[2], size_t minimum_early_bytes) noexcept {
    const auto result = prepare(arena, copy, events, minimum_early_bytes);
    if (result == status::success) queue_ = &queue;
    return result;
}

CudaStaging::Slot *CudaStaging::lookup(DeviceTicket ticket) noexcept {
    if (ticket.owner != this || ticket.slot >= 2 || !ticket.generation) return nullptr;
    auto &slot = slots_[ticket.slot];
    return slot.live && slot.generation == ticket.generation ? &slot : nullptr;
}

void CudaStaging::upload(Slot &slot, size_t offset, size_t bytes, bool deferred) {
    auto *begin = deferred ? slot.events.deferred_begin : slot.events.early_begin;
    auto *end = deferred ? slot.events.deferred_end : slot.events.early_end;
    if (begin) begin->record(*copy_);
    arena_->upload_async(static_cast<const unsigned char *>(slot.packet.data)+offset,
                         bytes, *copy_, slot.device.placement.offset+offset);
    if (end) end->record(*copy_);
}

status CudaStaging::release_host(Slot &slot) noexcept {
    if (slot.host.owner) {
        const auto result = queue_->release(slot.host);
        if (result != status::success) return result;
        slot.host = {};
    }
    if (slot.packet.release) slot.packet.release(slot.packet.owner);
    slot.packet = {};
    return status::success;
}

status CudaStaging::progress() noexcept {
    if (!arena_) return status::invalid_state;
    if (failed_) return status::cuda_failure;
    try {
        for (auto &slot : slots_) {
            if (!slot.live || !slot.ready_recorded) continue;
            if (slot.packet.data && slot.events.ready->ready()) {
                const auto released = release_host(slot);
                if (released != status::success) {
                    failed_ = true;
                    return released;
                }
            }
            if (slot.released && !slot.packet.data &&
                (!slot.last_reader_recorded || slot.events.last_reader->ready()))
                slot.live = false;
        }
        for (unsigned i = 0; i < 2; ++i) {
            auto &slot = slots_[i];
            if (!slot.live || slot.ready_recorded) continue;
            const auto &previous = slots_[1-i];
            if (previous.live && previous.generation == slot.previous_generation) {
                if (!previous.released || !previous.ready_recorded) continue;
                copy_->wait(*(previous.last_reader_recorded ? previous.events.last_reader : previous.events.ready));
            }
            const auto &place = slot.device.placement;
            if (place.deferred_bytes)
                upload(slot, slot.high ? 0 : place.early_bytes, place.deferred_bytes, true);
            slot.events.ready->record(*copy_);
            slot.ready_recorded = true;
        }
    } catch (...) {
        failed_ = true;
        return status::cuda_failure;
    }
    return status::success;
}

status CudaStaging::stage(FetchTicket packet, DeviceTicket *ticket) noexcept {
    if (!ticket || !queue_ || packet.owner != queue_) return status::invalid_argument;
    const auto result = progress();
    if (result != status::success) return result;
    const auto host = queue_->poll(packet);
    if (host.state == FetchState::failed || host.state == FetchState::stale) return host.status;
    if (host.state != FetchState::ready) return status::invalid_state;
    return admit({host.batch.packet_data, host.batch.packet_layout.bytes()}, packet, &host.batch, ticket);
}

status CudaStaging::stage(PreparedHostPacket packet, DeviceTicket *ticket) noexcept {
    if (!ticket || bool(packet.owner) != bool(packet.release)) return status::invalid_argument;
    const auto result = progress();
    if (result != status::success) return result;
    return admit(packet, {}, nullptr, ticket);
}

status CudaStaging::admit(PreparedHostPacket packet, FetchTicket host,
                          const FetchedBatch *fetched, DeviceTicket *ticket) noexcept {
    if (!packet.data || !packet.bytes) return status::invalid_argument;
    if (packet.bytes % alignment_) return status::invalid_alignment;
    if (generation_ == UINT64_MAX) return status::arithmetic_overflow;
    unsigned free = 2;
    for (unsigned i = 0; i < 2; ++i) {
        const auto &slot = slots_[i];
        if (!slot.live) free = i;
        else if (host.owner && slot.host.owner == host.owner && slot.host.slot == host.slot &&
                 slot.host.generation == host.generation)
            return status::invalid_argument;
    }
    if (free == 2) return status::capacity_exceeded;
    const auto &previous = slots_[1-free];
    const bool high = previous.live ? !previous.high : high_next_;
    PacketPlacement place{};
    const auto result = place_packet(capacity_, previous.live ? previous.device.bytes.bytes : 0,
                                     packet.bytes, high, minimum_early_, &place);
    if (result != status::success) return result;
    const auto storage = arena_->view();
    memory::cuda::DeviceView bytes{static_cast<unsigned char *>(storage.data)+place.offset,
                                   packet.bytes, storage.device};
    DeviceBatch batch{};
    if (fetched) {
        static_assert(tensor::base::device::SlicedEllLayout::alignment == packet_alignment);
        const auto bound = fetched->packet_layout.bind(bytes.data, bytes.bytes, &batch.view);
        if (bound != status::success) return bound;
        batch.source = fetched->source; batch.batch = fetched->batch;
        batch.row_map = fetched->row_map;
        batch.placement = place;
    }
    auto &slot = slots_[free];
    const auto events = slot.events;
    if (fetched) batch.ready = events.ready;
    slot = {};
    slot.live = true; slot.high = high; slot.generation = ++generation_;
    slot.previous_generation = place.deferred_bytes && previous.live ? previous.generation : 0;
    slot.host = host; slot.events = events; slot.batch = batch;
    slot.packet = packet; slot.device = {bytes, events.ready, place};
    high_next_ = !high;
    *ticket = {this, slot.generation, free};
    // After admission the stager retains the host lease even if submission
    // fails, since a prefix copy may already have been queued.
    try {
        if (place.early_bytes) upload(slot, place.early_offset, place.early_bytes, false);
    } catch (...) {
        failed_ = true;
        return status::cuda_failure;
    }
    return progress();
}

PreparedStageReport CudaStaging::poll_prepared(DeviceTicket ticket) noexcept {
    const auto result = progress();
    auto *slot = lookup(ticket);
    if (!slot || slot->released) return {};
    if (result != status::success) return {FetchState::failed, result, {}};
    if (!slot->ready_recorded) return {FetchState::pending, status::success, {}};
    slot->delivered = true;
    return {FetchState::ready, status::success, slot->device};
}

StageReport CudaStaging::poll(DeviceTicket ticket) noexcept {
    const auto *slot = lookup(ticket);
    if (!slot || !slot->batch.ready) { progress(); return {}; }
    const auto report = poll_prepared(ticket);
    return {report.state, report.status,
            report.state == FetchState::ready ? slot->batch : DeviceBatch{}};
}

status CudaStaging::wait_reader(DeviceTicket ticket, const Stream &reader) noexcept {
    if (!copy_) return status::invalid_state;
    if (failed_) return status::cuda_failure;
    if (reader.device() != copy_->device()) return status::invalid_placement;
    auto *slot = lookup(ticket);
    if (!slot || slot->released) return status::invalid_argument;
    if (!slot->ready_recorded) {
        const auto result = progress();
        if (result != status::success) return result;
        if (!slot->ready_recorded) return status::invalid_state;
    }
    try {
        if (slot->last_reader_recorded) {
            const auto stream = reader.get();
            if (!stream || stream == cudaStreamPerThread || stream != slot->reader_stream)
                reader.wait(*slot->events.last_reader);
        } else if (slot->packet.data) reader.wait(*slot->events.ready);
    } catch (...) {
        return status::cuda_failure;
    }
    slot->delivered = true;
    return status::success;
}

status CudaStaging::note_reader(DeviceTicket ticket, const Stream &reader) noexcept {
    auto *slot = lookup(ticket);
    if (!slot || slot->released) return status::invalid_argument;
    if (!slot->ready_recorded) return status::invalid_state;
    if (reader.device() != copy_->device()) return status::invalid_placement;
    try {
        slot->events.last_reader->record(reader);
        slot->last_reader_recorded = true;
        slot->reader_stream = reader.get();
    } catch (...) {
        failed_ = true;
        return status::cuda_failure;
    }
    return status::success;
}

status CudaStaging::release(DeviceTicket ticket, const Stream *last_reader) noexcept {
    auto *slot = lookup(ticket);
    if (!slot || slot->released) return status::invalid_argument;
    if (last_reader) {
        const auto result = note_reader(ticket, *last_reader);
        if (result != status::success) return result;
    }
    slot->released = true;
    return progress();
}

status CudaStaging::signal_reclaim(memory::cuda::Event &fence) noexcept {
    const auto result = progress();
    if (result != status::success) return result;
    if (!fence.get()) return status::invalid_argument;
    if (fence.device() != copy_->device()) return status::invalid_placement;
    if (can_stage()) return status::capacity_exceeded;
    try {
        for (auto &slot : slots_) {
            if (!slot.released || !slot.ready_recorded) continue;
            if (slot.last_reader_recorded) copy_->wait(*slot.events.last_reader);
            fence.record(*copy_);
            return status::success;
        }
    } catch (...) {
        failed_ = true;
        return status::cuda_failure;
    }
    return status::capacity_exceeded;
}

status CudaStaging::reclaim() noexcept {
    const auto result = progress();
    if (result != status::success) return result;
    if (!slots_[0].live || !slots_[1].live) return status::success;
    try {
        for (auto &slot : slots_) {
            if (!slot.released || !slot.ready_recorded) continue;
            (slot.last_reader_recorded ? slot.events.last_reader : slot.events.ready)->synchronize();
            return progress();
        }
    } catch (...) {
        failed_ = true;
        return status::cuda_failure;
    }
    return status::capacity_exceeded;
}

status CudaStaging::drain() noexcept {
    if (!arena_) return status::invalid_state;
    for (const auto &slot : slots_) if (slot.live && slot.delivered && !slot.released) return status::invalid_state;
    try {
        copy_->synchronize();
        for (auto &slot : slots_) {
            if (!slot.live) continue;
            if (slot.last_reader_recorded) slot.events.last_reader->synchronize();
            const auto released = release_host(slot);
            if (released != status::success) return released;
            slot.live = false;
        }
    } catch (...) {
        return status::cuda_failure;
    }
    queue_ = nullptr; arena_ = nullptr; copy_ = nullptr;
    return status::success;
}

} // namespace cellerator::execution::streaming

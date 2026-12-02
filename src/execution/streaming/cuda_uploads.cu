#include <Cellerator/execution/streaming/cuda_uploads.cuh>

namespace cellerator::execution::streaming {
namespace {

using memory::cuda::Stream;
using memory::status;
using planning::max_packet_lookahead;

bool overlap(size_t x, size_t nx, size_t y, size_t ny) noexcept {
    return x < y+ny && y < x+nx;
}

bool same_stream(cudaStream_t a, cudaStream_t b) noexcept {
    return a && a != cudaStreamPerThread && a == b;
}

void release_host(PreparedHostPacket &source) noexcept {
    if (!source.release) return;
    const auto host = source;
    source = {};
    host.release(host.owner);
}

} // namespace

status CudaUploads::prepare(memory::StripedBuffer &arena, const Stream &copy,
                            const planning::PacketUploadPlan &plan, UploadSlot *slots,
                            size_t count, size_t alignment) noexcept {
    if (arena_) return status::invalid_state;
    if (!slots || !count || !plan.spans || !plan.epoch_offsets || !plan.segments ||
        !plan.segment_count || plan.segment_count > plan.segment_capacity ||
        plan.epoch_offsets[0] || plan.epoch_offsets[count] != plan.segment_count)
        return status::invalid_argument;
    if (arena.device() != copy.device()) return status::invalid_placement;
    if (!alignment || (alignment & (alignment-1)) ||
        reinterpret_cast<uintptr_t>(arena.view().data)%alignment) return status::invalid_alignment;
    size_t handles;
    if (__builtin_mul_overflow(count, size_t(2), &handles)) return status::arithmetic_overflow;

    static_assert(sizeof(size_t) >= sizeof(uintptr_t));
    for (size_t p = 0; p < count; ++p) {
        const auto span = plan.spans[p];
        if (!span.bytes || span.offset%alignment || span.bytes%alignment) return status::invalid_alignment;
        if (span.offset > arena.bytes() || span.bytes > arena.bytes()-span.offset) return status::capacity_exceeded;
        if (!slots[p].ready || !slots[p].last_reader || !slots[p].ready->get() ||
            !slots[p].last_reader->get() || slots[p].ready->get() == slots[p].last_reader->get())
            return status::invalid_argument;
        if (slots[p].ready->device() != copy.device() || slots[p].last_reader->device() != copy.device())
            return status::invalid_placement;
        slots[p].submitted_ = reinterpret_cast<uintptr_t>(slots[p].ready->get());
        slots[p].next_reclaim_ = reinterpret_cast<uintptr_t>(slots[p].last_reader->get());
    }
    // Detect aliases even between distant epochs. A ready event can be
    // recorded before another occurrence overwrites an aliased reader event.
    // Use the slot counters as sort storage until the plan is bound.
    const auto key = [&](size_t i) noexcept -> size_t & {
        return i%2 ? slots[i/2].next_reclaim_ : slots[i/2].submitted_;
    };
    const auto sift = [&](size_t i, size_t n) noexcept {
        const size_t value = key(i);
        while (i < n/2) {
            size_t child = 2*i+1;
            if (child+1 < n && key(child) < key(child+1)) ++child;
            if (value >= key(child)) break;
            key(i) = key(child);
            i = child;
        }
        key(i) = value;
    };
    for (size_t i = handles/2; i;) sift(--i, handles);
    for (size_t n = handles; n > 1;) {
        const size_t end = --n, top = key(0);
        key(0) = key(end);
        key(end) = top;
        if (end+1 < handles && top == key(end+1)) return status::invalid_argument;
        sift(0, end);
    }
    if (key(0) == key(1)) return status::invalid_argument;
    for (size_t p = 0; p < count; ++p) {
        slots[p].submitted_ = 0;
        slots[p].next_reclaim_ = SIZE_MAX;
    }

    for (size_t e = 0; e < count; ++e) {
        const size_t begin = plan.epoch_offsets[e], end = plan.epoch_offsets[e+1];
        // The planner uses at most two endpoints per earlier reader and one
        // contiguous extent per packet. Bound the validation work per epoch.
        constexpr size_t limit = (1+max_packet_lookahead)*(1+2*max_packet_lookahead);
        if (begin > end || end > plan.segment_count || end-begin > limit) return status::invalid_argument;
        size_t previous = e;
        for (size_t i = begin; i < end; ++i) {
            const auto part = plan.segments[i];
            const size_t p = part.packet;
            if (p < previous || p >= count || p-e > max_packet_lookahead || !part.bytes)
                return status::invalid_argument;
            previous = p;
            const auto span = plan.spans[p];
            if (part.offset > span.bytes || part.bytes > span.bytes-part.offset ||
                part.bytes > span.bytes-slots[p].submitted_) return status::invalid_argument;
            for (size_t q = e; q < p; ++q) {
                const auto live = plan.spans[q];
                if (overlap(span.offset+part.offset, part.bytes, live.offset, live.bytes))
                    return status::invalid_argument;
            }
            const size_t earliest = p < max_packet_lookahead ? 0 : p-max_packet_lookahead;
            for (size_t j = plan.epoch_offsets[earliest]; j < i; ++j) {
                const auto prior = plan.segments[j];
                if (prior.packet == p && overlap(prior.offset, prior.bytes, part.offset, part.bytes))
                    return status::invalid_argument;
            }
            slots[p].submitted_ += part.bytes;
        }
        if (slots[e].submitted_ != plan.spans[e].bytes) return status::invalid_argument;
    }
    for (size_t p = 0; p < count; ++p) slots[p].submitted_ = 0;
    arena_ = &arena; copy_ = &copy; spans_ = plan.spans; epochs_ = plan.epoch_offsets;
    slots_ = slots; segments_ = plan.segments; count_ = count;
    return status::success;
}

status CudaUploads::submit_epoch(size_t epoch) noexcept {
    const size_t begin = epochs_[epoch], end = epochs_[epoch+1];
    for (size_t i = begin; i < end; ++i) {
        const auto p = segments_[i].packet;
        if (slots_[p].submitted_) continue;
        const auto &source = slots_[p].host;
        if (!source.data || source.bytes != spans_[p].bytes || bool(source.owner) != bool(source.release))
            return status::invalid_argument;
    }
    try {
        if (begin != end && last_ != copy_wait_) {
            copy_->wait(*slots_[last_].last_reader);
            copy_wait_ = last_;
        }
        for (size_t i = begin; i < end; ++i) {
            const auto [p, offset, bytes] = segments_[i];
            auto &slot = slots_[p];
            if (!slot.submitted_) {
                slot.active_ = slot.host;
                if (slot.active_.release) slot.host = {};
            }
            slot.submitted_ += bytes;
            arena_->upload_async(static_cast<const unsigned char *>(slot.active_.data)+offset,
                                 bytes, *copy_, spans_[p].offset+offset);
            if (slot.submitted_ != spans_[p].bytes) continue;
            slot.ready->record(*copy_);
            if (!slot.active_.release) continue;
            if (host_tail_ == SIZE_MAX) host_head_ = p;
            else slots_[host_tail_].next_reclaim_ = p;
            host_tail_ = p;
        }
    } catch (...) {
        failed_ = true;
        return status::cuda_failure;
    }
    return status::success;
}

status CudaUploads::submit() noexcept {
    if (!arena_ || started_) return status::invalid_state;
    if (failed_) return status::cuda_failure;
    const auto result = submit_epoch(0);
    started_ = result == status::success;
    return result;
}

status CudaUploads::progress() noexcept {
    if (!arena_) return status::invalid_state;
    if (failed_) return status::cuda_failure;
    try {
        while (host_head_ != SIZE_MAX) {
            auto &slot = slots_[host_head_];
            if (!slot.ready->ready()) break;
            host_head_ = slot.next_reclaim_;
            if (host_head_ == SIZE_MAX) host_tail_ = SIZE_MAX;
            release_host(slot.active_);
        }
    } catch (...) {
        failed_ = true;
        return status::cuda_failure;
    }
    return status::success;
}

status CudaUploads::wait_reader(size_t packet, const Stream &reader, memory::cuda::ConstDeviceView *out) noexcept {
    if (!started_ || reading_) return status::invalid_state;
    if (failed_) return status::cuda_failure;
    if (!out || packet != current_ || packet >= count_) return status::invalid_argument;
    if (reader.device() != copy_->device()) return status::invalid_placement;
    const auto &slot = slots_[packet];
    try {
        if (last_ != packet) reader.wait(*slot.ready);
        if (last_ != SIZE_MAX && !same_stream(last_stream_, reader.get())) reader.wait(*slots_[last_].last_reader);
    } catch (...) {
        failed_ = true;
        return status::cuda_failure;
    }
    const auto span = spans_[packet];
    *out = {static_cast<const unsigned char *>(arena_->view().data)+span.offset, span.bytes, arena_->device()};
    reader_ = reader.get(); reading_ = true;
    return status::success;
}

status CudaUploads::note_reader(size_t packet, const Stream &reader) noexcept {
    if (!reading_) return status::invalid_state;
    if (failed_) return status::cuda_failure;
    if (packet != current_ || reader.get() != reader_) return status::invalid_argument;
    if (reader.device() != copy_->device()) return status::invalid_placement;
    try {
        slots_[packet].last_reader->record(reader);
    } catch (...) {
        failed_ = true;
        return status::cuda_failure;
    }
    last_ = packet; last_stream_ = reader_; reading_ = false;
    return status::success;
}

status CudaUploads::retire(size_t packet) noexcept {
    if (!started_ || reading_) return status::invalid_state;
    if (failed_) return status::cuda_failure;
    if (packet != current_ || packet >= count_) return status::invalid_argument;
    auto result = progress();
    if (result != status::success) return result;
    result = packet+1 < count_ ? submit_epoch(packet+1) : status::success;
    if (result == status::success) ++current_;
    return result;
}

status CudaUploads::drain() noexcept {
    if (!arena_) return status::success;
    bool error = failed_;
    try { copy_->synchronize(); } catch (...) { error = true; }
    if (last_ != SIZE_MAX) {
        try { slots_[last_].last_reader->synchronize(); } catch (...) { error = true; }
    }
    if (reading_) {
        try { Stream::borrow(reader_, copy_->device()).synchronize(); } catch (...) { error = true; }
    }
    for (size_t p = 0; p < count_; ++p) {
        release_host(slots_[p].active_);
        slots_[p].active_ = {};
        slots_[p].submitted_ = 0;
        slots_[p].next_reclaim_ = SIZE_MAX;
    }
    arena_ = nullptr; copy_ = nullptr; spans_ = nullptr; epochs_ = nullptr; slots_ = nullptr; segments_ = nullptr;
    current_ = count_ = 0;
    last_ = copy_wait_ = host_head_ = host_tail_ = SIZE_MAX;
    reader_ = last_stream_ = nullptr;
    started_ = reading_ = failed_ = false;
    return error ? status::cuda_failure : status::success;
}

} // namespace cellerator::execution::streaming

#pragma once

#include <Cellerator/tensor/torch_sell.hh>
#include <stddef.h>

namespace cellerator::tensor {

namespace detail {
struct SellBatchState;
struct SellBatchTestAccess;
}

// Owns the lookahead window for prepared in-memory packets. A zero bound
// provisions from the first host packet. A nonzero bound caps the CUDA arena.
// A yielded tensor retains its packet and can outlive this coordinator.
class SellBatches final {
public:
    explicit SellBatches(at::Device device, size_t arena_bytes = 0);
    ~SellBatches();
    SellBatches(SellBatches &&) noexcept;
    SellBatches &operator=(SellBatches &&) noexcept;
    SellBatches(const SellBatches &) = delete;
    SellBatches &operator=(const SellBatches &) = delete;

    void prefetch(const SellPacket &packet);
    SellTensor bind(const SellPacket &packet);
    void close();

private:
    c10::intrusive_ptr<detail::SellBatchState> state_;
    friend struct detail::SellBatchTestAccess;
};

namespace detail {

// A source supplies one prepared packet per call. Producer callbacks run on
// the iterator's thread. Accepted transfers run on the native copy stream.
template<class Next>
class SellBatchRange final {
public:
    SellBatchRange(Next next, at::Device device, size_t arena_bytes)
        : next_(static_cast<Next &&>(next)), batches_(device, arena_bytes) {}

    struct Sentinel {};
    struct Iterator {
        SellBatchRange *range;

        const SellTensor &operator*() const { return range->current_; }
        Iterator &operator++() { range->advance(); return *this; }
        bool operator!=(Sentinel) const { return !range->finished_; }
    };

    Iterator begin() {
        TORCH_CHECK(!started_, "prepared tensor batches are a single-pass range");
        started_ = true;
        advance();
        return {this};
    }

    Sentinel end() const noexcept { return {}; }
    void close() {
        batches_.close();
        current_ = {};
        lookahead_ = {};
        finished_ = true;
    }

private:
    void advance() {
        if (finished_) return;
        if (lookahead_failed_) {
            close();
            TORCH_CHECK(false, "prepared tensor batch lookahead failed: ", lookahead_error_);
        }
        if (!lookahead_.defined() && (exhausted_ || !next_(lookahead_))) {
            close();
            return;
        }
        batches_.prefetch(lookahead_);
        current_ = batches_.bind(lookahead_);
        lookahead_ = {};
        try {
            exhausted_ = !next_(lookahead_);
            if (exhausted_) lookahead_ = {};
            else batches_.prefetch(lookahead_);
        } catch (const c10::Error &error) {
            remember_error(error.what_without_backtrace());
        } catch (...) {
            remember_error("packet producer threw an exception");
        }
    }

    void remember_error(const char *error) noexcept {
        size_t length = 0;
        while (length + 1 < sizeof(lookahead_error_) && error[length]) {
            lookahead_error_[length] = error[length];
            ++length;
        }
        lookahead_error_[length] = '\0';
        lookahead_failed_ = true;
    }

    Next next_;
    SellBatches batches_;
    SellPacket lookahead_;
    SellTensor current_;
    bool started_ = false, exhausted_ = false, finished_ = false;
    bool lookahead_failed_ = false;
    char lookahead_error_[256]{};
};

template<class Iterator, class Sentinel>
auto packet_source(Iterator current, Sentinel end) {
    return [current, end](SellPacket &packet) mutable {
        if (!(current != end)) return false;
        packet = *current;
        ++current;
        return true;
    };
}

} // namespace detail

// A generator fills the output and returns true for each packet, false at end.
template<class Next>
    requires requires(Next next, SellPacket &packet) { bool(next(packet)); }
auto batches(Next next, at::Device device, size_t arena_bytes = 0) {
    return detail::SellBatchRange<Next>(static_cast<Next &&>(next), device, arena_bytes);
}

template<class Sequence>
    requires requires(Sequence &packets) { packets.begin(); packets.end(); }
auto batches(Sequence &packets, at::Device device, size_t arena_bytes = 0) {
    return batches(detail::packet_source(packets.begin(), packets.end()), device, arena_bytes);
}

template<size_t Count>
auto batches(const SellPacket (&packets)[Count], at::Device device, size_t arena_bytes = 0) {
    return batches(detail::packet_source(packets, packets + Count), device, arena_bytes);
}

} // namespace cellerator::tensor

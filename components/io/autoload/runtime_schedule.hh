#pragma once

#include <Cellerator/io/autoload_tuning.hh>

namespace cellerator::io::autoload::detail {

inline constexpr unsigned runtime_lanes = 32;
inline constexpr unsigned runtime_chunks = 4;
inline constexpr uint64_t runtime_chunk_rows = 32;
inline constexpr uint64_t runtime_window_rows = runtime_chunks*runtime_chunk_rows;

struct RuntimeSample {
    size_t source = 0;
    uint64_t first = 0, cells = 0, entries = 0, elapsed = 0;
    uint8_t arm = 0;
    bool source_precision = false, part = false;
    Validation validation{};
};

struct RuntimeLane {
    size_t source = 0;
    unsigned next = 0;
    bool busy = false;
};

struct RuntimeSchedule {
    Tuner tuner{};
    TuningCandidate candidate{};
    TuningWindow window[2]{};
    RuntimeLane lanes[runtime_lanes]{};
    uint64_t availability[runtime_lanes*runtime_chunks]{};
    RuntimeSample observations[16]{};
    uint64_t pairs = 0, trials = 0, promotions = 0, rejected = 0, completion_pairs = 0;
    uint64_t started = 0, epoch = 0, next_part = 0;
    size_t next_source = 0;
    unsigned count = 0, running = 0, delivered = 0, samples = 0, wave = 0, cursor = 0;
    uint8_t arm = 0;
    double foreground_growth = 1.;
    bool scheduled = false, failed = false, interrupted = false;

    TuningSchedule schedule() const noexcept {
        return scheduled && arm ? candidate.schedule : tuner.schedule();
    }

    void start_wave(uint64_t now) noexcept {
        if (!wave) {
            if (++epoch == 0) ++epoch;
            samples = 0;
            foreground_growth = 1.;
        }
        arm = uint8_t((candidate.revision+tuner.pairs()+wave)%2);
        running = delivered = cursor = 0;
        for (unsigned i = 0; i < count; ++i) {
            lanes[i].next = 0;
            lanes[i].busy = false;
        }
        started = now;
        failed = false;
    }

    void observe(RuntimeSample a) noexcept {
        for (unsigned i = 0; i < samples; ++i) {
            auto &b = observations[i];
            if (a.source != b.source || a.first != b.first || a.cells != b.cells || a.entries != b.entries
                || a.source_precision != b.source_precision || a.part != b.part || a.validation != b.validation)
                continue;
            if (a.arm == b.arm) { b = a; return; }
            const double growth = a.arm ? double(a.elapsed)/double(b.elapsed) : double(b.elapsed)/double(a.elapsed);
            if (foreground_growth < growth) foreground_growth = growth;
            observations[i] = observations[--samples];
            ++completion_pairs;
            return;
        }
        if (samples < sizeof(observations)/sizeof(*observations)) observations[samples++] = a;
    }

    uint64_t availability_p95() noexcept {
        for (unsigned i = 1; i < delivered; ++i) {
            const uint64_t value = availability[i];
            unsigned j = i;
            while (j && value < availability[j-1]) { availability[j] = availability[j-1]; --j; }
            availability[j] = value;
        }
        return availability[(95*delivered+99)/100-1];
    }
};

} // namespace cellerator::io::autoload::detail

#pragma once

#include <stddef.h>
#include <stdint.h>
#include <memory>
#include <string>

namespace atlas_sampling {

struct ReadStats {
    uint64_t compressed_bytes = 0, decoded_bytes = 0, entries = 0;
    double seconds = 0;
};

// Benchmark-owned scratch for one numeric RDS reader. A zero checkpoint spacing
// selects the native default. An existing index is verified before use.
class RdsPanel {
public:
    RdsPanel();
    ~RdsPanel();
    RdsPanel(const RdsPanel&) = delete;
    RdsPanel& operator=(const RdsPanel&) = delete;

    bool open(const char* path, const char* index_path, uint32_t block_rows,
              uint64_t checkpoint_bytes, ReadStats& preparation);
    uint32_t cells() const;
    uint32_t features() const;
    uint64_t source_bytes() const;
    uint64_t index_bytes() const;
    bool cell_lengths(uint64_t* out, size_t count) const;
    bool verify_cell_names(const std::string* expected, size_t count, ReadStats& cost) const;

    // Blocks are unique and ascending. Panel indices are unique and retain
    // caller order. Supply count*block_rows*width doubles disjoint from inputs.
    // The last source block is zero-padded. Consume output only on success.
    bool read(const uint32_t* blocks, size_t count, const uint32_t* panel,
              size_t width, double* out, ReadStats& cost);

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace atlas_sampling

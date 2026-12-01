#pragma once

namespace cellerator::example::pbmc {

struct Fixture {
    Fixture() noexcept = default;
    ~Fixture();
    Fixture(const Fixture&) = delete;
    Fixture& operator=(const Fixture&) = delete;

    unsigned rows = 0, columns = 0, nonzeros = 0;
    unsigned *row_offsets = nullptr, *column_indices = nullptr;
    float* counts = nullptr;
    char *symbols = nullptr, *barcodes = nullptr;
    unsigned symbol_stride = 0, barcode_stride = 0;

private:
    void* storage_ = nullptr;
    friend bool load_fixture(const char*, Fixture&) noexcept;
};

// Populate an empty owner with the pinned raw PBMC3K counts in source order.
// Each axis uses fixed-stride, NUL-terminated strings. The contents remain
// valid for the owner's lifetime. An empty owner remains empty on failure.
// A null path resolves the fixture beneath CELLERATOR_DATA_ROOT or ~/data/Cellerator.
bool load_fixture(const char* path, Fixture& out) noexcept;

} // namespace cellerator::example::pbmc

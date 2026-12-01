#pragma once

#include <stdint.h>
#include <vector>

namespace atlas_sampling {

inline constexpr uint32_t bound_rows = 512;

struct PanelBounds {
    uint32_t cells = 0;
    std::vector<uint8_t> dpm_bins, rare_bits;
};

// Version 1 bounds the per-window means of normalized columns 6917 and 37.
// Dpm1 bin q means [q/256, (q+1)/256]. A zero rare bit means exact absence.
bool make_panel_bounds(const char* source, const char* exact_run_dir, const char* output);
bool load_panel_bounds(const char* source, const char* path, PanelBounds&);

} // namespace atlas_sampling

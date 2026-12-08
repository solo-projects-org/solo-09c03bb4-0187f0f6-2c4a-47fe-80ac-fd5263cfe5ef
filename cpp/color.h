// Shared NV12 -> RGB (BT.601 limited-range) pixel math.
//
// This header is the single source of truth for the color conversion and the
// source-coordinate -> chroma-coordinate mapping. Both the fused kernel
// (NV12 -> crop tensor directly) and the baseline (full-frame RGB temp then
// crop) include it, so the two native paths produce bit-identical values.
#pragma once

#include <cstdint>

namespace nv12 {

// BT.601 limited-range (studio swing) YCbCr -> RGB.
//
//   R = 1.164*(Y-16) + 1.596*(V-128)
//   G = 1.164*(Y-16) - 0.392*(U-128) - 0.813*(V-128)
//   B = 1.164*(Y-16) + 2.017*(U-128)
//
// Results are clamped to [0,255] and returned as float in that range.
// Callers divide by 255 through normalize255() so the exact same rounding is
// used by every path. NV12 stores the interleaved chroma pair as U then V.
inline void yuv_to_rgb255(std::uint8_t y, std::uint8_t u, std::uint8_t v,
                          float& r, float& g, float& b) {
    const float yf = static_cast<float>(y);
    const float uf = static_cast<float>(u) - 128.0f;
    const float vf = static_cast<float>(v) - 128.0f;
    const float y_adj = 1.164f * (yf - 16.0f);

    r = y_adj + 1.596f * vf;
    g = y_adj - 0.392f * uf - 0.813f * vf;
    b = y_adj + 2.017f * uf;

    if (r < 0.0f) {
        r = 0.0f;
    } else if (r > 255.0f) {
        r = 255.0f;
    }
    if (g < 0.0f) {
        g = 0.0f;
    } else if (g > 255.0f) {
        g = 255.0f;
    }
    if (b < 0.0f) {
        b = 0.0f;
    } else if (b > 255.0f) {
        b = 255.0f;
    }
}

// Clamped 0..255 RGB value -> normalized float32 in [0,1].
// The reciprocal is folded to a float constant by the compiler and the same
// inline operation is used by both native paths.
inline float normalize255(float rgb255) {
    return rgb255 * (1.0f / 255.0f);
}

// Map a luma source coordinate to its 4:2:0 chroma sample coordinate.
//
// NV12 is 4:2:0 with top-left co-siting: chroma sample (cx, cy) serves the
// luma block (2*cx,2*cy)..(2*cx+1,2*cy+1). The mapping is therefore floor
// division by two evaluated on the *selected source coordinate*. Crop origins
// may be odd: an odd origin simply shifts the chroma phase of the crop grid
// instead of being snapped to an even boundary.
//
// The caller guarantees s >= 0 (out-of-frame pixels are zero-filled and never
// reach this function).
inline int chroma_index(int source_coord) {
    return source_coord / 2;  // floor for non-negative coordinates
}

}  // namespace nv12

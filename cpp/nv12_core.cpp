// Implementation of the NV12 batch crop converter: fused hot path and the
// full-frame-then-crop baseline used by the native benchmark.
#include "nv12_core.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <vector>

#include "color.h"

namespace {

void set_error(char* err, std::size_t err_len, const char* fmt, ...) {
    if (err == nullptr || err_len == 0) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(err, err_len, fmt, ap);
    va_end(ap);
    err[err_len - 1] = '\0';
}

bool is_even(int v) { return (v & 1) == 0; }

// Shared validation for both paths. On failure writes err and returns false.
bool validate_batch(const nv12_frame_t* frames, int n_frames,
                    const nv12_crop_t* crops, int n_crops,
                    float* out, std::size_t out_capacity_floats,
                    char* err, std::size_t err_len) {
    if (frames == nullptr || n_frames <= 0) {
        set_error(err, err_len, "frames must be a non-empty array");
        return false;
    }
    if (crops == nullptr || n_crops <= 0) {
        set_error(err, err_len, "crops must be a non-empty array");
        return false;
    }
    if (out == nullptr) {
        set_error(err, err_len, "output tensor pointer is null");
        return false;
    }

    for (int f = 0; f < n_frames; ++f) {
        const nv12_frame_t& fr = frames[f];
        if (fr.y == nullptr || fr.uv == nullptr) {
            set_error(err, err_len, "frame %d: plane pointer is null", f);
            return false;
        }
        if (fr.width <= 0 || fr.height <= 0) {
            set_error(err, err_len, "frame %d: width/height must be positive", f);
            return false;
        }
        if (!is_even(fr.width) || !is_even(fr.height)) {
            set_error(err, err_len,
                      "frame %d: width and height must be even (got %dx%d)",
                      f, fr.width, fr.height);
            return false;
        }
        if (fr.y_stride < fr.width || fr.uv_stride < fr.width) {
            set_error(err, err_len,
                      "frame %d: strides must be >= width (y_stride=%d, "
                      "uv_stride=%d, width=%d)",
                      f, fr.y_stride, fr.uv_stride, fr.width);
            return false;
        }
        const std::size_t need_y =
            static_cast<std::size_t>(fr.height) * static_cast<std::size_t>(fr.y_stride);
        const std::size_t need_uv =
            static_cast<std::size_t>(fr.height / 2) *
            static_cast<std::size_t>(fr.uv_stride);
        if (fr.y_bytes < need_y) {
            set_error(err, err_len,
                      "frame %d: Y plane length %zu < required %zu "
                      "(height*y_stride)",
                      f, fr.y_bytes, need_y);
            return false;
        }
        if (fr.uv_bytes < need_uv) {
            set_error(err, err_len,
                      "frame %d: UV plane length %zu < required %zu "
                      "(height/2*uv_stride)",
                      f, fr.uv_bytes, need_uv);
            return false;
        }
    }

    const int crop_w = crops[0].width;
    const int crop_h = crops[0].height;
    if (crop_w <= 0 || crop_h <= 0) {
        set_error(err, err_len, "crop width/height must be positive");
        return false;
    }
    for (int k = 0; k < n_crops; ++k) {
        const nv12_crop_t& c = crops[k];
        if (c.width != crop_w || c.height != crop_h) {
            set_error(err, err_len,
                      "crop %d: all crop windows must be equal size "
                      "(first is %dx%d, this one is %dx%d)",
                      k, crop_w, crop_h, c.width, c.height);
            return false;
        }
        if (c.frame_index < 0 || c.frame_index >= n_frames) {
            set_error(err, err_len,
                      "crop %d: frame_index %d out of range [0,%d)",
                      k, c.frame_index, n_frames);
            return false;
        }
    }

    const std::size_t per_crop =
        static_cast<std::size_t>(3) * static_cast<std::size_t>(crop_h) *
        static_cast<std::size_t>(crop_w);
    const std::size_t need_out =
        per_crop * static_cast<std::size_t>(n_crops);
    if (out_capacity_floats < need_out) {
        set_error(err, err_len,
                  "output capacity %zu floats < required %zu",
                  out_capacity_floats, need_out);
        return false;
    }
    return true;
}

// Write one output pixel (RGB planar NCHW, normalized) for source coords
// (sx, sy). Returns false (and writes zeros) when the coordinate is outside
// the frame.
inline void write_crop_pixel(float* dst_r, float* dst_g, float* dst_b,
                             std::size_t plane_idx,
                             const nv12_frame_t& fr, int sx, int sy) {
    if (sx < 0 || sy < 0 || sx >= fr.width || sy >= fr.height) {
        // Out-of-frame positions are zero-filled exactly.
        dst_r[plane_idx] = 0.0f;
        dst_g[plane_idx] = 0.0f;
        dst_b[plane_idx] = 0.0f;
        return;
    }

    const std::uint8_t y =
        fr.y[static_cast<std::size_t>(sy) * fr.y_stride +
             static_cast<std::size_t>(sx)];

    const int cx = nv12::chroma_index(sx);
    const int cy = nv12::chroma_index(sy);
    const std::size_t uv_off =
        static_cast<std::size_t>(cy) * fr.uv_stride +
        static_cast<std::size_t>(cx) * 2;
    const std::uint8_t u = fr.uv[uv_off];
    const std::uint8_t v = fr.uv[uv_off + 1];

    float r, g, b;
    nv12::yuv_to_rgb255(y, u, v, r, g, b);
    dst_r[plane_idx] = nv12::normalize255(r);
    dst_g[plane_idx] = nv12::normalize255(g);
    dst_b[plane_idx] = nv12::normalize255(b);
}

}  // namespace

extern "C" int nv12_convert_fused(const nv12_frame_t* frames, int n_frames,
                                   const nv12_crop_t* crops, int n_crops,
                                   float* out,
                                   std::size_t out_capacity_floats,
                                   char* err, std::size_t err_len) {
    if (!validate_batch(frames, n_frames, crops, n_crops, out,
                        out_capacity_floats, err, err_len)) {
        return NV12_ERR_INVALID_ARG;
    }

    const int crop_w = crops[0].width;
    const int crop_h = crops[0].height;
    const std::size_t plane =
        static_cast<std::size_t>(crop_h) * crop_w;

    for (int k = 0; k < n_crops; ++k) {
        const nv12_crop_t& c = crops[k];
        const nv12_frame_t& fr = frames[c.frame_index];
        float* batch = out + static_cast<std::size_t>(k) * 3 * plane;
        float* dst_r = batch;
        float* dst_g = batch + plane;
        float* dst_b = batch + 2 * plane;

        for (int j = 0; j < crop_h; ++j) {
            const int sy = c.y + j;
            const std::size_t row_base =
                static_cast<std::size_t>(j) * crop_w;
            for (int i = 0; i < crop_w; ++i) {
                const int sx = c.x + i;
                write_crop_pixel(dst_r, dst_g, dst_b, row_base + i, fr,
                                 sx, sy);
            }
        }
    }
    return NV12_OK;
}

extern "C" int nv12_convert_baseline(const nv12_frame_t* frames, int n_frames,
                                     const nv12_crop_t* crops, int n_crops,
                                     float* out,
                                     std::size_t out_capacity_floats,
                                     nv12_mem_stats_t* mem,
                                     char* err, std::size_t err_len) {
    if (!validate_batch(frames, n_frames, crops, n_crops, out,
                        out_capacity_floats, err, err_len)) {
        return NV12_ERR_INVALID_ARG;
    }

    if (mem != nullptr) {
        mem->temp_peak_bytes = 0;
        mem->temp_total_alloc_bytes = 0;
        mem->temp_buffer_count = 0;
    }

    const int crop_w = crops[0].width;
    const int crop_h = crops[0].height;
    const std::size_t plane =
        static_cast<std::size_t>(crop_h) * crop_w;

    // Process frames in first-reference order. For each referenced frame:
    //   1) convert the ENTIRE NV12 frame into a packed float RGB255 temp
    //      image [height][width][3] (the baseline's full-frame intermediate);
    //   2) crop every window referencing this frame from that temp image and
    //      normalize into the NCHW output;
    //   3) release the temp buffer.
    // Only the temp full-frame image is accounted as temporary memory; the
    // input NV12 planes and the final output tensor are excluded.
    std::vector<int> frame_order;
    std::vector<char> seen(static_cast<std::size_t>(n_frames), 0);
    for (int k = 0; k < n_crops; ++k) {
        const int fi = crops[k].frame_index;
        if (!seen[static_cast<std::size_t>(fi)]) {
            seen[static_cast<std::size_t>(fi)] = 1;
            frame_order.push_back(fi);
        }
    }

    for (int fi : frame_order) {
        const nv12_frame_t& fr = frames[fi];
        const std::size_t rgb_pixels =
            static_cast<std::size_t>(fr.width) * fr.height;
        const std::size_t temp_floats = rgb_pixels * 3;
        const std::size_t temp_bytes = temp_floats * sizeof(float);

        std::vector<float> full_rgb(temp_floats);  // tracked temp buffer
        if (mem != nullptr) {
            mem->temp_total_alloc_bytes += temp_bytes;
            mem->temp_buffer_count += 1;
            mem->temp_peak_bytes = std::max(mem->temp_peak_bytes, temp_bytes);
        }

        // Full-frame NV12 -> packed float RGB (clamped 0..255).
        for (int sy = 0; sy < fr.height; ++sy) {
            const std::uint8_t* y_row =
                fr.y + static_cast<std::size_t>(sy) * fr.y_stride;
            const int cy = nv12::chroma_index(sy);
            const std::uint8_t* uv_row =
                fr.uv + static_cast<std::size_t>(cy) * fr.uv_stride;
            float* rgb_row =
                full_rgb.data() +
                static_cast<std::size_t>(sy) * fr.width * 3;
            for (int sx = 0; sx < fr.width; ++sx) {
                const int cx = nv12::chroma_index(sx);
                float r, g, b;
                nv12::yuv_to_rgb255(y_row[sx], uv_row[cx * 2],
                                     uv_row[cx * 2 + 1], r, g, b);
                rgb_row[sx * 3 + 0] = r;
                rgb_row[sx * 3 + 1] = g;
                rgb_row[sx * 3 + 2] = b;
            }
        }

        // Crop + normalize from the full-frame RGB temp.
        for (int k = 0; k < n_crops; ++k) {
            const nv12_crop_t& c = crops[k];
            if (c.frame_index != fi) {
                continue;
            }
            float* batch = out + static_cast<std::size_t>(k) * 3 * plane;
            float* dst_r = batch;
            float* dst_g = batch + plane;
            float* dst_b = batch + 2 * plane;

            for (int j = 0; j < crop_h; ++j) {
                const int sy = c.y + j;
                const std::size_t row_base =
                    static_cast<std::size_t>(j) * crop_w;
                for (int i = 0; i < crop_w; ++i) {
                    const int sx = c.x + i;
                    const std::size_t out_idx = row_base + i;
                    if (sx < 0 || sy < 0 || sx >= fr.width ||
                        sy >= fr.height) {
                        dst_r[out_idx] = 0.0f;
                        dst_g[out_idx] = 0.0f;
                        dst_b[out_idx] = 0.0f;
                        continue;
                    }
                    const float* px =
                        full_rgb.data() +
                        (static_cast<std::size_t>(sy) * fr.width + sx) * 3;
                    dst_r[out_idx] = nv12::normalize255(px[0]);
                    dst_g[out_idx] = nv12::normalize255(px[1]);
                    dst_b[out_idx] = nv12::normalize255(px[2]);
                }
            }
        }
        // full_rgb is released here; peak accounting keeps the high-water mark.
    }

    return NV12_OK;
}

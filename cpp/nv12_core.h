// C ABI for the NV12 batch crop -> float32 RGB NCHW converter.
//
// The FastAPI service loads the shared library built from nv12_core.cpp via
// ctypes and calls nv12_convert_fused(). The benchmark binary links the same
// translation unit and additionally exercises nv12_convert_baseline(), the
// "convert the whole frame first, then crop" reference path.
#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

#define NV12_OK 0
#define NV12_ERR_INVALID_ARG (-1)
#define NV12_ERR_BUFFER_TOO_SMALL (-2)

// One NV12 source frame.
//   y/uv     : plane pointers (Y plane, then interleaved UV plane)
//   y_bytes  : valid byte count of the Y buffer (>= height * y_stride)
//   uv_bytes : valid byte count of the UV buffer (>= height/2 * uv_stride)
//   width/height : luma dimensions, both must be even
//   y_stride/uv_stride : row byte strides (>= width); row-end padding is
//                        never indexed as pixels
typedef struct nv12_frame {
    const std::uint8_t* y;
    std::size_t y_bytes;
    const std::uint8_t* uv;
    std::size_t uv_bytes;
    int width;
    int height;
    int y_stride;
    int uv_stride;
} nv12_frame_t;

// One crop window. frame_index indexes the frames array. All crops in a batch
// must share the same width/height (the service enforces "裁窗等大").
// x/y are the crop origin in source-frame coordinates; they may be odd and
// the window may extend past the frame edges (out-of-frame pixels are 0).
typedef struct nv12_crop {
    int frame_index;
    int x;
    int y;
    int width;
    int height;
} nv12_crop_t;

// Peak temporary-memory accounting for the baseline path. Input planes and
// the caller-owned output tensor are never counted.
typedef struct nv12_mem_stats {
    std::size_t temp_peak_bytes;          // high-water mark of temp buffers
    std::size_t temp_total_alloc_bytes;   // cumulative temp allocations
    int temp_buffer_count;                // number of temp buffers allocated
} nv12_mem_stats_t;

// Fused hot path: for every crop in request order, read NV12 directly at the
// selected source coordinates and write RGB-order float32 NCHW into out.
// No full-frame RGB intermediate is allocated.
//
// out_capacity_floats must be >= n_crops * 3 * crop_height * crop_width.
// Returns NV12_OK on success; on failure returns a negative code and writes a
// NUL-terminated message into err (at most err_len bytes).
int nv12_convert_fused(const nv12_frame_t* frames, int n_frames,
                       const nv12_crop_t* crops, int n_crops,
                       float* out, std::size_t out_capacity_floats,
                       char* err, std::size_t err_len);

// Baseline reference path: materialize each referenced frame as a full-frame
// float RGB (clamped 0..255, packed RGB) temporary image, then crop and
// normalize into the same NCHW output. Uses the identical pixel math, so its
// output is bit-identical to the fused path. Memory stats describe only the
// temporary full-frame buffers.
int nv12_convert_baseline(const nv12_frame_t* frames, int n_frames,
                          const nv12_crop_t* crops, int n_crops,
                          float* out, std::size_t out_capacity_floats,
                          nv12_mem_stats_t* mem,
                          char* err, std::size_t err_len);

#ifdef __cplusplus
}  // extern "C"
#endif

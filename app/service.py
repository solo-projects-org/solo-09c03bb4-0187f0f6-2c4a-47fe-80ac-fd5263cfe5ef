"""Request validation and batch orchestration.

Every semantic check that can reject a whole batch (unknown frame id, plane
length mismatch, odd dimensions, unequal crop sizes, ...) is performed here
*before* the C++ call, so an invalid request never produces a partial tensor.
"""
from __future__ import annotations

import base64
import os

from .native import PlaneFrame, convert_fused
from .schemas import BatchRequest, BatchResponse

# Hard cap on the returned tensor size to protect the service from abusive
# batches. 256 MiB of float32 output by default.
MAX_TENSOR_BYTES = int(os.environ.get("NV12_MAX_BATCH_BYTES", str(256 * 1024 * 1024)))


class BatchRejected(Exception):
    """The entire batch is rejected with a structured error."""

    def __init__(self, code: str, message: str, details: dict | None = None,
                 status_code: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}
        self.status_code = status_code


def _validate_and_prepare(req: BatchRequest) -> tuple[list[PlaneFrame], list[tuple]]:
    frame_ids = [f.frame_id for f in req.frames]
    if len(set(frame_ids)) != len(frame_ids):
        dupes = sorted({fid for fid in frame_ids if frame_ids.count(fid) > 1})
        raise BatchRejected(
            "DUPLICATE_FRAME_ID",
            f"帧号重复: {dupes}；同一批内 frame_id 必须唯一",
            {"duplicate_frame_ids": dupes},
        )

    frames: list[PlaneFrame] = []
    index_by_id: dict[str, int] = {}
    for f in req.frames:
        if f.width <= 0 or f.height <= 0:
            raise BatchRejected("BAD_DIMENSIONS",
                                f"帧 {f.frame_id}: 宽高必须为正数",
                                {"frame_id": f.frame_id,
                                 "width": f.width, "height": f.height})
        if f.width % 2 != 0 or f.height % 2 != 0:
            raise BatchRejected(
                "BAD_DIMENSIONS",
                f"帧 {f.frame_id}: 宽高必须为偶数，收到 {f.width}x{f.height}",
                {"frame_id": f.frame_id, "width": f.width, "height": f.height},
            )
        if f.y_stride < f.width or f.uv_stride < f.width:
            raise BatchRejected(
                "BAD_STRIDE",
                f"帧 {f.frame_id}: 行步长不得小于宽度 "
                f"(y_stride={f.y_stride}, uv_stride={f.uv_stride}, width={f.width})",
                {"frame_id": f.frame_id, "width": f.width,
                 "y_stride": f.y_stride, "uv_stride": f.uv_stride},
            )

        expected_y = f.height * f.y_stride
        expected_uv = (f.height // 2) * f.uv_stride
        if len(f.y) != expected_y:
            raise BatchRejected(
                "PLANE_LENGTH_MISMATCH",
                f"帧 {f.frame_id} Y 平面长度不符: 实际 {len(f.y)} 字节，"
                f"应为 height*y_stride={f.height}*{f.y_stride}={expected_y}",
                {"frame_id": f.frame_id, "plane": "Y",
                 "expected_bytes": expected_y, "actual_bytes": len(f.y),
                 "height": f.height, "y_stride": f.y_stride},
            )
        if len(f.uv) != expected_uv:
            raise BatchRejected(
                "PLANE_LENGTH_MISMATCH",
                f"帧 {f.frame_id} UV 平面长度不符: 实际 {len(f.uv)} 字节，"
                f"应为 (height/2)*uv_stride={(f.height // 2)}*{f.uv_stride}"
                f"={expected_uv}",
                {"frame_id": f.frame_id, "plane": "UV",
                 "expected_bytes": expected_uv, "actual_bytes": len(f.uv),
                 "height": f.height, "uv_stride": f.uv_stride},
            )

        index_by_id[f.frame_id] = len(frames)
        frames.append(PlaneFrame(
            frame_id=f.frame_id, width=f.width, height=f.height,
            y_stride=f.y_stride, uv_stride=f.uv_stride, y=f.y, uv=f.uv,
        ))

    crop_w = req.crops[0].width
    crop_h = req.crops[0].height
    if crop_w <= 0 or crop_h <= 0:
        raise BatchRejected("BAD_CROP_SIZE", "裁窗宽高必须为正数")

    crop_refs: list[tuple[int, int, int, int, int]] = []
    for k, c in enumerate(req.crops):
        if c.width != crop_w or c.height != crop_h:
            raise BatchRejected(
                "CROP_SIZE_MISMATCH",
                f"第 {k} 个裁窗 {c.workpiece_id} 尺寸 {c.width}x{c.height} "
                f"与首个裁窗 {crop_w}x{crop_h} 不一致；同一批裁窗必须等大",
                {"crop_index": k, "workpiece_id": c.workpiece_id,
                 "first_crop_size": [crop_w, crop_h],
                 "this_crop_size": [c.width, c.height]},
            )
        if c.frame_id not in index_by_id:
            raise BatchRejected(
                "FRAME_NOT_FOUND",
                f"裁窗 {c.workpiece_id} 引用的帧号 '{c.frame_id}' "
                f"不在本批 frames 中；整批退回",
                {"workpiece_id": c.workpiece_id,
                 "frame_id": c.frame_id,
                 "known_frame_ids": list(index_by_id.keys()),
                 "crop_index": k},
            )
        crop_refs.append((index_by_id[c.frame_id], c.x, c.y, c.width, c.height))

    tensor_bytes = len(req.crops) * 3 * crop_h * crop_w * 4
    if tensor_bytes > MAX_TENSOR_BYTES:
        raise BatchRejected(
            "BATCH_TOO_LARGE",
            f"输出张量 {tensor_bytes} 字节超过上限 {MAX_TENSOR_BYTES} 字节",
            {"tensor_bytes": tensor_bytes, "max_bytes": MAX_TENSOR_BYTES},
            status_code=413,
        )

    return frames, crop_refs


def process_batch(req: BatchRequest) -> BatchResponse:
    frames, crop_refs = _validate_and_prepare(req)
    crop_w = req.crops[0].width
    crop_h = req.crops[0].height

    try:
        result = convert_fused(frames, crop_refs, crop_w, crop_h)
    except Exception as exc:  # native failure after our validation
        raise BatchRejected(
            "NATIVE_CONVERSION_FAILED",
            f"C++ 转换失败: {exc}",
            status_code=500,
        ) from exc
    # native_ms is measured inside the ctypes binding around the C++ call only.
    tensor_bytes = result.tensor
    native_ms = result.native_ms

    n = len(req.crops)
    return BatchResponse(
        batch_size=n,
        channels=3,
        layout="NCHW",
        color_order="RGB",
        dtype="float32",
        crop_shape=[crop_h, crop_w],
        tensor_shape=[n, 3, crop_h, crop_w],
        workpiece_ids=[c.workpiece_id for c in req.crops],
        tensor_b64=base64.b64encode(tensor_bytes).decode("ascii"),
        tensor_bytes=len(tensor_bytes),
        native_ms=round(native_ms, 4),
    )

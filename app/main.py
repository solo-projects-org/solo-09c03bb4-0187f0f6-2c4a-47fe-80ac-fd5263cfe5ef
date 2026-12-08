"""FastAPI application: NV12 batch crop -> C++ RGB float32 NCHW tensor.

Primary endpoint:
    POST /v1/nv12/batch-crops
        Content-Type: application/json
            {"frames": [{frame_id, width, height, y_stride, uv_stride,
                         y: <base64>, uv: <base64>}, ...],
             "crops":  [{frame_id, workpiece_id, x, y, width, height}, ...]}
        -> 200 BatchResponse (tensor_b64 is raw float32 NCHW bytes)

        Content-Type: multipart/form-data
            meta: JSON string with the same frames/crops metadata, where each
                  frame's plane parts are uploaded as files named
                  "<frame_id>.y" and "<frame_id>.uv" (or form fields
                  "y_<frame_id>" / "uv_<frame_id>", or the field names given
                  by y_part/uv_part in the meta frame object).

Alias paths accepted as well: /convert, /api/convert, /v1/convert,
/api/v1/nv12/batch-crops.
"""
from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from . import __version__
from .native import load_library
from .review_api import router as review_router
from .schemas import BatchRequest, BatchResponse, CropIn, FrameIn
from .service import BatchRejected, process_batch

app = FastAPI(
    title="NV12 批量裁窗复判张量服务 + 复判结果核对",
    description=(
        "接收带帧号的 NV12 原始帧（宽高/行步长）与等大裁窗请求，"
        "由 C++ 融合内核直接生成 RGB 顺序 float32 NCHW 批量张量，"
        "按裁窗请求顺序回传张量与工件号。BT.601 有限范围公式。\n\n"
        "另提供复判进程断尾结果的流式核对 API：以裁窗响应 "
        "workpiece_ids 为清单，分片接收 UTF-8 JSON 结果数组，"
        "去重/冲突/错配/缺报/清单外序号/截断处理，按原序出可用判定与重跑清单，"
        "标出视角未齐工件，并报告解析内存峰值、临时文件峰值与出清单耗时。"
    ),
    version=__version__,
)

app.include_router(review_router)


@app.exception_handler(BatchRejected)
async def batch_rejected_handler(_request: Request, exc: BatchRejected):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "ok": False,
            "error": {
                "code": exc.code,
                "message": exc.message,
                "details": exc.details,
            },
        },
    )


@app.get("/healthz")
def healthz() -> JSONResponse:
    try:
        lib = load_library()
        return JSONResponse(
            {
                "status": "ok",
                "service": "nv12-batch-crops",
                "version": __version__,
                "native_library": getattr(lib, "_name", "loaded"),
            }
        )
    except Exception as exc:  # pragma: no cover - depends on deployment
        return JSONResponse(status_code=503,
                            content={"status": "degraded", "error": str(exc)})


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "nv12-batch-crops + review-reconciliation",
        "version": __version__,
        "endpoints": {
            "convert": "POST /v1/nv12/batch-crops (JSON base64 or multipart)",
            "review_session_create": "POST /v1/review/sessions",
            "review_results_stream": "POST /v1/review/sessions/{session_id}/results",
            "review_reconcile_one_shot": "POST /v1/review/reconcile "
            "(envelope {workpiece_ids, results}; alias /api/v1/review/reconcile)",
            "health": "GET /healthz",
            "docs": "/docs",
        },
        "note": "See README.md, examples/call_api.py and "
        "examples/replay_review.py for runnable examples.",
    }


async def _parse_multipart(request: Request) -> BatchRequest:
    try:
        form = await request.form()
    except Exception as exc:  # python-multipart missing or malformed
        raise BatchRejected("BAD_MULTIPART", f"multipart 解析失败: {exc}",
                            status_code=400) from exc

    meta_raw = form.get("meta")
    if meta_raw is None:
        raise BatchRejected(
            "MISSING_META",
            "multipart 请求必须包含名为 meta 的 JSON 字段（帧元数据 + 裁窗列表）",
        )
    try:
        meta = json.loads(meta_raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise BatchRejected("BAD_META_JSON", f"meta 不是合法 JSON: {exc}") from exc

    uploads: dict[str, Any] = {}
    by_filename: dict[str, Any] = {}
    for key, value in form.multi_items():
        # UploadFile has a .read() coroutine; plain strings are meta fields.
        if hasattr(value, "read") and hasattr(value, "filename"):
            uploads[key] = value
            if getattr(value, "filename", None):
                by_filename[value.filename] = value

    frames: list[FrameIn] = []
    for mf in meta.get("frames", []):
        fid = mf.get("frame_id")
        if not fid:
            raise BatchRejected("BAD_META", "meta.frames[].frame_id 缺失")

        y_up = None
        uv_up = None
        y_part = mf.get("y_part") or f"y_{fid}"
        uv_part = mf.get("uv_part") or f"uv_{fid}"
        if y_part in uploads:
            y_up = uploads[y_part]
        if uv_part in uploads:
            uv_up = uploads[uv_part]
        if y_up is None:
            y_up = by_filename.get(f"{fid}.y") or by_filename.get(f"{fid}.Y")
        if uv_up is None:
            uv_up = by_filename.get(f"{fid}.uv") or by_filename.get(f"{fid}.UV")

        if y_up is None or uv_up is None:
            raise BatchRejected(
                "MISSING_PLANE_PART",
                f"帧 {fid} 缺少 Y/UV 文件分片（期望文件名 '{fid}.y'/'{fid}.uv' "
                f"或字段名 '{y_part}'/'{uv_part}'）",
                {"frame_id": fid},
            )

        y_bytes = await y_up.read()
        uv_bytes = await uv_up.read()
        try:
            frames.append(FrameIn(
                frame_id=str(fid),
                width=int(mf["width"]),
                height=int(mf["height"]),
                y_stride=int(mf["y_stride"]),
                uv_stride=int(mf["uv_stride"]),
                y=y_bytes,
                uv=uv_bytes,
            ))
        except (KeyError, TypeError, ValueError) as exc:
            raise BatchRejected("BAD_META_FRAME",
                                f"帧 {fid} 元数据字段无效: {exc}") from exc

    crops = []
    for mc in meta.get("crops", []):
        try:
            crops.append(CropIn(**mc))
        except Exception as exc:
            raise BatchRejected("BAD_META_CROP", f"裁窗元数据无效: {exc}") from exc

    if not frames or not crops:
        raise BatchRejected("EMPTY_BATCH", "meta 中 frames/crops 不能为空")
    return BatchRequest(frames=frames, crops=crops)


async def _dispatch(request: Request) -> BatchResponse:
    content_type = request.headers.get("content-type", "").lower()
    if content_type.startswith("application/json"):
        try:
            body = await request.json()
        except Exception as exc:
            raise BatchRejected("BAD_JSON", f"请求体不是合法 JSON: {exc}",
                                status_code=400) from exc
        try:
            req = BatchRequest.model_validate(body)
        except ValidationError as exc:
            raise RequestValidationError(exc.errors()) from exc
    elif content_type.startswith("multipart/form-data"):
        req = await _parse_multipart(request)
    else:
        raise BatchRejected(
            "UNSUPPORTED_CONTENT_TYPE",
            "仅支持 application/json（base64 平面）或 multipart/form-data",
            {"content_type": content_type},
            status_code=415,
        )
    return process_batch(req)


# Register the same handler on the canonical path and convenient aliases.
for _path in (
    "/v1/nv12/batch-crops",
    "/api/v1/nv12/batch-crops",
    "/v1/convert",
    "/api/convert",
    "/convert",
):
    app.post(_path, response_model=BatchResponse, summary="NV12 批量裁窗转换")(
        _dispatch
    )

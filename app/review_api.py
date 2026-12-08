# -*- coding: utf-8 -*-
"""HTTP routes for review-result reconciliation.

Workflow (faithful to the operator scenario):

1. The batch-crop response carries ``workpiece_ids`` in crop order. The caller
   registers that list as the manifest with
   ``POST /v1/review/sessions`` (also accepts the whole crop response object as
   ``crop_response``).
2. The crashed review process's leftover UTF-8 JSON *array* is streamed (any
   HTTP byte chunking) to
   ``POST /v1/review/sessions/{session_id}/results``. The body is spooled to a
   temp file and parsed by the bounded-memory streaming parser; the report is
   returned in crop order with usable verdicts / rerun list / out-of-manifest
   items / incomplete-view workpieces and resource metrics.

A single-call convenience endpoint ``POST /v1/review/reconcile`` accepts the
envelope ``{"workpiece_ids": [...], "results": [...]}`` (or
``{"manifest": [...], "results": [...]}``) and runs the same pipeline.

All semantic outcome cases (truncated tail, conflict, mismatch, missing) return
HTTP 200 with a structured report: the operator needs the partial list. Only
transport/contract problems (unknown session, bad content type, unreadable
manifest envelope, body over cap) return the shared structured error envelope.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

from fastapi import APIRouter, Request

from .review_engine import (
    MAX_BODY_BYTES,
    SESSIONS,
    TEMP_LEDGER,
    TempSpool,
    TracmallocPeak,
    process_max_rss_bytes,
    reconcile,
)
from .review_parser import parse_result_array_file
from .service import BatchRejected

router = APIRouter(tags=["review-reconciliation"])

_MANIFEST_KEYS = ("workpiece_ids", "manifest")
SESSION_TTL = float(os.environ.get("NV12_REVIEW_SESSION_TTL", "3600"))


async def _read_json_body(request: Request) -> Any:
    try:
        return json.loads((await request.body()).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BatchRejected("BAD_JSON", f"请求体不是合法 UTF-8 JSON: {exc}") from exc


def _extract_manifest(payload: Any) -> tuple[list[str], str]:
    """Resolve workpiece_ids from a session-create / reconcile payload."""
    if not isinstance(payload, dict):
        raise BatchRejected(
            "BAD_MANIFEST",
            "请求体必须是 JSON 对象，例如 {\"workpiece_ids\": [...]}",
        )
    raw_ids: Any = None
    source = "request.workpiece_ids"
    for key in _MANIFEST_KEYS:
        if key in payload and payload[key] is not None:
            raw_ids = payload[key]
            source = f"request.{key}"
            break
    if raw_ids is None and isinstance(payload.get("crop_response"), dict):
        crop_resp = payload["crop_response"]
        if crop_resp.get("workpiece_ids") is not None:
            raw_ids = crop_resp["workpiece_ids"]
            source = "crop_response.workpiece_ids"
    if raw_ids is None:
        raise BatchRejected(
            "MANIFEST_REQUIRED",
            "必须提供裁窗响应的 workpiece_ids 清单（字段 workpiece_ids/manifest，"
            "或直接传 crop_response 对象）",
        )
    if not isinstance(raw_ids, list) or not raw_ids:
        raise BatchRejected(
            "BAD_MANIFEST",
            "workpiece_ids 必须是非空字符串数组，顺序即裁窗原序",
        )
    ids: list[str] = []
    for k, wid in enumerate(raw_ids):
        if not isinstance(wid, str) or not wid:
            raise BatchRejected(
                "BAD_MANIFEST",
                f"workpiece_ids[{k}] 必须是非空字符串，实际为 {wid!r}",
                {"index": k},
            )
        if len(wid) > 128:
            raise BatchRejected(
                "BAD_MANIFEST",
                f"workpiece_ids[{k}] 长度 {len(wid)} 超过 128",
                {"index": k, "length": len(wid)},
            )
        ids.append(wid)
    if len(ids) > 20000:
        raise BatchRejected(
            "BAD_MANIFEST", f"清单裁窗数 {len(ids)} 超过上限 20000",
            status_code=413,
        )
    return ids, source


def _check_json_content_type(request: Request) -> None:
    ctype = request.headers.get("content-type", "").lower()
    # Be liberal: absent content-type is accepted for the raw-array upload
    # (raw sockets sometimes omit it); an explicit non-JSON type is a 415.
    if ctype and "json" not in ctype:
        raise BatchRejected(
            "UNSUPPORTED_CONTENT_TYPE",
            "复核结果端点仅接收 application/json（UTF-8 JSON 数组/信封）",
            {"content_type": ctype},
            status_code=415,
        )


async def _spool_stream(request: Request) -> TempSpool:
    """Receive the request body in chunks into a temp spool file."""
    spool = TempSpool()
    try:
        async for chunk in request.stream():
            if not chunk:
                continue
            if spool.bytes_written + len(chunk) > MAX_BODY_BYTES:
                spool.cleanup()
                raise BatchRejected(
                    "RESULT_BODY_TOO_LARGE",
                    f"结果报文超过上限 {MAX_BODY_BYTES} 字节"
                    f"（{MAX_BODY_BYTES // 1024 // 1024} MiB）；"
                    "请按裁窗批次拆分或调大 NV12_REVIEW_MAX_BODY_BYTES",
                    {"max_bytes": MAX_BODY_BYTES},
                    status_code=413,
                )
            spool.write(chunk)
        spool.finish_writing()
    except BatchRejected:
        raise
    except Exception as exc:  # client disconnect / transport error
        spool.cleanup()
        raise BatchRejected("RESULT_RECEIVE_FAILED",
                            f"接收结果报文失败: {exc}") from exc
    return spool


def _metrics_block(spool: TempSpool, meter: TracmallocPeak,
                  finalize_ms: float, conf_values: int) -> dict[str, Any]:
    meter.sample()
    return {
        # 收完最后一个报文字节 -> 清单报告对象生成（含流式解析与核对）。
        "finalize_ms": round(finalize_ms, 3),
        # tracemalloc 跟踪的本次解析+核对 Python 分配峰值（字节，请求内独立）。
        "parse_peak_bytes": int(meter.peak_bytes),
        "parse_current_bytes": int(meter.current_bytes),
        # 进程级 RSS 历史高水位（Linux ru_maxrss，字节），含 uvicorn/Python。
        "process_max_rss_bytes": process_max_rss_bytes(),
        # 本次请求的临时 spool 文件字节数。
        "temp_spool_bytes": int(spool.bytes_written),
        # 进程内并发 spool 的临时文件字节峰值（累计高水位）。
        "temp_peak_bytes": int(TEMP_LEDGER.peak_active_bytes),
        "temp_active_files": int(TEMP_LEDGER.active_files),
        "parse_block_bytes": 64 * 1024,
        "confidence_values_scanned": int(conf_values),
        "body_bytes": int(spool.bytes_written),
    }


@router.post("/v1/review/sessions", summary="登记裁窗 workpiece_ids 清单")
async def create_review_session(request: Request) -> dict[str, Any]:
    payload = await _read_json_body(request)
    ids, source = _extract_manifest(payload)
    sess = SESSIONS.create(ids, source=source)
    return {
        "ok": True,
        "session_id": sess.session_id,
        "workpiece_count": len(ids),
        "distinct_workpieces": len(set(ids)),
        "source": source,
        "results_path": f"/v1/review/sessions/{sess.session_id}/results",
        "ttl_seconds": int(SESSION_TTL),
    }


@router.get("/v1/review/sessions/{session_id}",
            summary="查询清单会话与最近一次核对报告")
async def get_review_session(session_id: str) -> dict[str, Any]:
    sess = SESSIONS.get(session_id)
    if sess is None:
        raise BatchRejected(
            "REVIEW_SESSION_NOT_FOUND",
            f"复核清单会话 '{session_id}' 不存在或已过期（默认 TTL 3600s）",
            {"session_id": session_id},
            status_code=404,
        )
    return {
        "ok": True,
        "session_id": sess.session_id,
        "workpiece_count": len(sess.workpiece_ids),
        "source": sess.source,
        "created_at": sess.created_at,
        "last_report": sess.last_report,
    }


@router.post("/v1/review/sessions/{session_id}/results",
             summary="分片上传 UTF-8 JSON 结果数组并出重跑清单")
async def upload_session_results(session_id: str, request: Request) -> dict[str, Any]:
    sess = SESSIONS.get(session_id)
    if sess is None:
        raise BatchRejected(
            "REVIEW_SESSION_NOT_FOUND",
            f"复核清单会话 '{session_id}' 不存在或已过期；请先 POST /v1/review/sessions",
            {"session_id": session_id},
            status_code=404,
        )
    _check_json_content_type(request)
    spool = await _spool_stream(request)
    try:
        t0 = time.perf_counter()
        meter = TracmallocPeak()
        with meter:
            parsed = parse_result_array_file(spool.path, mode="array")
            report = reconcile(sess.workpiece_ids, parsed,
                               manifest_source=sess.source)
        finalize_ms = (time.perf_counter() - t0) * 1000.0
        report["session_id"] = sess.session_id
        report["metrics"] = _metrics_block(
            spool, meter, finalize_ms, parsed.conf_values_scanned)
        sess.last_report = report
        return report
    finally:
        spool.cleanup()


@router.post("/v1/review/reconcile",
             summary="单次信封核对：workpiece_ids + results 数组（流式）")
@router.post("/api/v1/review/reconcile",
             summary="单次信封核对（/api 别名）")
async def reconcile_envelope(request: Request) -> dict[str, Any]:
    _check_json_content_type(request)
    spool = await _spool_stream(request)
    try:
        t0 = time.perf_counter()
        meter = TracmallocPeak()
        with meter:
            parsed = parse_result_array_file(spool.path, mode="envelope")
            if not parsed.manifest_complete or parsed.manifest is None:
                if parsed.truncated:
                    raise BatchRejected(
                        "MANIFEST_TRUNCATED",
                        "信封中的 workpiece_ids 清单在断尾处未完整接收，无法建立清单；"
                        "请改用 /v1/review/sessions 先登记清单再上传裸结果数组",
                        {"truncation_reason": parsed.truncation_reason,
                         "bytes_received": parsed.bytes_total},
                    )
                raise BatchRejected(
                    "MANIFEST_REQUIRED",
                    "信封必须包含完整的 workpiece_ids（或 manifest）字符串数组，"
                    "以及 results 结果数组",
                    {"parse_error": parsed.error},
                )
            report = reconcile(parsed.manifest, parsed,
                               manifest_source="request.workpiece_ids")
        finalize_ms = (time.perf_counter() - t0) * 1000.0
        report["session_id"] = None
        report["metrics"] = _metrics_block(
            spool, meter, finalize_ms, parsed.conf_values_scanned)
        return report
    finally:
        spool.cleanup()

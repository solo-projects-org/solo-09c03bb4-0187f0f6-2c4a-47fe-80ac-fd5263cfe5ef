# -*- coding: utf-8 -*-
"""Reconciliation logic for the review verdict array.

Given the manifest (the ``workpiece_ids`` list from the batch-crop response,
in crop request order; indices are the zero-based crop sequence numbers) and a
:class:`~app.review_parser.ParseReport`, this module produces the operator
report:

* ``windows`` -- one entry per manifest index, in original crop order, each
  classified ``usable`` or ``rerun`` with reason codes;
* ``usable`` -- verified verdicts in original order (out-of-order items are
  reordered; identical duplicate ``(window, verdict)`` submissions count once);
* ``rerun`` -- windows that are missing / conflicting / workpiece-mismatched /
  invalid, in original order;
* ``out_of_manifest`` -- items whose ``seq`` is outside ``[0, N)`` (or that
  cannot be mapped to a seq), reported separately;
* ``incomplete_views`` -- workpieces (manifest ``workpiece_id`` may repeat for
  multiple camera views) that do not have every view window usable.

The module also owns the in-memory manifest session registry, the process-wide
spool temp-file ledger and the tracemalloc peak meter used by the HTTP layer.
"""
from __future__ import annotations

import os
import resource
import tempfile
import time
import tracemalloc
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .review_parser import ItemRecord, ParseReport, ConfStats

# --- rerun reason codes -----------------------------------------------------
R_MISSING = "MISSING"                       # 清单窗完全没有完整结果项
R_VERDICT_CONFLICT = "VERDICT_CONFLICT"     # 同窗出现不同 0/1 判定
R_WPID_MISMATCH = "WORKPIECE_MISMATCH"      # 项内工件号与清单不一致
R_INVALID_VERDICT = "INVALID_VERDICT"       # verdict 缺失/非 0/1
R_MISSING_WPID = "MISSING_WORKPIECE_ID"     # 结果项缺少工件号
R_MALFORMED = "MALFORMED_ITEM"              # 序号/字段无法解析

# Out-of-manifest reason codes.
O_SEQ_RANGE = "SEQ_OUT_OF_MANIFEST"
O_MALFORMED = "SEQ_MISSING_OR_INVALID"

REASON_MESSAGES = {
    R_MISSING: "该裁窗在收到的结果数组中没有任何完整判定（可能断尾或复判漏写），须重跑",
    R_VERDICT_CONFLICT: "同一裁窗收到相互冲突的判定（0 与 1 并存），须重跑",
    R_WPID_MISMATCH: "结果项携带的工件号与裁窗响应清单不一致，须重跑",
    R_INVALID_VERDICT: "判定值缺失或不是 0/1 整数，须重跑",
    R_MISSING_WPID: "结果项缺少 workpiece_id，无法核对工件号，须重跑",
    R_MALFORMED: "结果项结构/序号无法解析，须重跑",
    O_SEQ_RANGE: "序号超出清单范围（不在 0..N-1），另报，不参与本批重跑清单",
    O_MALFORMED: "结果项缺少合法的从 0 起序号，无法归入任何裁窗，另报",
}


# ---------------------------------------------------------------------------
# Session registry (manifest only; the big array is streamed per request)
# ---------------------------------------------------------------------------

@dataclass
class ReviewSession:
    session_id: str
    workpiece_ids: list[str]
    source: str = "crop_response.workpiece_ids"
    created_at: float = field(default_factory=time.time)
    last_report: Optional[dict[str, Any]] = None


class SessionStore:
    """Small in-process manifest registry with lazy TTL eviction."""

    def __init__(self, ttl_seconds: float = 3600.0, max_sessions: int = 256):
        self._sessions: dict[str, ReviewSession] = {}
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions

    def create(self, workpiece_ids: list[str], source: str =
               "crop_response.workpiece_ids") -> ReviewSession:
        self._evict()
        sid = uuid.uuid4().hex
        sess = ReviewSession(session_id=sid, workpiece_ids=list(workpiece_ids),
                             source=source)
        self._sessions[sid] = sess
        # Hard cap: drop the oldest session if the registry is full.
        if len(self._sessions) > self.max_sessions:
            oldest = min(self._sessions.values(), key=lambda s: s.created_at)
            self._sessions.pop(oldest.session_id, None)
        return sess

    def get(self, session_id: str) -> Optional[ReviewSession]:
        sess = self._sessions.get(session_id)
        if sess is None:
            return None
        if time.time() - sess.created_at > self.ttl_seconds:
            self._sessions.pop(session_id, None)
            return None
        return sess

    def _evict(self) -> None:
        now = time.time()
        expired = [sid for sid, s in self._sessions.items()
                   if now - s.created_at > self.ttl_seconds]
        for sid in expired:
            self._sessions.pop(sid, None)


SESSIONS = SessionStore(
    ttl_seconds=float(os.environ.get("NV12_REVIEW_SESSION_TTL", "3600")),
    max_sessions=int(os.environ.get("NV12_REVIEW_MAX_SESSIONS", "256")),
)


# ---------------------------------------------------------------------------
# Spool temp-file ledger + memory meter
# ---------------------------------------------------------------------------

class TempLedger:
    """Process-wide accounting of active spool bytes and their peak."""

    def __init__(self) -> None:
        self.active_bytes = 0
        self.peak_active_bytes = 0
        self.active_files = 0

    def open_file(self) -> None:
        self.active_files += 1

    def add_bytes(self, n: int) -> None:
        self.active_bytes += n
        if self.active_bytes > self.peak_active_bytes:
            self.peak_active_bytes = self.active_bytes

    def close_file(self, n: int) -> None:
        self.active_bytes = max(0, self.active_bytes - n)
        self.active_files = max(0, self.active_files - 1)


TEMP_LEDGER = TempLedger()

DEFAULT_TMP_DIR = os.environ.get("NV12_REVIEW_TMPDIR") or tempfile.gettempdir()
MAX_BODY_BYTES = int(os.environ.get(
    "NV12_REVIEW_MAX_BODY_BYTES", str(256 * 1024 * 1024)))
SPOOL_BLOCK = 64 * 1024


class TempSpool:
    """A per-request spool file that receives raw body chunks."""

    def __init__(self) -> None:
        tmp_dir = DEFAULT_TMP_DIR
        Path(tmp_dir).mkdir(parents=True, exist_ok=True)
        fd, path = tempfile.mkstemp(prefix="review-result-", suffix=".json",
                                    dir=tmp_dir)
        self.path = path
        self._fh = os.fdopen(fd, "wb")
        self.bytes_written = 0
        self.closed = False
        TEMP_LEDGER.open_file()

    def write(self, chunk: bytes) -> None:
        self._fh.write(chunk)
        self.bytes_written += len(chunk)
        TEMP_LEDGER.add_bytes(len(chunk))

    def finish_writing(self) -> None:
        if not self.closed:
            self._fh.flush()
            os.fsync(self._fh.fileno())
            self._fh.close()
            self.closed = True

    def cleanup(self) -> None:
        if not self.closed:
            try:
                self._fh.close()
            except OSError:
                pass
            self.closed = True
        try:
            os.unlink(self.path)
        except OSError:
            pass
        TEMP_LEDGER.close_file(self.bytes_written)


class TracmallocPeak:
    """Per-call Python allocation peak via tracemalloc (start/stop bracket).

    The server process does not trace by default, so each reconciled request
    gets a clean request-local peak. If tracing was already enabled externally
    we only read and never stop it.
    """

    def __enter__(self) -> "TracmallocPeak":
        self._already = tracemalloc.is_tracing()
        if not self._already:
            tracemalloc.start(1)
        self.current_bytes = 0
        self.peak_bytes = 0
        return self

    def sample(self) -> None:
        # After __exit__ stops tracing, get_traced_memory() returns zeros;
        # keep the peak captured at exit instead of overwriting it.
        if not tracemalloc.is_tracing():
            return
        current, peak = tracemalloc.get_traced_memory()
        self.current_bytes = current
        self.peak_bytes = peak

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self.sample()
        finally:
            if not self._already:
                tracemalloc.stop()


def process_max_rss_bytes() -> int:
    """Linux ru_maxrss is in KiB; return bytes."""
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


# ---------------------------------------------------------------------------
# Reconciliation
# ---------------------------------------------------------------------------

def _merge_confidence(items: list[ItemRecord]) -> Optional[dict[str, Any]]:
    stats: Optional[ConfStats] = None
    for it in items:
        if it.conf is None or it.conf.count == 0:
            continue
        if stats is None:
            # Copy the summary values into a fresh accumulator.
            stats = ConfStats()
            stats.count = it.conf.count
            stats._sum = it.conf._sum
            stats._kahan_c = it.conf._kahan_c
            stats.min = it.conf.min
            stats.max = it.conf.max
            stats.range_violations = it.conf.range_violations
            stats.invalid_tokens = it.conf.invalid_tokens
            stats._digest = it.conf._digest
        else:
            stats.merge(it.conf)
    return stats.to_dict() if stats is not None else None


def reconcile(manifest: list[str], report: ParseReport,
              manifest_source: str = "crop_response.workpiece_ids") -> dict[str, Any]:
    """Pure reconciliation: manifest + parsed report -> operator report dict."""
    n = len(manifest)

    # Bucket complete items by manifest index; None key = unmappable.
    per_window: list[list[ItemRecord]] = [[] for _ in range(n)]
    oob: dict[Optional[int], list[ItemRecord]] = {}

    for item in report.items:
        if item.seq is None:
            oob.setdefault(None, []).append(item)
        elif 0 <= item.seq < n:
            per_window[item.seq].append(item)
        else:
            oob.setdefault(item.seq, []).append(item)

    windows: list[dict[str, Any]] = []
    usable: list[dict[str, Any]] = []
    rerun: list[dict[str, Any]] = []

    for i, expected_id in enumerate(manifest):
        entries = per_window[i]
        reasons: list[str] = []
        warnings: list[str] = []

        verdicts: list[int] = []
        reported_ids: list[str] = []
        core_errors: list[str] = []
        conf_errors = 0

        for it in entries:
            if it.verdict is not None:
                verdicts.append(it.verdict)
            if it.workpiece_id is not None:
                reported_ids.append(it.workpiece_id)
            for code in it.errors:
                core_errors.append(code)
                if code.startswith("CONF_"):
                    conf_errors += 1

        if not entries:
            reasons.append(R_MISSING)
        else:
            # Field-level validity.
            if any(c.startswith(("VERDICT_MISSING", "VERDICT_BAD"))
                   for c in core_errors) or not verdicts:
                reasons.append(R_INVALID_VERDICT)
            if any(c.startswith("WORKPIECE_ID_MISSING") for c in core_errors) \
                    or not reported_ids:
                reasons.append(R_MISSING_WPID)

            # Workpiece identity check against the manifest.
            bad_ids = sorted({wid for wid in reported_ids if wid != expected_id})
            if bad_ids:
                reasons.append(R_WPID_MISMATCH)

            # Verdict conflict (same seq, distinct 0/1 values).
            distinct_verdicts = sorted(set(verdicts))
            if len(distinct_verdicts) > 1:
                reasons.append(R_VERDICT_CONFLICT)

            if conf_errors:
                warnings.append(f"CONF_PARSE_ERRORS:{conf_errors}")

        distinct_obs = {
            (it.workpiece_id if it.seen_wpid else None,
             it.verdict if it.seen_verdict else None)
            for it in entries
        }
        occurrences = len(entries)
        duplicate_count = max(0, occurrences - len(distinct_obs))

        confidence = _merge_confidence(entries)
        is_usable = not reasons and len(set(verdicts)) == 1 and bool(verdicts)
        verdict = verdicts[0] if is_usable else (
            sorted(set(verdicts))[0] if len(set(verdicts)) == 1 else None
        )

        window = {
            "seq": i,
            "workpiece_id": expected_id,
            "state": "usable" if is_usable else "rerun",
            "verdict": verdict if is_usable else None,
            "reasons": reasons,
            "reason_messages": [REASON_MESSAGES[r] for r in reasons],
            "warnings": warnings,
            "confidence": confidence,
            "observed": {
                "occurrences": occurrences,
                "duplicate_collapsed": duplicate_count,
                "distinct_verdicts": sorted(set(verdicts)),
                "reported_workpiece_ids": sorted(set(reported_ids)),
            },
        }
        windows.append(window)

        if is_usable:
            usable.append({
                "seq": i,
                "workpiece_id": expected_id,
                "verdict": verdict,
                "confidence": confidence,
                "occurrences": occurrences,
                "duplicate_collapsed": duplicate_count,
            })
        else:
            rerun.append({
                "seq": i,
                "workpiece_id": expected_id,
                "reasons": reasons,
                "reason_messages": [REASON_MESSAGES[r] for r in reasons],
                "observed": window["observed"],
            })

    # Out-of-manifest items, grouped by their reported seq.
    out_of_manifest: list[dict[str, Any]] = []
    for key in sorted(oob.keys(), key=lambda k: (k is None, k if k is not None else 0)):
        entries = oob[key]
        verdicts = [it.verdict for it in entries if it.verdict is not None]
        ids = [it.workpiece_id for it in entries if it.workpiece_id is not None]
        reasons = [O_MALFORMED] if key is None else [O_SEQ_RANGE]
        if len(set(verdicts)) > 1:
            reasons.append(R_VERDICT_CONFLICT)
        distinct_obs = {
            (it.workpiece_id if it.seen_wpid else None,
             it.verdict if it.seen_verdict else None)
            for it in entries
        }
        out_of_manifest.append({
            "seq": key,
            "reasons": reasons,
            "reason_messages": [REASON_MESSAGES[r] for r in reasons],
            "occurrences": len(entries),
            "duplicate_collapsed": max(0, len(entries) - len(distinct_obs)),
            "verdicts": sorted(set(verdicts)),
            "reported_workpiece_ids": sorted(set(ids)),
        })

    # Workpiece-level view completeness (same workpiece_id may label several
    # camera views / crop windows in one batch).
    view_seqs: dict[str, list[int]] = {}
    for i, wid in enumerate(manifest):
        view_seqs.setdefault(wid, []).append(i)

    incomplete_views: list[dict[str, Any]] = []
    for wid, seqs in view_seqs.items():
        unavailable = [w for w in windows
                      if w["workpiece_id"] == wid and w["state"] == "rerun"]
        if unavailable:
            incomplete_views.append({
                "workpiece_id": wid,
                "view_seqs": list(seqs),
                "view_count": len(seqs),
                "available_view_seqs": [w["seq"] for w in windows
                                        if w["workpiece_id"] == wid and w["state"] == "usable"],
                "unavailable_seqs": [w["seq"] for w in unavailable],
                "reasons": {str(w["seq"]): w["reasons"] for w in unavailable},
            })

    if report.truncated:
        result_status = "truncated"
    elif report.error:
        result_status = "parse_error"
    else:
        result_status = "complete"

    return {
        "ok": True,
        "api": "review-reconciliation",
        "schema_version": "1",
        "manifest": {
            "source": manifest_source,
            "count": n,
            "distinct_workpieces": len(view_seqs),
            "workpiece_ids": list(manifest),
        },
        "result_status": result_status,
        "truncated": report.truncated,
        "truncation": (
            {
                "at_bytes": report.bytes_total,
                "reason": report.truncation_reason,
                "complete_items_preserved": len(report.items),
            }
            if report.truncated else None
        ),
        "parse_error": (
            {"message": report.error, "char_offset": report.error_char_offset}
            if report.error else None
        ),
        "warnings": list(report.warnings),
        "windows": windows,
        "usable": usable,
        "rerun": rerun,
        "out_of_manifest": out_of_manifest,
        "incomplete_views": incomplete_views,
        "stats": {
            "manifest_windows": n,
            "distinct_workpieces": len(view_seqs),
            "usable_windows": len(usable),
            "rerun_windows": len(rerun),
            "out_of_manifest_groups": len(out_of_manifest),
            "incomplete_view_workpieces": len(incomplete_views),
            "complete_items_parsed": len(report.items),
            "confidence_values_scanned": report.conf_values_scanned,
        },
    }

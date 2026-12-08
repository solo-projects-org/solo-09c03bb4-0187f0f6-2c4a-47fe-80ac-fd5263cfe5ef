#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""API replay for the review-result reconciliation endpoint (stdlib only).

Simulates the on-call operator's recovery flow against a *running* service:

  1. POST /v1/nv12/batch-crops with the fixed fixture request -> take the real
     crop response ``workpiece_ids`` as the manifest (crop order = seq 0..N-1).
  2. POST /v1/review/sessions to register that manifest.
  3. Replay the same deterministic result array in three transports:
       whole      -- one HTTP write of the complete JSON array;
       byte       -- one byte per write (plus a chunk-size matrix 1/7/64/4096);
       truncated  -- a half-written tail (cut inside an item), sent both as a
                     whole prefix and one-byte-at-a-time.
  4. Cross-check the one-shot envelope endpoint /v1/review/reconcile.
  5. Run a second, multi-view batch where one workpiece_id labels three crop
     windows from different cameras and one view is missing -> the report must
     mark that workpiece in incomplete_views.

Every replay asserts the exact reconciliation conclusions, and the whole vs
chunked vs truncated-prefix reports are compared on their semantic payload
(metrics/timing excluded). Writes a JSON evidence report and exits non-zero if
any check fails.

Examples:
    python3 examples/replay_review.py --base-url http://127.0.0.1:8000 --mode all
    python3 examples/replay_review.py --base-url http://api:8000 --mode all \
        --out /app/reports/review_replay_report.json
"""
from __future__ import annotations

import argparse
import base64
import http.client
import json
import platform
import sys
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Fixture / crop request (same deterministic fixture as examples/call_api.py)
# ---------------------------------------------------------------------------

def build_crop_request(manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = manifest_path.parent
    frames = []
    for fr in manifest["frames"]:
        y = (base / fr["y_file"]).read_bytes()
        uv = (base / fr["uv_file"]).read_bytes()
        frames.append({
            "frame_id": fr["frame_id"],
            "width": fr["width"],
            "height": fr["height"],
            "y_stride": fr["y_stride"],
            "uv_stride": fr["uv_stride"],
            "y": base64.b64encode(y).decode("ascii"),
            "uv": base64.b64encode(uv).decode("ascii"),
        })
    crops = [dict(c) for c in manifest["crops"]]
    return {"frames": frames, "crops": crops}


def relabel_multiview(req: dict) -> list[str]:
    """Relabel the 15 fixture crops into 6 workpieces with repeated ids so the
    same workpiece spans several camera views. Returns the new id list."""
    relabel = {
        0: "WP-MV-A",   # cam-c-f3 sparse window
        4: "WP-MV-A",   # cam-b-f2 overlap window
        9: "WP-MV-A",   # cam-a-f1 tiny odd-origin window
        1: "WP-MV-B",   # cam-c-f3
        5: "WP-MV-B",   # cam-b-f2
        13: "WP-MV-B",  # cam-d-f4 padded window
    }
    ids = []
    for i, crop in enumerate(req["crops"]):
        wid = relabel.get(i, f"WP-SOLO-{i:02d}")
        crop["workpiece_id"] = wid
        ids.append(wid)
    return ids


# ---------------------------------------------------------------------------
# Minimal HTTP client (http.client gives exact write/chunk control)
# ---------------------------------------------------------------------------

class HttpClient:
    def __init__(self, base_url: str, timeout: float = 180.0):
        parts = urllib.parse.urlsplit(base_url)
        self.host = parts.hostname or "127.0.0.1"
        self.port = parts.port or (443 if parts.scheme == "https" else 80)
        self.scheme = parts.scheme
        self.timeout = timeout

    def _conn(self) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port,
                                              timeout=self.timeout)
        return http.client.HTTPConnection(self.host, self.port,
                                          timeout=self.timeout)

    def post_json(self, path: str, payload: dict) -> tuple[int, dict]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn = self._conn()
        try:
            conn.request("POST", path, body=body,
                         headers={"Content-Type": "application/json; charset=utf-8"})
            resp = conn.getresponse()
            raw = resp.read()
            status = resp.status
        finally:
            conn.close()
        try:
            return status, json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            raise RuntimeError(f"POST {path} -> HTTP {status}, non-JSON: "
                               f"{raw[:500]!r}")

    def post_raw(self, path: str, body: bytes, chunk_size: int | None = None,
                 content_type: str = "application/json; charset=utf-8") -> tuple[int, dict, float]:
        """Send ``body`` with explicit write chunking; returns status, JSON, ms."""
        conn = self._conn()
        t0 = time.perf_counter()
        try:
            conn.putrequest("POST", path)
            conn.putheader("Content-Type", content_type)
            conn.putheader("Content-Length", str(len(body)))
            conn.endheaders()
            if chunk_size is None or chunk_size <= 0 or chunk_size >= len(body):
                conn.send(body)
            else:
                for i in range(0, len(body), chunk_size):
                    conn.send(body[i:i + chunk_size])
            resp = conn.getresponse()
            raw = resp.read()
            status = resp.status
        finally:
            conn.close()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        try:
            return status, json.loads(raw.decode("utf-8")), elapsed_ms
        except json.JSONDecodeError:
            raise RuntimeError(f"POST {path} -> HTTP {status}, non-JSON: "
                               f"{raw[:500]!r}")


# ---------------------------------------------------------------------------
# Scenario construction
# ---------------------------------------------------------------------------

def big_conf(n: int = 9000) -> list[float]:
    return [round(0.000001 * ((i * 37) % 1_000_000), 6) for i in range(n)]


def fixture_scenario_parts() -> list[str]:
    """One JSON object string per array element, in deliberately shuffled order.

    Indices refer to the 15 crop positions from fixtures/manifest.json:
      0 WP-SPARSE-01  1 WP-SPARSE-02  2 WP-SPARSE-03  3 WP-SPARSE-04
      4 WP-OVL-01     5 WP-OVL-02     6 WP-OVL-03     7 WP-OVL-04
      8 WP-OVL-05     9 WP-TINY-01     10 WP-TINY-02    11 WP-TINY-03
      12 WP-PAD-01    13 WP-PAD-02     14 WP-DUP-01
    """
    items = [
        {"seq": 0, "workpiece_id": "WP-SPARSE-01", "verdict": 1,
         "conf": [0.97, 0.95, 0.91, 0.88]},
        {"seq": 5, "workpiece_id": "WP-OVL-02", "verdict": 0,
         "conf": [0.02, 0.05]},
        {"seq": 10, "workpiece_id": "WP-TINY-02", "verdict": 1, "conf": big_conf()},
        {"seq": 2, "workpiece_id": "WP-SPARSE-03", "verdict": 1},
        {"seq": 2, "workpiece_id": "WP-SPARSE-03", "verdict": 1},  # exact dup
        {"seq": 14, "workpiece_id": "WP-DUP-01", "verdict": 1},
        {"seq": 3, "workpiece_id": "WP-SPARSE-04", "verdict": 0},
        {"seq": 3, "workpiece_id": "WP-SPARSE-04", "verdict": 1},   # conflict
        {"seq": 4, "workpiece_id": "WP-OVL-MISMATCH", "verdict": 1},  # mismatch
        {"seq": 6, "workpiece_id": "WP-OVL-03", "verdict": 1},
        {"seq": 7, "workpiece_id": "WP-OVL-04", "verdict": 0},
        {"seq": 9, "workpiece_id": "WP-TINY-01", "verdict": 1},
        {"seq": 11, "workpiece_id": "WP-TINY-03", "verdict": 0},
        {"seq": 12, "workpiece_id": "WP-PAD-01", "verdict": 1},
        {"seq": 13, "workpiece_id": "WP-PAD-02", "verdict": 0},
        {"seq": 15, "workpiece_id": "WP-EXTRA-15", "verdict": 1},   # OOM (N=15)
        {"seq": 99, "workpiece_id": "WP-GHOST-99", "verdict": 0},  # OOM
    ]
    return [json.dumps(it, ensure_ascii=False) for it in items]


FULL_EXPECT = {
    "usable_seqs": [0, 2, 5, 6, 7, 9, 10, 11, 12, 13, 14],
    "rerun_seqs": [1, 3, 4, 8],          # 1 missing (never sent), 3 conflict,
                                         # 4 mismatch, 8 missing
    "oom_seqs": [15, 99],
    "incomplete_ids": ["WP-SPARSE-02", "WP-SPARSE-04", "WP-OVL-01", "WP-OVL-05"],
}

# Truncation: keep the first 6 complete parts (seqs 0,5,10,2,2,14), cut the
# 7th part (seq 3, verdict 0) in half.
TRUNC_K = 6


def trunc_prefix(parts: list[str]) -> bytes:
    cut_part = parts[TRUNC_K][: max(24, len(parts[TRUNC_K]) // 2)]
    return ("[" + ",".join(parts[:TRUNC_K]) + "," + cut_part).encode("utf-8")


TRUNC_EXPECT = {
    "preserved_items": TRUNC_K,
    "usable_seqs": [0, 2, 5, 10, 14],
    "must_rerun": [1, 3, 4, 8],
}


def multiview_scenario() -> tuple[list[str], bytes, dict]:
    ids = None  # filled from the relabeled crop response by caller
    items = [
        {"seq": 0, "workpiece_id": "WP-MV-A", "verdict": 1},   # A view cam-c
        {"seq": 1, "workpiece_id": "WP-MV-B", "verdict": 1},   # B view cam-c
        {"seq": 2, "workpiece_id": "WP-SOLO-02", "verdict": 0},
        {"seq": 3, "workpiece_id": "WP-SOLO-03", "verdict": 1},
        # seq 4 = WP-MV-A cam-b view: deliberately MISSING
        {"seq": 5, "workpiece_id": "WP-MV-B", "verdict": 0},   # B view cam-b
        {"seq": 6, "workpiece_id": "WP-SOLO-06", "verdict": 1},
        {"seq": 7, "workpiece_id": "WP-SOLO-07", "verdict": 1},
        {"seq": 8, "workpiece_id": "WP-SOLO-08", "verdict": 0},
        {"seq": 9, "workpiece_id": "WP-MV-A", "verdict": 1},   # A view cam-a
        {"seq": 10, "workpiece_id": "WP-SOLO-10", "verdict": 1},
        {"seq": 11, "workpiece_id": "WP-SOLO-11", "verdict": 0},
        {"seq": 12, "workpiece_id": "WP-SOLO-12", "verdict": 1},
        {"seq": 13, "workpiece_id": "WP-MV-B", "verdict": 1},   # B view cam-d
        {"seq": 14, "workpiece_id": "WP-SOLO-14", "verdict": 0},
    ]
    body = json.dumps(items, ensure_ascii=False).encode("utf-8")
    expect = {
        "incomplete_ids": ["WP-MV-A"],
        "mv_a_unavailable": [4],
        "rerun_seqs": [4],
    }
    return ids or [], body, expect


def semantic(report: dict) -> dict:
    """Transport-independent conclusion payload."""
    return {
        "result_status": report["result_status"],
        "truncated": report["truncated"],
        "usable": report["usable"],
        "rerun": report["rerun"],
        "out_of_manifest": report["out_of_manifest"],
        "incomplete_views": report["incomplete_views"],
        "stats": report["stats"],
    }


def check(name: str, cond: bool, detail: str, results: list[dict]) -> bool:
    results.append({"case": name, "pass": bool(cond), "detail": detail})
    flag = "PASS" if cond else "FAIL"
    print(f"  [{flag}] {name}: {detail}")
    return bool(cond)


# ---------------------------------------------------------------------------
# Main replay
# ---------------------------------------------------------------------------

def run(base_url: str, manifest_path: Path, out_path: Path, mode: str,
        chunk_size: int) -> int:
    http = HttpClient(base_url)
    checks: list[dict] = []
    evidence: dict = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_url": base_url,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "modes": [],
        "checks": checks,
    }
    all_ok = True

    print(f"[replay] base_url={base_url} mode={mode}")

    # --- Step 1: real crop response -> manifest ---------------------------
    print("[1] POST /v1/nv12/batch-crops (fixture, 15 crops) ...")
    crop_req = build_crop_request(manifest_path)
    t0 = time.perf_counter()
    status, crop_resp = http.post_json("/v1/nv12/batch-crops", crop_req)
    crop_ms = (time.perf_counter() - t0) * 1000
    if not check("crop-api-200", status == 200 and crop_resp.get("ok"),
                 f"HTTP {status}, batch_size={crop_resp.get('batch_size')}, "
                 f"native_ms={crop_resp.get('native_ms'):.2f}"
                 if isinstance(crop_resp.get("native_ms"), (int, float))
                 else f"HTTP {status}", checks):
        evidence["fatal"] = "crop API unavailable; cannot derive manifest"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        return 2
    manifest_ids = crop_resp["workpiece_ids"]
    check("manifest-from-crop-response", len(manifest_ids) == 15
          and manifest_ids[0] == "WP-SPARSE-01"
          and manifest_ids[-1] == "WP-DUP-01",
          f"{len(manifest_ids)} ids, first={manifest_ids[0]}, last={manifest_ids[-1]}",
          checks)
    evidence["crop_call_ms"] = round(crop_ms, 1)
    evidence["manifest_ids"] = manifest_ids

    parts = fixture_scenario_parts()
    full_body = ("[" + ",".join(parts) + "]").encode("utf-8")
    trunc_body = trunc_prefix(parts)
    print(f"[2] scenario bodies: full={len(full_body)} B "
          f"(conf tail ~{len(big_conf())} numbers), trunc-prefix={len(trunc_body)} B")

    def new_session(ids: list[str], label: str) -> str:
        st, resp = http.post_json("/v1/review/sessions",
                                  {"workpiece_ids": ids, "source":
                                   "examples/replay_review.py"})
        assert st == 200 and resp.get("session_id"), (st, resp)
        print(f"    session {label}: {resp['session_id'][:12]}... "
              f"({resp['workpiece_count']} windows)")
        return resp["session_id"]

    whole_report = None

    # --- Mode: whole block --------------------------------------------------
    if mode in ("all", "whole"):
        print("[3] WHOLE-BLOCK replay (one HTTP write) ...")
        sid = new_session(manifest_ids, "whole")
        status, rep, ms = http.post_raw(
            f"/v1/review/sessions/{sid}/results", full_body, chunk_size=None)
        evidence["modes"].append({"transport": "whole", "http_status": status,
                                  "client_ms": round(ms, 2),
                                  "metrics": rep.get("metrics")})
        all_ok &= check("whole-http-200", status == 200 and rep.get("ok"),
                        f"HTTP {status}, client {ms:.1f} ms", checks)
        whole_report = rep
        all_ok &= check(
            "whole-usable-order",
            [u["seq"] for u in rep["usable"]] == FULL_EXPECT["usable_seqs"],
            f"usable seqs={[u['seq'] for u in rep['usable']]}", checks)
        all_ok &= check(
            "whole-rerun-order",
            [r["seq"] for r in rep["rerun"]] == FULL_EXPECT["rerun_seqs"],
            f"rerun seqs={[r['seq'] for r in rep['rerun']]} "
            f"reasons={[r['reasons'] for r in rep['rerun']]}", checks)
        oom = sorted(e["seq"] for e in rep["out_of_manifest"])
        all_ok &= check("whole-out-of-manifest", oom == FULL_EXPECT["oom_seqs"],
                        f"out_of_manifest seqs={oom}", checks)
        incomplete = [v["workpiece_id"] for v in rep["incomplete_views"]]
        all_ok &= check("whole-incomplete-views",
                        incomplete == FULL_EXPECT["incomplete_ids"],
                        f"incomplete={incomplete}", checks)
        dup_win = rep["windows"][2]
        all_ok &= check("whole-duplicate-once",
                        dup_win["state"] == "usable"
                        and dup_win["observed"]["occurrences"] == 2
                        and dup_win["observed"]["duplicate_collapsed"] == 1,
                        f"seq2 occurrences={dup_win['observed']['occurrences']} "
                        f"collapsed={dup_win['observed']['duplicate_collapsed']}",
                        checks)
        big_win = rep["windows"][10]
        all_ok &= check("whole-big-conf-verified",
                        big_win["confidence"] is not None
                        and big_win["confidence"]["count"] == len(big_conf())
                        and big_win["confidence"]["invalid_tokens"] == 0,
                        f"seq10 conf count={big_win['confidence']['count']} "
                        f"digest={big_win['confidence']['digest'][:16]}...",
                        checks)
        m = rep.get("metrics", {})
        all_ok &= check("whole-metrics-present",
                        m.get("temp_spool_bytes") == len(full_body)
                        and m.get("finalize_ms", -1) >= 0
                        and m.get("parse_peak_bytes", 0) > 0
                        and m.get("temp_peak_bytes", 0) >= len(full_body),
                        f"finalize={m.get('finalize_ms')} ms, "
                        f"parse_peak={m.get('parse_peak_bytes')} B, "
                        f"temp={m.get('temp_spool_bytes')} B, "
                        f"temp_peak={m.get('temp_peak_bytes')} B", checks)

        # --- Envelope one-shot cross-check ---------------------------------
        print("[4] ENVELOPE /v1/review/reconcile cross-check ...")
        env_body = json.dumps({"workpiece_ids": manifest_ids,
                               "results": json.loads(full_body)},
                              ensure_ascii=False).encode("utf-8")
        status, env_rep, ms = http.post_raw("/v1/review/reconcile", env_body)
        evidence["modes"].append({"transport": "envelope-whole",
                                  "http_status": status, "client_ms": round(ms, 2),
                                  "metrics": env_rep.get("metrics")})
        all_ok &= check("envelope-http-200", status == 200 and env_rep.get("ok"),
                        f"HTTP {status}", checks)
        if whole_report is not None:
            all_ok &= check("envelope-semantic-equals-session",
                            semantic(env_rep) == semantic(whole_report),
                            "envelope report semantic payload == session report",
                            checks)

    # --- Mode: byte-by-byte --------------------------------------------------
    if mode in ("all", "byte"):
        print(f"[5] BYTE-BY-BYTE replay (chunk_size={chunk_size}) ...")
        sid = new_session(manifest_ids, "byte")
        status, byte_rep, ms = http.post_raw(
            f"/v1/review/sessions/{sid}/results", full_body,
            chunk_size=chunk_size)
        evidence["modes"].append({"transport": f"byte-chunk-{chunk_size}",
                                  "http_status": status, "client_ms": round(ms, 2),
                                  "metrics": byte_rep.get("metrics")})
        all_ok &= check("byte-http-200", status == 200 and byte_rep.get("ok"),
                        f"HTTP {status}, client {ms:.1f} ms", checks)
        if whole_report is not None:
            all_ok &= check("byte-conclusion-equals-whole",
                            semantic(byte_rep) == semantic(whole_report),
                            f"1-byte split conclusion identical to whole block "
                            f"({len(full_body)} bytes)", checks)
        else:
            all_ok &= check(
                "byte-usable-order",
                [u["seq"] for u in byte_rep["usable"]] == FULL_EXPECT["usable_seqs"],
                f"usable seqs={[u['seq'] for u in byte_rep['usable']]}", checks)

        # Chunk-size matrix: every granularity must reach the same conclusion.
        if mode == "all":
            for cs in (7, 64, 4096):
                sid_c = new_session(manifest_ids, f"chunk{cs}")
                st, rep_c, ms_c = http.post_raw(
                    f"/v1/review/sessions/{sid_c}/results", full_body,
                    chunk_size=cs)
                same = whole_report is not None and semantic(rep_c) == semantic(whole_report)
                evidence["modes"].append({"transport": f"chunk-{cs}",
                                          "http_status": st,
                                          "client_ms": round(ms_c, 2),
                                          "semantic_match_whole": same})
                all_ok &= check(f"chunk{cs}-invariance", st == 200 and same,
                                f"chunk_size={cs}: semantic == whole", checks)

    # --- Mode: truncated tail ----------------------------------------------
    if mode in ("all", "truncated"):
        print("[6] TRUNCATED-TAIL replay (half-written JSON) ...")
        sid = new_session(manifest_ids, "trunc-block")
        status, tr_rep, ms = http.post_raw(
            f"/v1/review/sessions/{sid}/results", trunc_body, chunk_size=None)
        evidence["modes"].append({"transport": "truncated-whole-prefix",
                                  "http_status": status, "client_ms": round(ms, 2),
                                  "body_bytes": len(trunc_body),
                                  "metrics": tr_rep.get("metrics")})
        all_ok &= check("trunc-http-200", status == 200 and tr_rep.get("ok"),
                        f"HTTP {status} (partial report is still 200)", checks)
        all_ok &= check("trunc-flagged",
                        tr_rep.get("truncated") is True
                        and tr_rep.get("result_status") == "truncated"
                        and bool(tr_rep.get("truncation", {}).get("reason")),
                        f"truncation={tr_rep.get('truncation')}", checks)
        all_ok &= check("trunc-preserved-count",
                        tr_rep["truncation"]["complete_items_preserved"]
                        == TRUNC_EXPECT["preserved_items"],
                        f"complete_items_preserved="
                        f"{tr_rep['truncation']['complete_items_preserved']}",
                        checks)
        all_ok &= check("trunc-usable-prefix",
                        [u["seq"] for u in tr_rep["usable"]]
                        == TRUNC_EXPECT["usable_seqs"],
                        f"usable seqs={[u['seq'] for u in tr_rep['usable']]}",
                        checks)
        rerun_seqs = [r["seq"] for r in tr_rep["rerun"]]
        all_ok &= check("trunc-rerun-covers-unreceived",
                        all(s in rerun_seqs for s in TRUNC_EXPECT["must_rerun"]),
                        f"rerun seqs={rerun_seqs}", checks)

        # Same truncated prefix streamed one byte at a time -> same conclusion.
        sid_t = new_session(manifest_ids, "trunc-byte")
        st2, tr_byte, ms2 = http.post_raw(
            f"/v1/review/sessions/{sid_t}/results", trunc_body, chunk_size=1)
        evidence["modes"].append({"transport": "truncated-byte-prefix",
                                  "http_status": st2, "client_ms": round(ms2, 2),
                                  "body_bytes": len(trunc_body)})
        all_ok &= check("trunc-byte-split-identical",
                        st2 == 200
                        and semantic(tr_byte) == semantic(tr_rep),
                        "truncated prefix byte-split conclusion == block prefix",
                        checks)

    # --- Multi-view workpiece scenario -------------------------------------
    if mode == "all":
        print("[7] MULTI-VIEW scenario (same workpiece across 3 cameras) ...")
        mv_req = build_crop_request(manifest_path)
        mv_ids = relabel_multiview(mv_req)
        st, mv_crop = http.post_json("/v1/nv12/batch-crops", mv_req)
        all_ok &= check("multiview-crop-200", st == 200
                        and mv_crop.get("workpiece_ids") == mv_ids,
                        f"relabeled crop response returns {len(mv_ids)} ids "
                        f"with repeats", checks)
        _, mv_body, mv_expect = multiview_scenario()
        sid_mv = new_session(mv_ids, "multiview")
        st, mv_rep, ms = http.post_raw(
            f"/v1/review/sessions/{sid_mv}/results", mv_body, chunk_size=64)
        evidence["modes"].append({"transport": "multiview-chunk64",
                                  "http_status": st, "client_ms": round(ms, 2),
                                  "metrics": mv_rep.get("metrics")})
        inc = {v["workpiece_id"]: v for v in mv_rep.get("incomplete_views", [])}
        all_ok &= check("multiview-incomplete-marked",
                        st == 200 and list(inc) == mv_expect["incomplete_ids"]
                        and inc["WP-MV-A"]["unavailable_seqs"]
                        == mv_expect["mv_a_unavailable"],
                        f"incomplete_views={mv_rep.get('incomplete_views')}",
                        checks)
        all_ok &= check("multiview-rerun-list",
                        [r["seq"] for r in mv_rep["rerun"]]
                        == mv_expect["rerun_seqs"],
                        f"rerun={[r['seq'] for r in mv_rep['rerun']]}", checks)

    evidence["all_pass"] = all_ok
    evidence["summary"] = {
        "total_checks": len(checks),
        "passed": sum(1 for c in checks if c["pass"]),
        "failed": sum(1 for c in checks if not c["pass"]),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"\n[replay] {evidence['summary']['passed']}/{evidence['summary']['total_checks']} "
          f"checks passed; evidence -> {out_path}")
    if not all_ok:
        print("[replay] FAILURES present", file=sys.stderr)
        return 1
    print("[replay] PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--manifest", default=str(ROOT / "fixtures" / "manifest.json"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "review_replay_report.json"))
    ap.add_argument("--mode", choices=["all", "whole", "byte", "truncated"],
                    default="all")
    ap.add_argument("--chunk-size", type=int, default=1,
                    help="chunk size (bytes) for the byte replay (default 1)")
    args = ap.parse_args()
    return run(args.base_url.rstrip("/"), Path(args.manifest), Path(args.out),
               args.mode, args.chunk_size)


if __name__ == "__main__":
    raise SystemExit(main())

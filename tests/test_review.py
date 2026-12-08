# -*- coding: utf-8 -*-
"""Tests for the review-result reconciliation API and its streaming parser.

Covers every clause of the task:
- zero-based seq / workpiece_id / 0-1 verdict items, optional conf arrays;
- out-of-order input; same (window, verdict) duplicate counted once;
- verdict conflict / workpiece mismatch / missing -> rerun in original order;
- out-of-manifest seq reported separately (including negative / missing seq);
- truncated tail flags truncation and keeps earlier verified items;
- workpieces with repeated ids (multiple camera views) marked incomplete;
- byte-split invariance (exhaustive split sweep on small bodies, chunk-size
  matrix + one-byte feeding on larger bodies, split inside multibyte UTF-8);
- >64 KiB confidence arrays still verified with bounded parse memory;
- HTTP session + one-shot envelope endpoints, metrics contract, error codes.
"""
from __future__ import annotations

import hashlib
import json
import tracemalloc

import pytest

from app.review_engine import reconcile
from app.review_parser import (
    StreamingReviewParser,
    parse_result_array_bytes,
    parse_result_array_file,
)

# ---------------------------------------------------------------------------
# Fixtures / builders
# ---------------------------------------------------------------------------

MANIFEST = ["WP-000", "WP-001", "WP-002", "WP-003", "WP-004"]


def make_items():
    """A scenario exercising every rule; array order is deliberately shuffled."""
    return [
        # seq 2: good, with confidence array
        {"seq": 2, "workpiece_id": "WP-002", "verdict": 1,
         "conf": [0.91, 0.88, 0.77]},
        # seq 0: good + exact duplicate same verdict (count once)
        {"seq": 0, "workpiece_id": "WP-000", "verdict": 1},
        {"seq": 0, "workpiece_id": "WP-000", "verdict": 1},
        # seq 1: conflict (0 then 1)
        {"seq": 1, "workpiece_id": "WP-001", "verdict": 0},
        {"seq": 1, "workpiece_id": "WP-001", "verdict": 1},
        # seq 3: workpiece mismatch
        {"seq": 3, "workpiece_id": "WP-FAKE", "verdict": 0},
        # seq 4: good (no conf)
        {"seq": 4, "workpiece_id": "WP-004", "verdict": 0},
        # out-of-manifest sequences
        {"seq": 5, "workpiece_id": "WP-EXTRA", "verdict": 1},
        {"seq": 99, "workpiece_id": "WP-GHOST", "verdict": 0},
        {"seq": -1, "workpiece_id": "WP-NEG", "verdict": 1},
        # unmappable item (missing seq)
        {"workpiece_id": "WP-NOSEQ", "verdict": 0},
    ]


def body_bytes(items=None, manifest=None, envelope=False) -> bytes:
    items = make_items() if items is None else items
    if envelope:
        return json.dumps({"workpiece_ids": manifest or MANIFEST,
                           "results": items}, ensure_ascii=False).encode("utf-8")
    return json.dumps(items, ensure_ascii=False).encode("utf-8")


def semantic_payload(report: dict) -> dict:
    """Fields whose value must be independent of transport chunking/metrics."""
    return {
        "result_status": report["result_status"],
        "truncated": report["truncated"],
        "usable": report["usable"],
        "rerun": report["rerun"],
        "out_of_manifest": report["out_of_manifest"],
        "incomplete_views": report["incomplete_views"],
        "stats": report["stats"],
        "windows": [
            {k: w[k] for k in ("seq", "workpiece_id", "state", "verdict",
                               "reasons", "confidence", "observed")}
            for w in report["windows"]
        ],
    }


# ---------------------------------------------------------------------------
# Parser unit tests
# ---------------------------------------------------------------------------

def test_parser_extracts_shuffled_items_and_conf_stats():
    rep = parse_result_array_bytes(body_bytes())
    assert rep.complete is True
    assert rep.truncated is False
    assert rep.error is None
    assert len(rep.items) == len(make_items())

    by_ordinal = {it.ordinal: it for it in rep.items}
    first = by_ordinal[0]
    assert first.seq == 2 and first.workpiece_id == "WP-002" and first.verdict == 1
    assert first.conf is not None
    assert first.conf.count == 3
    assert first.conf.min == 0.77 and first.conf.max == 0.91
    assert abs(first.conf._sum - 2.56) < 1e-9
    expected_digest = hashlib.blake2b(
        b"0.91\x1f0.88\x1f0.77\x1f", digest_size=8).hexdigest()
    assert first.conf.digest == expected_digest
    # Duplicate item parsed independently.
    dupes = [it for it in rep.items if it.seq == 0]
    assert len(dupes) == 2 and all(it.verdict == 1 for it in dupes)


def test_exhaustive_two_chunk_split_sweep_small_body():
    data = body_bytes()
    baseline = parse_result_array_bytes(data)
    base_sig = [(it.ordinal, it.seq, it.workpiece_id, it.verdict,
                 it.conf.to_dict() if it.conf else None, list(it.errors))
                for it in baseline.items]
    for split in range(len(data) + 1):
        p = StreamingReviewParser()
        p.feed_bytes(data[:split])
        p.feed_bytes(data[split:])
        rep = p.finish()
        sig = [(it.ordinal, it.seq, it.workpiece_id, it.verdict,
                it.conf.to_dict() if it.conf else None, list(it.errors))
               for it in rep.items]
        assert sig == base_sig, f"split at byte {split} changed parse"
        assert rep.complete == baseline.complete
        assert rep.error == baseline.error


def test_one_byte_at_a_time_with_cjk_ids_and_escapes():
    data = json.dumps([
        {"seq": 0, "workpiece_id": "工件-甲", "verdict": 1,
         "note": "转义\n制表\t引号\"反斜杠\\", "conf": [0.1, 0.2]},
        {"seq": 1, "workpiece_id": "WP-乙", "verdict": 0},
    ], ensure_ascii=False).encode("utf-8")
    p = StreamingReviewParser()
    for i in range(0, len(data), 1):
        p.feed_bytes(data[i:i + 1])
    rep = p.finish()
    assert rep.complete, rep.error
    assert rep.items[0].workpiece_id == "工件-甲"
    assert rep.items[1].workpiece_id == "WP-乙"
    assert rep.items[0].conf.count == 2


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 16, 64, 4096, 65535, 65536, 65537])
def test_chunk_size_matrix_with_large_conf_array(chunk_size):
    values = [round(0.01 * (i % 97), 4) for i in range(12000)]  # ~70-90 KiB
    data = json.dumps([
        {"seq": 0, "workpiece_id": "WP-BIG", "verdict": 1, "conf": values},
        {"seq": 1, "workpiece_id": "WP-OK", "verdict": 0},
    ]).encode("utf-8")
    p = StreamingReviewParser()
    for i in range(0, len(data), chunk_size):
        p.feed_bytes(data[i:i + chunk_size])
    rep = p.finish()
    assert rep.complete, rep.error
    assert rep.items[0].conf.count == len(values)
    assert rep.items[0].conf.range_violations == 0
    assert rep.items[1].verdict == 0

    # Whole-block reference must agree.
    ref = parse_result_array_bytes(data)
    assert rep.items[0].conf.digest == ref.items[0].conf.digest
    assert rep.items[0].conf.to_dict() == ref.items[0].conf.to_dict()


def test_truncated_tail_keeps_only_closed_items():
    items = make_items()
    parts = [json.dumps(it, ensure_ascii=False) for it in items]
    full = ("[" + ",".join(parts) + "]").encode("utf-8")
    # Cut inside item ordinal 3 (the conflict pair's first item) at 40%.
    prefix = ("[" + ",".join(parts[:3]) + "," + parts[3][: len(parts[3]) // 2]).encode()
    rep = parse_result_array_bytes(prefix)
    assert rep.truncated is True
    assert rep.complete is False
    assert rep.error is None
    assert rep.truncation_reason  # pointed out
    # Only the first three objects are fully closed.
    assert [it.ordinal for it in rep.items] == [0, 1, 2]
    # Array order is shuffled: ordinal0 -> seq2, ordinals1/2 -> the seq0 dup pair.
    assert [it.seq for it in rep.items] == [2, 0, 0]

    out = reconcile(MANIFEST, rep)
    assert out["result_status"] == "truncated"
    assert out["truncation"]["complete_items_preserved"] == 3
    usable_seqs = {u["seq"] for u in out["usable"]}
    # ordinal 0 -> seq2 good; ordinal1/2 -> seq0 good (one is the duplicate)
    assert usable_seqs == {0, 2}
    rerun_seqs = {r["seq"] for r in out["rerun"]}
    assert rerun_seqs == {1, 3, 4}  # everything not preserved is rerun


def test_truncation_split_inside_multibyte_utf8():
    data = json.dumps([{"seq": 0, "workpiece_id": "工件", "verdict": 1}
                       ], ensure_ascii=False).encode("utf-8")
    # Cut the CJK string at a byte that splits a 3-byte char.
    cut = data.index("工".encode("utf-8")) + 1  # only first byte of 工
    rep = parse_result_array_bytes(data[:cut])
    assert rep.truncated is True
    assert rep.items == []  # object never closed


def test_malformed_json_stops_cleanly_and_keeps_prior_items():
    good = json.dumps({"seq": 0, "workpiece_id": "WP-000", "verdict": 1})
    data = ("[" + good + ', {"seq": 1, "workpiece_id": "WP-001", "verdict": '
            'BADTOKEN}, {"seq": 2} ]').encode("utf-8")
    rep = parse_result_array_bytes(data)
    assert rep.error is not None
    assert rep.complete is False
    # The first good item is preserved; the broken object is not emitted.
    assert len(rep.items) == 1
    assert rep.items[0].seq == 0


def test_envelope_mode_extracts_manifest_and_results():
    data = body_bytes(envelope=True)
    rep = parse_result_array_bytes(data, mode="envelope")
    assert rep.complete is True
    assert rep.manifest_complete is True
    assert rep.manifest == MANIFEST
    assert len(rep.items) == len(make_items())


def test_leading_utf8_bom_is_ignored():
    data = b"\xef\xbb\xbf" + json.dumps(
        [{"seq": 0, "workpiece_id": "WP-000", "verdict": 1}]).encode("utf-8")
    rep = parse_result_array_bytes(data)
    assert rep.complete, rep.error
    assert rep.items[0].workpiece_id == "WP-000"
    # BOM split across the first two feeds must still be tolerated.
    p = StreamingReviewParser()
    p.feed_bytes(data[:2])
    p.feed_bytes(data[2:])
    rep2 = p.finish()
    assert rep2.complete and rep2.items[0].verdict == 1


def test_conf_over_64k_file_driver_peak_memory_bounded(tmp_path):
    """A >64 KiB conf array must parse with memory that does not scale with it."""
    values_small = [0.5 for _ in range(2000)]          # ~10 KiB text
    values_big = [0.5 + (i % 50) / 100.0 for i in range(120000)]  # ~1.2 MiB
    for label, values, max_peak in (("small", values_small, 4 * 1024 * 1024),
                                    ("big", values_big, 8 * 1024 * 1024)):
        data = json.dumps([
            {"seq": 0, "workpiece_id": "WP-000", "verdict": 1, "conf": values},
        ]).encode("utf-8")
        path = tmp_path / f"conf-{label}.json"
        path.write_bytes(data)
        tracemalloc.start(1)
        try:
            rep = parse_result_array_file(str(path), block_size=64 * 1024)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert rep.complete, rep.error
        assert rep.items[0].conf.count == len(values)
        # Peak traced Python memory stays a few MiB at most regardless of the
        # array length (the body itself lives on disk, not in parser state).
        assert peak < max_peak, (label, peak)
        if label == "big":
            assert len(data) > 64 * 1024


# ---------------------------------------------------------------------------
# Reconciliation engine tests
# ---------------------------------------------------------------------------

def test_reconcile_all_good_reorders_to_manifest_order():
    manifest = ["A", "B", "C"]
    items = [
        {"seq": 2, "workpiece_id": "C", "verdict": 0},
        {"seq": 0, "workpiece_id": "A", "verdict": 1},
        {"seq": 1, "workpiece_id": "B", "verdict": 1},
    ]
    rep = parse_result_array_bytes(json.dumps(items).encode())
    out = reconcile(manifest, rep)
    assert out["result_status"] == "complete"
    assert [u["seq"] for u in out["usable"]] == [0, 1, 2]
    assert [u["workpiece_id"] for u in out["usable"]] == ["A", "B", "C"]
    assert [u["verdict"] for u in out["usable"]] == [1, 1, 0]
    assert out["rerun"] == []
    assert out["stats"]["usable_windows"] == 3


def test_duplicate_same_window_same_verdict_counts_once():
    manifest = ["A"]
    items = [
        {"seq": 0, "workpiece_id": "A", "verdict": 1},
        {"seq": 0, "workpiece_id": "A", "verdict": 1},
        {"seq": 0, "workpiece_id": "A", "verdict": 1},
    ]
    rep = parse_result_array_bytes(json.dumps(items).encode())
    out = reconcile(manifest, rep)
    assert len(out["usable"]) == 1
    w = out["windows"][0]
    assert w["state"] == "usable"
    assert w["observed"]["occurrences"] == 3
    assert w["observed"]["duplicate_collapsed"] == 2
    assert out["usable"][0]["duplicate_collapsed"] == 2


def test_conflict_mismatch_missing_and_out_of_manifest():
    rep = parse_result_array_bytes(body_bytes())
    out = reconcile(MANIFEST, rep)
    by_seq = {w["seq"]: w for w in out["windows"]}

    assert by_seq[0]["state"] == "usable" and by_seq[0]["verdict"] == 1
    assert by_seq[0]["observed"]["occurrences"] == 2  # duplicate pair

    assert by_seq[1]["state"] == "rerun"
    assert "VERDICT_CONFLICT" in by_seq[1]["reasons"]
    assert by_seq[1]["observed"]["distinct_verdicts"] == [0, 1]

    assert by_seq[2]["state"] == "usable" and by_seq[2]["verdict"] == 1

    assert by_seq[3]["state"] == "rerun"
    assert "WORKPIECE_MISMATCH" in by_seq[3]["reasons"]
    assert by_seq[3]["observed"]["reported_workpiece_ids"] == ["WP-FAKE"]

    assert by_seq[4]["state"] == "usable" and by_seq[4]["verdict"] == 0

    assert [r["seq"] for r in out["rerun"]] == [1, 3]  # original order
    assert [u["seq"] for u in out["usable"]] == [0, 2, 4]

    oob_seqs = {e["seq"] for e in out["out_of_manifest"]}
    assert {5, 99, -1, None} <= oob_seqs
    assert all("SEQ_OUT_OF_MANIFEST" in e["reasons"]
               for e in out["out_of_manifest"] if e["seq"] is not None)
    none_entry = next(e for e in out["out_of_manifest"] if e["seq"] is None)
    assert "SEQ_MISSING_OR_INVALID" in none_entry["reasons"]


def test_multi_view_workpiece_incomplete_views_grouping():
    # Same workpiece id appears at three crop positions (three cameras/views);
    # another workpiece has two views and is fully present.
    manifest = ["WP-MULTI", "WP-SOLO", "WP-MULTI", "WP-MULTI", "WP-DUAL", "WP-DUAL"]
    items = [
        {"seq": 0, "workpiece_id": "WP-MULTI", "verdict": 1},   # view 1 ok
        # seq 2 (WP-MULTI view 2) missing
        {"seq": 3, "workpiece_id": "WP-MULTI", "verdict": 0},   # view 3 ok
        {"seq": 1, "workpiece_id": "WP-SOLO", "verdict": 1},    # solo ok
        {"seq": 4, "workpiece_id": "WP-DUAL", "verdict": 1},
        {"seq": 5, "workpiece_id": "WP-DUAL", "verdict": 1},    # both dual ok
    ]
    rep = parse_result_array_bytes(json.dumps(items).encode())
    out = reconcile(manifest, rep)
    incomplete = {v["workpiece_id"]: v for v in out["incomplete_views"]}
    assert set(incomplete) == {"WP-MULTI"}
    mv = incomplete["WP-MULTI"]
    assert mv["view_seqs"] == [0, 2, 3]
    assert mv["unavailable_seqs"] == [2]
    assert mv["reasons"]["2"] == ["MISSING"]
    assert out["stats"]["incomplete_view_workpieces"] == 1
    assert [r["seq"] for r in out["rerun"]] == [2]


def test_truncated_engine_report_preserves_verified_prefix():
    items = make_items()
    parts = [json.dumps(it, ensure_ascii=False) for it in items]
    prefix = ("[" + ",".join(parts[:4])).encode()  # closes 4 objects then EOF
    rep = parse_result_array_bytes(prefix)
    assert rep.truncated
    out = reconcile(MANIFEST, rep)
    assert out["result_status"] == "truncated"
    assert out["truncation"]["complete_items_preserved"] == 4
    # First four array ordinals cover seq 2, seq0 x2, seq1 conflict pair start:
    # ordinal 3 is the first seq1 verdict (0); the conflict's second item is
    # in the dropped tail, so seq1 has only verdict 0 -> but it is a single
    # observation with correct id, hence usable here (the tail that would
    # conflict was never received).
    assert {u["seq"] for u in out["usable"]} == {0, 2, 1}
    assert out["windows"][1]["verdict"] == 0


# ---------------------------------------------------------------------------
# HTTP API tests (TestClient)
# ---------------------------------------------------------------------------

def _create_session(client, ids=None, payload=None):
    if payload is None:
        payload = {"workpiece_ids": MANIFEST if ids is None else ids}
    r = client.post("/v1/review/sessions", json=payload)
    assert r.status_code == 200, r.text
    return r.json()["session_id"]


def _post_results(client, sid, data: bytes, chunk_size: int | None = None,
                  content_type="application/json"):
    headers = {"Content-Type": content_type}
    if chunk_size is None:
        return client.post(
            f"/v1/review/sessions/{sid}/results", content=data, headers=headers)
    chunks = [data[i:i + chunk_size] for i in range(0, len(data), chunk_size)]
    return client.post(
        f"/v1/review/sessions/{sid}/results", content=iter(chunks), headers=headers)


def test_api_session_whole_block_report_and_metrics(client):
    sid = _create_session(client)
    data = body_bytes()
    r = _post_results(client, sid, data)
    assert r.status_code == 200, r.text
    rep = r.json()
    assert rep["ok"] is True
    assert rep["session_id"] == sid
    assert rep["manifest"]["count"] == len(MANIFEST)
    assert rep["result_status"] == "complete"
    assert [u["seq"] for u in rep["usable"]] == [0, 2, 4]
    assert [r_["seq"] for r_ in rep["rerun"]] == [1, 3]
    assert {e["seq"] for e in rep["out_of_manifest"]} >= {5, 99, -1, None}

    m = rep["metrics"]
    assert m["body_bytes"] == len(data)
    assert m["temp_spool_bytes"] == len(data)
    assert m["finalize_ms"] >= 0.0
    assert m["parse_peak_bytes"] > 0
    assert m["process_max_rss_bytes"] > 0
    assert m["temp_peak_bytes"] >= len(data)
    assert m["confidence_values_scanned"] == 3  # only seq2's conf in make_items


def test_api_byte_chunked_and_whole_conclusions_identical(client):
    data = body_bytes()
    sid_whole = _create_session(client)
    whole = _post_results(client, sid_whole, data).json()

    sid_byte = _create_session(client)
    byte_resp = _post_results(client, sid_byte, data, chunk_size=1)
    assert byte_resp.status_code == 200, byte_resp.text
    byte_rep = byte_resp.json()
    assert semantic_payload(byte_rep) == semantic_payload(whole)

    # A different chunk granularity must agree too.
    sid_7 = _create_session(client)
    seven = _post_results(client, sid_7, data, chunk_size=7).json()
    assert semantic_payload(seven) == semantic_payload(whole)


def test_api_truncated_tail_reports_truncation_and_keeps_good(client):
    items = make_items()
    parts = [json.dumps(it, ensure_ascii=False) for it in items]
    # Prefix ending inside a later item (ordinal 6 = out-of-manifest seq5).
    cut = ("[" + ",".join(parts[:6]) + "," + parts[6][:40]).encode("utf-8")
    sid = _create_session(client)
    r = _post_results(client, sid, cut, chunk_size=1)  # truncated AND byte-split
    assert r.status_code == 200, r.text
    rep = r.json()
    assert rep["truncated"] is True
    assert rep["result_status"] == "truncated"
    assert rep["truncation"]["at_bytes"] == len(cut)
    assert rep["truncation"]["complete_items_preserved"] == 6
    # Preserved complete items cover ordinals 0..5 -> seqs 2,0,0,1,1,3.
    assert {u["seq"] for u in rep["usable"]} == {0, 2}
    rerun_seqs = {r_["seq"] for r_ in rep["rerun"]}
    assert {1, 3, 4} <= rerun_seqs
    # Metrics still present for the truncated finalize path.
    assert rep["metrics"]["temp_spool_bytes"] == len(cut)
    assert rep["metrics"]["finalize_ms"] >= 0


def test_api_unknown_session_is_404_structured(client):
    r = _post_results(client, "does-not-exist", b"[]")
    assert r.status_code == 404
    err = r.json()["error"]
    assert err["code"] == "REVIEW_SESSION_NOT_FOUND"


def test_api_session_create_accepts_crop_response(client):
    r = client.post("/v1/review/sessions",
                   json={"crop_response": {"workpiece_ids": ["W1", "W2"],
                                           "tensor_b64": "ignored"}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["workpiece_count"] == 2
    assert body["source"] == "crop_response.workpiece_ids"


def test_api_session_create_requires_manifest(client):
    r = client.post("/v1/review/sessions", json={"nope": 1})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "MANIFEST_REQUIRED"


def test_api_reconcile_envelope_endpoint_and_alias(client):
    data = body_bytes(envelope=True)
    r1 = client.post("/v1/review/reconcile", content=data,
                     headers={"Content-Type": "application/json"})
    assert r1.status_code == 200, r1.text
    rep = r1.json()
    assert rep["session_id"] is None
    assert [u["seq"] for u in rep["usable"]] == [0, 2, 4]
    assert [r_["seq"] for r_ in rep["rerun"]] == [1, 3]

    r2 = client.post("/api/v1/review/reconcile", content=data,
                     headers={"Content-Type": "application/json"})
    assert r2.status_code == 200, r2.text
    assert semantic_payload(r2.json()) == semantic_payload(rep)


def test_api_reconcile_envelope_truncated_manifest_is_400(client):
    # Cut inside the workpiece_ids list (manifest before results).
    env = json.dumps({"workpiece_ids": ["WP-000", "WP-001", "WP-002"],
                      "results": []}).encode()
    cut = env[: env.index(b"WP-002") + 3]
    r = client.post("/v1/review/reconcile", content=cut,
                     headers={"Content-Type": "application/json"})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "MANIFEST_TRUNCATED"


def test_api_wrong_content_type_is_415(client):
    sid = _create_session(client)
    r = client.post(f"/v1/review/sessions/{sid}/results", content=b"[]",
                     headers={"Content-Type": "text/plain"})
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "UNSUPPORTED_CONTENT_TYPE"


def test_api_bad_json_session_body_is_400(client):
    r = client.post("/v1/review/sessions", content=b"{not json",
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "BAD_JSON"


def test_api_large_confidence_array_memory_metric_bounded(client):
    values = [round(0.1 + (i % 90) / 100.0, 4) for i in range(60000)]  # >64 KiB
    items = [
        {"seq": 0, "workpiece_id": "WP-000", "verdict": 1, "conf": values},
        {"seq": 1, "workpiece_id": "WP-001", "verdict": 0},
        {"seq": 2, "workpiece_id": "WP-002", "verdict": 1},
        {"seq": 3, "workpiece_id": "WP-003", "verdict": 0},
        {"seq": 4, "workpiece_id": "WP-004", "verdict": 1},
    ]
    data = json.dumps(items).encode()
    assert len(data) > 64 * 1024
    sid = _create_session(client)
    r = _post_results(client, sid, data)
    assert r.status_code == 200, r.text
    rep = r.json()
    assert rep["stats"]["confidence_values_scanned"] == len(values)
    w0 = rep["windows"][0]
    assert w0["confidence"]["count"] == len(values)
    # Request-local Python allocation peak must not scale with the array length.
    assert rep["metrics"]["parse_peak_bytes"] < 8 * 1024 * 1024, \
        rep["metrics"]["parse_peak_bytes"]
    assert rep["metrics"]["temp_spool_bytes"] == len(data)

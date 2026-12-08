#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Measure review-reconciliation overhead vs confidence-array size.

For each target serialized ``conf`` array size (including 0 = no conf), builds a
valid same-batch result array whose seq-0 item carries one confidence array of
that size (all other windows are plain 0/1 verdicts), posts it to a live
``/v1/review/sessions/{id}/results`` endpoint, and records the server-reported
metrics per run:

  * ``metrics.parse_peak_bytes``   -- tracemalloc request-local Python peak
                                     (must stay roughly flat as conf grows);
  * ``metrics.temp_spool_bytes`` / ``temp_peak_bytes`` -- spool file peak;
  * ``metrics.finalize_ms``        -- bytes-received -> list produced;
  * client wall time and conf value count / serialized size.

Writes a JSON report (default reports/review_overhead_report.json) with median
tables and a bounded-memory check, and prints a Markdown table. Exits 1 if the
parse-memory bound is exceeded (regression guard); timing is informational.

Examples:
    python3 tools/bench_review.py --base-url http://127.0.0.1:8000
    python3 tools/bench_review.py --base-url http://api:8000 --quick
    python3 tools/bench_review.py --base-url http://api:8000 \
        --sizes 0,65536,262144,1048576,4194304 --repeats 3
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples"))

from replay_review import HttpClient, build_crop_request  # noqa: E402


def conf_for_target(target_bytes: int) -> list[float] | None:
    """Build a number array whose compact JSON serialization is ~target bytes."""
    if target_bytes <= 0:
        return None
    # Every value is a 6-decimal fraction in [0,1): token ~8 chars + comma.
    count = max(1, int(target_bytes // 9))
    return [round((i * 7919) % 1_000_000 / 1_000_000.0, 6) for i in range(count)]


def build_results(ids: list[str], conf: list[float] | None) -> bytes:
    items = []
    for i, wid in enumerate(ids):
        item = {"seq": i, "workpiece_id": wid, "verdict": i % 2}
        if i == 0 and conf is not None:
            item["conf"] = conf
        items.append(item)
    return json.dumps(items, ensure_ascii=False).encode("utf-8")


def median(values: list[float]) -> float:
    return round(statistics.median(values), 3) if values else 0.0


def run_bench(base_url: str, manifest_path: Path, out_path: Path,
              sizes: list[int], repeats: int, warmup: int,
              manifest_source: str, windows: int, memory_limit_mib: int) -> int:
    http = HttpClient(base_url, timeout=300)

    if manifest_source == "fixture":
        crop_req = build_crop_request(manifest_path)
        st, crop_resp = http.post_json("/v1/nv12/batch-crops", crop_req)
        if st != 200 or not crop_resp.get("ok"):
            print(f"[bench] crop API failed: HTTP {st} {str(crop_resp)[:300]}",
                  file=sys.stderr)
            return 2
        ids = crop_resp["workpiece_ids"]
        manifest_origin = f"crop-response {manifest_path.name}"
    else:
        ids = [f"WP-BENCH-{i:03d}" for i in range(windows)]
        manifest_origin = f"synthetic-{windows}-ids"

    print(f"[bench] manifest: {len(ids)} windows from {manifest_origin}")
    print(f"[bench] sizes(target conf bytes)={sizes} repeats={repeats} "
          f"warmup={warmup}")

    rows = []
    all_runs = []
    max_parse_peak = 0
    memory_limit_bytes = memory_limit_mib * 1024 * 1024

    for target in sizes:
        conf = conf_for_target(target)
        conf_serialized = len(json.dumps(conf, separators=(",", ":"))) if conf else 0
        body = build_results(ids, conf)

        st, sess = http.post_json("/v1/review/sessions",
                                  {"workpiece_ids": ids, "source": "bench_review"})
        if st != 200:
            print(f"[bench] session create failed: {st} {sess}", file=sys.stderr)
            return 2
        sid = sess["session_id"]

        # Warmup (not recorded).
        for _ in range(warmup):
            http.post_raw(f"/v1/review/sessions/{sid}/results", body, chunk_size=65536)

        run_records = []
        for rep_idx in range(repeats):
            st, rep, client_ms = http.post_raw(
                f"/v1/review/sessions/{sid}/results", body, chunk_size=65536)
            if st != 200 or not rep.get("ok"):
                print(f"[bench] size={target} run={rep_idx} HTTP {st}: {str(rep)[:300]}",
                      file=sys.stderr)
                return 2
            m = rep["metrics"]
            rec = {
                "size_target_bytes": target,
                "conf_values": m["confidence_values_scanned"],
                "conf_serialized_bytes": conf_serialized,
                "body_bytes": m["body_bytes"],
                "client_ms": round(client_ms, 3),
                "finalize_ms": m["finalize_ms"],
                "parse_peak_bytes": m["parse_peak_bytes"],
                "process_max_rss_bytes": m["process_max_rss_bytes"],
                "temp_spool_bytes": m["temp_spool_bytes"],
                "temp_peak_bytes": m["temp_peak_bytes"],
            }
            run_records.append(rec)
            all_runs.append(rec)
            max_parse_peak = max(max_parse_peak, m["parse_peak_bytes"])
            print(f"  size={target:>9} conf_n={rec['conf_values']:>7} "
                  f"body={rec['body_bytes']:>9}B finalize={m['finalize_ms']:>9}ms "
                  f"parse_peak={m['parse_peak_bytes'] / 1024:.1f}KiB "
                  f"client={client_ms:>9}ms")

        row = {
            "size_target_bytes": target,
            "conf_values": run_records[0]["conf_values"],
            "conf_serialized_bytes": conf_serialized,
            "body_bytes_median": median([r["body_bytes"] for r in run_records]),
            "finalize_ms_median": median([r["finalize_ms"] for r in run_records]),
            "finalize_ms_min": min(r["finalize_ms"] for r in run_records),
            "finalize_ms_max": max(r["finalize_ms"] for r in run_records),
            "client_ms_median": median([r["client_ms"] for r in run_records]),
            "parse_peak_bytes_median": median([r["parse_peak_bytes"] for r in run_records]),
            "parse_peak_bytes_max": max(r["parse_peak_bytes"] for r in run_records),
            "temp_spool_bytes": run_records[0]["temp_spool_bytes"],
            "temp_peak_bytes": max(r["temp_peak_bytes"] for r in run_records),
            "finalize_ms_per_mib_conf": round(
                (median([r["finalize_ms"] for r in run_records])
                 / max(conf_serialized / 1024 / 1024, 1e-9)), 3)
            if conf_serialized else None,
        }
        rows.append(row)

    # Memory-flatness check: peak parse memory must stay under the bound even
    # for the largest array; and the largest-size peak must not be wildly above
    # the smallest non-zero-size peak (parser state is O(1) per array).
    nonzero_peaks = [r["parse_peak_bytes_max"] for r in rows
                     if r["conf_serialized_bytes"] > 0]
    smallest_peak = min(nonzero_peaks) if nonzero_peaks else 0
    largest_peak = max(nonzero_peaks) if nonzero_peaks else max_parse_peak
    growth_ratio = round(largest_peak / smallest_peak, 2) if smallest_peak else None
    memory_pass = max_parse_peak <= memory_limit_bytes
    report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_url": base_url,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "manifest": {"source": manifest_origin, "window_count": len(ids)},
        "parameters": {"sizes_target_bytes": sizes, "repeats": repeats,
                       "warmup": warmup, "chunk_send_bytes": 65536},
        "memory_check": {
            "max_parse_peak_bytes": max_parse_peak,
            "memory_limit_bytes": memory_limit_bytes,
            "largest_vs_smallest_peak_ratio": growth_ratio,
            "pass": memory_pass,
            "interpretation": "parse_peak is tracemalloc Python-allocation peak "
                              "of parse+reconcile per request; confidence values "
                              "are streamed with O(1) state, so it must not grow "
                              "with conf array length (body is spooled to disk).",
        },
        "rows": rows,
        "runs": all_runs,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                        encoding="utf-8")

    # Markdown table for DELIVERY/README.
    print("\n| target conf bytes | conf values | serialized conf | body bytes | "
          "finalize median ms | client median ms | parse peak median | temp peak |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['size_target_bytes']} | {r['conf_values']} | "
              f"{r['conf_serialized_bytes']} | {r['body_bytes_median']} | "
              f"{r['finalize_ms_median']} | {r['client_ms_median']} | "
              f"{r['parse_peak_bytes_median'] / 1024:.1f} KiB | "
              f"{r['temp_peak_bytes']} |")
    print(f"\n[bench] memory check: max parse peak={max_parse_peak} B "
          f"(limit {memory_limit_bytes} B), growth ratio="
          f"{growth_ratio}, pass={memory_pass}")
    print(f"[bench] report -> {out_path}")
    return 0 if memory_pass else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--manifest", default=str(ROOT / "fixtures" / "manifest.json"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "review_overhead_report.json"))
    ap.add_argument("--sizes", default="0,1024,65536,131072,1048576,4194304",
                    help="comma-separated target serialized conf bytes")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--manifest-source", choices=["fixture", "synthetic"],
                    default="fixture")
    ap.add_argument("--windows", type=int, default=12,
                    help="window count for --manifest-source synthetic")
    ap.add_argument("--memory-limit-mib", type=int, default=16)
    ap.add_argument("--quick", action="store_true",
                    help="small fast profile: sizes 0,65536,1048576 repeats 1 warmup 0")
    args = ap.parse_args()
    if args.quick:
        sizes = [0, 65536, 1048576]
        repeats, warmup = 1, 0
    else:
        sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
        repeats, warmup = args.repeats, args.warmup
    return run_bench(args.base_url.rstrip("/"), Path(args.manifest),
                     Path(args.out), sizes, repeats, warmup,
                     args.manifest_source, args.windows, args.memory_limit_mib)


if __name__ == "__main__":
    raise SystemExit(main())

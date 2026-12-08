# -*- coding: utf-8 -*-
"""Run the native benchmark binary itself on the fixed fixture and verify
the parity/memory report contract."""
from __future__ import annotations

import json
import subprocess
import sys

from conftest import ROOT, ensure_native_build


def test_benchmark_binary_parity_and_report(tmp_path):
    ensure_native_build()
    out = tmp_path / "report.json"
    proc = subprocess.run(
        [
            str(ROOT / "build" / "nv12_bench"),
            "--manifest", str(ROOT / "fixtures" / "bench_manifest.tsv"),
            "--out", str(out),
            "--warmup", "2",
            "--iters", "5",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"bench failed:\n{proc.stdout}\n{proc.stderr}"
    report = json.loads(out.read_text(encoding="utf-8"))

    assert report["status"] == "PASS"
    assert report["parity"]["exact_bitwise_mismatches"] == 0
    assert report["parity"]["max_abs_diff"] == 0.0
    assert report["batch"]["crop_count"] == 15
    assert report["batch"]["tensor_shape_nchw"] == [15, 3, 224, 224]

    fused = report["paths"]["fused_direct"]
    base = report["paths"]["baseline_fullframe_then_crop"]
    assert fused["temp_peak_bytes"] == 0
    # Largest referenced frame is cam-c-f3: 1280*720*3 float32 = 11,059,200 B.
    assert base["temp_peak_bytes"] == 1280 * 720 * 3 * 4
    assert base["temp_buffer_count"] == 4  # one full-frame temp per referenced frame
    for key in ("median_ms", "min_ms", "mean_ms", "p95_ms"):
        assert fused[key] > 0 and base[key] > 0
    assert report["median_speedup_baseline_over_fused"] > 0

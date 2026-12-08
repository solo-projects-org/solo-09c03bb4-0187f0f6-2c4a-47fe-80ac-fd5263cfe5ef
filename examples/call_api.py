#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Callable example for the NV12 batch-crop API (standard library only).

Loads the fixed fixture manifest + raw NV12 planes, posts the batch as JSON
(base64 plane bytes), decodes the returned float32 NCHW tensor and verifies
that workpiece ids come back in crop request order.

Examples:
    python examples/call_api.py
    python examples/call_api.py --base-url http://localhost:8000 \
        --manifest fixtures/manifest.json
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import urllib.error
import urllib.request
from array import array
from pathlib import Path


def build_request(manifest_path: Path) -> dict:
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
    crops = [
        {
            "frame_id": c["frame_id"],
            "workpiece_id": c["workpiece_id"],
            "x": c["x"],
            "y": c["y"],
            "width": c["width"],
            "height": c["height"],
        }
        for c in manifest["crops"]
    ]
    return {"frames": frames, "crops": crops}


def post_json(url: str, payload: dict, timeout: float = 60.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(f"HTTP {exc.code} from {url}\n{body}", file=sys.stderr)
        raise


def decode_tensor(resp: dict) -> array:
    raw = base64.b64decode(resp["tensor_b64"])
    arr = array("f")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    expected = resp["batch_size"] * resp["channels"] * \
        resp["tensor_shape"][2] * resp["tensor_shape"][3]
    if len(arr) != expected:
        raise RuntimeError(f"tensor length {len(arr)} != expected {expected}")
    return arr


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--manifest", default=str(root / "fixtures" / "manifest.json"))
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    print(f"[example] loading fixture {manifest_path} "
          f"({len(manifest['frames'])} frames, {len(manifest['crops'])} crops)")

    payload = build_request(manifest_path)
    resp = post_json(f"{args.base_url.rstrip('/')}/v1/nv12/batch-crops", payload)

    arr = decode_tensor(resp)
    n, c, h, w = resp["tensor_shape"]
    print(f"[example] response: shape={resp['tensor_shape']} "
          f"dtype={resp['dtype']} layout={resp['layout']} order={resp['color_order']}")
    print(f"[example] native C++ time: {resp['native_ms']:.4f} ms; "
          f"tensor bytes: {resp['tensor_bytes']}")

    expected_ids = [c["workpiece_id"] for c in manifest["crops"]]
    if resp["workpiece_ids"] != expected_ids:
        print("[example] FAIL: workpiece id order does not match request order",
              file=sys.stderr)
        return 1
    print("[example] workpiece order matches crop request order:")
    for k, wp in enumerate(resp["workpiece_ids"]):
        plane = h * w
        # RGB means for this crop's three planar channels.
        means = []
        zero_count = 0
        for ch in range(3):
            seg = arr[(k * 3 + ch) * plane:(k * 3 + ch + 1) * plane]
            means.append(sum(seg) / len(seg))
            zero_count += seg.count(0.0)
        print(f"  [{k:2d}] {wp:14s} RGB mean=({means[0]:.4f},"
              f"{means[1]:.4f},{means[2]:.4f}) exact-zero floats={zero_count}")

    # Basic value-range contract.
    lo, hi = min(arr), max(arr)
    if lo < -1e-7 or hi > 1.0 + 1e-7:
        print(f"[example] FAIL: tensor values out of [0,1]: min={lo} max={hi}",
              file=sys.stderr)
        return 1
    print(f"[example] value range OK: min={lo:.6f} max={hi:.6f}")
    print("[example] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

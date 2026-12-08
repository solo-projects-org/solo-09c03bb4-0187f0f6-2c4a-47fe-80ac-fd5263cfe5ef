# -*- coding: utf-8 -*-
"""API contract, end-to-end parity with the NumPy reference and rejection
semantics for the key scenarios from the task statement."""
from __future__ import annotations

import base64

import numpy as np
import pytest

from app.native import PlaneFrame
from app.reference import reference_batch
from conftest import api_request_from_manifest, decode_tensor, plane_frames_from_request


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "ok"
    assert "libnv12batch.so" in body["native_library"]


def test_fixture_batch_shape_order_and_parity(client, manifest, root):
    req = api_request_from_manifest(manifest, root)
    r = client.post("/v1/nv12/batch-crops", json=req)
    assert r.status_code == 200, r.text
    resp = r.json()

    n = len(manifest["crops"])
    assert resp["ok"] is True
    assert resp["batch_size"] == n
    assert resp["tensor_shape"] == [n, 3, 224, 224]
    assert resp["crop_shape"] == [224, 224]
    assert resp["layout"] == "NCHW" and resp["color_order"] == "RGB"
    assert resp["dtype"] == "float32"
    assert resp["tensor_bytes"] == n * 3 * 224 * 224 * 4
    assert len(base64.b64decode(resp["tensor_b64"])) == resp["tensor_bytes"]
    assert resp["workpiece_ids"] == [c["workpiece_id"] for c in manifest["crops"]]
    assert resp["native_ms"] > 0

    got = decode_tensor(resp)
    assert got.dtype == np.float32
    assert got.shape == (n, 3, 224, 224)
    assert float(got.min()) >= 0.0 and float(got.max()) <= 1.0 + 1e-7

    # Independent NumPy reference over the same raw planes and crop list.
    frames = plane_frames_from_request(req)
    crop_tuples = [(c["frame_id"], c["x"], c["y"], c["width"], c["height"])
                   for c in req["crops"]]
    expected = reference_batch(frames, crop_tuples)
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=5e-6)

    # Out-of-frame positions must be exactly zero in the API tensor.
    by_id = {f.frame_id: f for f in frames}
    for k, c in enumerate(req["crops"]):
        fr = by_id[c["frame_id"]]
        xs = c["x"] + np.arange(c["width"])
        ys = c["y"] + np.arange(c["height"])
        sx, sy = np.meshgrid(xs, ys, indexing="xy")
        oob = ~((sx >= 0) & (sx < fr.width) & (sy >= 0) & (sy < fr.height))
        if oob.any():
            assert np.all(got[k, :, oob] == 0.0), (
                c["workpiece_id"], "OOB pixels must be exact zeros")


def test_reversed_crop_order_reorders_tensor_rows(client, manifest, root):
    forward = api_request_from_manifest(manifest, root)
    r1 = client.post("/convert", json=forward)  # alias path
    assert r1.status_code == 200, r1.text
    a = decode_tensor(r1.json())

    rev_order = list(reversed(range(len(manifest["crops"]))))
    reversed_req = api_request_from_manifest(manifest, root, order=rev_order)
    r2 = client.post("/api/v1/nv12/batch-crops", json=reversed_req)
    assert r2.status_code == 200, r2.text
    resp2 = r2.json()
    assert resp2["workpiece_ids"] == [
        manifest["crops"][i]["workpiece_id"] for i in rev_order
    ]
    b = decode_tensor(resp2)
    # Each crop's conversion is order-independent; reversed request must give
    # bit-identical rows to the corresponding forward rows.
    np.testing.assert_array_equal(b, a[rev_order])


def test_missing_frame_id_rejects_whole_batch(client):
    y = bytes(64 * 64)
    uv = bytes(32 * 64)
    req = {
        "frames": [{
            "frame_id": "f1", "width": 64, "height": 64,
            "y_stride": 64, "uv_stride": 64,
            "y": base64.b64encode(y).decode(),
            "uv": base64.b64encode(uv).decode(),
        }],
        "crops": [{
            "frame_id": "ghost", "workpiece_id": "WP-X",
            "x": 0, "y": 0, "width": 32, "height": 32,
        }],
    }
    r = client.post("/v1/nv12/batch-crops", json=req)
    assert r.status_code == 400
    body = r.json()
    assert body["ok"] is False
    assert body["error"]["code"] == "FRAME_NOT_FOUND"
    assert body["error"]["details"]["frame_id"] == "ghost"
    assert "tensor_b64" not in body


def test_y_plane_length_mismatch_rejects_batch(client):
    good_y = bytes(64 * 64)
    req = {
        "frames": [{
            "frame_id": "f1", "width": 64, "height": 64,
            "y_stride": 64, "uv_stride": 64,
            "y": base64.b64encode(good_y[:-1]).decode(),  # one byte short
            "uv": base64.b64encode(bytes(32 * 64)).decode(),
        }],
        "crops": [{
            "frame_id": "f1", "workpiece_id": "WP-1",
            "x": 0, "y": 0, "width": 32, "height": 32,
        }],
    }
    r = client.post("/v1/nv12/batch-crops", json=req)
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["code"] == "PLANE_LENGTH_MISMATCH"
    assert err["details"]["plane"] == "Y"
    assert err["details"]["expected_bytes"] == 4096
    assert err["details"]["actual_bytes"] == 4095


def test_uv_plane_length_mismatch_rejects_batch(client):
    req = {
        "frames": [{
            "frame_id": "f1", "width": 64, "height": 64,
            "y_stride": 64, "uv_stride": 64,
            "y": base64.b64encode(bytes(64 * 64)).decode(),
            "uv": base64.b64encode(bytes(32 * 64 + 7)).decode(),  # wrong length
        }],
        "crops": [{
            "frame_id": "f1", "workpiece_id": "WP-1",
            "x": 0, "y": 0, "width": 32, "height": 32,
        }],
    }
    r = client.post("/v1/nv12/batch-crops", json=req)
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["code"] == "PLANE_LENGTH_MISMATCH"
    assert err["details"]["plane"] == "UV"
    assert err["details"]["expected_bytes"] == 2048


def test_odd_dimensions_rejected(client):
    req = {
        "frames": [{
            "frame_id": "f1", "width": 65, "height": 64,  # odd width
            "y_stride": 66, "uv_stride": 66,
            "y": base64.b64encode(bytes(64 * 66)).decode(),
            "uv": base64.b64encode(bytes(32 * 66)).decode(),
        }],
        "crops": [{
            "frame_id": "f1", "workpiece_id": "WP-1",
            "x": 0, "y": 0, "width": 32, "height": 32,
        }],
    }
    r = client.post("/v1/nv12/batch-crops", json=req)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "BAD_DIMENSIONS"


def test_unequal_crop_sizes_rejected(client):
    req = {
        "frames": [{
            "frame_id": "f1", "width": 64, "height": 64,
            "y_stride": 64, "uv_stride": 64,
            "y": base64.b64encode(bytes(4096)).decode(),
            "uv": base64.b64encode(bytes(2048)).decode(),
        }],
        "crops": [
            {"frame_id": "f1", "workpiece_id": "WP-A", "x": 0, "y": 0,
             "width": 32, "height": 32},
            {"frame_id": "f1", "workpiece_id": "WP-B", "x": 0, "y": 0,
             "width": 48, "height": 48},
        ],
    }
    r = client.post("/v1/nv12/batch-crops", json=req)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "CROP_SIZE_MISMATCH"


def test_duplicate_frame_id_rejected(client):
    plane_y = base64.b64encode(bytes(4096)).decode()
    plane_uv = base64.b64encode(bytes(2048)).decode()
    frame = {
        "frame_id": "dup", "width": 64, "height": 64,
        "y_stride": 64, "uv_stride": 64, "y": plane_y, "uv": plane_uv,
    }
    req = {"frames": [frame, dict(frame)],
           "crops": [{"frame_id": "dup", "workpiece_id": "WP-1",
                      "x": 0, "y": 0, "width": 16, "height": 16}]}
    r = client.post("/v1/nv12/batch-crops", json=req)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "DUPLICATE_FRAME_ID"


def test_empty_crops_is_422(client):
    req = {"frames": [{
        "frame_id": "f1", "width": 8, "height": 8,
        "y_stride": 8, "uv_stride": 8,
        "y": base64.b64encode(bytes(64)).decode(),
        "uv": base64.b64encode(bytes(32)).decode(),
    }], "crops": []}
    r = client.post("/v1/nv12/batch-crops", json=req)
    assert r.status_code == 422


def test_unsupported_content_type(client):
    r = client.post("/v1/nv12/batch-crops", content=b"{}",
                    headers={"Content-Type": "text/plain"})
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "UNSUPPORTED_CONTENT_TYPE"


def _synthetic_padded_frame():
    """4x4 frame with 4 bytes/row Y and UV row padding full of garbage."""
    w = h = 4
    ys = us = 8  # stride 8 for a 4-wide frame -> 4 padding bytes
    y = bytearray(h * ys)
    uv = bytearray((h // 2) * us)
    for row in range(h):
        for col in range(w):
            y[row * ys + col] = (row * w + col * 17 + 30) & 0xFF
        y[row * ys + w:row * ys + ys] = b"\xAA" * (ys - w)
    for row in range(h // 2):
        for cc in range(w // 2):
            uv[row * us + 2 * cc] = (10 + cc * 3 + row * 5) & 0xFF
            uv[row * us + 2 * cc + 1] = (200 - cc * 9 - row * 4) & 0xFF
        uv[row * us + w:row * us + us] = b"\xDE" * (us - w)
    return bytes(y), bytes(uv), w, h, ys, us


def test_stride_padding_never_pixels_and_odd_origin_oob(client):
    y, uv, w, h, ys, us = _synthetic_padded_frame()
    # All crops share size 4x4: one full-frame-aligned, one odd-origin that
    # crosses the edge ((3,6)+4 -> x max 6 >= 4, y max 9 >= 4).
    req = {
        "frames": [{
            "frame_id": "pad", "width": w, "height": h,
            "y_stride": ys, "uv_stride": us,
            "y": base64.b64encode(y).decode(),
            "uv": base64.b64encode(uv).decode(),
        }],
        "crops": [
            {"frame_id": "pad", "workpiece_id": "ALIGNED",
             "x": 0, "y": 0, "width": 4, "height": 4},
            {"frame_id": "pad", "workpiece_id": "ODD_OOB",
             "x": 1, "y": 1, "width": 4, "height": 4},
            {"frame_id": "pad", "workpiece_id": "CROSS",
             "x": 3, "y": 6, "width": 4, "height": 4},
        ],
    }
    r = client.post("/v1/nv12/batch-crops", json=req)
    assert r.status_code == 200, r.text
    resp = r.json()
    got = decode_tensor(resp)

    frames = [PlaneFrame("pad", w, h, ys, us, y, uv)]
    crop_tuples = [
        ("pad", 0, 0, 4, 4),
        ("pad", 1, 1, 4, 4),
        ("pad", 3, 6, 4, 4),
    ]
    expected = reference_batch(frames, crop_tuples)
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=5e-6)

    # The crossing crop must have exact zero border where coordinates are OOB.
    cross = got[2]
    # x=3..6 on width 4: only local i==0 (sx=3) is valid; i=1..3 OOB.
    assert np.all(cross[:, :, 1:] == 0.0)
    # y=6..9 on height 4: every row OOB -> whole crop zero.
    assert np.all(cross == 0.0)

    # The odd-origin crop at (1,1): check a specific chroma-phase mapping.
    # Local (0,0) -> source (1,1) -> Y[1*8+1], UV row 0 pair col 0.
    odd = got[1]
    yv = y[1 * ys + 1]
    u = uv[0 * us + 0]
    v = uv[0 * us + 1]
    # Recompute expected normalized R with the same float formula.
    yf, uf, vf = np.float32(yv), np.float32(u) - np.float32(128), \
        np.float32(v) - np.float32(128)
    r255 = np.clip(np.float32(1.164) * (yf - np.float32(16))
                   + np.float32(1.596) * vf, 0, 255)
    assert abs(float(odd[0, 0, 0]) - float(r255 * np.float32(1 / 255))) < 2e-6


def test_multipart_upload_endpoint(client):
    y, uv, w, h, ys, us = _synthetic_padded_frame()
    meta = {
        "frames": [{
            "frame_id": "mp", "width": w, "height": h,
            "y_stride": ys, "uv_stride": us,
        }],
        "crops": [{"frame_id": "mp", "workpiece_id": "MP-1",
                   "x": 0, "y": 0, "width": 4, "height": 4}],
    }
    r = client.post(
        "/v1/nv12/batch-crops",
        files={
            "meta": (None, __import__("json").dumps(meta), "application/json"),
            "mp.y": ("mp.y", y, "application/octet-stream"),
            "mp.uv": ("mp.uv", uv, "application/octet-stream"),
        },
    )
    assert r.status_code == 200, r.text
    resp = r.json()
    assert resp["workpiece_ids"] == ["MP-1"]
    got = decode_tensor(resp)
    expected = reference_batch(
        [PlaneFrame("mp", w, h, ys, us, y, uv)],
        [("mp", 0, 0, 4, 4)],
    )
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=5e-6)

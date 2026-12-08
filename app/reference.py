"""Independent NumPy reference of the documented conversion semantics.

Used by the test-suite to cross-check the C++/FastAPI output. It deliberately
re-implements the mapping (floor chroma coordinates of the *selected source
coordinate*, stride-aware indexing, exact zero fill, BT.601 limited range)
with float32 arrays so the comparison is tight but not tied to the C++ code.
"""
from __future__ import annotations

import numpy as np

from .service import PlaneFrame


def bt601_limited_float32(y: np.ndarray, u: np.ndarray, v: np.ndarray):
    """Return (r, g, b) float32 arrays in 0..255 after clamping."""
    yf = y.astype(np.float32)
    uf = u.astype(np.float32) - np.float32(128.0)
    vf = v.astype(np.float32) - np.float32(128.0)
    y_adj = np.float32(1.164) * (yf - np.float32(16.0))
    r = y_adj + np.float32(1.596) * vf
    g = y_adj - np.float32(0.392) * uf - np.float32(0.813) * vf
    b = y_adj + np.float32(2.017) * uf
    return (
        np.clip(r, np.float32(0.0), np.float32(255.0)),
        np.clip(g, np.float32(0.0), np.float32(255.0)),
        np.clip(b, np.float32(0.0), np.float32(255.0)),
    )


def reference_batch(
    frames: list[PlaneFrame],
    crops: list[tuple[str, int, int, int, int]],
) -> np.ndarray:
    """Compute the expected NCHW float32 tensor.

    ``crops`` entries are ``(frame_id, x, y, width, height)`` in request order.
    """
    by_id = {f.frame_id: f for f in frames}
    n = len(crops)
    cw = crops[0][3]
    ch = crops[0][4]
    out = np.zeros((n, 3, ch, cw), dtype=np.float32)
    recip255 = np.float32(1.0 / 255.0)

    for k, (frame_id, x0, y0, w, h) in enumerate(crops):
        fr = by_id[frame_id]
        y_plane = np.frombuffer(fr.y, dtype=np.uint8).reshape(fr.height, fr.y_stride)
        uv_plane = np.frombuffer(fr.uv, dtype=np.uint8).reshape(
            fr.height // 2, fr.uv_stride
        )

        xs = x0 + np.arange(cw, dtype=np.int64)
        ys = y0 + np.arange(ch, dtype=np.int64)
        sx, sy = np.meshgrid(xs, ys, indexing="xy")
        valid = (sx >= 0) & (sx < fr.width) & (sy >= 0) & (sy < fr.height)
        sx_c = np.clip(sx, 0, fr.width - 1)
        sy_c = np.clip(sy, 0, fr.height - 1)

        yv = y_plane[sy_c, sx_c]
        cx = sx_c // 2
        cy = sy_c // 2
        u = uv_plane[cy, cx * 2]
        v = uv_plane[cy, cx * 2 + 1]

        r, g, b = bt601_limited_float32(yv, u, v)
        rgb = np.stack([r * recip255, g * recip255, b * recip255], axis=0)
        out[k] = np.where(valid[None, :, :], rgb, np.float32(0.0))
    return out

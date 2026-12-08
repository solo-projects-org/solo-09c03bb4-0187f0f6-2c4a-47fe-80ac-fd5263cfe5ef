"""Shared pytest fixtures and helpers."""
from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import os  # noqa: E402

os.environ.setdefault("NV12_LIB_PATH", str(ROOT / "build" / "libnv12batch.so"))


def ensure_native_build() -> None:
    if not (ROOT / "build" / "libnv12batch.so").is_file() or not (
        ROOT / "build" / "nv12_bench"
    ).is_file():
        subprocess.run(["make", "lib", "bench-bin"], cwd=ROOT, check=True)
    if not (ROOT / "fixtures" / "manifest.json").is_file():
        subprocess.run(
            [sys.executable, "tools/generate_fixture.py"], cwd=ROOT, check=True
        )


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def manifest() -> dict:
    ensure_native_build()
    return json.loads((ROOT / "fixtures" / "manifest.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def client(manifest):  # noqa: ANN001
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as tc:
        yield tc


def b64(bytes_like: bytes) -> str:
    return base64.b64encode(bytes_like).decode("ascii")


def api_request_from_manifest(manifest: dict, root: Path, order: list[int] | None = None,
                              frame_mutator=None) -> dict:
    """Build a JSON request body from the generated fixture manifest."""
    fixture_dir = root / "fixtures"
    frames = []
    for fr in manifest["frames"]:
        y = (fixture_dir / fr["y_file"]).read_bytes()
        uv = (fixture_dir / fr["uv_file"]).read_bytes()
        frame = {
            "frame_id": fr["frame_id"],
            "width": fr["width"],
            "height": fr["height"],
            "y_stride": fr["y_stride"],
            "uv_stride": fr["uv_stride"],
            "y": b64(y),
            "uv": b64(uv),
        }
        if frame_mutator is not None:
            frame = frame_mutator(frame, fr) or frame
        frames.append(frame)
    crops = [dict(c) for c in manifest["crops"]]
    if order is not None:
        crops = [crops[i] for i in order]
    return {"frames": frames, "crops": crops}


def decode_tensor(response_json: dict):
    import numpy as np

    raw = base64.b64decode(response_json["tensor_b64"])
    arr = np.frombuffer(raw, dtype=np.float32)
    n, c, h, w = response_json["tensor_shape"]
    return arr.reshape(n, c, h, w)


def plane_frames_from_request(req: dict):
    """Convert a JSON request dict into app.reference.PlaneFrame list."""
    from app.native import PlaneFrame

    frames = []
    for f in req["frames"]:
        frames.append(PlaneFrame(
            frame_id=f["frame_id"], width=f["width"], height=f["height"],
            y_stride=f["y_stride"], uv_stride=f["uv_stride"],
            y=base64.b64decode(f["y"]), uv=base64.b64decode(f["uv"]),
        ))
    return frames

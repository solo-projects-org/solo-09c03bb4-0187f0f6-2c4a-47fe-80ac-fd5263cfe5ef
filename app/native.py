"""ctypes binding to the C++ fused NV12 batch converter.

The shared library ``libnv12batch.so`` is built by ``make lib`` (or inside the
Docker image). Its location is resolved from ``NV12_LIB_PATH`` first, then
from ``<repo>/build`` and the container path ``/app/build``.
"""
from __future__ import annotations

import ctypes
import os
import time
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CANDIDATES = [
    Path(os.environ.get("NV12_LIB_PATH", "")) if os.environ.get("NV12_LIB_PATH") else None,
    _REPO_ROOT / "build" / "libnv12batch.so",
    Path("/app/build/libnv12batch.so"),
]


class NativeConversionError(RuntimeError):
    def __init__(self, code: int, message: str):
        super().__init__(f"nv12 native conversion failed (code={code}): {message}")
        self.code = code
        self.message = message


class _Nv12Frame(ctypes.Structure):
    _fields_ = [
        ("y", ctypes.c_void_p),
        ("y_bytes", ctypes.c_size_t),
        ("uv", ctypes.c_void_p),
        ("uv_bytes", ctypes.c_size_t),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("y_stride", ctypes.c_int),
        ("uv_stride", ctypes.c_int),
    ]


class _Nv12Crop(ctypes.Structure):
    _fields_ = [
        ("frame_index", ctypes.c_int),
        ("x", ctypes.c_int),
        ("y", ctypes.c_int),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
    ]


_lib: ctypes.CDLL | None = None
_lib_path: str | None = None


def library_path() -> str:
    if _lib_path is not None:
        return _lib_path
    for candidate in _DEFAULT_CANDIDATES:
        if candidate is not None and candidate.is_file():
            return str(candidate)
    tried = ", ".join(str(c) for c in _DEFAULT_CANDIDATES if c is not None)
    raise FileNotFoundError(
        "libnv12batch.so not found; run `make lib` or set NV12_LIB_PATH. "
        f"looked at: {tried}"
    )


def load_library() -> ctypes.CDLL:
    global _lib, _lib_path
    if _lib is None:
        path = library_path()
        lib = ctypes.CDLL(path)
        lib.nv12_convert_fused.argtypes = [
            ctypes.POINTER(_Nv12Frame),
            ctypes.c_int,
            ctypes.POINTER(_Nv12Crop),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.nv12_convert_fused.restype = ctypes.c_int
        _lib = lib
        _lib_path = path
    return _lib


@dataclass(frozen=True)
class PlaneFrame:
    frame_id: str
    width: int
    height: int
    y_stride: int
    uv_stride: int
    y: bytes
    uv: bytes


@dataclass(frozen=True)
class ConversionResult:
    tensor: bytes
    native_ms: float  # wall time inside the C++ call only


def convert_fused(
    frames: list[PlaneFrame],
    crop_refs: list[tuple[int, int, int, int, int]],
    crop_width: int,
    crop_height: int,
) -> ConversionResult:
    """Run the C++ fused kernel.

    ``crop_refs`` is a list of ``(frame_index, x, y, width, height)`` in
    request order. Returns the raw float32 little-endian NCHW tensor bytes and
    the precise wall-clock duration of the foreign C++ call.
    """
    lib = load_library()
    n_frames = len(frames)
    n_crops = len(crop_refs)

    frame_arr = (_Nv12Frame * n_frames)()
    # Keep the ctypes buffers (and therefore the copied plane bytes) alive
    # until the foreign call returns.
    keepalive: list[ctypes.Array] = []
    for i, f in enumerate(frames):
        y_buf = ctypes.create_string_buffer(f.y, len(f.y))
        uv_buf = ctypes.create_string_buffer(f.uv, len(f.uv))
        keepalive.extend([y_buf, uv_buf])
        frame_arr[i].y = ctypes.cast(y_buf, ctypes.c_void_p).value
        frame_arr[i].y_bytes = len(f.y)
        frame_arr[i].uv = ctypes.cast(uv_buf, ctypes.c_void_p).value
        frame_arr[i].uv_bytes = len(f.uv)
        frame_arr[i].width = f.width
        frame_arr[i].height = f.height
        frame_arr[i].y_stride = f.y_stride
        frame_arr[i].uv_stride = f.uv_stride

    crop_arr = (_Nv12Crop * n_crops)()
    for k, (fi, x, y, cw, ch) in enumerate(crop_refs):
        crop_arr[k] = _Nv12Crop(fi, x, y, cw, ch)

    float_count = n_crops * 3 * crop_height * crop_width
    out_arr = (ctypes.c_float * float_count)()
    err_buf = ctypes.create_string_buffer(2048)

    t0 = time.perf_counter()
    rc = lib.nv12_convert_fused(
        frame_arr,
        n_frames,
        crop_arr,
        n_crops,
        out_arr,
        float_count,
        err_buf,
        len(err_buf),
    )
    native_ms = (time.perf_counter() - t0) * 1000.0
    if rc != 0:
        message = err_buf.value.decode("utf-8", errors="replace") or "unknown native error"
        raise NativeConversionError(rc, message)

    return ConversionResult(
        tensor=ctypes.string_at(out_arr, float_count * ctypes.sizeof(ctypes.c_float)),
        native_ms=native_ms,
    )

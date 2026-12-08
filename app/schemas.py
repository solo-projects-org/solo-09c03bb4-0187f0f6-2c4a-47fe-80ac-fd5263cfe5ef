"""Request/response schemas for the NV12 batch crop API.

Transport note: ``FrameIn.y`` / ``FrameIn.uv`` are raw NV12 plane bytes.
Over JSON they are carried as standard base64 strings (Pydantic encodes and
decodes ``bytes`` as base64). The multipart endpoint instead uploads the same
raw planes as file parts plus a JSON ``meta`` field.
"""
from __future__ import annotations

import base64

from pydantic import BaseModel, Field, field_validator


def _decode_plane_bytes(value: object) -> bytes:
    """Accept either a standard base64 string (JSON transport) or raw bytes
    (multipart file parts already read into memory)."""
    if isinstance(value, str):
        text = "".join(value.split())
        text += "=" * (-len(text) % 4)  # tolerate missing padding
        try:
            return base64.b64decode(text, validate=True)
        except Exception as exc:  # binascii.Error / ValueError
            raise ValueError(f"NV12 平面字段不是合法 base64: {exc}") from exc
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    raise ValueError("NV12 平面字段必须是 base64 字符串或原始字节")


class FrameIn(BaseModel):
    frame_id: str = Field(min_length=1, max_length=128, description="带帧号 (unique)")
    width: int = Field(gt=0, description="帧宽，必须为偶数")
    height: int = Field(gt=0, description="帧高，必须为偶数")
    y_stride: int = Field(gt=0, description="Y 平面每行字节步长 (>= width)")
    uv_stride: int = Field(gt=0, description="UV 平面每行字节步长 (>= width)")
    y: bytes = Field(description="Y 平面原始字节，长度须等于 height*y_stride")
    uv: bytes = Field(description="UV 平面原始字节，长度须等于 (height/2)*uv_stride")

    @field_validator("y", "uv", mode="before")
    @classmethod
    def _decode_plane(cls, value: object) -> bytes:
        return _decode_plane_bytes(value)


class CropIn(BaseModel):
    frame_id: str = Field(min_length=1, max_length=128, description="裁窗所属帧号")
    workpiece_id: str = Field(min_length=1, max_length=128, description="工件号，随结果按序回传")
    x: int = Field(description="裁窗左上角 x（原帧坐标，允许奇数/越界）")
    y: int = Field(description="裁窗左上角 y（原帧坐标，允许奇数/越界）")
    width: int = Field(gt=0, description="裁窗宽；同一批所有裁窗必须等大")
    height: int = Field(gt=0, description="裁窗高；同一批所有裁窗必须等大")


class BatchRequest(BaseModel):
    frames: list[FrameIn] = Field(min_length=1)
    crops: list[CropIn] = Field(min_length=1)


class BatchResponse(BaseModel):
    ok: bool = True
    batch_size: int
    channels: int = 3
    layout: str = "NCHW"
    color_order: str = "RGB"
    dtype: str = "float32"
    crop_shape: list[int] = Field(description="[height, width] of each crop")
    tensor_shape: list[int] = Field(description="[N, 3, H, W]")
    workpiece_ids: list[str] = Field(
        description="工件号，顺序与 tensor 第 0 维（裁窗请求顺序）一致"
    )
    tensor_b64: str = Field(description="base64 编码的原始 float32 小端 NCHW 张量字节")
    tensor_bytes: int
    native_ms: float = Field(description="C++ 融合内核调用本身的墙钟耗时（毫秒，不含 HTTP/Base64/封送）")
    conversion: str = (
        "BT.601 limited-range; clamp RGB to [0,255]; divide by 255; "
        "out-of-frame pixels are exactly 0"
    )

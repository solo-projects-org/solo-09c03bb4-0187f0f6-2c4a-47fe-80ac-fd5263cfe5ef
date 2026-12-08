# NV12 批量裁窗 → RGB float32 NCHW 张量服务

多台质检相机共用一个复判模型：各相机把带帧号的 NV12 原始帧（含宽高与 Y/UV 行步长）
发给本服务，每个裁窗携带帧号与工件号且裁窗等大；服务用 **C++ 融合内核**批量完成
NV12 → RGB、BT.601 有限范围转色、归一化，输出 **float32 / RGB 顺序 / NCHW** 张量，
并严格按裁窗请求顺序回传张量与工件号。

- FastAPI 接收（JSON + base64，或 multipart 原始平面分片）
- C++17 共享库 `libnv12batch.so`，经 ctypes 调用；热路径**不生成整帧 RGB 中间图**
- 固定夹具含稀疏窗、重叠窗、奇数起点、越界窗、行尾填充垃圾字节、重复几何
- 同机预热后与「C++ 先转整帧再裁窗」基线**逐值比对（2,257,920 值 0 差异）**，
  报告两路原生耗时与峰值临时内存（扣除输入平面与最终张量）
- Docker Compose 一键启动 API，`bench` profile 运行原生基准

## 目录结构

```
app/                 FastAPI 服务
  main.py            路由 / JSON+multipart 分发 / 错误处理 / 健康检查
  schemas.py         请求/响应模型（base64 字符串与原始字节都接受）
  service.py         整批校验、帧号/平面长度核对、编排与计时
  native.py          ctypes 绑定 + C ABI 结构
  reference.py       独立 NumPy 参考实现（仅测试用）
cpp/
  color.h           共享 BT.601 有限范围公式与 UV 坐标映射（两路同一份）
  nv12_core.h/.cpp  C ABI：融合路径 nv12_convert_fused + 整帧基线 nv12_convert_baseline
  bench.cpp         固定夹具基准：预热/计时/逐值比对/内存统计/JSON 报告
tools/generate_fixture.py   确定性夹具生成器（纯标准库）
examples/
  call_api.py        可调用示例（纯标准库，加载夹具→POST→解码→校验顺序/数值）
  curl_example.sh    curl 调用示例（使用 fixtures/sample_request.json）
tests/               pytest：API 契约、NumPy 逐值 parity、拒绝场景、multipart、基准
scripts/             build_native.sh / run_bench.sh / selftest.sh
fixtures/            生成的固定夹具（manifest.json、bench_manifest.tsv、
                     sample_request.json、frames/*.y|*.uv）
reports/             benchmark_report.json（实测报告）
Dockerfile           多阶段：g++ 编译原生产物 → python:3.11-slim 运行
docker-compose.yml   api 服务 + bench(profile) 服务
Makefile             make lib / bench / fixture / test / selftest / run
```

## 关键语义约定（与实现、测试、基准三方一致）

1. **帧约束**：`width`、`height` 必须为偶数；`y_stride >= width`、`uv_stride >= width`。
2. **平面长度契约**：Y 平面字节数必须恰为 `height * y_stride`；UV 平面（`height/2` 行）
   必须恰为 `(height/2) * uv_stride`。长度不符或帧号找不到 → **整批拒绝（400）**，
   不产生任何部分张量。
3. **行尾填充**：只按 `row * stride + pixel` 索引有效像素列，stride 多出的填充字节
   （夹具中填 `0xAA/0xDE` 垃圾）永远不会被当作像素。
4. **UV 取样与奇数起点**：NV12 为 4:2:0、左上共址。输出像素对应的原帧坐标为
   `(sx=x+i, sy=y+j)`，其 UV 对取 `UV[floor(sy/2)*uv_stride + floor(sx/2)*2 .. +1]`
   （NV12 交错顺序 U 在前、V 在后）。即 **UV 按所选原帧坐标取样**；裁窗起点为奇数时
   不做偶数对齐，而是自然改变裁窗网格的色度相位。
5. **越界填 0**：`sx/sy` 落在帧外的输出像素，RGB 三个通道精确写 `0.0f`
   （不是 Y=16 转出的黑）。
6. **转色公式**（BT.601 有限范围，float）：
   ```
   R = 1.164*(Y-16) + 1.596*(V-128)
   G = 1.164*(Y-16) - 0.392*(U-128) - 0.813*(V-128)
   B = 1.164*(Y-16) + 2.017*(U-128)
   ```
   先逐通道夹到 `[0,255]`，再乘 `1/255` 得到 `[0,1]` float32。
7. **输出布局**：`tensor_shape = [N, 3, H, W]`（N=裁窗数，H/W=统一裁窗高宽），
   通道顺序 RGB，每个裁窗内部平面顺序 R、G、B；第 0 维与响应 `workpiece_ids`
   都严格等于请求中 `crops` 的顺序。

## 用 Docker Compose 启动

```bash
# 构建并启动 API（监听 8000）
docker compose up --build api
# 健康检查
curl -s http://localhost:8000/healthz

# 另开终端：可调用示例（容器外宿主执行，示例纯标准库）
python3 examples/call_api.py --base-url http://localhost:8000
bash examples/curl_example.sh
```

运行原生基准（融合路径 vs 整帧基线，报告写入宿主 `./reports/benchmark_report.json`）：

```bash
docker compose --profile bench run --rm bench
cat reports/benchmark_report.json
```

> 说明：本仓库的实测在无 Docker 守护进程的沙箱中完成，Dockerfile/compose 的构建与
> 运行步骤均用等价原生命令验证（g++ 12 编译、与镜像内相同的依赖版本、uvicorn 实跑）；
> 详见 [DELIVERY.md](DELIVERY.md) 的“未完成项/限制”。

## 本地原生构建与自测（不依赖 Docker）

```bash
# 1) C++ 共享库 + 基准二进制
make lib bench-bin
# 2) 生成固定夹具（已随仓库提供生成产物，可重复生成）
python3 tools/generate_fixture.py
# 3) 原生基准（逐值比对 + 耗时 + 峰值内存 → reports/benchmark_report.json）
make bench
# 4) Python 依赖（建议虚拟环境）
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
# 5) 全部测试
make test PYTHON=python3
# 或一键全流程（构建+夹具+基准+pytest+真实 uvicorn+示例客户端）
PYTHON=python3 bash scripts/selftest.sh
# 6) 直接启动服务
make run            # 或：PYTHONPATH=. python3 -m uvicorn app.main:app --port 8000
```

## API 契约

### `POST /v1/nv12/batch-crops`（别名：`/api/v1/nv12/batch-crops`、`/v1/convert`、
`/api/convert`、`/convert`）

**JSON 请求**（`y`/`uv` 为标准 base64 的原始平面字节）：

```json
{
  "frames": [
    {
      "frame_id": "cam-a-f1",
      "width": 320, "height": 240,
      "y_stride": 320, "uv_stride": 320,
      "y": "<base64, 长度 240*320>",
      "uv": "<base64, 长度 120*320>"
    }
  ],
  "crops": [
    {"frame_id": "cam-a-f1", "workpiece_id": "WP-001",
     "x": 1, "y": 1, "width": 224, "height": 224}
  ]
}
```

**200 响应**：

```json
{
  "ok": true,
  "batch_size": 1,
  "channels": 3,
  "layout": "NCHW",
  "color_order": "RGB",
  "dtype": "float32",
  "crop_shape": [224, 224],
  "tensor_shape": [1, 3, 224, 224],
  "workpiece_ids": ["WP-001"],
  "tensor_b64": "<base64；解码后为小端 float32，长度 N*3*H*W*4 字节>",
  "tensor_bytes": 602112,
  "native_ms": 11.9,
  "conversion": "BT.601 limited-range; ..."
}
```

解码张量（Python）：

```python
import base64, numpy as np
t = np.frombuffer(base64.b64decode(resp["tensor_b64"]), dtype=np.float32)
t = t.reshape(resp["tensor_shape"])          # [N,3,H,W], RGB, 值在 [0,1]
```

**multipart 方式**：表单字段 `meta` 为上述不含平面字节的 JSON
（frames 元数据 + crops），每个帧上传两个文件分片，文件名约定
`<frame_id>.y` / `<frame_id>.uv`（也支持字段名 `y_<frame_id>` / `uv_<frame_id>`，
或在 meta 帧对象里用 `y_part`/`uv_part` 指定字段名）。

**错误响应**（整批拒绝，`HTTP 400`，结构统一）：

```json
{"ok": false, "error": {"code": "FRAME_NOT_FOUND",
  "message": "裁窗 WP-... 引用的帧号 'xxx' 不在本批 frames 中；整批退回",
  "details": {"frame_id": "xxx", "known_frame_ids": ["..."]}}}
```

错误码：`BAD_JSON` / `BAD_DIMENSIONS`（宽高非偶数）/ `BAD_STRIDE` /
`PLANE_LENGTH_MISMATCH`（含 expected/actual 字节数）/ `DUPLICATE_FRAME_ID` /
`CROP_SIZE_MISMATCH`（裁窗不等大）/ `FRAME_NOT_FOUND` / `BATCH_TOO_LARGE`(413) /
`UNSUPPORTED_CONTENT_TYPE`(415) / `BAD_MULTIPART*` / `NATIVE_CONVERSION_FAILED`(500)。
Pydantic 结构错误返回标准 422。

### `GET /healthz`

返回 `{"status":"ok", ..., "native_library":"/app/build/libnv12batch.so"}`，
供 Docker healthcheck 与编排探活。

## 固定夹具与基准结果摘要

夹具（`tools/generate_fixture.py`，种子 `20261208`，确定性）：

| 帧号 | 宽×高 | Y/UV 步长 | 覆盖点 |
|---|---|---|---|
| cam-a-f1 | 320×240 | 320/320 | 小帧、奇数起点、越界窗 |
| cam-b-f2 | 640×480 | 656/656 | 行尾 16B 填充、5 个高度重叠窗、越界簇 |
| cam-c-f3 | 1280×720 | 1280/1296 | 稀疏大帧窗、UV 填充、右下越界、重复几何 |
| cam-d-f4 | 256×256 | 288/272 | Y/UV 不同步长与填充 |

共 **15 个 224×224 裁窗**（4 个稀疏、4 个重叠簇 + 1 个近距重叠、越界、奇数起点、
1 组同几何不同工件号）。

本机（Intel i5-8279U @2.40GHz，8 逻辑核，Linux 7.0，g++ 12.2 `-O2`）
预热 20 次、计时 200 轮交替采样的最近一次报告 `reports/benchmark_report.json`
（2026-12-08 16:57 UTC 生成；多次运行中位值在 ±15% 内波动）：

| 路径 | 中位耗时 | 最小 | 均值 | p95 | 峰值临时内存 |
|---|---:|---:|---:|---:|---:|
| **融合直转（服务热路径）** | **11.33 ms** | 10.09 | 11.92 | 15.08 | **0 B** |
| 先整帧 RGB float 再裁窗（基线） | 15.98 ms | 13.93 | 17.14 | 22.99 | 11,059,200 B（10.55 MiB） |

- 中位加速比 **1.41×**；逐值比对 **2,257,920 / 2,257,920 完全相等，0 个位级差异**。
- 基线临时内存为最大被引用整帧 `1280×720×3×float32 = 11,059,200 B`；
  4 个帧各分配一次（累计 16,453,632 B），输入 NV12 与两份最终张量均未计入。
- 另：FastAPI 实跑时 C++ 内核调用本身约 11.9 ms（`examples/curl_example.sh` 实测
  `native_ms=11.8564`）；API 输出与独立 NumPy 参考在本机也为 2,257,920 值逐位相同。

> 耗时随机器负载有 ±15% 级波动，复现请以你机器上 `scripts/run_bench.sh` 的报告为准。

## 配置

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `NV12_LIB_PATH` | `<repo>/build/libnv12batch.so`，其次 `/app/build/...` | C++ 共享库路径 |
| `NV12_MAX_BATCH_BYTES` | `268435456`（256 MiB） | 输出张量字节上限 |

## 测试

`tests/`（14 个用例）覆盖：健康检查；夹具全量 15 窗的形状/顺序/值域/与 NumPy 参考
逐值一致/越界精确零；请求逆序时张量行随请求重排且位级一致；全部整批拒绝场景
（帧号缺失、Y/UV 长度不符、奇数宽高、裁窗不等大、帧号重复、空 crops、错误 Content-Type）；
带填充垃圾字节的小帧 + 奇数起点 + 全越界窗的手工语义核对；multipart 上传；
基准二进制自身的报告契约（PASS、0 差异、内存数字）。

```bash
pip install -r requirements-dev.txt
make test PYTHON=python3
```

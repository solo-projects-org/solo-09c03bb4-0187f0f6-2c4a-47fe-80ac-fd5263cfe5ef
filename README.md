# NV12 批量裁窗 → RGB float32 NCHW 张量服务 + 复判断尾结果核对

多台质检相机共用一个复判模型：各相机把带帧号的 NV12 原始帧（含宽高与 Y/UV 行步长）
发给本服务，每个裁窗携带帧号与工件号且裁窗等大；服务用 **C++ 融合内核**批量完成
NV12 → RGB、BT.601 有限范围转色、归一化，输出 **float32 / RGB 顺序 / NCHW** 张量，
并严格按裁窗请求顺序回传张量与工件号。

在此之上，本仓库新增**复判结果断尾核对 API**：复判进程提前退出会留下半截 JSON，
值班员以裁窗响应的 `workpiece_ids` 为清单，分片上传 UTF-8 JSON 结果数组；服务用
**纯标准库增量流式解析器**（任意字节切分结论一致、断尾保留此前完整判定、
>64 KiB 像素置信度数组逐值核对且解析额外内存不随数组长度增长），按裁窗原序返回
可用判定与重跑清单，另报清单外序号、标出视角未齐的工件，并回传解析内存峰值、
临时文件峰值与收完报文到出清单的耗时。

- FastAPI 接收（JSON + base64，或 multipart 原始平面分片）
- C++17 共享库 `libnv12batch.so`，经 ctypes 调用；热路径**不生成整帧 RGB 中间图**
- 固定夹具含稀疏窗、重叠窗、奇数起点、越界窗、行尾填充垃圾字节、重复几何
- 同机预热后与「C++ 先转整帧再裁窗」基线**逐值比对（2,257,920 值 0 差异）**，
  报告两路原生耗时与峰值临时内存（扣除输入平面与最终张量）
- 复判核对：`examples/replay_review.py` 附**同批整块 / 逐字节 / 断尾**三种 API 回放
  （26 项断言全过），`tools/bench_review.py` 用 0 B～4 MiB 置信度数组测开销，
  实测解析峰值内存恒定 ~136 KiB
- Docker Compose 一键启动 API，`replay` / `review-bench` / `bench` 三个 profile
  分别运行回放、核对开销基准与原生基准

## 目录结构

```
app/                 FastAPI 服务
  main.py            路由 / JSON+multipart 分发 / 错误处理 / 健康检查 / 挂载复核路由
  schemas.py         请求/响应模型（base64 字符串与原始字节都接受）
  service.py         整批校验、帧号/平面长度核对、编排与计时
  native.py          ctypes 绑定 + C ABI 结构
  reference.py       独立 NumPy 参考实现（仅测试用）
  review_parser.py   复判结果增量流式 JSON 解析器（字节切分无关、conf 流式核对）
  review_engine.py   清单核对规则、会话注册表、临时文件台账、内存峰值计量
  review_api.py      /v1/review/* 路由（sessions / results / reconcile）
cpp/
  color.h           共享 BT.601 有限范围公式与 UV 坐标映射（两路同一份）
  nv12_core.h/.cpp  C ABI：融合路径 nv12_convert_fused + 整帧基线 nv12_convert_baseline
  bench.cpp         固定夹具基准：预热/计时/逐值比对/内存统计/JSON 报告
tools/generate_fixture.py   确定性夹具生成器（纯标准库）
tools/bench_review.py       不同大小置信度数组的核对开销/内存测量（纯标准库）
examples/
  call_api.py        可调用示例（纯标准库，加载夹具→POST→解码→校验顺序/数值）
  replay_review.py   复核 API 回放：真实裁窗响应取清单→整块/逐字节/断尾/多视角
  curl_example.sh    curl 调用示例（使用 fixtures/sample_request.json）
tests/               pytest：API 契约、NumPy 逐值 parity、拒绝场景、multipart、
                     基准契约、tests/test_review.py（35 例：解析器切分不变性、
                     断尾、内存有界、全部核对规则与 HTTP 指标契约）
scripts/             build_native.sh / run_bench.sh / selftest.sh
fixtures/            生成的固定夹具（manifest.json、bench_manifest.tsv、
                     sample_request.json、frames/*.y|*.uv）
reports/             benchmark_report.json（原生基准）、
                     review_replay_report.json（26 项回放证据）、
                     review_overhead_report.json（置信度开销实测）
Dockerfile           多阶段：g++ 编译原生产物 → python:3.11-slim 运行
docker-compose.yml   api 服务 + review-replay / review-bench / bench 三个 profile
Makefile             make lib / bench / fixture / test / review-test /
                     review-replay / review-bench / selftest / run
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

复判核对回放与置信度开销（API 需已在 `api` 服务健康）：

```bash
# 同批整块 / 逐字节 / 断尾 API 回放 + 多视角场景，证据写 reports/review_replay_report.json
docker compose --profile replay run --rm review-replay
# 0 B~4 MiB 置信度数组开销与有界内存测量，写 reports/review_overhead_report.json
docker compose --profile review-bench run --rm review-bench
```

> 说明：本仓库的实测在无 Docker 守护进程的沙箱中完成，Dockerfile/compose 的构建与
> 运行步骤均用等价原生命令验证（g++ 12 编译、与镜像内相同的依赖版本、uvicorn 实跑、
> `examples/replay_review.py` 对真实 uvicorn 26 项断言全过、`tools/bench_review.py`
> 六档尺寸实测）；在有 Docker 的环境中应先执行一次
> `docker compose up --build api` 与两个 profile 复核，详见 [DELIVERY.md](DELIVERY.md)。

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
# 5) 全部测试（49 个：原 14 个 NV12 契约/parity + 35 个复核解析/规则/HTTP）
make test PYTHON=python3
# 只跑复核模块
make review-test PYTHON=python3
# 或一键全流程（构建+夹具+原生基准+pytest+真实 uvicorn+裁窗示例+复核回放+快速开销）
PYTHON=python3 bash scripts/selftest.sh
# 6) 直接启动服务
make run            # 或：PYTHONPATH=. python3 -m uvicorn app.main:app --port 8000
# 7) 另开终端：复核三模式回放与置信度开销（服务在 8000 时）
python3 examples/replay_review.py --base-url http://127.0.0.1:8000 --mode all
python3 tools/bench_review.py --base-url http://127.0.0.1:8000
# 或 make review-replay / make review-bench REVIEW_BASE_URL=http://127.0.0.1:8000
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

## 复判结果断尾核对 API（`/v1/review`）

复判进程提前退出会留下**半截 JSON 结果数组**。本服务以裁窗响应
`POST /v1/nv12/batch-crops` 返回的 `workpiece_ids`（按裁窗请求原序，下标即
从 0 起的裁窗序号 `seq`）为清单，接收 UTF-8 JSON 结果数组并给出重跑清单。

### 工作流（两段式，与值班操作一致）

```bash
# 1) 用裁窗响应的 workpiece_ids 登记清单（也可直接传整个 crop_response）
curl -s http://localhost:8000/v1/review/sessions \
  -H 'Content-Type: application/json' \
  -d '{"workpiece_ids": ["WP-001", "WP-002", ...]}'
# -> {"ok": true, "session_id": "ab12...", "workpiece_count": 15,
#     "results_path": "/v1/review/sessions/ab12.../results"}

# 2) 把复判进程留下的结果数组文件分片/整块 POST 上去（任意字节切分均可）
curl -s http://localhost:8000/v1/review/sessions/ab12.../results \
  -H 'Content-Type: application/json' --data-binary @results.json \
  -o review_report.json
```

也提供单次信封接口（流式解析同一个引擎）：

```bash
curl -s http://localhost:8000/v1/review/reconcile \
  -H 'Content-Type: application/json' \
  -d '{"workpiece_ids": ["WP-001", ...], "results": [ {结果项}, ... ]}'
# 别名：POST /api/v1/review/reconcile
```

### 结果项 schema

```json
{
  "seq": 3,                 // 从 0 起的裁窗序号，对应 workpiece_ids[seq]
  "workpiece_id": "WP-OVL-01",
  "verdict": 1,            // 仅接受整数 0 / 1（true/false、1.0 不算）
  "conf": [0.91, 0.88]     // 可选：像素置信度数字数组，逐值流式核对
}
```

- 数组可乱序；同一 `(seq, verdict)` 的重复提交**只计一次**（`observed.occurrences`
  保留原始次数、`duplicate_collapsed` 记录合并数）。
- 每项的 `conf` 不落地为 Python 列表：扫描时只维护计数、Kahan 和、min/max、
  越界计数与 BLAKE2b 摘要，响应里给出 `confidence` 核对摘要；**数组超过 64 KiB
  甚至数 MiB 时解析额外内存仍为 O(1) 量级**（实测峰值恒定 ~136 KiB，见下）。

### 核对规则与响应

| 情况 | 判定 | 原因码 |
|---|---|---|
| 清单窗没有任何完整结果项（含断尾未写到） | 重跑 | `MISSING` |
| 同一 `seq` 出现不同 0/1 判定 | 重跑 | `VERDICT_CONFLICT` |
| 项内 `workpiece_id` ≠ `workpiece_ids[seq]` | 重跑 | `WORKPIECE_MISMATCH` |
| `verdict` 缺失/非 0/1 整数、缺工件号 | 重跑 | `INVALID_VERDICT` / `MISSING_WORKPIECE_ID` |
| `seq` 不在 `[0, N)` 或无法解析 | **另报** `out_of_manifest` | `SEQ_OUT_OF_MANIFEST` / `SEQ_MISSING_OR_INVALID` |
| 报文在数组闭合前结束（断尾） | 报告 `truncated=true` + `truncation.reason/at_bytes`，**此前已闭合且核对通过的判定全部保留** | `result_status="truncated"` |
| JSON 语法损坏 | 报告 `parse_error`，仍保留损坏点之前的完整项 | `result_status="parse_error"` |

响应关键字段（`windows` 严格按裁窗原序，每项含 `state/verdict/reasons/confidence/
observed`）：

```json
{
  "ok": true,
  "result_status": "complete",          // complete | truncated | parse_error
  "truncated": false,
  "truncation": null,
  "manifest": {"count": 15, "distinct_workpieces": 15, "workpiece_ids": [...]},
  "usable":  [{"seq": 0, "workpiece_id": "WP-SPARSE-01", "verdict": 1,
               "confidence": {...}, "occurrences": 1, "duplicate_collapsed": 0}],
  "rerun":   [{"seq": 1, "workpiece_id": "WP-SPARSE-02", "reasons": ["MISSING"], ...}],
  "out_of_manifest": [{"seq": 99, "reasons": ["SEQ_OUT_OF_MANIFEST"], ...}],
  "incomplete_views": [
    {"workpiece_id": "WP-MV-A", "view_seqs": [0, 4, 9], "view_count": 3,
     "available_view_seqs": [0, 9], "unavailable_seqs": [4],
     "reasons": {"4": ["MISSING"]}}
  ],
  "stats": {"manifest_windows": 15, "usable_windows": 11, "rerun_windows": 4,
            "out_of_manifest_groups": 2, "incomplete_view_workpieces": 4,
            "complete_items_parsed": 17, "confidence_values_scanned": 9003},
  "metrics": {"finalize_ms": 359.0, "parse_peak_bytes": 143233,
              "process_max_rss_bytes": 114335744, "temp_spool_bytes": 90017,
              "temp_peak_bytes": 90275, "confidence_values_scanned": 9003,
              "body_bytes": 90017}
}
```

**视角未齐的工件**：同一 `workpiece_id` 可在清单中出现多次（多相机/多视角裁窗，
`view_seqs` 列出全部序号）。只有该工件的**所有**视角窗都 `usable` 才算齐；任一视角
重跑/缺失/冲突/错配都会进入 `incomplete_views` 并指出 `unavailable_seqs` 与原因。

**HTTP 状态约定**：断尾、冲突、错配、缺报等业务结论一律 `200` + 结构化报告
（值班员需要这份清单）；仅会话不存在（`REVIEW_SESSION_NOT_FOUND` → 404）、
Content-Type 非 JSON（415）、信封清单无法建立（`MANIFEST_REQUIRED` /
`MANIFEST_TRUNCATED` → 400）、报文超 `NV12_REVIEW_MAX_BODY_BYTES`（413）等
传输/契约问题返回统一 `{"ok": false, "error": {...}}`。

### 任意字节切分结论一致

服务端先把请求体按到达分片写入临时 spool 文件，再以 64 KiB 块喂给
`app/review_parser.py` 的增量状态机（带增量 UTF-8 解码，切在多字节字符中间也正确）；
解析器本身也是严格增量的，单元测试对小报文**穷举所有切分位置**、对大置信度数组
跑 1/2/3/7/16/64/4096/65535/65536/65537 字节分片矩阵，并逐字节喂入含中文的报文，
结论（含 conf 摘要）完全一致。回放脚本还在真实 uvicorn 上用 1 字节/写重放 90 KB
报文，语义报告与整块发送逐字段相等。

### 三项资源/耗时指标

每个报告的 `metrics` 都带：

- `parse_peak_bytes`：本次解析+核对的 tracemalloc Python 分配峰值（请求内
  start/stop，请求间独立）；
- `temp_spool_bytes` / `temp_peak_bytes`：本请求临时 spool 文件字节数 / 进程内
  并发 spool 的累计峰值（文件用后即删，目录由 `NV12_REVIEW_TMPDIR` 控制）；
- `finalize_ms`：收完最后一个报文字节到清单报告生成的墙钟耗时（含流式解析与核对；
  该计时区间内开启了内存计量，数字偏保守）；
- 另附 `process_max_rss_bytes`（`ru_maxrss` 进程高水位）、`body_bytes`、
  `confidence_values_scanned`。

### 回放与开销实测

```bash
# 对已启动的服务跑三种回放（纯标准库，内含真实裁窗调用取清单）
python3 examples/replay_review.py --base-url http://localhost:8000 --mode all
#   覆盖：同批整块 / 逐字节(1B) + 7/64/4096 分片矩阵 / 断尾前缀(整块与逐字节) /
#         信封端点交叉比对 / 三相机同工件多视角场景；26 项断言，
#         证据写 reports/review_replay_report.json，失败退出码 1。

# 不同大小置信度数组的开销测量（默认 0/1KiB/64KiB/128KiB/1MiB/4MiB，3 次中位）
python3 tools/bench_review.py --base-url http://localhost:8000
python3 tools/bench_review.py --base-url http://localhost:8000 --quick   # 快档
#   报告写 reports/review_overhead_report.json；解析峰值超 16 MiB 阈值则退出码 1。

# Docker Compose 方式（API 需先 up --build api）
docker compose --profile replay run --rm review-replay
docker compose --profile review-bench run --rm review-bench
```

本机沙箱实测（Python 3.11.2 + 钉版本依赖，真实 uvicorn，2026-12-08；
完整报告 `reports/review_overhead_report.json`，每组 1 次预热 + 3 次计时取中位）：

| 目标 conf 大小 | conf 值数 | 序列化 conf | 请求体 | `finalize_ms` 中位 | 客户端 ms 中位 | `parse_peak` 中位 |
|---:|---:|---:|---:|---:|---:|---:|
| 无 conf | 0 | 0 B | 845 B | 3.9 | 7.5 | 75.4 KiB |
| 1 KiB | 113 | 1,001 B | 1,968 B | 10.7 | 13.8 | 77.1 KiB |
| 64 KiB | 7,281 | 64,718 B | 72,853 B | 207.6 | 210.9 | **136.4 KiB** |
| 128 KiB | 14,563 | 129,446 B | 144,863 B | 494.3 | 497.5 | **136.4 KiB** |
| 1 MiB | 116,508 | 1,035,599 B | 1,152,961 B | 3,407 | 3,463 | **136.4 KiB** |
| 4 MiB | 466,033 | 4,142,439 B | 4,609,326 B | 13,957 | 14,081 | **136.4 KiB** |

解析峰值在 64 KiB～4 MiB（46.6 万个置信度值）区间**恒定 136.4 KiB**，证明解析额外
内存不随数组长度增长（报文本身落临时文件，峰值即最大请求体 4.4 MiB）；耗时随扫描
值数近似线性（纯标准库逐字符状态机；关闭 tracemalloc 计量时 4.4 MiB 裸解析约
3.0 s，计量开启时约 14.8 s，API 的 `finalize_ms` 为含计量的保守值）。回放场景
（90 KB / 9,000 个 conf 值 + 17 个乱序结果项）整块 `finalize≈359 ms`、
`parse_peak≈140 KiB`，逐字节传输结论与整块完全一致。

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
（2026-12-08 21:37 UTC 由 `scripts/selftest.sh` 复跑生成；多次运行中位值在 ±15% 内波动）：

| 路径 | 中位耗时 | 最小 | 均值 | p95 | 峰值临时内存 |
|---|---:|---:|---:|---:|---:|
| **融合直转（服务热路径）** | **10.73 ms** | 9.81 | 11.13 | 13.95 | **0 B** |
| 先整帧 RGB float 再裁窗（基线） | 15.01 ms | 13.64 | 15.79 | 21.62 | 11,059,200 B（10.55 MiB） |

- 中位加速比 **1.40×**；逐值比对 **2,257,920 / 2,257,920 完全相等，0 个位级差异**。
- 基线临时内存为最大被引用整帧 `1280×720×3×float32 = 11,059,200 B`；
  4 个帧各分配一次（累计 16,453,632 B），输入 NV12 与两份最终张量均未计入。
- 另：FastAPI 实跑时 C++ 内核调用本身约 11.5 ms（复核回放中真实裁窗调用实测
  `native_ms=11.51`）；API 输出与独立 NumPy 参考在本机也为 2,257,920 值逐位相同。

> 耗时随机器负载有 ±15% 级波动，复现请以你机器上 `scripts/run_bench.sh` 的报告为准。

## 配置

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `NV12_LIB_PATH` | `<repo>/build/libnv12batch.so`，其次 `/app/build/...` | C++ 共享库路径 |
| `NV12_MAX_BATCH_BYTES` | `268435456`（256 MiB） | 裁窗输出张量字节上限 |
| `NV12_REVIEW_MAX_BODY_BYTES` | `268435456`（256 MiB） | 复核结果报文 spool 字节上限（超限 413） |
| `NV12_REVIEW_TMPDIR` | 系统临时目录（容器内 `/tmp`） | 结果报文临时 spool 目录（用后即删） |
| `NV12_REVIEW_SESSION_TTL` | `3600` 秒 | 清单会话 TTL |
| `NV12_REVIEW_MAX_SESSIONS` | `256` | 内存清单会话上限（超出淘汰最旧） |

## 测试

`tests/`（**49 个用例**）覆盖：健康检查；夹具全量 15 窗的形状/顺序/值域/与 NumPy 参考
逐值一致/越界精确零；请求逆序时张量行随请求重排且位级一致；全部整批拒绝场景
（帧号缺失、Y/UV 长度不符、奇数宽高、裁窗不等大、帧号重复、空 crops、错误 Content-Type）；
带填充垃圾字节的小帧 + 奇数起点 + 全越界窗的手工语义核对；multipart 上传；
基准二进制自身的报告契约（PASS、0 差异、内存数字）。

`tests/test_review.py`（35 个用例）覆盖复核链路：解析器字段/conf 摘要；**小报文穷举
全部字节切分位置**结论一致、中文与转义、10 档分片矩阵（含 1 字节）、断尾保留闭合项、
多字节 UTF-8 切分、坏 JSON 容错、信封模式；64 KiB～1.2 MiB conf 经文件驱动解析的
tracemalloc 峰值有界；引擎的乱序重排、同窗同判定去重、冲突/错配/缺报/清单外/负序号/
缺序号、多视角 `incomplete_views` 分组、断尾语义；HTTP 会话与信封端点、逐字节
chunked 与整块语义相等、截断 200、未知会话 404、清单缺失/截断 400、415/400、
大 conf 的 `parse_peak_bytes` 有界与指标契约。

```bash
pip install -r requirements-dev.txt
make test PYTHON=python3          # 全量 49 例
make review-test PYTHON=python3   # 仅复核 35 例
```

端到端回放与开销证据（对真实 uvicorn）：`reports/review_replay_report.json`
（26/26 断言）、`reports/review_overhead_report.json`（六档尺寸）。


# 交付报告：多相机 NV12 批量裁窗 → C++ RGB float32 NCHW 服务

日期：2026-12-08　分支：`main`（工作区交付，未做 git commit，按约定等用户确认后再提交）

## 1. 任务要求 → 交付对照

| # | 要求 | 交付物 / 落实位置 | 状态 |
|---|---|---|---|
| 1 | FastAPI 接收带帧号的 NV12 原始帧、宽高、Y/UV 行步长，宽高为偶数 | `app/main.py`、`app/schemas.py`、`app/service.py`；JSON(base64) 与 multipart 两种协议；偶数校验 `BAD_DIMENSIONS`（Python + C++ 双校验） | ✅ 实测 |
| 2 | 每个裁窗带帧号和工件号，裁窗等大 | `CropIn.frame_id/workpiece_id/...`；`CROP_SIZE_MISMATCH` 整批拒绝；C++ 也校验等大 | ✅ 实测 |
| 3 | C++ 批量转 RGB 顺序 float32 NCHW，按请求顺序回传张量与工件号 | `cpp/nv12_core.cpp::nv12_convert_fused`（C ABI）→ `app/native.py` ctypes → `BatchResponse.tensor_b64` + `workpiece_ids`；逆序请求测试证明行序随请求 | ✅ 实测 |
| 4 | UV 按所选原帧坐标取样，允许奇数起点 | `cpp/color.h::chroma_index`（`floor(s/2)` 作用于 `x0+i/y0+j`）；不做偶数对齐；`test_stride_padding...` 核对 (1,1) 起点具体像素 | ✅ 实测 |
| 5 | 越界位置填 0；行尾填充字节不能当像素 | 越界三通道精确写 `0.0f`；全部按 stride 寻址；夹具填充 `0xAA/0xDE` 垃圾；测试断言越界区全 0、填充不影响结果 | ✅ 实测 |
| 6 | BT.601 有限范围公式，夹 0~255 后 /255 | `cpp/color.h::yuv_to_rgb255`（标准系数 1.164/1.596/−0.392/−0.813/2.017，Y−16、C−128）+ `normalize255`；NumPy 参考同式 | ✅ 逐值一致 |
| 7 | 帧号找不到或平面长度不符退回整批 | 转换前完成全部校验；`FRAME_NOT_FOUND` / `PLANE_LENGTH_MISMATCH`（含 expected/actual）返回 400，无部分张量；4 个专项测试 | ✅ 实测 |
| 8 | 热路径不生成整帧 RGB 中间图 | 融合内核直接写调用方 NCHW 输出；基准内存统计融合路径临时峰值 = 0 B；代码中无整帧缓冲 | ✅ 代码+度量 |
| 9 | 固定夹具含稀疏、重叠裁窗 | `tools/generate_fixture.py`（种子 20261208）生成 4 帧 + 15 个 224² 窗：大帧稀疏窗、5 窗重叠簇、奇数起点、右下越界、stride 填充、同几何不同工件号 | ✅ 已生成并入库于工作区 `fixtures/` |
| 10 | 同机预热后与「C++ 先整帧再裁窗」基线逐值比对 | `cpp/bench.cpp` + `nv12_convert_baseline`（共享 `color.h`）；20 预热 + 200 交替计时；2,257,920 值 **0 个位级差异** | ✅ PASS |
| 11 | 报告两路原生耗时与峰值临时内存（扣除输入和最终张量） | `reports/benchmark_report.json` + 控制台表格；自定义临时缓冲记账，输入平面/输出张量不计；另附 `ru_maxrss` 思路但未混入 headline | ✅ 见 §3 |
| 12 | Docker Compose 启动 + 可调用 API 示例 | `Dockerfile`（多阶段）、`docker-compose.yml`（api + bench profile）、`examples/call_api.py`（纯标准库）、`examples/curl_example.sh` | ✅ 文件齐备；原生等价验证通过（沙箱无 Docker，见 §5） |
| 13 | 交付前核对改动、自测关键场景、写清完成内容/实测/未完成项 | 本文件 + `README.md`；`scripts/selftest.sh` 一键全流程；14 个 pytest 全绿 | ✅ |

## 2. 完成内容概览

**服务链路**：HTTP(JSON/multipart) → Pydantic 模型（base64 字符串或原始字节统一解码）
→ `service.py` 整批语义校验（帧号唯一/存在、偶数宽高、stride≥宽、平面长度严格等于
`h*y_stride` 与 `(h/2)*uv_stride`、裁窗等大、输出上限 256 MiB）
→ ctypes 调用 `libnv12batch.so` 的融合 C++ 内核
→ 返回 base64(float32 小端 NCHW)、`tensor_shape`、`workpiece_ids`、C++ 内核自身耗时。

**C++ 两路实现共用同一份像素数学 `cpp/color.h`**，保证比对公平且位级一致：

- 融合路径 `nv12_convert_fused`：每个裁窗像素直接按原帧坐标取 Y/UV，越界写 0，
  转色→夹取→归一化→直接写 NCHW 三个平面；无任何整帧/整图临时缓冲。
- 基线 `nv12_convert_baseline`：按首次引用顺序逐帧把**整帧**转成 packed float32 RGB
  （夹取后的 0~255 值，不做 uint8 量化，因此与融合路径算术完全同构），再从该临时图
  裁窗归一化；用 `nv12_mem_stats_t` 记录临时缓冲峰值/累计/个数。

**基准程序** `cpp/bench.cpp`：解析 `fixtures/bench_manifest.tsv` 与原始平面文件，
同进程同输入，20 次预热后 200 轮交替计时（steady_clock，每轮一次完整批调用），
输出 median/min/mean/p95、加速比、内存、逐值比对（精确 `!=` 计数 + 最大绝对差），
写 `reports/benchmark_report.json`，比对失败时退出码 1。

**测试** `tests/`（14 用例）：夹具全量端到端 + 独立 NumPy 参考 parity；逆序请求行重排
且位级一致；健康检查；7 类拒绝场景；填充垃圾/奇数起点/全越界小帧的手工语义；
multipart；基准二进制报告契约（含基线峰值必须等于 1280×720×3×4=11,059,200 B、
4 个临时缓冲）。

**工程化**：`Makefile`（lib/bench-bin/fixture/bench/test/run/selftest/clean）、
`scripts/` 三个脚本、`requirements.txt`（运行时 4 个钉版本依赖）、
`requirements-dev.txt`（加 numpy/pytest/httpx）、Docker 多阶段构建与 compose、
`.dockerignore`/`.gitignore`、中文 README（契约/语义/复现）。

## 3. 实测结果（本机沙箱）

环境：Linux 7.0.0-42-generic x86_64，Intel Core i5-8279U @2.40GHz（8 逻辑核，
容器/沙箱负载有波动），g++ 12.2.0（`-std=c++17 -O2 -Wall -Wextra -Wpedantic`，
零警告），Python 3.11.2；FastAPI 0.115.6 / Pydantic 2.10.4 / uvicorn 0.34.0 /
python-multipart 0.0.20 / NumPy 2.2.1 / pytest 8.3.4 / httpx 0.28.1
（依赖装在 `/tmp/venvtest`，非仓库内容）。

### 3.1 原生基准（`reports/benchmark_report.json`，2026-12-08 16:57 UTC，20 预热/200 计时）

```
批大小: 4 帧 / 15 窗 / 224x224 / 张量 [15,3,224,224] float32 = 9,031,680 B
路径                              median(ms)  min(ms)   mean(ms)  p95(ms)   峰值临时内存
融合直转（服务热路径）               11.33      10.09     11.92     15.08      0 B (0 MiB)
先整帧再裁窗（基线）                 15.98      13.93     17.14     22.99      11,059,200 B (10.55 MiB)
中位加速比 1.410x
逐值比对: 2,257,920/2,257,920 相等，exact mismatches=0，max|diff|=0  → status PASS
基线临时缓冲: 4 个（每被引用帧一个整帧 RGB float），累计分配 16,453,632 B
```

多次运行（16:49、16:52、16:57）融合中位在 10.9~12.3 ms、基线 15.3~17.3 ms，
结论稳定：融合路径更快且临时内存为零；基线峰值即最大整帧
`cam-c-f3 1280×720×3×4 B`。内存统计只含 C++ 临时堆缓冲，输入 NV12 平面
（2,084,224 B）与两路各 9,031,680 B 输出张量均未计入。

### 3.2 自动化测试

```
$ PYTHON=/tmp/venvtest/bin/python bash scripts/selftest.sh   # 退出码 0
[4/5] pytest: 14 passed, 1 warning in ~2.1s
[3/5] 基准: parity PASS（0 mismatch）
[5/5] 真实 uvicorn(127.0.0.1:8000) + examples/call_api.py: PASS
      shape=[15,3,224,224]，工件号顺序与请求一致，值范围 [0,1]
      WP-SPARSE-01 与同几何的 WP-DUP-01 统计完全相同（顺序/重复几何正确）
```

另外用 TestClient 做的独立量化：**API 返回张量与 `app/reference.py` NumPy 参考
在全量夹具上 2,257,920 个 float32 值最大绝对差 = 0.0（逐位相同）**
（pytest 中保留 `atol=5e-6` 容差以兼容不同编译器/硬件的舍入差异）。

### 3.3 真实 HTTP / 示例

- `GET /healthz` → 200，`native_library=/workspace/build/libnv12batch.so`
  （Docker 内为 `/app/build/libnv12batch.so`，代码含该回退路径）。
- `examples/curl_example.sh` 对真实 uvicorn POST `fixtures/sample_request.json`
  → 200，`tensor_shape [15,3,224,224]`，15 个工件号顺序正确，
  `native_ms=11.8564`（仅 C++ 调用计时，与基准融合中位一致）。
- 按 Docker CMD 形态验证：直接用 `uvicorn app.main:app` 控制台脚本、不设
  `PYTHONPATH`、工作目录为仓库根，健康检查 200、启动无错误。
- 关键拒绝场景经 HTTP 实测返回结构化 400：未知帧号 `FRAME_NOT_FOUND`、
  Y 少 1 字节 `PLANE_LENGTH_MISMATCH(expected 4096 actual 4095)`、
  UV 长度错误、奇数宽 `BAD_DIMENSIONS`、裁窗不等大 `CROP_SIZE_MISMATCH`、
  重复帧号、空 crops 422、错误 Content-Type 415、multipart 上传 200 且与参考一致。

## 4. 交付前核对

- `git status`：仓库初始提交 `f424b34` 之后的全部新增文件均在工作区
  （`app/ cpp/ tools/ examples/ tests/ scripts/ fixtures/ reports/`、
  `Dockerfile docker-compose.yml Makefile requirements*.txt README.md DELIVERY.md
  .dockerignore .gitignore`）；未跟踪文件即本次全部交付物，无意外改动既有文件
  （初始仓库只有 `.git`）。
- C++ 以 `-Wall -Wextra -Wpedantic` 编译零警告；`bash -n` 校验全部 shell 脚本；
  `python -m compileall` 通过；docker-compose YAML 经 PyYAML 解析通过。
- 已清理一次性产物（`reports/api_response.json`、临时 uvicorn 日志、`__pycache__`、
  `.pytest_cache`）；保留 `reports/benchmark_report.json` 作为实测证据。
- 复现入口：`bash scripts/selftest.sh`（设置 `PYTHON` 指向装有
  `requirements-dev.txt` 的解释器），或 Docker：
  `docker compose up --build api` + `python3 examples/call_api.py`，
  基准：`docker compose --profile bench run --rm bench`。

## 5. 未完成项 / 限制（如实说明）

1. **本沙箱没有 Docker 守护进程，也没有 docker/podman 二进制**，因此
   `docker compose build/up` 未在本机实际执行。已用等价方式验证 Dockerfile 的每个
   关键环节：同一 g++ 12 与 `-O2` 编译命令产出 `.so`/bench（零警告并跑通）；
   钉版本 Python 依赖在 Python 3.11（与 `python:3.11-slim-bookworm` 同小版本、
   同为 Debian 12/glibc 2.36）中安装并跑通全部服务/测试；按镜像 CMD 形态启动
   uvicorn 成功。在有 Docker 的环境中应先执行一次 `docker compose up --build` 复核。
2. 任务范围是**张量制备与回传**，不含复判模型本身的推理调用；服务输出即模型输入，
   未集成具体模型/推理运行时（按题意未要求）。
3. 性能数字来自较弱的共享沙箱 CPU（i5-8279U 笔记本 U + 可能的调度噪声），
   绝对值不代表产线机器；两种路径同机同进程同输入的**相对比较与内存结论**有效，
   产线验收请用 `scripts/run_bench.sh` 在目标机以更大 `WARMUP/ITERS` 复跑。
4. JSON 传输使用 base64（体积约 +33%），对夹具规模（~2 MB 平面）无压力；
   已额外提供 multipart 原始平面上传协议供大帧场景使用，但未实现分块/流式解析，
   超大批量受 `NV12_MAX_BATCH_BYTES`（默认 256 MiB 输出）保护。
5. 未做 git commit/push（用户未要求）；如需提交，提交信息将按要求附带
   `Co-Authored-By: Claude Code <noreply@anthropic.com>`。

---

# 第二轮交付（2026-12-08 晚）：复判断尾结果核对 API

任务：复判进程提前退出会留下半截 JSON，值班员要找出哪些裁窗需要重跑。
新增以裁窗响应 `workpiece_ids` 为清单、分片接收 UTF-8 JSON 结果数组的核对 API，
并交付三种传输回放、不同置信度数组尺寸的开销测量与交付前全量复跑。

## R1. 任务要求 → 交付对照

| # | 要求 | 交付物 / 落实位置 | 状态 |
|---|---|---|---|
| 1 | 以裁窗响应 `workpiece_ids` 为清单（裁窗原序，下标=从 0 起序号） | `POST /v1/review/sessions` 接受 `workpiece_ids` 或整个 `crop_response`（自动取 `crop_response.workpiece_ids`）；回放先真实调用 `/v1/nv12/batch-crops` 取 15 个 ID 再建会话 | ✅ 实测 |
| 2 | 分片接收 UTF-8 JSON 结果数组 | `POST /v1/review/sessions/{id}/results` 经 `request.stream()` 逐块接收→临时 spool→64 KiB 块流式解析；另有单次信封 `POST /v1/review/reconcile`（别名 `/api/v1/review/reconcile`） | ✅ 实测 |
| 3 | 每项含从 0 起序号、工件号、0/1 判定，可附像素置信度数组 | `app/review_parser.py` 状态机提取 `seq/workpiece_id/verdict/conf`；`verdict` 仅接受整数 0/1（`true`、`1.0` 判无效）；`conf` 为可选数字数组 | ✅ 49 测试 |
| 4 | 结果可乱序；同窗同判定只计一次 | 按 `seq` 归桶、按清单原序输出；重复 `(seq,wpid,verdict)` 折叠，`observed.occurrences/duplicate_collapsed` 留痕（回放 seq2 两次重复→折叠 1） | ✅ 实测 |
| 5 | 判定冲突/工件号错配/缺报须重跑 | 原因码 `VERDICT_CONFLICT` / `WORKPIECE_MISMATCH` / `MISSING`（及 `INVALID_VERDICT`、`MISSING_WORKPIECE_ID`）；`rerun` 严格按原序 | ✅ 实测 |
| 6 | 清单外序号另报 | `out_of_manifest` 按 seq 分组（含 `seq=15/99/-1` 与缺 seq 的 `null`），原因 `SEQ_OUT_OF_MANIFEST` / `SEQ_MISSING_OR_INVALID` | ✅ 实测 |
| 7 | 断尾指出截断，保留此前完整且核对通过的判定 | 项对象闭合 `}` 才入报告；EOF 中断置 `truncated=true`+`truncation.reason/at_bytes/complete_items_preserved`；业务结论一律 HTTP 200 | ✅ 26 回放断言 |
| 8 | 按裁窗原序返回可用判定和重跑清单 | `windows`（N 项全量明细，原序）+ `usable` / `rerun` 派生列表均按 `seq` 升序 | ✅ 实测 |
| 9 | 标出视角未齐的工件 | 清单允许同一 `workpiece_id` 对应多个 seq（多相机视角）；`incomplete_views` 按工件分组给出 `view_seqs/available/unavailable_seqs/reasons`；三相机同工件场景实测只标 `WP-MV-A`（缺 seq4） | ✅ 实测 |
| 10 | 任意字节切分结论一致 | 解析器为严格增量状态机 + 增量 UTF-8 解码（切在多字节字符中间也正确）；测试对小报文**穷举每个切分点**、大数组跑 10 档分片矩阵与逐字节中文；真实 uvicorn 上 1 字节/写重放 90 KB 与整块语义逐字段相等；服务端先重组落盘再解析，HTTP 分块不影响结果 | ✅ 测试+回放 |
| 11 | conf 数组 >64 KiB 仍可核对，解析额外内存不随长度增长 | `conf` 逐 token 扫描，只保留 count/Kahan 和/min/max/越界数/BLAKE2b 摘要（O(1) 状态，绝不构造 float 列表）；文件驱动解析；实测 64 KiB→4 MiB（466,033 值）`parse_peak` 恒定 136.4 KiB | ✅ 基准报告 |
| 12 | 报告解析内存峰值、临时文件峰值、收完报文到出清单耗时 | 每响应 `metrics`：`parse_peak_bytes`（请求内 tracemalloc 峰值）、`process_max_rss_bytes`、`temp_spool_bytes`/`temp_peak_bytes`（spool 台账）、`finalize_ms`（末字节→清单）、`body_bytes`、`confidence_values_scanned` | ✅ 实测 |
| 13 | Docker Compose 启动 + 同批整块/逐字节/断尾 API 回放 | `docker-compose.yml` 新增 `api` healthcheck 与 `review-replay`（profile `replay`，depends healthy）、`review-bench`（profile `review-bench`）；`examples/replay_review.py` 三种回放+信封交叉+多视角，26/26 | ✅ 文件齐备；沙箱无 Docker，等价原生验证见 R5 |
| 14 | 不同大小 conf 数组测开销 | `tools/bench_review.py` 六档 0/1 KiB/64 KiB/128 KiB/1 MiB/4 MiB ×（1 预热+3 次），写 `reports/review_overhead_report.json`，含有界内存回归阈值（16 MiB，超则退出 1） | ✅ 实测 |
| 15 | 交付前对照改动跑一遍，写清做成/测到/剩余 | `scripts/selftest.sh` 扩为 6 步全流程并退出 0；本文件 R3–R5；README 新增完整 API 章节与实测表 | ✅ |

## R2. 做成了什么

**新增三个模块（约 1,630 行，纯标准库，无新依赖）**

- `app/review_parser.py`（894 行）：增量 JSON 状态机解析器。状态栈覆盖顶层数组/信封对象、
  键与字符串（含 `\uXXXX` 与代理对、转义）、整数/浮点 token、`conf` 数字数组流式统计、
  未知字段值的任意深度跳过；`StreamingReviewParser.feed_bytes()` 接受任意字节块，
  `finish()` 产出 `ParseReport`（完整项、截断标志与原因、语法错误与字符偏移、信封清单）。
  `ConfStats` 以 O(1) 状态核对置信度数组并给出确定性 BLAKE2b 摘要；兼容前导 UTF-8 BOM。
  另提供 `parse_result_array_bytes`（测试用）与 `parse_result_array_file`（64 KiB 块驱动）。
- `app/review_engine.py`（461 行）：纯函数 `reconcile(manifest, report)` 实现全部核对规则、
  原序 `windows/usable/rerun`、`out_of_manifest` 分组、按工件聚合的 `incomplete_views`；
  `SessionStore`（TTL+容量上限的内存清单会话）、`TempLedger/TempSpool`（临时文件台账与
  用后即删）、`TracmallocPeak`（请求级 tracemalloc 峰值，已在 tracing 时不重复 stop）、
  `process_max_rss_bytes`。
- `app/review_api.py`（278 行）：5 条路由（会话创建/查询、会话结果流式上传、信封核对
  及其 `/api` 别名），统一复用既有 `BatchRejected` 结构化错误处理；收包→spool→
  计时+计量→解析→核对→指标块；body 上限 `NV12_REVIEW_MAX_BODY_BYTES`（默认 256 MiB，
  超限 413），临时目录 `NV12_REVIEW_TMPDIR`。
- `app/main.py`：挂载 `review_router`，根路由与 OpenAPI 标题/描述列出新端点。

**工程与证据**

- `tests/test_review.py`（552 行，35 个新用例）：解析器切分不变性穷举/矩阵、断尾、
  多字节、坏 JSON、BOM、大数组内存有界；引擎全部规则与多视角；TestClient 下会话/信封/
  逐字节 chunked/截断/404/400/415/指标契约。全仓 **49 passed**（原 14 + 新 35）。
- `examples/replay_review.py`（547 行，纯标准库 `http.client` 精确控制写块）：真实夹具
  裁窗→取 `workpiece_ids`→建会话→整块/1 字节/7/64/4096 分片/断尾前缀（整块+逐字节）/
  信封交叉/三相机多视角；26 项断言，写 `reports/review_replay_report.json`。
- `tools/bench_review.py`（242 行）：六档置信度尺寸开销与内存测量，写
  `reports/review_overhead_report.json`（含每轮原始记录、中位表、内存检查），`--quick`
  供 selftest。
- `docker-compose.yml`：api 增加 healthcheck 与 `NV12_REVIEW_*` 环境；新增
  `review-replay`（profile `replay`）与 `review-bench`（profile `review-bench`），
  均 `depends_on: api (service_healthy)` 并挂载 `./reports`。
- `Makefile` 增加 `review-test / review-replay / review-bench` 目标与 `REVIEW_BASE_URL`；
  `scripts/selftest.sh` 扩为 6 步（新增第 6 步回放+quick 基准）；`README.md` 增加
  “复判结果断尾核对 API”整章（契约/规则表/响应示例/切分不变性/指标/回放命令/实测表）、
  目录结构、配置项与测试数，并把原生基准表更新为最近一次 selftest 复跑值。

## R3. 测到了什么（本机沙箱，2026-12-08 UTC）

环境：Linux 7.0 x86_64（i5-8279U，8 逻辑核），g++ 12.2；Python 3.11.2；
依赖装在 `/tmp/review-venv`（fastapi 0.115.6 / pydantic 2.10.4 / uvicorn 0.34.0 /
pytest 8.3.4 / numpy 2.2.1 / httpx 0.28.1，与 `requirements-dev.txt` 钉版本一致；
另仅为校验 compose 安装了 pyyaml，未写入项目依赖）。

1. **全量自测一键通过**：`PYTHON=/tmp/review-venv/bin/python bash scripts/selftest.sh`
   退出码 0（日志 `/tmp/selftest-review.log`）。各阶段：C++ 库/基准编译；夹具再生成；
   原生基准
   `2,257,920/2,257,920` 值 0 差异 PASS（融合中位 10.73 ms、临时峰值 0 B；基线
   15.01 ms、峰值 11,059,200 B，加速 1.40×）；该次 selftest 内 `pytest tests -q`
   → **48 passed**（彼时复核模块 34 例）；真实 uvicorn（127.0.0.1:8000，镜像 CMD
   同形态）+ `examples/call_api.py` → PASS（shape `[15,3,224,224]`）；复核回放
   **26/26**；quick 开销内存检查 pass。交付前又补了一个前导 BOM 容忍用例
   （见 R2/R4），最终代码直接跑 `pytest tests -q` → **49 passed**，并在最终代码的
   8012 实例上重跑回放 26/26（见下条）。
2. **最终代码又在 8012 端口实跑复核回放**（BOM 改动之后）：
   `reports/review_replay_report.json`（21:43Z）`all_pass=true, 26/26`。关键结论：
   - 15 个真实裁窗 ID 作清单；构造 17 个乱序结果项（含重复、冲突、错配、缺报、
     seq 15/99/-1/缺 seq、9,000 值 conf）→ 整块与所有分片粒度的语义报告完全相等；
     `usable=[0,2,5,6,7,9,10,11,12,13,14]`、`rerun=[1(MISSING),3(CONFLICT),
     4(MISMATCH),8(MISSING)]`、OOM=`[15,99]`、重复 seq2 occurrences=2/collapsed=1。
   - 断尾前缀 89,428 B（切在第 7 项字符串中）→ `truncated=true`、保留 6 个完整项、
     可用 `[0,2,5,10,14]`，逐字节重放同一前缀结论一致。
   - 多视角重标批次（WP-MV-A 占 seq 0/4/9 三个相机视角，seq4 缺报）→
     `incomplete_views` 仅 `WP-MV-A`，`unavailable_seqs=[4]`。
   - 指标实例（90,017 B 体、9,003 conf 值）：`finalize_ms≈276–475`、
     `parse_peak_bytes≈140–143 KiB`、`temp_spool_bytes=90,017`、进程 `temp_peak`
     随请求增长到最大报文。
   - 另用真实 HTTP 验证前导 UTF-8 BOM 报文 → 200 complete 且判定正确。
3. **置信度尺寸开销**（`reports/review_overhead_report.json`，真实 uvicorn，
   每档 1 预热+3 计时中位；清单为真实裁窗响应 15 ID，大数组挂 seq0）：

   | 目标 conf | conf 值数 | 序列化 conf | 请求体 | finalize 中位(ms，含 tracemalloc 计量) | 客户端中位(ms) | parse 峰值中位 |
   |---:|---:|---:|---:|---:|---:|---:|
   | 0（无 conf） | 0 | 0 B | 845 B | 3.90 | 7.53 | 75.4 KiB |
   | 1 KiB | 113 | 1,001 B | 1,968 B | 10.70 | 13.75 | 77.1 KiB |
   | 64 KiB | 7,281 | 64,718 B | 72,853 B | 207.65 | 210.91 | **136.4 KiB** |
   | 128 KiB | 14,563 | 129,446 B | 144,863 B | 494.29 | 497.50 | **136.4 KiB** |
   | 1 MiB | 116,508 | 1,035,599 B | 1,152,961 B | 3,407.32 | 3,463.10 | **136.4 KiB** |
   | 4 MiB | 466,033 | 4,142,439 B | 4,609,326 B | 13,957.03 | 14,080.75 | **136.4 KiB** |

   内存检查 `pass=true`（上限 16 MiB；64 KiB～4 MiB 峰值完全持平 139,651 B 上限）；
   临时文件峰值即最大 spool 4,609,326 B（报文落盘，不计入解析内存）。
   裸解析对照（不开 tracemalloc）：4.4 MiB/466,033 值约 3.03 s；开启请求级计量约
   14.8 s——API 的 `finalize_ms` 区间内含计量，是偏保守的耗时。
4. **解析器切分不变性的单元级证据**：377 个切分点穷举（含中文/转义/conf 的场景体）
   签名逐字节一致；12,000 值大数组在 10 种分片粒度下 digest/统计与整块一致；
   200,000 值（1.5 MiB）文件驱动解析 tracemalloc 峰值 0.13 MiB。
5. 人工联调期间对 8011/8012 两个真实服务的 58+ 个 HTTP 请求日志无 5xx/异常；
   所有预期 404/400/415 均由 TestClient 用例覆盖。

## R4. 交付前核对（实际执行）

- `/tmp/review-venv/bin/python -m pytest tests -q` → **49 passed**（最后一次 BOM 改动后）。
- `PYTHON=/tmp/review-venv/bin/python bash scripts/selftest.sh` → **EXIT=0**
  （完整六步，日志 `/tmp/selftest-review.log`）。
- `python -m compileall app examples tools` 通过；`bash -n scripts/selftest.sh` 通过；
  `docker-compose.yml` 经 PyYAML 解析，服务列表
  `[api, review-replay, review-bench, bench]`。
- 路由注册表确认 5 条 `/v1/review/...` 与 `/api/v1/review/reconcile` 均挂载。
- 证据文件入库工作区：`reports/review_replay_report.json`（26/26）、
  `reports/review_overhead_report.json`（六档）、`reports/review_overhead_quick.json`、
  `reports/benchmark_report.json`（selftest 复跑 PASS）。
- 未新增任何第三方运行时依赖（复核链路与回放/基准均为标准库），Dockerfile 现有
  `COPY app/ examples/ tools/ tests/ fixtures/ scripts/` 已覆盖全部新文件，无需改镜像。

## R5. 还剩什么 / 限制（如实说明）

1. **本沙箱仍无 Docker 守护进程与 docker/podman 二进制**（无 `/var/run/docker.sock`、
   非 root 无法 `apt install`），因此 `docker compose up --build` 与两个新 profile
   未在本机实际执行。已用等价方式验证：同一 Python 3.11.2 + 钉版本依赖的 venv 中按
   Docker CMD 形态启动 `uvicorn app.main:app` 并跑通全部回放/基准；compose YAML 语法
   与 `depends_on: service_healthy` 结构经解析校验；新代码零新依赖且都在被 COPY 的
   目录内。在有 Docker 的环境应执行
   `docker compose up --build api`、`docker compose --profile replay run --rm review-replay`、
   `docker compose --profile review-bench run --rm review-bench` 做一次终验。
2. 解析器为纯标准库逐字符状态机，吞吐约 1.5 MB/s（裸）/ 计量下更低；对题设的
   裁窗批次（15 窗级、conf 可选）为毫秒～秒级，且内存有界是硬指标、已达标。若未来
   单批 conf 达数十 MiB 且对延迟敏感，可加正则快速路径或把该流式扫描下沉到既有 C++
   内核（`cpp/`），当前不影响正确性与内存契约。
3. 清单会话为**单进程内存态**（默认 TTL 1 h、上限 256），与现有 compose 单 `api`
   容器/单 uvicorn worker 部署一致；若多副本/多 worker 水平扩展，需把会话换到共享
   存储或改用无状态信封端点 `/v1/review/reconcile`（该端点不依赖会话）。
4. 复核 API 只做结果核对与重跑清单，不触发实际重跑调度（题意要求“找出哪些裁窗需要
   重跑”，重跑编排属值班/上游系统）；也不含复判模型推理本身。
5. 未做 git commit/push（用户未要求）。当前工作区 git 索引处于初始归档后的
   “全部文件 staged-deletion + 工作区未跟踪”状态（环境快照所致），所有交付文件均在
   `/workspace` 工作区且测试/回放可复现；如需提交，提交信息将附带
   `Co-Authored-By: Claude Code <noreply@anthropic.com>`。


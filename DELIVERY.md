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

#!/usr/bin/env bash
# Full local self-test:
#   1. build C++ library + benchmark
#   2. generate the deterministic fixed fixture
#   3. run native parity/timing/memory benchmark (fused vs full-frame baseline)
#   4. run pytest (NV12 contract/parity + review reconciliation, 49 cases)
#   5. start the real uvicorn server and run the stdlib callable example
#   6. run the review replay (whole/byte/truncated/multi-view) + quick overhead
#
# Choose the Python interpreter with the dev dependencies installed:
#   PYTHON=/tmp/review-venv/bin/python bash scripts/selftest.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python3}"
PORT="${SMOKE_PORT:-8000}"

echo "=== [1/6] build native ==="
make lib bench-bin

echo "=== [2/6] generate fixed fixture ==="
"$PY" tools/generate_fixture.py

echo "=== [3/6] native benchmark + value parity ==="
./build/nv12_bench \
  --manifest fixtures/bench_manifest.tsv \
  --out reports/benchmark_report.json \
  --warmup "${WARMUP:-20}" \
  --iters "${ITERS:-200}"

echo "=== [4/6] pytest (NV12 API + review reconciliation, 49 cases) ==="
PYTHONPATH="$ROOT" "$PY" -m pytest tests -q

echo "=== [5/6] live HTTP smoke (uvicorn + examples/call_api.py) ==="
PYTHONPATH="$ROOT" NV12_LIB_PATH="$ROOT/build/libnv12batch.so" \
  "$PY" -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT" \
  > reports/uvicorn_smoke.log 2>&1 &
SRV_PID=$!
cleanup() { kill "$SRV_PID" 2>/dev/null || true; }
trap cleanup EXIT
for _ in $(seq 1 100); do
  if curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1; then break; fi
  sleep 0.2
done
curl -sf "http://127.0.0.1:$PORT/healthz" | "$PY" -m json.tool
"$PY" examples/call_api.py --base-url "http://127.0.0.1:$PORT" \
  --manifest fixtures/manifest.json

echo "=== [6/6] review replay (whole / byte / truncated + multi-view) and quick overhead ==="
"$PY" examples/replay_review.py --base-url "http://127.0.0.1:$PORT" --mode all \
  --out reports/review_replay_report.json
"$PY" tools/bench_review.py --base-url "http://127.0.0.1:$PORT" --quick \
  --out reports/review_overhead_quick.json

cleanup
trap - EXIT

echo "=== SELFTEST PASSED ==="

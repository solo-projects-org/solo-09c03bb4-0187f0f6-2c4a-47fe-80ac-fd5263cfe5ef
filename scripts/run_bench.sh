#!/usr/bin/env bash
# Run the native fused-vs-baseline benchmark on the fixed fixture.
# Override counts via environment: WARMUP=50 ITERS=500 bash scripts/run_bench.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
make lib bench-bin fixture
./build/nv12_bench \
  --manifest fixtures/bench_manifest.tsv \
  --out reports/benchmark_report.json \
  --warmup "${WARMUP:-20}" \
  --iters "${ITERS:-200}"
echo "report: $ROOT/reports/benchmark_report.json"

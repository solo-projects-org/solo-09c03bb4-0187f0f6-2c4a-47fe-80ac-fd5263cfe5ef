#!/usr/bin/env bash
# Call the running service with the generated fixed fixture via curl.
#
# Usage:
#   bash examples/curl_example.sh
#   BASE_URL=http://localhost:8000 bash examples/curl_example.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
RESP="$ROOT/reports/api_response.json"
mkdir -p "$ROOT/reports"

echo "== GET $BASE_URL/healthz =="
curl -sS --fail "$BASE_URL/healthz"
echo
echo "== POST $BASE_URL/v1/nv12/batch-crops (fixture/sample_request.json) =="
curl -sS --fail -X POST "$BASE_URL/v1/nv12/batch-crops" \
  -H 'Content-Type: application/json' \
  --data-binary @"$ROOT/fixtures/sample_request.json" \
  -o "$RESP"
echo "response saved to $RESP"

python3 - "$RESP" <<'PY'
import base64, json, sys
from array import array
r = json.load(open(sys.argv[1], encoding="utf-8"))
raw = base64.b64decode(r["tensor_b64"])
a = array("f"); a.frombytes(raw)
print("tensor_shape:", r["tensor_shape"], "ids:", r["workpiece_ids"])
print("native_ms:", r["native_ms"], "first 8 floats:",
      [round(x, 6) for x in a[:8]])
PY

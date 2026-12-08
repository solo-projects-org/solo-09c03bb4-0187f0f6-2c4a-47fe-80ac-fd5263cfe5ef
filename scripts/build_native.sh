#!/usr/bin/env bash
# Build the C++ shared library and benchmark binary.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
make lib bench-bin
echo "built:"
ls -l build/libnv12batch.so build/nv12_bench

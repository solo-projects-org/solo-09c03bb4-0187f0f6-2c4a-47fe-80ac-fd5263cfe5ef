# NV12 batch crop service - native build / fixture / benchmark / tests
#
# Usage:
#   make lib        # build build/libnv12batch.so (loaded by FastAPI via ctypes)
#   make bench-bin  # build build/nv12_bench
#   make fixture    # (re)generate deterministic fixtures/
#   make bench       # build + run native parity/timing/memory benchmark
#   make test        # run pytest (use PYTHON=/path/to/python to pick an env)
#   make review-test # run only the review-reconciliation test module
#   make review-replay  # replay whole/byte/truncated against BASE_URL (server up)
#   make review-bench   # confidence-size overhead bench against BASE_URL
#   make selftest    # full local self-test: lib + fixture + bench + pytest + live
#   make run         # start uvicorn on 0.0.0.0:8000
#   make clean

CXX ?= g++
PYTHON ?= python3
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wpedantic

BUILD := build
LIB := $(BUILD)/libnv12batch.so
BENCH := $(BUILD)/nv12_bench
MANIFEST := fixtures/bench_manifest.tsv
REPORT := reports/benchmark_report.json
REVIEW_BASE_URL ?= http://127.0.0.1:8000
WARMUP ?= 20
ITERS ?= 200

.PHONY: all lib bench-bin fixture bench test review-test review-replay review-bench run selftest clean

all: lib bench-bin fixture

$(BUILD):
	mkdir -p $(BUILD)

lib: $(LIB)

$(LIB): cpp/nv12_core.cpp cpp/nv12_core.h cpp/color.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -fPIC -shared cpp/nv12_core.cpp -o $@

bench-bin: $(BENCH)

$(BENCH): cpp/bench.cpp cpp/nv12_core.cpp cpp/nv12_core.h cpp/color.h | $(BUILD)
	$(CXX) $(CXXFLAGS) cpp/bench.cpp cpp/nv12_core.cpp -o $@

fixture:
	$(PYTHON) tools/generate_fixture.py

bench: $(BENCH) fixture
	./$(BENCH) --manifest $(MANIFEST) --out $(REPORT) \
		--warmup $(WARMUP) --iters $(ITERS)

test: lib fixture
	PYTHONPATH=. $(PYTHON) -m pytest tests -q

review-test: lib fixture
	PYTHONPATH=. $(PYTHON) -m pytest tests/test_review.py -q

review-replay:
	$(PYTHON) examples/replay_review.py --base-url $(REVIEW_BASE_URL) --mode all \
		--out reports/review_replay_report.json

review-bench:
	$(PYTHON) tools/bench_review.py --base-url $(REVIEW_BASE_URL) \
		--out reports/review_overhead_report.json

run: lib fixture
	PYTHONPATH=. NV12_LIB_PATH=$(CURDIR)/$(LIB) $(PYTHON) -m uvicorn app.main:app \
		--host 0.0.0.0 --port 8000

selftest: lib bench-bin fixture bench test
	@echo "=== selftest complete ==="

clean:
	rm -rf $(BUILD)

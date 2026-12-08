# Multi-stage image: compile the C++ shared library + benchmark binary with
# g++, then run the FastAPI service on a slim Python image.
FROM python:3.11-slim-bookworm AS native-builder

RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY cpp/ ./cpp/
COPY Makefile ./Makefile
# Build the fused library (used by the API via ctypes) and the native bench.
RUN make lib bench-bin

FROM python:3.11-slim-bookworm AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    NV12_LIB_PATH=/app/build/libnv12batch.so

WORKDIR /app

# Python dependencies first for better layer caching.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Application code and callable examples/fixtures.
COPY app/ ./app/
COPY examples/ ./examples/
COPY tools/ ./tools/
COPY tests/ ./tests/
COPY fixtures/ ./fixtures/
COPY scripts/ ./scripts/

# Native artifacts from the builder stage.
COPY --from=native-builder /build/build/libnv12batch.so /app/build/libnv12batch.so
COPY --from=native-builder /build/build/nv12_bench /app/build/nv12_bench
RUN chmod +x /app/build/nv12_bench /app/scripts/*.sh 2>/dev/null || true

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=5s --retries=5 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3).status==200 else 1)"

# Default: API service. The bench service in docker-compose overrides this.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

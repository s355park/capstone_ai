FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    CMAKE_ARGS="-DGGML_CUDA=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF" \
    CMAKE_BUILD_PARALLEL_LEVEL=8 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates cmake git python3 python3-dev python3-pip \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11.28 /uv /uvx /bin/
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev
RUN uv pip install "runpod==1.9.1"
COPY serverless_worker.py ./
COPY tests ./tests
RUN /app/.venv/bin/python -m unittest discover -s tests -v

FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/runpod-volume/Qwen_Qwen3.6-27B-Q4_K_M.gguf \
    MMPROJ_PATH=/runpod-volume/mmproj-Qwen_Qwen3.6-27B-bf16.gguf \
    CTX_SIZE=8192 \
    GPU_LAYERS=-1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY handler.py serverless_worker.py clothing.schema.json ./

CMD ["/app/.venv/bin/python", "handler.py"]

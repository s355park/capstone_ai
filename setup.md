# Qwen3.6-27B clothing benchmark setup

This project loads Qwen3.6 directly in Python through `llama-cpp-python`; it does
not start or call `llama-server`. It measures:

1. **Cold parameter load:** construction of the multimodal chat handler and
   `Llama` instance, including loading the model, projector, context, and GPU
   buffers.
2. **End-to-end inference:** image processing, prompt evaluation, constrained
   JSON generation, and Python binding overhead.

The generated JSON is constrained during decoding and independently checked
against `clothing.schema.json`.

## Why the JamePeng binding

The upstream `llama-cpp-python` package does not currently support Qwen3.6
vision. This project therefore installs the JamePeng fork, whose
`Qwen35ChatHandler` supports both Qwen3.5 and Qwen3.6. The package still imports
as `llama_cpp`. The resolved source revision is pinned in `uv.lock`; commit that
file alongside `pyproject.toml` so future installs use the same binding.

## 1. Install build prerequisites

Install Python 3.11+, [uv](https://docs.astral.sh/uv/), Git, CMake 3.21+, and a
C/C++ compiler. The binding builds and bundles llama.cpp during installation.

Configure the hardware backend before the first `uv sync`.

Windows with NVIDIA CUDA (PowerShell):

```powershell
$env:CMAKE_ARGS = "-DGGML_CUDA=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF"
uv sync
```

Apple Silicon (Metal is enabled by default):

```bash
export CMAKE_ARGS="-DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF"
uv sync
```

If you change backend options later, force a clean rebuild of the binding.

## 2. Download the model and projector

Download the Q4_K_M Qwen3.6-27B GGUF and its matching multimodal projector from
the same repository and revision. Keep the quantization, model revision, image
dimensions, context size, and hardware settings fixed when comparing runs.

## 3. Run the benchmark

PowerShell:

```powershell
uv run python benchmark.py `
  --model "D:\models\Qwen_Qwen3.6-27B-Q4_K_M.gguf" `
  --mmproj "D:\models\mmproj-Qwen_Qwen3.6-27B-bf16.gguf" `
  --image "C:\path\to\clothing.jpg" `
  --repeats 3 `
  --output "results"
```

macOS/Linux:

```bash
uv run python benchmark.py \
  --model /path/to/Qwen_Qwen3.6-27B-Q4_K_M.gguf \
  --mmproj /path/to/mmproj-Qwen_Qwen3.6-27B-bf16.gguf \
  --image /path/to/clothing.jpg \
  --repeats 3 \
  --output results
```

The default `--gpu-layers -1` requests full GPU offload. Reduce it if the model
does not fit. Lower `--ctx-size` from 8192 to reduce context/KV-cache memory.
Pass `--verbose` to show the underlying llama.cpp loader and detailed timing
logs.

Outputs:

- `results/timings.csv`: one row per inference.
- `results/results.json`: load and inference measurements.
- `results/metadata-N.json`: schema-valid clothing metadata for each run.

The Python chat completion response exposes token usage but not the server's
separate `prompt_ms` and `predicted_ms` fields, so the machine-readable results
record end-to-end `wall_ms`. With `--verbose`, llama.cpp prints its internal
prompt and generation timing breakdown to the console.

## Troubleshooting

- **Unknown model architecture or missing `Qwen35ChatHandler`:** ensure uv
  installed the JamePeng fork, not the older upstream PyPI wheel.
- **Out of memory:** reduce `--ctx-size` or `--gpu-layers`.
- **Images fail:** use the projector built for the exact model/revision.
- **No GPU offload:** rebuild after setting the correct `CMAKE_ARGS`; backend
  support is selected when the Python package is compiled.

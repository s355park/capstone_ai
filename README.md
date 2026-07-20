# Qwen3.6 clothing benchmark

An in-process Python benchmark for extracting schema-valid clothing metadata
from an image with a Qwen3.6 27B Q4 GGUF model.

The benchmark uses `llama-cpp-python` directly. It does not require or start a
`llama-server` process, open a local port, or send the image over HTTP.

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- A Qwen3.6 27B Q4 GGUF model
- The matching multimodal projector GGUF
- A supported llama.cpp hardware backend

Qwen3.6 vision support comes from the JamePeng `llama-cpp-python` fork pinned in
`uv.lock`. See [setup.md](setup.md) for compiler, CUDA, and Metal installation
instructions.

## Quick start

```bash
uv sync

uv run python benchmark.py \
  --model /path/to/Qwen3.6-27B-Q4_K_M.gguf \
  --mmproj /path/to/mmproj-Qwen3.6-27B-bf16.gguf \
  --image /path/to/clothing.jpg \
  --repeats 3 \
  --output results
```

The model filename must contain `Q4`; this prevents accidentally benchmarking a
different quantization. The model and projector must come from compatible
releases.

## Measurements and outputs

The benchmark records cold in-process model loading time, end-to-end inference
wall time, and prompt/output token counts. Generated metadata is constrained
during decoding and validated against `clothing.schema.json`.

- `results/timings.csv`: one row per inference
- `results/results.json`: complete timing and token data
- `results/metadata-N.json`: validated metadata for each run

Use `--verbose` to print llama.cpp's detailed loader and inference timings. See
[setup.md](setup.md) for all options, memory guidance, and troubleshooting.

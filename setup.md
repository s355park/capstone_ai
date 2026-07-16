# Qwen3.6-27B clothing benchmark setup

This project measures three different things:

1. **Cold parameter load:** time from starting `llama-server` until `/health` reports ready. The benchmark adds `--no-warmup`, so this is startup/model loading rather than an inference warm-up.
2. **Image + prompt processing:** llama.cpp's `timings.prompt_ms`. For a multimodal request this includes vision encoding/projector work and text prompt prefill; llama.cpp does not currently split those two values in the Chat Completions response.
3. **Strict-JSON generation:** llama.cpp's `timings.predicted_ms`, plus total client-observed `wall_ms`.

The schema is enforced during decoding, parsed, and independently validated. A successful run therefore produces syntactically valid JSON with exactly the fields in `clothing.schema.json`.

## Manual steps

### 1. Install prerequisites

- Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
- Install a recent llama.cpp build with the backend for your hardware. On Windows with an NVIDIA GPU, use the CUDA release from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases), or build current `master` with CUDA enabled. The executable needed below is `llama-server.exe`.
- Update your NVIDIA driver if the CUDA build cannot initialize the GPU.

Do not install `llama-cpp-python`; this benchmark controls the official `llama-server` process and uses Python only as the measurement client.

### 2. Download the model and vision projector

Download the **Q4_K_M** Qwen3.6-27B GGUF and its matching multimodal projector from the **same repository/release**. A current option is [bartowski/Qwen_Qwen3.6-27B-GGUF](https://huggingface.co/bartowski/Qwen_Qwen3.6-27B-GGUF), which includes a Q4_K_M model and `mmproj-Qwen_Qwen3.6-27B-bf16.gguf`.

This benchmark is fixed to `Q4_K_M`, a balanced Q4 quantization. Expect roughly 16–17 GB for model weights plus about 1 GB for the vision projector, with additional memory required for context/KV cache and runtime buffers. If it does not fit in VRAM, llama.cpp will offload fewer layers to the GPU, but inference will be slower. Use a Hugging Face access token only if the selected repository requires it. The benchmark checks that the model filename contains `Q4` to guard against accidental runs with another quant.

Record the exact repository, revision, GGUF filename, projector filename, and llama.cpp version with your results. Quantization and build changes materially affect every timing.

### 3. Choose a clothing image

Use a local JPEG, PNG, or WebP image. For comparable runs, keep image dimensions and format unchanged. Put it anywhere convenient; the script embeds it as a base64 data URL and does not upload it to another service.

## Install the Python environment

From this directory:

```powershell
uv sync
```

## Run the complete cold-start benchmark

Replace the paths below. This starts and stops its own server, so nothing should already be listening on port 8080.

```powershell
uv run python benchmark.py `
  --server "C:\path\to\llama-server.exe" `
  --model "D:\models\Qwen_Qwen3.6-27B-Q4_K_M.gguf" `
  --mmproj "D:\models\mmproj-Qwen_Qwen3.6-27B-bf16.gguf" `
  --image "C:\path\to\clothing.jpg" `
  --repeats 3 `
  --output "results"
```

If some layers must remain on CPU, set `--gpu-layers` to an appropriate number. The default `999` requests maximum GPU offload. To reduce KV-cache memory, lower `--ctx-size` from the default 8192, but keep it fixed across comparisons.

Outputs:

- `results/timings.csv`: one row per inference, convenient for a spreadsheet.
- `results/results.json`: timings in machine-readable form.
- `results/metadata-N.json`: schema-valid clothing metadata for each run.
- `results/llama-server.log`: loader/backend details useful for confirming GPU offload and diagnosing failures.

Run 1 is cold with respect to inference but follows a freshly loaded server. Runs 2 and 3 show steady-state behavior. Prompt caching may affect repeats; use different images in separate cold-start invocations when comparing per-image latency.

## Benchmark an already running server

Omit `--server`, `--model`, and `--mmproj`:

```powershell
uv run python benchmark.py --url http://127.0.0.1:8080 --image "C:\path\to\clothing.jpg"
```

This mode cannot measure parameter load and reports it as `null`.

## Interpreting the numbers

- `cold_start_load_ms` includes reading/mapping weights, backend initialization, GPU upload, projector loading, and context allocation. It is the operational load-to-ready time, not storage I/O alone.
- `prompt_image_ms` is the closest supported server measurement for “input a picture”; it also includes the short text prompt.
- `generation_ms` is constrained JSON decoding time.
- `wall_ms` includes base64 decoding, HTTP handling, queueing, prompt/image processing, generation, JSON transfer, and client overhead.

For defensible results, reboot or clear filesystem caches only if you specifically want storage-cold measurements; otherwise label the result “process cold, OS cache uncontrolled.” Repeat at least five independent server starts, report median and range, and keep GPU power mode and other workloads constant.

## Troubleshooting

- **Out of memory:** try a smaller quant, reduce `--ctx-size`, or lower `--gpu-layers`. The vision projector also consumes memory.
- **Model loads but images fail:** confirm the projector belongs to the exact base model and use a current llama.cpp build with Qwen3.6 multimodal support.
- **No `timings` object:** update llama.cpp; current `llama-server` returns prompt and prediction timings on `/v1/chat/completions`.
- **Port already in use:** stop the other server, or run it yourself on another port and use the already-running-server mode.

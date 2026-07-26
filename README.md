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

## RunPod Serverless

The included `Dockerfile` runs the same model as a RunPod Serverless worker.
Store the model and matching projector on a network volume, then configure these
endpoint environment variables:

- `MODEL_PATH` (default `/runpod-volume/Qwen_Qwen3.6-27B-Q4_K_M.gguf`)
- `MMPROJ_PATH` (default `/runpod-volume/mmproj-Qwen_Qwen3.6-27B-bf16.gguf`)
- `CTX_SIZE` (default `8192`)
- `GPU_LAYERS` (default `-1`, which requests full GPU offload)

Build and push the image, create a Serverless template from it, and attach the
network volume containing both GGUF files. The handler accepts OpenAI-style chat
requests inside RunPod's `input` envelope. Both JSON Object mode and strict JSON
Schema mode use llama.cpp constrained decoding.

The defaults match the files from
[`bartowski/Qwen_Qwen3.6-27B-GGUF`](https://huggingface.co/bartowski/Qwen_Qwen3.6-27B-GGUF):

```bash
huggingface-cli download bartowski/Qwen_Qwen3.6-27B-GGUF \
  Qwen_Qwen3.6-27B-Q4_K_M.gguf \
  mmproj-Qwen_Qwen3.6-27B-bf16.gguf \
  --local-dir /runpod-volume
```

```json
{
  "input": {
    "messages": [
      {
        "role": "user",
        "content": [
          {
            "type": "text",
            "text": "Return the garment type visible in this image."
          },
          {
            "type": "image_url",
            "image_url": {
              "url": "data:image/jpeg;base64,YOUR_BASE64_IMAGE"
            }
          }
        ]
      }
    ],
    "temperature": 0,
    "max_tokens": 256,
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "garment",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {
            "garment_type": {"type": "string"}
          },
          "required": ["garment_type"],
          "additionalProperties": false
        }
      }
    }
  }
}
```

The worker translates the OpenAI-style `json_schema` wrapper into the format
expected by `llama-cpp-python`, then parses and validates the generated content
before returning it. `{"type":"json_object"}` and llama.cpp's direct
`{"type":"json_object","schema":{...}}` form are also accepted. Streaming is
intentionally rejected because this worker returns one completed RunPod job.

The two intended request shapes are provided in:

- `examples/outfit-request.json` for a text-only outfit request with a custom
  response schema.
- `examples/image-metadata-request.json` for image analysis with the strict
  clothing metadata schema.

For convenience, `input.prompt` creates one user message. Adding
`input.image_url` makes it a multimodal message. Full OpenAI-style
`input.messages` remains available when you need system prompts or conversation
history; do not combine the two input styles in one request.

For constrained requests, use `output.parsed` as the ready-to-use validated JSON
object. The original JSON string remains in
`output.choices[0].message.content`, and token counts remain in `output.usage`.

After deploying, send `runpod-smoke-test.json` to the synchronous endpoint:

```bash
curl -X POST "https://api.runpod.ai/v2/YOUR_ENDPOINT_ID/runsync" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  --data @runpod-smoke-test.json
```

The RunPod response should have `COMPLETED` status and its `output` should be an
OpenAI-style chat completion whose `choices[0].message.content` is a JSON string
matching the schema. Container builds run the mocked handler tests, while the
smoke test verifies the real CUDA/model/constrained-decoding path on RunPod.

This endpoint constrains JSON in `message.content`. That is suitable for typed
extraction and for generating an argument object that your application passes to
a function. It does not currently return OpenAI `message.tool_calls` objects or
execute tools.

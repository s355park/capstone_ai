# Qwen3.6 clothing Serverless worker

An in-process Python benchmark for extracting schema-valid clothing metadata
from an image with a Qwen3.6 27B Q4 GGUF model.

## Team member quick start

The deployed RunPod Serverless endpoint is:

```text
ac1g1mghsjdn9p
```

Ask the endpoint owner for a dedicated restricted RunPod API key. The key
should have these permissions:

- `api.runpod.io/graphql`: `None`
- `api.runpod.ai`: `Restricted`
- `capstone_ai`: `Read / Write`
- All other endpoints: `None`

Treat the key like a password. Do not paste it into source code, commit it, or
put it in a shared `.env` file. Calls made with the key are billed to the RunPod
account that owns the endpoint.

### Exact jeans image test

The successful deployment test used the public image at
[`https://upload.wikimedia.org/wikipedia/commons/5/5a/Jeans.jpg`](https://commons.wikimedia.org/wiki/File:Jeans.jpg)
and this exact prompt:

```text
Analyze the single garment in this image for wardrobe calibration. Return garment_type as Top or Bottom, a short display name, and exactly three tags in this order: primary_colour, pattern, fabric. Use lowercase tag values. Confidence must be between 0 and 1.
```

The complete request, including the strict JSON Schema, is stored in
[`examples/jeans-test-request.json`](examples/jeans-test-request.json). From the
repository root, run it in Windows PowerShell with:

```powershell
$secureKey = Read-Host "RunPod API key" -AsSecureString
$runpodKey = [Net.NetworkCredential]::new("", $secureKey).Password
$endpointId = "ac1g1mghsjdn9p"
$body = Get-Content -Raw ".\examples\jeans-test-request.json"

$response = Invoke-RestMethod `
  -Method Post `
  -Uri "https://api.runpod.ai/v2/$endpointId/runsync" `
  -Headers @{ Authorization = "Bearer $runpodKey" } `
  -ContentType "application/json" `
  -Body $body

$response.output.parsed | ConvertTo-Json -Depth 20
```

The verified response was:

```json
{
  "garment": {
    "garment_type": "Bottom",
    "name": "Blue Denim Jeans"
  },
  "tags": [
    {
      "confidence": 0.98,
      "tag_key": "primary_colour",
      "tag_val": "blue"
    },
    {
      "confidence": 0.98,
      "tag_key": "pattern",
      "tag_val": "solid"
    },
    {
      "confidence": 0.98,
      "tag_key": "fabric",
      "tag_val": "denim"
    }
  ]
}
```

The model fills only the computer-vision-owned metadata. The coordinator or
backend must supply `garment_id`, `user_id`, `location_index`, `image_url`, and
each `tag_id` before inserting the records into the database.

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
object. The original JSON string is in `output.content`, and token counts are in
`output.usage`.

After deploying, send `runpod-smoke-test.json` to the synchronous endpoint:

```bash
curl -X POST "https://api.runpod.ai/v2/YOUR_ENDPOINT_ID/runsync" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  --data @runpod-smoke-test.json
```

The RunPod response should have `COMPLETED` status and its `output` should be an
object containing `content`, `parsed`, and `usage`. `output.parsed` is the JSON
object validated against the supplied schema. Container builds run the mocked
handler tests, while the smoke test verifies the real
CUDA/model/constrained-decoding path on RunPod.

This endpoint constrains JSON during generation and returns the validated object
in `output.parsed`. That is suitable for typed extraction and for generating an
argument object that your application passes to a function. It does not
currently return OpenAI `message.tool_calls` objects or execute tools.

## Testing with a local image

Postman cannot base64-encode a local file into a JSON body, so use the
`build-image-request.sh` helper to turn an image into a ready-to-send request,
then post it with `curl`. It embeds the image as a `data:` URL and includes the
strict clothing schema so the request takes the working constrained path.

```bash
./build-image-request.sh /path/to/photo.jpg image-request.json

curl -X POST "https://api.runpod.ai/v2/ac1g1mghsjdn9p/runsync" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  --data @image-request.json
```

The endpoint accepts JPG and PNG (llama.cpp decodes via stb_image). WebP, HEIC,
and AVIF are not decodable and must be converted first. On macOS, `sips` handles
both conversion and resizing:

```bash
sips -s format jpeg -Z 1024 photo.heic --out photo.jpg
```

### Downsize before sending

**Resize large photos to ~768–1024px on the longest side before sending.** A
full-resolution phone photo (e.g. 5712×4284, ~24 MP) overloads the worker: the
job returns `COMPLETED` but with **no `output` field**, because the oversized
image exhausts the worker before it can serialize a result. The failure is
silent — the response looks successful but the `output` is simply absent.

Verified with the same image and schema:

| Image | Request size | Result |
| --- | --- | --- |
| 5712×4284 (~24 MP) | ~4 MB | `COMPLETED`, no `output` |
| 768px longest side | ~80 KB | `COMPLETED`, full `output.parsed` |

The coordinator's camera captures at 1280×720 (~0.9 MP), which is well within
the safe range and needs no resizing. Only manually-supplied full-resolution
photos hit this limit.

### Async fallback

`runsync` returns early with `{"status": "IN_QUEUE", "id": ...}` when the worker
is cold or busy. Poll for the result with the returned id:

```bash
curl "https://api.runpod.ai/v2/ac1g1mghsjdn9p/status/JOB_ID" \
  -H "Authorization: Bearer $RUNPOD_API_KEY"
```

from __future__ import annotations

import argparse
import base64
import csv
import json
import mimetypes
import subprocess
import sys
import time
from pathlib import Path

import httpx
from jsonschema import Draft202012Validator


PROMPT = """Analyze only the main visible clothing item. Return metadata matching the supplied JSON schema. Use visually grounded observations; use \"unknown\" rather than guessing material, fit, neckline, or other uncertain attributes. Return JSON only."""


def wait_until_ready(url: str, process: subprocess.Popen[str], timeout: float) -> float:
    started = time.perf_counter()
    deadline = started + timeout
    with httpx.Client(timeout=2) as client:
        while time.perf_counter() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {process.returncode}; inspect the log")
            try:
                if client.get(f"{url}/health").status_code == 200:
                    return (time.perf_counter() - started) * 1000
            except httpx.HTTPError:
                pass
            time.sleep(0.25)
    raise TimeoutError(f"server did not become ready within {timeout:g}s")


def image_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def extract_content(response: dict) -> str:
    content = response["choices"][0]["message"]["content"]
    if not isinstance(content, str):
        raise TypeError("assistant content was not a string")
    return content


def run_request(url: str, image: Path, schema: dict, timeout: float) -> tuple[dict, dict]:
    body = {
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {"url": image_data_url(image)}},
        ]}],
        "temperature": 0,
        "seed": 42,
        "max_tokens": 512,
        "stream": False,
        "response_format": {"type": "json_schema", "schema": schema},
    }
    started = time.perf_counter()
    response = httpx.post(f"{url}/v1/chat/completions", json=body, timeout=timeout)
    wall_ms = (time.perf_counter() - started) * 1000
    response.raise_for_status()
    raw = response.json()
    metadata = json.loads(extract_content(raw))
    Draft202012Validator(schema).validate(metadata)
    timings = raw.get("timings", {})
    row = {
        "wall_ms": round(wall_ms, 3),
        "prompt_image_ms": timings.get("prompt_ms"),
        "generation_ms": timings.get("predicted_ms"),
        "prompt_tokens_processed": timings.get("prompt_n"),
        "prompt_tokens_cached": timings.get("cache_n"),
        "output_tokens": timings.get("predicted_n"),
        "prompt_tokens_per_second": timings.get("prompt_per_second"),
        "output_tokens_per_second": timings.get("predicted_per_second"),
    }
    return row, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, help="path to llama-server executable; omit to benchmark an already running server")
    parser.add_argument("--model", type=Path, help="GGUF model path (required with --server)")
    parser.add_argument("--mmproj", type=Path, help="multimodal projector GGUF (required with --server)")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--schema", type=Path, default=Path(__file__).with_name("clothing.schema.json"))
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--ctx-size", type=int, default=8192)
    parser.add_argument("--gpu-layers", type=int, default=999)
    parser.add_argument("--startup-timeout", type=float, default=900)
    parser.add_argument("--request-timeout", type=float, default=600)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    for path in (args.image, args.schema):
        if not path.is_file():
            parser.error(f"file not found: {path}")
    if args.server and (not args.model or not args.mmproj):
        parser.error("--model and --mmproj are required with --server")
    if args.model and "q4" not in args.model.name.lower():
        parser.error("this benchmark is configured for Q4; --model filename must contain 'Q4'")
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    args.output.mkdir(parents=True, exist_ok=True)
    process: subprocess.Popen[str] | None = None
    load_ms: float | None = None
    log_handle = None
    try:
        if args.server:
            for path in (args.server, args.model, args.mmproj):
                if path is None or not path.is_file():
                    parser.error(f"file not found: {path}")
            log_handle = (args.output / "llama-server.log").open("w", encoding="utf-8")
            command = [str(args.server), "-m", str(args.model), "--mmproj", str(args.mmproj),
                       "--host", "127.0.0.1", "--port", "8080", "-c", str(args.ctx_size),
                       "-ngl", str(args.gpu_layers), "--flash-attn", "on", "--no-warmup"]
            process = subprocess.Popen(command, stdout=log_handle, stderr=subprocess.STDOUT, text=True)
            load_ms = wait_until_ready(args.url, process, args.startup_timeout)
            print(f"cold server startup / parameter load: {load_ms / 1000:.3f}s")

        rows = []
        for run in range(1, args.repeats + 1):
            row, metadata = run_request(args.url, args.image, schema, args.request_timeout)
            row = {"run": run, "cold_start_load_ms": load_ms if run == 1 else None, **row}
            rows.append(row)
            (args.output / f"metadata-{run}.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            print(f"run {run}: wall={row['wall_ms'] / 1000:.3f}s prompt/image={row['prompt_image_ms']}ms generation={row['generation_ms']}ms")

        with (args.output / "timings.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        summary = {"cold_start_load_ms": load_ms, "runs": rows}
        (args.output / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"results written to {args.output.resolve()}")
    finally:
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        if log_handle is not None:
            log_handle.close()


if __name__ == "__main__":
    try:
        main()
    except (httpx.HTTPError, json.JSONDecodeError, RuntimeError, TimeoutError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)

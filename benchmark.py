from __future__ import annotations

import argparse
import base64
import csv
import json
import mimetypes
import sys
import time
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Qwen35ChatHandler


PROMPT = """Analyze only the main visible clothing item. Return metadata matching the supplied JSON schema. Use visually grounded observations; use \"unknown\" rather than guessing material, fit, neckline, or other uncertain attributes. Return JSON only."""


def image_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def extract_content(response: dict[str, Any]) -> str:
    content = response["choices"][0]["message"]["content"]
    if not isinstance(content, str):
        raise TypeError("assistant content was not a string")
    return content


def load_model(args: argparse.Namespace) -> tuple[Llama, float]:
    started = time.perf_counter()
    chat_handler = Qwen35ChatHandler(
        mmproj_path=str(args.mmproj),
        enable_thinking=False,
        verbose=args.verbose,
    )
    llm = Llama(
        model_path=str(args.model),
        chat_handler=chat_handler,
        n_ctx=args.ctx_size,
        n_gpu_layers=args.gpu_layers,
        seed=42,
        verbose=args.verbose,
        ctx_checkpoints=0,
    )
    return llm, (time.perf_counter() - started) * 1000


def run_request(
    llm: Llama, image_url: str, schema: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    started = time.perf_counter()
    response = llm.create_chat_completion(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ],
        temperature=0,
        seed=42,
        max_tokens=512,
        stream=False,
        response_format={"type": "json_object", "schema": schema},
    )
    wall_ms = (time.perf_counter() - started) * 1000
    if not isinstance(response, dict):
        raise TypeError("streaming response returned unexpectedly")

    metadata = json.loads(extract_content(response))
    Draft202012Validator(schema).validate(metadata)
    usage = response.get("usage", {})
    row = {
        "wall_ms": round(wall_ms, 3),
        "prompt_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
    }
    return row, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Qwen3.6 GGUF model")
    parser.add_argument("--mmproj", type=Path, required=True, help="matching multimodal projector GGUF")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--schema", type=Path, default=Path(__file__).with_name("clothing.schema.json"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--ctx-size", type=int, default=8192)
    parser.add_argument("--gpu-layers", type=int, default=-1, help="layers to offload; -1 means all")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--verbose", action="store_true", help="show llama.cpp loader and timing logs")
    args = parser.parse_args()

    for path in (args.model, args.mmproj, args.image, args.schema):
        if not path.is_file():
            parser.error(f"file not found: {path}")
    if "q4" not in args.model.name.lower():
        parser.error("this benchmark is configured for Q4; --model filename must contain 'Q4'")
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    args.output.mkdir(parents=True, exist_ok=True)

    llm, load_ms = load_model(args)
    print(f"cold in-process parameter load: {load_ms / 1000:.3f}s")
    image_url = image_data_url(args.image)

    rows = []
    for run in range(1, args.repeats + 1):
        row, metadata = run_request(llm, image_url, schema)
        row = {"run": run, "cold_start_load_ms": load_ms if run == 1 else None, **row}
        rows.append(row)
        (args.output / f"metadata-{run}.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        print(f"run {run}: wall={row['wall_ms'] / 1000:.3f}s tokens={row['total_tokens']}")

    with (args.output / "timings.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {"cold_start_load_ms": load_ms, "runs": rows}
    (args.output / "results.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"results written to {args.output.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (json.JSONDecodeError, RuntimeError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)

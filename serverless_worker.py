from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError


_MODEL: Any | None = None
_MODEL_LOCK = threading.Lock()

_COMPLETION_PARAMETERS = {
    "frequency_penalty",
    "logit_bias",
    "max_tokens",
    "min_p",
    "presence_penalty",
    "repeat_penalty",
    "seed",
    "stop",
    "temperature",
    "top_k",
    "top_p",
    "typical_p",
}


class RequestError(ValueError):
    """Raised when a Serverless job contains an invalid inference request."""


def _required_path(variable: str) -> Path:
    value = os.getenv(variable)
    if not value:
        raise RuntimeError(f"{variable} must point to a file inside the container")
    path = Path(value)
    if not path.is_file():
        raise RuntimeError(f"{variable} file not found: {path}")
    return path


def load_model() -> Any:
    """Load the model once per warm worker."""
    from llama_cpp import Llama
    from llama_cpp.llama_chat_format import Qwen35ChatHandler

    model_path = _required_path("MODEL_PATH")
    mmproj_path = _required_path("MMPROJ_PATH")
    verbose = os.getenv("VERBOSE", "false").lower() in {"1", "true", "yes"}

    chat_handler = Qwen35ChatHandler(
        mmproj_path=str(mmproj_path),
        enable_thinking=False,
        verbose=verbose,
    )
    return Llama(
        model_path=str(model_path),
        chat_handler=chat_handler,
        n_ctx=int(os.getenv("CTX_SIZE", "8192")),
        n_gpu_layers=int(os.getenv("GPU_LAYERS", "-1")),
        seed=int(os.getenv("SEED", "42")),
        verbose=verbose,
        ctx_checkpoints=0,
    )


def get_model() -> Any:
    global _MODEL
    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:
                _MODEL = load_model()
    return _MODEL


def normalize_response_format(value: Any) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Convert supported OpenAI response formats to llama-cpp-python's format."""
    if value is None:
        return None, None
    if not isinstance(value, dict):
        raise RequestError("response_format must be an object")

    response_type = value.get("type")
    if response_type == "text":
        return None, None

    schema: Any = None
    if response_type == "json_object":
        schema = value.get("schema")
    elif response_type == "json_schema":
        wrapper = value.get("json_schema")
        if isinstance(wrapper, dict):
            schema = wrapper.get("schema")
        else:
            schema = value.get("schema")
        if schema is None:
            raise RequestError(
                "response_format.json_schema.schema (or response_format.schema) is required"
            )
    else:
        raise RequestError(
            "response_format.type must be text, json_object, or json_schema"
        )

    normalized: dict[str, Any] = {"type": "json_object"}
    if schema is not None:
        if not isinstance(schema, dict):
            raise RequestError("JSON schema must be an object")
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as exc:
            raise RequestError(f"invalid JSON schema: {exc.message}") from exc
        normalized["schema"] = schema
        return normalized, schema

    return normalized, None


def _assistant_content(response: dict[str, Any]) -> str:
    try:
        content = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("llama.cpp returned an invalid chat completion") from exc
    if not isinstance(content, str):
        raise RuntimeError("llama.cpp returned non-string assistant content")
    return content


def _messages_from_input(job_input: dict[str, Any]) -> list[dict[str, Any]]:
    messages = job_input.get("messages")
    if messages is not None:
        if not isinstance(messages, list) or not messages:
            raise RequestError("input.messages must be a non-empty array")
        if "prompt" in job_input or "image_url" in job_input:
            raise RequestError("use either input.messages or input.prompt/image_url, not both")
        return messages

    prompt = job_input.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise RequestError("input.prompt must be a non-empty string when messages is omitted")

    image_url = job_input.get("image_url")
    if image_url is None:
        content: Any = prompt
    else:
        if not isinstance(image_url, str) or not image_url:
            raise RequestError("input.image_url must be a non-empty URL or data URL")
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_url}},
        ]
    return [{"role": "user", "content": content}]


def _contains_media(messages: list[dict[str, Any]]) -> bool:
    for message in messages:
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(item, dict) and item.get("type") in {"image_url", "audio_url", "video_url"}
            for item in content
        ):
            return True
    return False


def _text_instructions(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(
                item["text"]
                for item in content
                if isinstance(item, dict)
                and item.get("type") == "text"
                and isinstance(item.get("text"), str)
            )
    return "\n".join(parts)


def process_job(job: dict[str, Any], llm: Any) -> dict[str, Any]:
    job_input = job.get("input")
    if not isinstance(job_input, dict):
        raise RequestError("job.input must be an object")

    messages = _messages_from_input(job_input)
    if job_input.get("stream") is True:
        raise RequestError("streaming is not supported by this Serverless handler")

    response_format, schema = normalize_response_format(job_input.get("response_format"))
    completion_args: dict[str, Any] = {
        "max_tokens": int(os.getenv("DEFAULT_MAX_TOKENS", "512")),
        "seed": int(os.getenv("SEED", "42")),
        "temperature": float(os.getenv("DEFAULT_TEMPERATURE", "0")),
    }
    completion_args.update({
        key: job_input[key]
        for key in _COMPLETION_PARAMETERS
        if key in job_input
    })
    completion_args.update(
        {
            "messages": messages,
            "stream": False,
        }
    )
    if response_format is not None:
        completion_args["response_format"] = response_format

    if response_format is not None and _contains_media(messages):
        # The current Qwen3.6 llama.cpp multimodal path can process images or
        # apply a JSON grammar reliably, but combining both in the same native
        # generation can return no serializable output. Keep one loaded model
        # and perform vision extraction followed by constrained normalization.
        vision_args = dict(completion_args)
        vision_args.pop("response_format", None)
        vision_response = llm.create_chat_completion(**vision_args)
        if not isinstance(vision_response, dict):
            raise RuntimeError("llama.cpp unexpectedly returned a streaming vision response")
        observation = _assistant_content(vision_response)
        completion_args["messages"] = [
            {
                "role": "user",
                "content": (
                    "Return only JSON matching the requested schema. Use the original task "
                    "and the visual observation below. Do not add facts that are not supported.\n\n"
                    f"Original task:\n{_text_instructions(messages)}\n\n"
                    f"Visual observation:\n{observation}"
                ),
            }
        ]

    response = llm.create_chat_completion(**completion_args)
    if not isinstance(response, dict):
        raise RuntimeError("llama.cpp unexpectedly returned a streaming response")

    if response_format is not None:
        content = _assistant_content(response)
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise RuntimeError("llama.cpp returned invalid JSON despite constrained decoding") from exc
        if schema is not None:
            try:
                Draft202012Validator(schema).validate(parsed)
            except ValidationError as exc:
                raise RuntimeError(
                    f"llama.cpp output failed JSON Schema validation: {exc.message}"
                ) from exc
        # Return a deliberately small JSON-native envelope. Some multimodal
        # completion responses contain implementation-specific values that the
        # RunPod SDK cannot serialize, which otherwise produces a completed job
        # with a missing output field.
        result: dict[str, Any] = {
            "content": content,
            "parsed": parsed,
        }
        usage = response.get("usage")
        if isinstance(usage, dict):
            result["usage"] = usage
        return result

    return response


def handler(job: dict[str, Any]) -> dict[str, Any]:
    try:
        return process_job(job, get_model())
    except RequestError as exc:
        return {
            "error": {
                "type": "invalid_request_error",
                "message": str(exc),
            }
        }
    except RuntimeError as exc:
        return {
            "error": {
                "type": "inference_error",
                "message": str(exc),
            }
        }
    except Exception as exc:
        return {
            "error": {
                "type": "inference_error",
                "message": f"{type(exc).__name__}: {exc}",
            }
        }


def main() -> None:
    import runpod

    # Register immediately; get_model() loads once when the first job arrives.
    runpod.serverless.start({"handler": handler})


if __name__ == "__main__":
    main()

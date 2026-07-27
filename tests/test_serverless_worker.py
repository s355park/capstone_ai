from __future__ import annotations

import unittest

from unittest.mock import patch

from serverless_worker import RequestError, handler, normalize_response_format, process_job


SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}},
    "required": ["name"],
    "additionalProperties": False,
}


class FakeLlama:
    def __init__(self, content: str = '{"name":"jacket"}') -> None:
        self.content = content
        self.arguments = None

    def create_chat_completion(self, **kwargs):
        self.arguments = kwargs
        return {
            "choices": [{"message": {"role": "assistant", "content": self.content}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }


class ResponseFormatTests(unittest.TestCase):
    def test_openai_json_schema_is_normalized_for_llama_cpp(self) -> None:
        normalized, schema = normalize_response_format(
            {
                "type": "json_schema",
                "json_schema": {"name": "item", "strict": True, "schema": SCHEMA},
            }
        )
        self.assertEqual(normalized, {"type": "json_object", "schema": SCHEMA})
        self.assertIs(schema, SCHEMA)

    def test_schema_is_forwarded_and_output_is_validated(self) -> None:
        llm = FakeLlama()
        result = process_job(
            {
                "input": {
                    "messages": [{"role": "user", "content": "Describe it"}],
                    "temperature": 0,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "item", "schema": SCHEMA},
                    },
                }
            },
            llm,
        )
        self.assertEqual(result["content"], '{"name":"jacket"}')
        self.assertEqual(result["parsed"], {"name": "jacket"})
        self.assertEqual(
            result["usage"],
            {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )
        self.assertEqual(
            llm.arguments["response_format"],
            {"type": "json_object", "schema": SCHEMA},
        )
        self.assertEqual(llm.arguments["temperature"], 0)
        self.assertFalse(llm.arguments["stream"])

    def test_multimodal_message_is_forwarded_unchanged(self) -> None:
        content = [
            {"type": "text", "text": "Describe the garment"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,AAAA"},
            },
        ]
        llm = FakeLlama()
        process_job(
            {
                "input": {
                    "messages": [{"role": "user", "content": content}],
                }
            },
            llm,
        )
        self.assertEqual(llm.arguments["messages"][0]["content"], content)

    def test_prompt_and_image_url_create_a_multimodal_message(self) -> None:
        llm = FakeLlama()
        process_job(
            {
                "input": {
                    "prompt": "Describe the garment",
                    "image_url": "data:image/jpeg;base64,AAAA",
                }
            },
            llm,
        )
        self.assertEqual(
            llm.arguments["messages"],
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe the garment"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/jpeg;base64,AAAA"},
                        },
                    ],
                }
            ],
        )

    def test_multimodal_schema_uses_vision_then_constrained_generation(self) -> None:
        class FakeVisionLlama:
            def __init__(self) -> None:
                self.calls = []

            def create_chat_completion(self, **kwargs):
                self.calls.append(kwargs)
                content = "blue denim trousers" if len(self.calls) == 1 else '{"name":"jeans"}'
                return {
                    "choices": [{"message": {"role": "assistant", "content": content}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }

        llm = FakeVisionLlama()
        result = process_job(
            {
                "input": {
                    "prompt": "Describe the garment",
                    "image_url": "data:image/jpeg;base64,AAAA",
                    "response_format": {"type": "json_object", "schema": SCHEMA},
                }
            },
            llm,
        )
        self.assertEqual(result["parsed"], {"name": "jeans"})
        self.assertEqual(len(llm.calls), 2)
        self.assertNotIn("response_format", llm.calls[0])
        self.assertEqual(llm.calls[1]["response_format"], {"type": "json_object", "schema": SCHEMA})
        self.assertIn("blue denim trousers", llm.calls[1]["messages"][0]["content"])

    def test_text_prompt_creates_a_user_message(self) -> None:
        llm = FakeLlama()
        process_job(
            {
                "input": {
                    "prompt": "Suggest an outfit",
                    "response_format": {"type": "json_object", "schema": SCHEMA},
                }
            },
            llm,
        )
        self.assertEqual(
            llm.arguments["messages"],
            [{"role": "user", "content": "Suggest an outfit"}],
        )

    def test_invalid_generated_json_is_rejected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "invalid JSON"):
            process_job(
                {
                    "input": {
                        "messages": [{"role": "user", "content": "Describe it"}],
                        "response_format": {"type": "json_object"},
                    }
                },
                FakeLlama("not json"),
            )

    def test_schema_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Schema validation"):
            process_job(
                {
                    "input": {
                        "messages": [{"role": "user", "content": "Describe it"}],
                        "response_format": {"type": "json_object", "schema": SCHEMA},
                    }
                },
                FakeLlama('{"wrong":"value"}'),
            )

    def test_streaming_is_rejected(self) -> None:
        with self.assertRaises(RequestError):
            process_job(
                {
                    "input": {
                        "messages": [{"role": "user", "content": "Describe it"}],
                        "stream": True,
                    }
                },
                FakeLlama(),
            )

    def test_handler_returns_inference_error_without_raising(self) -> None:
        with patch("serverless_worker.get_model", return_value=FakeLlama("not json")):
            result = handler(
                {
                    "input": {
                        "messages": [{"role": "user", "content": "Describe it"}],
                        "response_format": {"type": "json_object"},
                    }
                }
            )
        self.assertEqual(result["error"]["type"], "inference_error")

    def test_handler_returns_unexpected_errors_as_structured_output(self) -> None:
        with patch("serverless_worker.get_model", side_effect=ValueError("vision failed")):
            result = handler({"input": {"prompt": "Describe it"}})
        self.assertEqual(result["error"]["type"], "inference_error")
        self.assertEqual(result["error"]["message"], "ValueError: vision failed")


if __name__ == "__main__":
    unittest.main()

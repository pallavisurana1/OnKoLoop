from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from .llm import LLMError, OpenAILLM, make_llm


class DirectOpenAITests(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            "provider": "openai",
            "openai": {
                "base_url": "https://api.openai.com/v1",
                "model": "gpt-test",
                "api_key_env": "OPENAI_API_KEY",
                "temperature": None,
            },
            "models": {"openai_reasoning": "gpt-reasoning-test"},
        }

    def test_direct_chat_completions_uses_key_and_json_mode_without_litellm(self):
        body = {
            "id": "chatcmpl-test",
            "model": "gpt-reasoning-test",
            "choices": [{"message": {"content": '{"answer":"ok"}'}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
        }
        response = SimpleNamespace(status_code=200, json=lambda: body, text="")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=False):
            llm = make_llm(self.cfg)
            self.assertIsInstance(llm, OpenAILLM)
            with patch("onko_loop.llm.requests.post", return_value=response) as post:
                result = llm.generate(
                    "Return JSON", system="Be precise", model_role="reasoning", json_mode=True,
                )
                embeddings = llm.embed(["local-only text"])

        self.assertEqual(result, '{"answer":"ok"}')
        self.assertEqual(len(embeddings), 1)
        self.assertEqual(post.call_args.args[0], "https://api.openai.com/v1/chat/completions")
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer test-key")
        self.assertFalse(post.call_args.kwargs["allow_redirects"])
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "gpt-reasoning-test")
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertNotIn("temperature", payload)
        self.assertEqual(llm.cfg["_llm_usage"][0]["total_tokens"], 16)

    def test_missing_key_and_insecure_endpoint_fail_explicitly(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(LLMError, "OPENAI_API_KEY"):
                OpenAILLM(self.cfg)
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=False):
            config = dict(self.cfg)
            config["openai"] = {**self.cfg["openai"], "base_url": "http://api.openai.com/v1"}
            with self.assertRaisesRegex(LLMError, "https://api.openai.com/v1"):
                OpenAILLM(config)
            config["openai"] = {**self.cfg["openai"], "base_url": "https://example.com/v1"}
            with self.assertRaisesRegex(LLMError, "https://api.openai.com/v1"):
                OpenAILLM(config)

    def test_api_errors_do_not_return_success_shaped_text(self):
        response = SimpleNamespace(status_code=401, json=lambda: {}, text="unauthorized")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=False):
            llm = OpenAILLM(self.cfg)
            with patch("onko_loop.llm.requests.post", return_value=response):
                with self.assertRaisesRegex(LLMError, "OpenAI API error 401"):
                    llm.generate("Return JSON")


if __name__ == "__main__":
    unittest.main()

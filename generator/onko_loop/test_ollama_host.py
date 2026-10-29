from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from .llm import LLMError, OllamaLLM


_CONFIG = {"models": {"local_general": "test-model"}}


class OllamaHostTest(unittest.TestCase):
    def test_accepts_ollama_host_without_scheme(self):
        with patch.dict(os.environ, {"OLLAMA_HOST": "127.0.0.1:11434"}, clear=False):
            client = OllamaLLM(_CONFIG)
        self.assertEqual(client.host, "http://127.0.0.1:11434")

    def test_accepts_local_url_with_scheme(self):
        with patch.dict(os.environ, {"OLLAMA_HOST": "http://localhost:11434"}, clear=False):
            client = OllamaLLM(_CONFIG)
        self.assertEqual(client.host, "http://localhost:11434")

    def test_rejects_remote_host(self):
        with patch.dict(os.environ, {"OLLAMA_HOST": "remote.example:11434"}, clear=False):
            with self.assertRaisesRegex(LLMError, "Refusing non-local Ollama host"):
                OllamaLLM(_CONFIG)

    def test_refuses_prompt_that_would_exceed_configured_context(self):
        config = {
            "models": {"local_general": "test-model"},
            "ollama": {"num_ctx": 16, "max_num_ctx": 16, "num_predict": 10},
        }
        client = OllamaLLM(config)
        with patch.dict(os.environ, {"ONKO_LOOP_NUM_CTX": "16", "ONKO_LOOP_NUM_PREDICT": "10"}):
            with patch("onko_loop.llm.requests.post") as post:
                with self.assertRaisesRegex(LLMError, "refusing a request that would truncate"):
                    client.generate("source context " * 20)
        post.assert_not_called()


if __name__ == "__main__":
    unittest.main()

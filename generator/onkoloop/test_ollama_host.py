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


if __name__ == "__main__":
    unittest.main()

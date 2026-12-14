"""The OpenRouter example must be usable without embedding credentials."""
import json
from pathlib import Path
import unittest

from .config import load_config


class OpenRouterConfigTests(unittest.TestCase):
    def test_example_routes_litellm_to_openrouter_without_a_stored_key(self):
        path = Path(__file__).parents[1] / "configs" / "openrouter.example.json"
        example = json.loads(path.read_text())
        cfg = load_config(str(path))

        self.assertEqual(cfg["provider"], "litellm")
        self.assertEqual(cfg["litellm"]["api_base"], "https://openrouter.ai/api/v1")
        self.assertTrue(all(
            model.startswith("openrouter/")
            for name, model in cfg["models"].items()
            if name.startswith("remote_")
        ))
        self.assertNotIn("api_key", example.get("litellm", {}))
        self.assertFalse(cfg["internet"])

    def test_nvidia_nim_example_has_provider_endpoint_and_no_key(self):
        path = Path(__file__).parents[1] / "configs" / "nvidia_nim.example.json"
        example = json.loads(path.read_text())
        cfg = load_config(str(path))

        self.assertEqual(cfg["provider"], "litellm")
        self.assertEqual(cfg["litellm"]["api_base"], "https://integrate.api.nvidia.com/v1")
        self.assertTrue(all(
            model.startswith("nvidia_nim/")
            for name, model in cfg["models"].items()
            if name.startswith("remote_")
        ))
        self.assertNotIn("api_key", example.get("litellm", {}))
        self.assertFalse(cfg["internet"])


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from .llm import AirLLMLLM, LLMError, make_llm


class FakeTokenIds:
    def __init__(self, length: int):
        self.shape = (1, length)


class FakeTensor(FakeTokenIds):
    def to(self, device: str):
        return self

    def __getitem__(self, key):
        token_slice = key[1]
        start = token_slice.start or 0
        stop = token_slice.stop or self.shape[-1]
        return FakeTokenIds(max(0, stop - start))


class FakeTokenizer:
    chat_template = "fake-template"

    def __init__(self):
        self.message_history = []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        self.message_history.append(messages)
        return "formatted prompt"

    def __call__(self, text, *, return_tensors, truncation, max_length):
        self.max_length = max_length
        return {"input_ids": FakeTensor(7)}

    def decode(self, token_ids, *, skip_special_tokens):
        return "Generated answer"


class FakeModel:
    device = "cpu"

    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.generation_args = None

    def generate(self, input_ids, **kwargs):
        self.generation_args = kwargs
        return SimpleNamespace(sequences=FakeTensor(input_ids.shape[-1] + 4))


class AirLLMTests(unittest.TestCase):
    def test_requires_optional_dependency_with_actionable_error(self):
        with patch.dict(sys.modules, {"airllm": None}):
            with self.assertRaisesRegex(LLMError, "optional AirLLM dependency"):
                AirLLMLLM({"airllm": {"model": "example/model"}})

    def test_loads_once_formats_chat_and_records_actual_token_counts(self):
        model = FakeModel()
        loaded_models = []

        def from_pretrained(name):
            loaded_models.append(name)
            return model

        auto_model = SimpleNamespace(from_pretrained=from_pretrained)
        cfg = {
            "provider": "airllm",
            "airllm": {"model": "example/model", "max_new_tokens": 64},
        }
        with patch.dict(sys.modules, {"airllm": SimpleNamespace(AutoModel=auto_model)}):
            llm = make_llm(cfg)
            self.assertEqual(llm.generate("question", system="system", model_role="reasoning"), "Generated answer")
            self.assertEqual(llm.generate("another question"), "Generated answer")
            self.assertEqual(llm.generate("json please", json_mode=True), "Generated answer")

        self.assertEqual(model.tokenizer.message_history[0][0], {"role": "system", "content": "system"})
        self.assertEqual(model.tokenizer.message_history[1][0], {"role": "user", "content": "another question"})
        self.assertIn("Return only a valid JSON value.", model.tokenizer.message_history[2][0]["content"])
        self.assertEqual(model.generation_args["max_new_tokens"], 64)
        self.assertEqual(loaded_models, ["example/model"])
        self.assertEqual(len(cfg["_llm_usage"]), 3)
        self.assertEqual(cfg["_llm_usage"][0]["prompt_tokens"], 7)
        self.assertEqual(cfg["_llm_usage"][0]["completion_tokens"], 4)

if __name__ == "__main__":
    unittest.main()

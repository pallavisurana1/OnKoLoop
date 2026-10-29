from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests


class LLMError(RuntimeError):
    pass


def _record_usage(cfg: Dict[str, Any], *, kind: str, model: str, role: str,
                  started: float, response: Dict[str, Any]) -> None:
    """Persist Ollama-reported usage; never estimate tokens from text length.

    Ollama provides prompt/evaluation counts and durations for generation requests.
    Keeping the raw reported values makes paper figures and cost/runtime comparisons
    auditable. Embedding endpoints do not consistently report token counts, so those
    rows deliberately retain ``None`` rather than invent a number.
    """
    cfg.setdefault("_llm_usage", []).append({
        "kind": kind,
        "model": model,
        "role": role,
        "wall_seconds": round(time.perf_counter() - started, 4),
        "prompt_tokens": response.get("prompt_eval_count"),
        "completion_tokens": response.get("eval_count"),
        "total_duration_seconds": round(float(response.get("total_duration", 0) or 0) / 1e9, 4) or None,
        "load_duration_seconds": round(float(response.get("load_duration", 0) or 0) / 1e9, 4) or None,
    })


def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def extract_json(text: str) -> Any:
    text = strip_thinking(text)
    text = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    for opener, closer in [("{", "}"), ("[", "]")]:
        start = text.find(opener)
        if start < 0:
            continue
        depth = 0
        for idx, ch in enumerate(text[start:], start):
            if ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : idx + 1])
                    except Exception:
                        break
    return {"raw_response": text}


class BaseLLM:
    def generate(self, prompt: str, system: str = "", model_role: str = "general", json_mode: bool = False) -> str:
        if json_mode and "conservative claim ledger" in prompt:
            return json.dumps({"claims": [{
                "claim": "The paper reports that a treatment changes a measured biological readout.",
                "claim_type": "association", "scope": "the paper's reported experimental setting",
                "entities": ["treatment", "biological readout"], "direction": "treatment-associated change",
                "status": "finding", "excerpt": "Dry-run paper context mentions assay changes.",
                "caveat": "Dry-run placeholder; not a scientific extraction."
            }]})
        raise NotImplementedError

    def embed(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError


class MockLLM(BaseLLM):
    """Deterministic offline fallback for tests and dry-runs. Not a real scientific model."""

    def generate(self, prompt: str, system: str = "", model_role: str = "general", json_mode: bool = False) -> str:
        if json_mode and "most likely represent" in prompt:
            # Conservative dry-run default for the open-ended characterizer: say
            # nothing rather than fabricate an assay guess offline.
            return json.dumps({"likely_modality": "unknown", "likely_assay": "unknown",
                                "supporting_columns": [], "candidate_question": "",
                                "confidence": "low"})
        if json_mode and "registered data modalities" in prompt:
            # Conservative dry-run default: defer to the deterministic keyword gate
            # in dataset_suitability.py rather than guessing a modality.
            return json.dumps({"modalities": []})
        if json_mode and "important reported results" in prompt:
            return json.dumps({
                "important_results": [{
                    "result": "Dry-run extracted result: treatment changes the measured biological readout.",
                    "evidence_from_paper": "Dry-run paper context mentions assay changes.",
                    "needed_data": ["tiny_data.csv"],
                    "reproducibility_notes": "Replace mock provider with a real model for scientific use."
                }],
                "tables_to_reproduce": [{
                    "table_id": "dry_run_table",
                    "description": "Exact-copy baseline for supplied data table.",
                    "needed_data": ["tiny_data.csv"],
                    "expected_columns": [],
                    "methods_summary": "Copy input table as baseline."
                }]
            })
        if "Write one Python script to reproduce one table" in prompt:
            input_match = re.search(r"Input data path:\n(.+?)\n\nOutput CSV path:", prompt, re.DOTALL)
            output_match = re.search(r"Output CSV path:\n(.+?)\n\nNotes JSON path:", prompt, re.DOTALL)
            notes_match = re.search(r"Notes JSON path:\n(.+?)\n\nReturn only Python code", prompt, re.DOTALL)
            input_path = (input_match.group(1).strip() if input_match else "examples/tiny_data.csv")
            output_csv = (output_match.group(1).strip() if output_match else "reproduced.csv")
            notes_json = (notes_match.group(1).strip() if notes_match else "notes.json")
            return f"""import json
import pandas as pd

df = pd.read_csv({input_path!r})
df.to_csv({output_csv!r}, index=False)
with open({notes_json!r}, 'w') as f:
    json.dump({{'method': 'dry_run_exact_copy'}}, f)
"""
        if json_mode and "Classify whether each snippet" in prompt:
            return json.dumps({"items": [{"idx": 0, "label": "SUPPORT", "score": 0.55, "rationale": "dry-run overlap"}]})
        if json_mode and "strict peer reviewer" in prompt:
            return json.dumps({
                "novelty": 0.55, "feasibility": 0.70, "support": 0.50,
                "falsifiability": 0.75, "specificity": 0.60, "risk": 0.35,
                "brief_review": "Dry-run scoring placeholder.",
                "rejection_risks": ["Replace mock provider with real model for scientific use."]
            })
        if json_mode:
            return json.dumps({
                "hypotheses": [{
                    "source_claim_ids": ["C1"],
                    "source_claim_summary": "The paper reports a treatment-associated biological change.",
                    "statement": "A measurable biological mechanism in the manuscript may be modulated by an untested upstream regulator.",
                    "alternative": "The observed effect is explained by an indirect confounder or cell-state composition change.",
                    "mechanism": "This dry-run placeholder should be replaced by an Ollama or API model for real use.",
                    "claim_type": "integrated",
                    "scope": "the reported experimental model and treatment condition",
                    "shared_observation": "Both models explain the treatment-associated change in the measured readout.",
                    "null_confounder": "Cell-state composition or technical batch effects explain the apparent treatment association.",
                    "discriminating_prediction": "Upstream-regulator perturbation changes the readout after matched batch correction, whereas a composition confounder does not.",
                    "decisive_test": "Compare matched perturbation, rescue, and negative-control samples using the primary readout; no effect after rescue falsifies the competing claim.",
                    "known_vs_speculative": "The treatment-associated readout is source-grounded; the upstream regulator is a dry-run speculation.",
                    "predictions": ["Perturbing the regulator changes the primary assay readout.", "Independent validation changes downstream pathway markers."],
                    "future_directions": ["Validate with orthogonal perturbation and independent cohort.", "Test whether the mechanism is cell-type specific."],
                    "experiment_plan": ["Run a targeted perturbation and compare against negative and positive controls.", "Measure expression, viability, and pathway activity after rescue."],
                    "assumptions": ["Input paper/data contains sufficient biological context."]
                }]
            })
        return "Dry-run response. Configure provider=ollama or provider=litellm for real model calls."

    def embed(self, texts: List[str]) -> List[List[float]]:
        # Simple hashed bag-of-words embedding for deterministic retrieval tests.
        # hashlib, not hash(): str hashing is salted per process (PYTHONHASHSEED),
        # which made "deterministic" retrieval differ across runs.
        vectors = []
        for t in texts:
            vec = [0.0] * 256
            for tok in re.findall(r"[a-zA-Z0-9_]+", t.lower()):
                bucket = int.from_bytes(hashlib.md5(tok.encode()).digest()[:4], "big") % 256
                vec[bucket] += 1.0
            norm = sum(x * x for x in vec) ** 0.5 or 1.0
            vectors.append([x / norm for x in vec])
        return vectors


class OllamaLLM(BaseLLM):
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        # Ollama itself conventionally accepts OLLAMA_HOST as ``host:port``, and the
        # executor model registry uses that form when constructing its OpenAI-compatible
        # URL.  ``urlparse('127.0.0.1:11434')`` treats ``127.0.0.1`` as a scheme and leaves
        # hostname=None, which previously made a genuinely local endpoint fail this guard.
        # Normalize only the missing scheme; locality is still checked on the parsed host.
        raw_host = os.getenv("OLLAMA_HOST", "http://localhost:11434").strip().rstrip("/")
        self.host = raw_host if "://" in raw_host else f"http://{raw_host}"
        parsed = urlparse(self.host)
        if parsed.scheme not in {"http", "https"}:
            raise LLMError(f"Unsupported Ollama URL scheme: {parsed.scheme or '(missing)'}")
        if parsed.hostname not in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}:
            # Intentional for data sovereignty when internet=False.
            raise LLMError(f"Refusing non-local Ollama host: {raw_host}")

    def _model(self, role: str) -> str:
        m = self.cfg["models"]
        if role == "reasoning":
            return m.get("local_reasoning") or m["local_general"]
        if role == "bio":
            return m.get("local_bio") or m["local_general"]
        if role == "fast":
            return m.get("local_fast") or m["local_general"]
        return m["local_general"]

    def generate(self, prompt: str, system: str = "", model_role: str = "general", json_mode: bool = False) -> str:
        ollama_cfg = self.cfg.get("ollama", {})
        timeout = int(os.getenv("ONKO_LOOP_OLLAMA_TIMEOUT", ollama_cfg.get("generate_timeout", 2400)))
        num_ctx = int(os.getenv("ONKO_LOOP_NUM_CTX", ollama_cfg.get("num_ctx", 4096)))
        num_predict = int(os.getenv("ONKO_LOOP_NUM_PREDICT", ollama_cfg.get("num_predict", 4096)))
        temperature = float(os.getenv("ONKO_LOOP_TEMPERATURE", ollama_cfg.get("temperature", 0.25)))
        endpoint = os.getenv("ONKO_LOOP_OLLAMA_ENDPOINT", ollama_cfg.get("endpoint", "chat")).lower()
        # Default ON: grammar-constrained JSON is the single most effective guard against
        # malformed/hallucinated JSON from small local models. Set force_json=false in a
        # config only if a model is known to misbehave with Ollama's format=json.
        force_json = bool(ollama_cfg.get("force_json", True))
        # Silent truncation guard. Ollama truncates the prompt to num_ctx without warning;
        # a small model that has lost the paper context but kept the instructions will
        # confabulate paper-specific details. Estimate tokens (~3.2 chars/token is
        # conservative for scientific English) and grow num_ctx up to max_num_ctx.
        est_tokens = (len(prompt) + len(system)) // 3 + min(num_predict, 2048)
        if est_tokens > num_ctx:
            max_num_ctx = int(ollama_cfg.get("max_num_ctx", 32768))
            new_ctx = min(max(est_tokens, num_ctx), max_num_ctx)
            if new_ctx > num_ctx:
                print(f"[LLM] prompt (~{est_tokens} tok) exceeds num_ctx={num_ctx}; "
                      f"raising to {new_ctx} for role {model_role}", flush=True)
                num_ctx = new_ctx
            if est_tokens > num_ctx:
                raise LLMError(
                    f"Prompt estimate (~{est_tokens} tokens) exceeds Ollama context "
                    f"num_ctx={num_ctx} (max_num_ctx={max_num_ctx}) for role {model_role}; "
                    "refusing a request that would truncate source context. Reduce prompt "
                    "budgets or raise ollama.max_num_ctx only if the selected model supports it."
                )
        if endpoint == "chat":
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            payload = {
                "model": self._model(model_role),
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature, "num_ctx": num_ctx, "num_predict": num_predict},
            }
            if json_mode and force_json:
                payload["format"] = "json"
            started = time.perf_counter()
            try:
                r = requests.post(f"{self.host}/api/chat", json=payload, timeout=timeout)
            except requests.exceptions.Timeout as e:
                raise LLMError(f"Ollama timed out after {timeout}s using model {payload['model']} for role {model_role}") from e
            if r.status_code >= 400:
                raise LLMError(f"Ollama error {r.status_code}: {r.text[:500]}")
            response = r.json()
            _record_usage(self.cfg, kind="generate", model=payload["model"], role=model_role,
                          started=started, response=response)
            return strip_thinking(response.get("message", {}).get("content", ""))
        payload = {
            "model": self._model(model_role),
            "prompt": prompt,
            "system": system,
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": num_ctx, "num_predict": num_predict},
        }
        if json_mode and force_json:
            payload["format"] = "json"
        started = time.perf_counter()
        try:
            r = requests.post(f"{self.host}/api/generate", json=payload, timeout=timeout)
        except requests.exceptions.Timeout as e:
            raise LLMError(f"Ollama timed out after {timeout}s using model {payload['model']} for role {model_role}") from e
        if r.status_code >= 400:
            raise LLMError(f"Ollama error {r.status_code}: {r.text[:500]}")
        response = r.json()
        _record_usage(self.cfg, kind="generate", model=payload["model"], role=model_role,
                      started=started, response=response)
        return strip_thinking(response.get("response", ""))

    def embed(self, texts: List[str]) -> List[List[float]]:
        model = self.cfg["models"].get("embedding", "nomic-embed-text")
        out = []
        timeout = int(os.getenv("ONKO_LOOP_OLLAMA_EMBED_TIMEOUT", self.cfg.get("ollama", {}).get("embed_timeout", 600)))
        for text in texts:
            started = time.perf_counter()
            r = requests.post(f"{self.host}/api/embeddings", json={"model": model, "prompt": text}, timeout=timeout)
            if r.status_code >= 400:
                raise LLMError(f"Ollama embedding error {r.status_code}: {r.text[:500]}")
            response = r.json()
            _record_usage(self.cfg, kind="embed", model=model, role="embedding",
                          started=started, response=response)
            out.append(response["embedding"])
        return out


class LiteLLMLLM(BaseLLM):
    """Optional LiteLLM router for API providers other than the direct OpenAI adapter."""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        try:
            import litellm  # noqa: F401
        except Exception as e:
            raise LLMError("Install litellm or use provider=ollama/mock") from e

    def _model(self, role: str) -> str:
        m = self.cfg["models"]
        if role == "reasoning":
            return m.get("remote_reasoning") or m["remote_general"]
        if role == "bio":
            return m.get("remote_bio") or m["remote_general"]
        if role == "fast":
            return m.get("remote_fast") or m["remote_general"]
        return m["remote_general"]

    def generate(self, prompt: str, system: str = "", model_role: str = "general", json_mode: bool = False) -> str:
        from litellm import completion
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        litellm_cfg = self.cfg.get("litellm", {})
        temperature = float(litellm_cfg.get(
            "temperature", self.cfg.get("ollama", {}).get("temperature", 0.35)))
        kwargs = {"model": self._model(model_role), "messages": messages,
                  "temperature": temperature}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        # api_base/api_key point "openai/<model>" at a custom endpoint, e.g. argo-proxy.
        for key in ("max_tokens", "timeout", "seed", "api_base", "api_key"):
            if key in litellm_cfg:
                kwargs[key] = litellm_cfg[key]
        started = time.perf_counter()
        try:
            resp = completion(**kwargs)
        except Exception as e:
            # Some models (gpt-5, claude-opus-5) reject a custom temperature. Retry once
            # without it instead of hardcoding a model list.
            if "temperature" in str(e).lower() and "temperature" in kwargs:
                kwargs.pop("temperature")
                resp = completion(**kwargs)
            else:
                raise
        usage = getattr(resp, "usage", None)
        def reported(key):
            return usage.get(key) if isinstance(usage, dict) else getattr(usage, key, None)
        self.cfg.setdefault("_llm_usage", []).append({
            "kind": "generate", "model": kwargs["model"], "role": model_role,
            "resolved_model": getattr(resp, "model", None),
            "response_id": getattr(resp, "id", None),
            "wall_seconds": round(time.perf_counter() - started, 4),
            "prompt_tokens": reported("prompt_tokens"),
            "completion_tokens": reported("completion_tokens"),
            "total_tokens": reported("total_tokens"),
        })
        return strip_thinking(resp.choices[0].message.content or "")

    def embed(self, texts: List[str]) -> List[List[float]]:
        # Prefer local embeddings even with remote generation to avoid sending corpus unless explicitly desired.
        return MockLLM().embed(texts)


class OpenAILLM(BaseLLM):
    """Direct OpenAI Chat Completions client; does not depend on LiteLLM."""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        openai_cfg = cfg.get("openai", {})
        self.api_key_env = str(openai_cfg.get("api_key_env", "OPENAI_API_KEY"))
        self.api_key = os.getenv(self.api_key_env, "").strip()
        if not self.api_key:
            raise LLMError(f"Set {self.api_key_env} in the environment to use provider=openai")
        self.base_url = str(openai_cfg.get("base_url", "https://api.openai.com/v1")).rstrip("/")
        parsed = urlparse(self.base_url)
        if (parsed.scheme != "https" or parsed.hostname != "api.openai.com"
                or parsed.path.rstrip("/") != "/v1" or parsed.username or parsed.password
                or parsed.query or parsed.fragment):
            raise LLMError("OpenAI base_url must be https://api.openai.com/v1")
        self.timeout = int(openai_cfg.get("timeout", 1200))
        self.default_model = str(openai_cfg.get("model", "")).strip()

    def _model(self, role: str) -> str:
        models = self.cfg.get("models", {})
        model = models.get(f"openai_{role}") or self.default_model
        if not model:
            raise LLMError("Set openai.model or models.openai_<role> to an OpenAI model ID")
        return str(model)

    def generate(self, prompt: str, system: str = "", model_role: str = "general",
                 json_mode: bool = False) -> str:
        openai_cfg = self.cfg.get("openai", {})
        payload: Dict[str, Any] = {
            "model": self._model(model_role),
            "messages": ([{"role": "system", "content": system}] if system else [])
                        + [{"role": "user", "content": prompt}],
        }
        max_completion_tokens = openai_cfg.get("max_completion_tokens", 4096)
        if max_completion_tokens is not None:
            payload["max_completion_tokens"] = int(max_completion_tokens)
        temperature = openai_cfg.get("temperature", 0.25)
        if temperature is not None:
            payload["temperature"] = float(temperature)
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        started = time.perf_counter()
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}",
                         "Content-Type": "application/json"},
                json=payload,
                timeout=self.timeout,
                allow_redirects=False,
            )
        except requests.exceptions.Timeout as error:
            raise LLMError(
                f"OpenAI request timed out after {self.timeout}s using model {payload['model']}"
            ) from error
        except requests.RequestException as error:
            raise LLMError(f"OpenAI request failed: {error}") from error
        if response.status_code >= 300:
            raise LLMError(f"OpenAI API error {response.status_code}: {response.text[:500]}")
        try:
            body = response.json()
        except ValueError as error:
            raise LLMError("OpenAI API returned invalid JSON") from error
        choices = body.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise LLMError("OpenAI API response contained no completion choice")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", "")) for part in content if isinstance(part, dict)
            )
        if not isinstance(content, str) or not content.strip():
            raise LLMError("OpenAI API returned no text content")
        usage = body.get("usage") or {}
        self.cfg.setdefault("_llm_usage", []).append({
            "kind": "generate",
            "model": payload["model"],
            "role": model_role,
            "resolved_model": body.get("model"),
            "response_id": body.get("id"),
            "wall_seconds": round(time.perf_counter() - started, 4),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
        })
        return strip_thinking(content)

    def embed(self, texts: List[str]) -> List[List[float]]:
        return MockLLM().embed(texts)


class AirLLMLLM(BaseLLM):
    """Optional local Hugging Face inference using AirLLM's layer-wise loading."""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.airllm_cfg = cfg.get("airllm", {})
        self.model_name = self.airllm_cfg.get("model")
        if not self.model_name:
            raise LLMError("Set airllm.model to a Hugging Face model ID or local model path")
        try:
            from airllm import AutoModel
        except ImportError as e:
            raise LLMError("Install the optional AirLLM dependency with `pip install -e '.[airllm]'`") from e
        self._auto_model = AutoModel
        self._model_instance = None

    def _model(self):
        if self._model_instance is None:
            self._model_instance = self._auto_model.from_pretrained(self.model_name)
        return self._model_instance

    def generate(self, prompt: str, system: str = "", model_role: str = "general", json_mode: bool = False) -> str:
        model = self._model()
        if json_mode:
            json_instruction = "Return only a valid JSON value."
            system = f"{system}\n{json_instruction}".strip()
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        tokenizer = model.tokenizer
        if getattr(tokenizer, "chat_template", None):
            input_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
        else:
            input_text = f"{system}\n\n{prompt}" if system else prompt
        max_input_tokens = int(self.airllm_cfg.get("max_input_tokens", 32768))
        tokenized = tokenizer(
            [input_text], return_tensors="pt", truncation=True, max_length=max_input_tokens,
        )
        input_ids = tokenized["input_ids"].to(model.device)
        if input_ids.shape[-1] >= max_input_tokens:
            print(
                f"[LLM] AirLLM input reached max_input_tokens={max_input_tokens}; "
                "the prompt may have been truncated.",
                flush=True,
            )
        generation_args = {
            "max_new_tokens": int(self.airllm_cfg.get("max_new_tokens", 4096)),
            "use_cache": True,
            "return_dict_in_generate": True,
        }
        temperature = float(self.airllm_cfg.get("temperature", 0.25))
        if temperature > 0:
            generation_args.update({"do_sample": True, "temperature": temperature})
        else:
            generation_args["do_sample"] = False

        started = time.perf_counter()
        output = model.generate(input_ids, **generation_args)
        sequences = getattr(output, "sequences", output)
        generated_ids = sequences[0, input_ids.shape[-1]:]
        result = strip_thinking(tokenizer.decode(generated_ids, skip_special_tokens=True))
        completion_tokens = int(generated_ids.shape[-1])
        prompt_tokens = int(input_ids.shape[-1])
        self.cfg.setdefault("_llm_usage", []).append({
            "kind": "generate",
            "model": self.model_name,
            "role": model_role,
            "wall_seconds": round(time.perf_counter() - started, 4),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        })
        return result

    def embed(self, texts: List[str]) -> List[List[float]]:
        return MockLLM().embed(texts)


def make_llm(cfg: Dict[str, Any]) -> BaseLLM:
    provider = cfg.get("provider", "ollama").lower()
    if provider == "ollama":
        return OllamaLLM(cfg)
    if provider == "airllm":
        return AirLLMLLM(cfg)
    if provider == "openai":
        return OpenAILLM(cfg)
    if provider in {"litellm", "gemini", "claude"}:
        return LiteLLMLLM(cfg)
    if provider == "mock":
        return MockLLM()
    raise LLMError(f"Unknown provider: {provider}")

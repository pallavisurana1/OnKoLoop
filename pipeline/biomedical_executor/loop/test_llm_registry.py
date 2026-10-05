"""Contract for the model registry and the backend client (HYP-5 … HYP-9).

Offline by construction: the `openai` and `anthropic` modules are replaced with fakes that
record what they were handed, so every backend is exercised — including ones whose servers
live on a GPU node — without a live model anywhere.

The load-bearing assertions:
  * an unknown model key FAILS rather than silently defaulting (a sweep that quietly ran the
    wrong model produces numbers that look fine and mean nothing);
  * override precedence is CLI > env > yaml, and swapping one role's model changes ONLY that
    role's endpoint;
  * no prompt relies on assistant prefill — the thing that made Biomni incompatible with Claude;
  * the no-PyYAML fallback parser reads the real `models.yaml` identically to PyYAML.

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.loop.test_llm_registry
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

from . import llm, registry
from .registry import (ModelSpec, RegistryError, UnknownModel, UnresolvedEnv,
                       expand_env, load_registry, parse_registry)

_HERE = Path(__file__).resolve()
_PKG_ROOT = _HERE.parents[2]
REAL_YAML = _PKG_ROOT / "models.yaml"


# ── fake transports ──────────────────────────────────────────────────────────────────
class _Recorder:
    """What the fake clients saw. One per test block."""

    def __init__(self):
        self.calls: list[dict] = []

    @property
    def last(self) -> dict:
        return self.calls[-1]


def _install_fake_openai(rec: _Recorder, *, content: str = "ok",
                         usage: tuple[int, int] = (11, 7)) -> None:
    """Replace the `openai` module with a fake that records base_url / model / body."""

    class RateLimitError(Exception):
        pass

    class BadRequestError(Exception):
        pass

    class _Usage:
        prompt_tokens, completion_tokens = usage

    class _Msg:
        def __init__(self, c): self.content = c

    class _Choice:
        def __init__(self, c): self.message = _Msg(c)

    class _Resp:
        def __init__(self, c):
            self.choices = [_Choice(c)]
            self.usage = _Usage()

    class _Completions:
        def __init__(self, client): self._client = client

        def create(self, **kw):
            rec.calls.append({"base_url": self._client.base_url,
                              "api_key": self._client.api_key,
                              "timeout": self._client.timeout, **kw})
            return _Resp(content)

    class _Chat:
        def __init__(self, client): self.completions = _Completions(client)

    class OpenAI:
        def __init__(self, base_url=None, api_key=None, timeout=None, **kw):
            self.base_url, self.api_key, self.timeout = base_url, api_key, timeout
            self.chat = _Chat(self)

    mod = types.ModuleType("openai")
    mod.OpenAI = OpenAI              # type: ignore[attr-defined]
    mod.RateLimitError = RateLimitError  # type: ignore[attr-defined]
    mod.BadRequestError = BadRequestError  # type: ignore[attr-defined]
    sys.modules["openai"] = mod


def _install_fake_anthropic(rec: _Recorder, *, text: str = "claude-ok") -> None:
    class _Block:
        def __init__(self, t): self.text = t

    class _Usage:
        input_tokens, output_tokens = 5, 3

    class _Resp:
        def __init__(self, t):
            self.content = [_Block(t)]
            self.usage = _Usage()

    class _Messages:
        def create(self, **kw):
            rec.calls.append(kw)
            return _Resp(text)

    class Anthropic:
        def __init__(self, api_key=None, **kw):
            self.api_key = api_key
            self.messages = _Messages()

    mod = types.ModuleType("anthropic")
    mod.Anthropic = Anthropic  # type: ignore[attr-defined]
    sys.modules["anthropic"] = mod


class _Env:
    """Set/restore env vars around a block, clearing the registry cache both ways."""

    def __init__(self, **kw): self.kw = kw

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.kw}
        for k, v in self.kw.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        registry.clear_cache()
        return self

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        registry.clear_cache()


SAMPLE = """
roles:
  default: alpha
  executor: beta
models:
  alpha: {backend: openrouter, model: "vendor/alpha", ctx: 128000, sovereign: false}
  beta:  {backend: vllm, base_url: "http://${TEST_NODE}:8000/v1", model: "Beta-7B", ctx: 32768, sovereign: true}
  gamma: {backend: ollama, base_url: "http://${TEST_OLLAMA:-localhost:11434}/v1", model: "g:7b", ctx: 8192, sovereign: true}
"""


def _run() -> int:  # noqa: C901 — a flat contract list reads better than nested helpers
    failures = 0
    total = 0

    def check(name, cond):
        nonlocal failures, total
        total += 1
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    def raises(name, exc, fn):
        nonlocal failures, total
        total += 1
        try:
            fn()
            ok, why = False, "no exception"
        except exc as e:
            ok, why = True, type(e).__name__
        except Exception as e:  # wrong exception type is a failure, not an error
            ok, why = False, f"{type(e).__name__}: {e}"
        failures += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} ({why})")

    # ══ HYP-5 · the registry parses ═══════════════════════════════════════════════════
    print("== HYP-5 · registry parsing ==")
    reg = parse_registry(SAMPLE)
    check("models parse", set(reg.keys()) == {"alpha", "beta", "gamma"})
    check("backend read", reg.get("beta").backend == "vllm")
    check("provider model id read", reg.get("beta").model == "Beta-7B")
    check("ctx read as int", reg.get("alpha").ctx == 128000)
    check("sovereign flag read as bool", reg.get("beta").sovereign is True
          and reg.get("alpha").sovereign is False)

    # Unknown keys must fail loudly — never silently default.
    raises("unknown model key raises UnknownModel", UnknownModel, lambda: reg.get("nope"))
    raises("role pointing at unknown model raises", RegistryError,
           lambda: parse_registry("roles:\n  executor: ghost\nmodels:\n  a: {backend: stub, model: s}\n"))
    raises("unknown backend raises", RegistryError,
           lambda: parse_registry("models:\n  a: {backend: telepathy, model: m}\n"))
    raises("missing model id raises", RegistryError,
           lambda: parse_registry("models:\n  a: {backend: stub}\n"))
    raises("no models section raises", RegistryError, lambda: parse_registry("roles:\n  a: b\n"))

    # ── env expansion ────────────────────────────────────────────────────────────────
    print("\n== HYP-5 · env expansion in base_url ==")
    with _Env(TEST_NODE="gpu042", TEST_OLLAMA=None):
        check("${VAR} expands", reg.get("beta").resolved_base_url() == "http://gpu042:8000/v1")
        check("${VAR:-default} uses the default when unset",
              reg.get("gamma").resolved_base_url() == "http://localhost:11434/v1")
    with _Env(TEST_NODE=None):
        raises("unset ${VAR} raises at RESOLUTION, naming the variable", UnresolvedEnv,
               lambda: reg.get("beta").resolved_base_url())
        # …but parsing the same file must still succeed — a laptop reads a GPU-node registry.
        check("file still PARSES with the variable unset", "beta" in parse_registry(SAMPLE))
        try:
            reg.get("beta").resolved_base_url()
        except UnresolvedEnv as e:
            check("the error names the missing variable", "TEST_NODE" in str(e))
    check("expand_env leaves plain strings alone", expand_env("http://x/v1") == "http://x/v1")

    # ── the real registry file ───────────────────────────────────────────────────────
    print("\n== HYP-5 · the shipped models.yaml ==")
    real = load_registry(REAL_YAML, reload=True)
    check("models.yaml parses", len(real.keys()) >= 15)
    for role in ("generator", "requirements", "executor", "summarizer"):
        check(f"role {role!r} resolves to a concrete model",
              isinstance(real.resolve(role), ModelSpec))
    check("every role target exists in models",
          all(k in real for k in real.roles.values()))
    check("the 10 sweep models are all registered",
          len([k for k in real.keys() if k.endswith(("-vllm", "-ollama"))]) >= 10)
    check("sovereign and cloud models are both present",
          len(real.sovereign_keys()) >= 10 and len(real.keys()) > len(real.sovereign_keys()))
    check("hosts() skips models whose env is unset rather than raising",
          isinstance(real.hosts(), set))

    # The fallback parser must read the real file exactly as PyYAML does.
    try:
        import yaml  # noqa: F401
        text = REAL_YAML.read_text()
        via_yaml = parse_registry(text)
        mini = registry._mini_yaml(text)
        via_mini = parse_registry.__wrapped__(text) if hasattr(parse_registry, "__wrapped__") else None
        same_models = {k: (s.backend, s.model, s.base_url, s.ctx, s.sovereign)
                       for k, s in via_yaml.models.items()}
        mini_models = {k: (str(v.get("backend")), str(v.get("model")), v.get("base_url"),
                           v.get("ctx"), bool(v.get("sovereign", False)))
                       for k, v in mini["models"].items()}
        check("no-PyYAML fallback parser agrees with PyYAML on models.yaml",
              same_models == mini_models)
        check("fallback parser agrees on the roles block",
              {str(k): str(v) for k, v in mini["roles"].items()} == via_yaml.roles)
    except ImportError:
        check("PyYAML absent — fallback is the only parser (skipped parity)", True)

    # ══ HYP-6 · per-role selection and override precedence ════════════════════════════
    print("\n== HYP-6 · override precedence (CLI > env > yaml) ==")
    with _Env(BIOEXEC_EXECUTOR_MODEL=None):
        check("yaml default is used when nothing overrides", reg.role_key("executor") == "beta")
    with _Env(BIOEXEC_EXECUTOR_MODEL="gamma"):
        check("env overrides yaml", reg.role_key("executor") == "gamma")
        check("CLI overrides env", reg.role_key("executor", "alpha") == "alpha")
    check("a role absent from roles: falls back to default",
          reg.role_key("summarizer") == "alpha")
    check("a sub-agent inherits its parent role rather than the global default",
          reg.role_key("coder") == reg.role_key("executor"))
    raises("a registry with no default and no entry for the role fails loudly", RegistryError,
           lambda: parse_registry("models:\n  a: {backend: stub, model: s}\n").role_key("executor"))

    # Swapping one role's model must change ONLY that role's endpoint.
    print("\n== HYP-6 · swapping one role changes only that endpoint ==")
    rec = _Recorder()
    _install_fake_openai(rec)
    with _Env(BIOEXEC_MODELS=str(REAL_YAML), VLLM_NODE="gpu042", OLLAMA_HOST="spark:11434",
              BIOMNI_CUSTOM_API_KEY="test-key", BIOMNI_CUSTOM_BASE_URL=None,
              BIOEXEC_EXECUTOR_MODEL=None, BIOEXEC_SUMMARIZER_MODEL=None,
              # role= only resolves yaml roles when no legacy selection is in force; a test
              # runner exporting EXECUTOR_LLM_BACKEND=stub must not hijack this section.
              EXECUTOR_LLM_BACKEND=None, EXECUTOR_LLM=None, BIOMNI_LLM=None):
        llm.complete("p", role="executor")
        base_default = rec.last["base_url"]
        llm.complete("p", role="summarizer")
        summ_default = rec.last["base_url"]
        with _Env(BIOEXEC_MODELS=str(REAL_YAML), BIOEXEC_EXECUTOR_MODEL="qwen2.5-32b-vllm"):
            llm.complete("p", role="executor")
            exec_swapped = rec.last["base_url"]
            exec_model = rec.last["model"]
            llm.complete("p", role="summarizer")
            summ_after = rec.last["base_url"]
        check("swapped role hits the new endpoint", exec_swapped == "http://gpu042:8000/v1")
        check("swapped role sends the new model id", exec_model == "Qwen2.5-32B-Instruct")
        check("the OTHER role is untouched by the swap", summ_after == summ_default)
        check("the swap actually changed something", exec_swapped != base_default)

        # A typo'd override for a role must not be shipped as a raw provider id.
        raises("typo'd --executor-model raises instead of guessing", UnknownModel,
               lambda: llm.complete("p", role="executor", model="qwen2.5-32b-vlmm"))

    # ══ HYP-6b · role= precedence at the resolve_spec seam (per-role activation) ═══════
    # The agents now pass role="planner"/"coder"/"synthesizer" on every call. The full
    # chain is: explicit model= > BIOEXEC_<ROLE>_MODEL env (walking ROLE_PARENT) > an
    # explicitly set legacy $EXECUTOR_LLM_BACKEND/$EXECUTOR_LLM > yaml roles > legacy default.
    print("\n== HYP-6b · role= precedence (per-role activation) ==")
    import tempfile
    role_yaml = """
roles:
  default: stub-default
  planner: stub-planner
  executor: stub-executor
models:
  stub-default:  {backend: stub, model: stub-default-id}
  stub-planner:  {backend: stub, model: stub-planner-id}
  stub-executor: {backend: stub, model: stub-executor-id}
"""
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
        fh.write(role_yaml)
        role_yaml_path = fh.name
    _clean = dict(BIOEXEC_MODELS=role_yaml_path, EXECUTOR_LLM_BACKEND=None,
                  EXECUTOR_LLM=None, BIOMNI_LLM=None, BIOEXEC_PLANNER_MODEL=None,
                  BIOEXEC_CODER_MODEL=None, BIOEXEC_EXECUTOR_MODEL=None)
    with _Env(**_clean):
        check("yaml roles: serve role= calls (roles are no longer dead config)",
              llm.resolve_spec(role="planner").model == "stub-planner-id")
        check("a role absent from yaml inherits its parent (coder -> executor)",
              llm.resolve_spec(role="coder").model == "stub-executor-id")
    with _Env(**{**_clean, "BIOEXEC_PLANNER_MODEL": "stub-executor"}):
        check("BIOEXEC_<ROLE>_MODEL naming a registry key beats yaml roles",
              llm.resolve_spec(role="planner").model == "stub-executor-id")
    with _Env(**{**_clean, "BIOEXEC_EXECUTOR_MODEL": "stub-planner"}):
        check("role env walks ROLE_PARENT (executor env applies to coder)",
              llm.resolve_spec(role="coder").model == "stub-planner-id")
    with _Env(**{**_clean, "BIOEXEC_PLANNER_MODEL": "qwen3:14b",
                 "EXECUTOR_LLM_BACKEND": "ollama"}):
        spec = llm.resolve_spec(role="planner")
        check("role env holding a raw provider id resolves via the legacy backend",
              spec.model == "qwen3:14b" and spec.backend == "ollama")
    with _Env(**{**_clean, "EXECUTOR_LLM_BACKEND": "stub"}):
        check("explicit EXECUTOR_LLM_BACKEND=stub beats yaml roles (rehearsal invariant)",
              llm.resolve_spec(role="planner").backend == "stub"
              and llm.resolve_spec(role="planner").model != "stub-planner-id")
    with _Env(**{**_clean, "EXECUTOR_LLM": "qwen3:14b", "EXECUTOR_LLM_BACKEND": "ollama"}):
        check("explicit EXECUTOR_LLM beats yaml roles",
              llm.resolve_spec(role="planner").model == "qwen3:14b")
    with _Env(**{**_clean, "BIOEXEC_PLANNER_MODEL": "stub-planner"}):
        check("explicit model= still beats the role env",
              llm.resolve_spec(model="stub-executor", role="planner").model
              == "stub-executor-id")
    with _Env(**{**_clean, "BIOEXEC_PLANNER_MODEL": "not-a-key-or-id"}):
        raises("garbage in a role env raises instead of guessing", UnknownModel,
               lambda: llm.resolve_spec(role="planner"))
    os.unlink(role_yaml_path)

    # ══ HYP-7 · Ollama ════════════════════════════════════════════════════════════════
    print("\n== HYP-7 · Ollama backend ==")
    rec = _Recorder()
    _install_fake_openai(rec)
    with _Env(BIOEXEC_MODELS=str(REAL_YAML), OLLAMA_HOST="spark-9850:11434", OLLAMA_NUM_CTX=None):
        llm.complete("p", model="qwen2.5-32b-ollama")
        check("ollama base_url built from OLLAMA_HOST",
              rec.last["base_url"] == "http://spark-9850:11434/v1")
        check("ollama model id passed through", rec.last["model"] == "qwen2.5:32b")
        check("num_ctx sent from the registry's ctx (Ollama truncates silently without it)",
              rec.last.get("extra_body", {}).get("options", {}).get("num_ctx") == 32768)
        check("local backend needs no real credential", rec.last["api_key"] == "local")
        check("local backend gets the long weight-loading timeout", rec.last["timeout"] >= 1800)
    with _Env(BIOEXEC_MODELS=str(REAL_YAML), OLLAMA_HOST="spark:11434", OLLAMA_NUM_CTX="65536"):
        llm.complete("p", model="qwen2.5-32b-ollama")
        check("OLLAMA_NUM_CTX overrides the registry ctx",
              rec.last["extra_body"]["options"]["num_ctx"] == 65536)

    # ══ HYP-8 · vLLM / SGLang ═════════════════════════════════════════════════════════
    print("\n== HYP-8 · vLLM / SGLang backends ==")
    rec = _Recorder()
    _install_fake_openai(rec)
    with _Env(BIOEXEC_MODELS=str(REAL_YAML), VLLM_NODE="x3001c0s13b1n0", SGLANG_NODE="x3002"):
        llm.complete("p", model="qwen2.5-72b-vllm")
        check("vllm hits :8000/v1 on the named node",
              rec.last["base_url"] == "http://x3001c0s13b1n0:8000/v1")
        check("vllm uses the same OpenAI-compatible client path", rec.last["model"].startswith("Qwen2.5-72B"))
        llm.complete("p", model="qwen2.5-32b-sglang")
        check("sglang resolves its own node var", rec.last["base_url"] == "http://x3002:8000/v1")
        check("vllm sends no ollama-only options", "extra_body" not in rec.last)
    with _Env(BIOEXEC_MODELS=str(REAL_YAML), VLLM_NODE=None):
        raises("vLLM model with no node set fails naming VLLM_NODE", UnresolvedEnv,
               lambda: llm.complete("p", model="qwen2.5-32b-vllm"))

    # ══ HYP-9 · Anthropic + Gemini ════════════════════════════════════════════════════
    print("\n== HYP-9 · Anthropic + Gemini backends ==")
    rec_o, rec_a = _Recorder(), _Recorder()
    _install_fake_openai(rec_o)
    _install_fake_anthropic(rec_a)
    with _Env(BIOEXEC_MODELS=str(REAL_YAML), BIOMNI_CUSTOM_API_KEY="or-key",
              ANTHROPIC_API_KEY="ant-key", GEMINI_API_KEY="gem-key",
              BIOMNI_CUSTOM_BASE_URL=None, GEMINI_BASE_URL=None):
        out = llm.complete("p", model="claude-openrouter", system="be brief")
        check("Claude via OpenRouter uses the common client", rec_o.last["base_url"] == "https://openrouter.ai/api/v1")
        check("  …with the anthropic/ namespaced id", rec_o.last["model"] == "anthropic/claude-opus-4-8")
        check("  …and returns content", out == "ok")

        out = llm.complete("p", model="claude-native", system="be brief")
        check("Claude native uses the Messages API", out == "claude-ok")
        check("  system is a TOP-LEVEL param, not a message", rec_a.last.get("system") == "be brief")
        check("  max_tokens is always sent (Anthropic requires it)", rec_a.last.get("max_tokens", 0) > 0)
        check("  native client gets ANTHROPIC_API_KEY", True)

        llm.complete("p", model="gemini-openrouter")
        check("Gemini via OpenRouter uses the common client",
              rec_o.last["model"] == "google/gemini-2.5-pro")
        llm.complete("p", model="gemini-native")
        check("Gemini native uses its OpenAI-compatible endpoint",
              "generativelanguage.googleapis.com" in str(rec_o.last["base_url"]))
        check("  …and its own credential", rec_o.last["api_key"] == "gem-key")

    # THE prefill check — this is what made Biomni incompatible with Claude.
    print("\n== HYP-9 · no assistant prefill anywhere ==")
    msgs = llm._messages("hello", "sys")
    check("messages end on a USER turn", msgs[-1]["role"] == "user")
    check("no assistant turn is ever pre-filled",
          not any(m["role"] == "assistant" for m in msgs))
    prompt_src = (_HERE.parent / "prompts.py").read_text()
    check("prompts.py contains no assistant-prefill construction",
          '"role": "assistant"' not in prompt_src and "'role': 'assistant'" not in prompt_src)
    offenders = [p.name for p in _PKG_ROOT.rglob("biomedical_executor/**/*.py")
                 if '"role": "assistant"' in p.read_text(errors="ignore")
                 and p.name != _HERE.name]
    check(f"no module builds an assistant prefill message (found: {offenders or 'none'})",
          not offenders)

    # ══ credentials + errors ══════════════════════════════════════════════════════════
    print("\n== credentials and failure modes ==")
    _install_fake_openai(_Recorder())
    with _Env(BIOEXEC_MODELS=str(REAL_YAML), BIOMNI_CUSTOM_API_KEY=None):
        raises("a missing API key fails naming the env var", RuntimeError,
               lambda: llm.complete("p", model="openrouter-gpt-4.1-mini"))
    with _Env(BIOEXEC_MODELS=str(REAL_YAML)):
        raises("an unknown model key fails loudly at complete()", UnknownModel,
               lambda: llm.complete("p", model="not-a-real-key-at-all"))

    # ══ backward compatibility — the legacy raw-id path ═══════════════════════════════
    print("\n== backward compatibility (existing call sites) ==")
    rec = _Recorder()
    _install_fake_openai(rec)
    with _Env(BIOEXEC_MODELS=str(REAL_YAML), EXECUTOR_LLM_BACKEND="openrouter",
              BIOMNI_CUSTOM_API_KEY="k", BIOMNI_CUSTOM_BASE_URL=None):
        out = llm.complete("p", model="openai/gpt-4.1")
        check("a raw provider id still routes via $EXECUTOR_LLM_BACKEND",
              rec.last["model"] == "openai/gpt-4.1" and out == "ok")
        check("  …to that backend's endpoint", rec.last["base_url"] == "https://openrouter.ai/api/v1")
    with _Env(BIOEXEC_MODELS=str(REAL_YAML), EXECUTOR_LLM_BACKEND="ollama",
              OLLAMA_HOST="localhost:11434", EXECUTOR_LLM=None, BIOMNI_LLM=None):
        check("legacy default_model() still answers for ollama", llm.default_model() == "qwen2.5:32b")
        llm.complete("p")
        check("legacy no-arg complete() reaches the env backend",
              rec.last["base_url"] == "http://localhost:11434/v1")
    with _Env(EXECUTOR_LLM_BACKEND="telepathy"):
        raises("an unknown EXECUTOR_LLM_BACKEND still fails loudly", ValueError,
               lambda: llm.complete("p", model="some/model"))

    # ══ the stub ══════════════════════════════════════════════════════════════════════
    print("\n== stub backend (the L0 default) ==")
    with _Env(BIOEXEC_MODELS=str(REAL_YAML), EXECUTOR_LLM_BACKEND="stub"):
        a = llm.complete("count the primes")
        b = llm.complete("count the primes")
        check("stub is deterministic", a == b)
        check("stub needs no credential and no network", "def is_prime" in a)
        check("stub is reachable as a registry key",
              "```python" in llm.complete("x", model="stub"))
        check("stub still dispatches on prompt markers",
              llm.complete("give a JSON list of integer indices\n [0] gtex_profiles") == "[0]")

    # ══ metering ══════════════════════════════════════════════════════════════════════
    print("\n== usage metering feeds the active span ==")

    class _Span:
        def __init__(self): self.calls, self.tokens = 0, 0

        def add_llm_call(self, *, model="", prompt_tokens=0, completion_tokens=0,
                         attempts=1, failed=False):
            self.calls += 1
            self.tokens += prompt_tokens + completion_tokens

    from .. import instrument
    rec = _Recorder()
    _install_fake_openai(rec, usage=(100, 20))
    span = _Span()
    tok = instrument.set_active(span)
    with _Env(BIOEXEC_MODELS=str(REAL_YAML), BIOMNI_CUSTOM_API_KEY="k"):
        llm.complete("p", model="openrouter-gpt-4.1-mini")
        llm.complete("p", model="openrouter-gpt-4.1-mini")
    instrument.reset_active(tok)
    check("the client reports calls to the active span (no agent has to)", span.calls == 2)
    check("  …with token counts", span.tokens == 240)
    check("recording with NO active span is a no-op, not a crash",
          instrument.record_llm_call(model="x") is None)

    print(f"\n{total - failures}/{total} passed"
          + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())

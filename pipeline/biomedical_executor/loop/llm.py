"""LLM client for the whole pipeline — registry-driven, backend-agnostic.

Every agent reaches a model through `complete()`. Which model that is comes from the registry
(`models.yaml`, see `registry.py`), resolved per ROLE:

    complete(prompt, role="executor")     # whatever models.yaml says serves the executor
    complete(prompt, model="qwen2.5-32b-vllm")   # a specific registry key
    complete(prompt, model="openai/gpt-4.1")     # legacy: a raw provider id + $EXECUTOR_LLM_BACKEND

The third form is why the old module-level `backend()` switch survives underneath: dozens of
existing call sites pass a raw provider model id and expect the env-configured backend. Those
keep working unchanged; new code passes `role=` and gets the config-driven path.

**Ollama, vLLM, SGLang, argo-proxy, OpenRouter and Gemini are all OpenAI-compatible**, so they
collapse into ONE client path that differs only by base_url, credential and a couple of extra
body fields. Only Anthropic's native Messages API needs its own function, and even that is
optional — Claude via OpenRouter goes down the common path. Keeping one path matters because
it is the path with the retry logic, the token accounting and the max_tokens cap in it;
a per-backend copy of that would drift.

Usage is reported to `instrument.record_llm_call` so the timing tree gets calls and tokens
without any agent having to remember to report them.
"""
from __future__ import annotations

import asyncio
import contextvars
import functools
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

from .. import instrument
from .registry import (KNOWN_BACKENDS, OPENAI_COMPATIBLE, ROLE_PARENT, ModelSpec,
                       RegistryError, UnknownModel, load_registry)

# .../sovereign_biomedical_executor/biomedical_executor/loop/llm.py
#   parents[0]=loop  [1]=biomedical_executor  [2]=sovereign_biomedical_executor  [3]=repo root
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (no python-dotenv dependency). Does not override real env."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip())


_load_dotenv(_REPO_ROOT / ".env")


def backend() -> str:
    """The legacy env-configured backend, used when no registry key is in play."""
    return os.environ.get("EXECUTOR_LLM_BACKEND", "stub").lower()


def default_model() -> str:
    m = os.environ.get("EXECUTOR_LLM") or os.environ.get("BIOMNI_LLM")
    if m:
        return m
    b = backend()
    if b == "argo":
        return "gpt-4o"
    if b == "ollama":
        return "qwen2.5:32b"        # pulled on Polaris; see CLAUDE.md POC/pbs/run_ollama.sh
    return "openai/gpt-4o"


def extract_code(text: str) -> str:
    """Pull a python block out of an LLM reply (strips <think> + markdown fences)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    match = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    return (match.group(1) if match else text).strip()


def _max_tokens() -> int:
    """Cap the completion length. Override with EXECUTOR_MAX_TOKENS.

    OpenRouter reserves credit for the MAXIMUM possible completion before it will run a
    request, not for what the model actually emits. Unset, that reservation is the model's
    ceiling — 65,536 tokens on Kimi K3 — which fails with a 402 ("requires more credits,
    or fewer max_tokens") on any modestly funded account, no matter how short the real
    answer is. Every prompt in this codebase asks for a JSON object or a short script, so
    the ceiling was pure reservation overhead.

    16384 leaves room for a reasoning model's thinking tokens PLUS a full structured JSON
    answer. 8192 was too tight: the RequirementsAgent's JSON (claim + genes + unmet + a
    multi-step analysis_plan + per-item triage) reached ~8090 tokens on nemotron-120B and any
    slightly longer answer was truncated mid-JSON — an unparseable reply that, under
    LLM-mandatory, fails loudly. A truncated structured response is a silent-wrong-answer risk
    for ANY verbose model, so the budget must clear it. (OpenRouter reserves credit against
    this ceiling; sovereign/local backends do not, and OpenRouter is not the deployment path.)
    """
    try:
        return max(256, int(os.environ.get("EXECUTOR_MAX_TOKENS", "16384")))
    except ValueError:
        return 16384


# ── resolution: what model serves this call ──────────────────────────────────────────
def resolve_spec(*, model: Optional[str] = None, role: Optional[str] = None) -> ModelSpec:
    """Decide which `ModelSpec` serves a call, preserving the legacy raw-model form.

    Order of interpretation:
      1. `model` naming a registry key wins outright (explicit beats configured).
      2. `model` shaped like a raw provider id (`vendor/model`, `qwen2.5:32b`) is the legacy
         form, served by `$EXECUTOR_LLM_BACKEND`.
      3. `role` resolves through the registry, honouring the CLI>env>yaml chain.

    An explicitly-passed `model` that is NEITHER a known key nor shaped like a provider id is
    a typo, and raises. This is the distinction that matters: `--executor-model qwen2.5-32b-vlmm`
    must not quietly become a raw provider id and get shipped to OpenRouter as a nonexistent
    model — a sweep that ran the wrong thing produces numbers that look fine and mean nothing.
    The namespace separator is what tells the two apart, so a genuinely bare provider id has to
    be registered in `models.yaml` (one line) to be usable.

    The `default_model()` fallback is exempt from that check: it comes from the environment,
    not from a user typing, and `$EXECUTOR_LLM` legitimately holds bare ids for some backends.
    """
    reg = None
    try:
        reg = load_registry()
    except RegistryError:
        reg = None  # no registry on disk: legacy behaviour is the only behaviour

    if model:
        if reg is not None and model in reg:
            return reg.get(model)
        if not _looks_like_provider_id(model):
            known = ", ".join(reg.keys()) if reg is not None else "(no registry loaded)"
            for_role = f" for role {role!r}" if role else ""
            raise UnknownModel(
                f"unknown model key {model!r}{for_role}. Known keys: {known}. "
                f"If this is a raw provider id, use its namespaced form (vendor/model) "
                f"or add it to models.yaml."
            )
        return _legacy_spec(model)
    if role:
        # Role precedence: BIOEXEC_<ROLE>_MODEL env (walking ROLE_PARENT) > an explicitly
        # set legacy $EXECUTOR_LLM_BACKEND/$EXECUTOR_LLM > yaml `roles:` > legacy default.
        # The legacy env must outrank yaml roles: `--backend stub` rehearsals and every
        # script exporting EXECUTOR_LLM would otherwise be silently rerouted to whatever
        # models.yaml's role defaults name (an OpenRouter model, needing a key).
        key = _role_env_override(role)
        if key:
            if reg is not None and key in reg:
                return reg.get(key)
            if _looks_like_provider_id(key):
                return _legacy_spec(key)
            known = ", ".join(reg.keys()) if reg is not None else "(no registry loaded)"
            raise UnknownModel(
                f"unknown model key {key!r} from BIOEXEC_{role.upper()}_MODEL (or a parent "
                f"role's env var). Known keys: {known}. If this is a raw provider id, use "
                f"its namespaced form (vendor/model) or add it to models.yaml."
            )
        if (os.environ.get("EXECUTOR_LLM_BACKEND") or os.environ.get("EXECUTOR_LLM")
                or os.environ.get("BIOMNI_LLM") or reg is None):
            return _legacy_spec(default_model())
        return reg.resolve(role)
    return _legacy_spec(default_model())


def _role_env_override(role: str) -> Optional[str]:
    """The BIOEXEC_<ROLE>_MODEL value for `role`, inheriting up ROLE_PARENT (coder→executor)."""
    seen: set[str] = set()
    while role and role not in seen:
        seen.add(role)
        value = os.environ.get(f"BIOEXEC_{role.upper()}_MODEL")
        if value:
            return value
        role = ROLE_PARENT.get(role, "")
    return None


def _looks_like_provider_id(value: str) -> bool:
    """A raw provider id carries a namespace or tag separator: `vendor/model`, `qwen2.5:32b`."""
    return "/" in value or ":" in value


def _legacy_spec(model: str) -> ModelSpec:
    """Wrap `$EXECUTOR_LLM_BACKEND` + a raw provider id as a spec, so one path serves all."""
    b = backend()
    if b not in KNOWN_BACKENDS:
        raise ValueError(
            f"Unknown EXECUTOR_LLM_BACKEND: {b!r} "
            f"(use {' | '.join(sorted(KNOWN_BACKENDS))})"
        )
    base_url = None
    if b == "ollama":
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        if "://" not in host:
            host = f"http://{host}"
        base_url = host if host.endswith("/v1") else f"{host}/v1"
    elif b == "argo":
        base_url = os.environ.get("ARGO_BASE_URL", "http://localhost:44497/v1")
    elif b in ("vllm", "sglang"):
        base_url = os.environ.get("EXECUTOR_LLM_BASE_URL", "http://localhost:8000/v1")
    return ModelSpec(key=f"env:{b}", backend=b, model=model, base_url=base_url,
                     sovereign=b in ("ollama", "vllm", "sglang", "stub"))


# ── the common OpenAI-compatible client ──────────────────────────────────────────────
def _api_key_for(spec: ModelSpec) -> str:
    """The credential for this endpoint, or a placeholder for local servers that ignore it."""
    var = spec.key_env()
    if var is None:
        return "local"          # Ollama/vLLM/SGLang accept anything; they authenticate nothing
    key = os.environ.get(var)
    if not key:
        raise RuntimeError(
            f"{var} not set — required by model {spec.key!r} (backend {spec.backend}). "
            f"Expected in the repo-root .env."
        )
    return key


def _extra_body(spec: ModelSpec) -> dict[str, Any]:
    """Backend-specific body fields. Ollama needs its context window set explicitly.

    Ollama defaults to a small context and silently TRUNCATES beyond it — our prompts carry
    the tool catalog and staged metrics, so a truncated one produces a confidently wrong
    answer rather than an error. The registry's `ctx` is the right value per model; the env
    var remains an escape hatch.
    """
    if spec.backend != "ollama":
        return {}
    ctx = int(os.environ.get("OLLAMA_NUM_CTX", spec.ctx or 32768))
    return {"options": {"num_ctx": ctx}}


def _timeout_for(spec: ModelSpec) -> float:
    """Local servers pay for weight loading on the first call, so they get a long leash."""
    if spec.backend in ("ollama", "vllm", "sglang"):
        return float(os.environ.get("OLLAMA_TIMEOUT", "1800"))
    return float(os.environ.get("LLM_TIMEOUT", "600"))


def _call_with_deadline(fn, secs: float):
    """Wall-clock cap on one request. Proxy keep-alive padding resets the socket read
    timeout, so a stalled upstream otherwise hangs the run forever."""
    import threading
    box: dict[str, Any] = {}

    def run():
        try:
            box["ok"] = fn()
        except BaseException as e:
            box["err"] = e
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(secs)
    if t.is_alive():
        raise TimeoutError(f"LLM call exceeded {secs:.0f}s wall clock")
    if "err" in box:
        raise box["err"]
    return box["ok"]


def _messages(prompt: str, system: Optional[str]) -> list[dict[str, str]]:
    """A plain system+user exchange.

    Note the shape: it ends on a USER turn and never pre-fills an assistant turn. Anthropic's
    API forbids assistant prefill, which is exactly what made Biomni incompatible with Claude.
    Keeping every prompt in this codebase to this shape is what lets Claude serve any role.
    """
    msgs: list[dict[str, str]] = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    return msgs


def _report_usage(resp: Any, spec: ModelSpec, attempts: int) -> None:
    usage = getattr(resp, "usage", None)
    instrument.record_llm_call(
        model=spec.tag(),
        prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
        completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
        attempts=attempts,
    )


def _complete_openai_compatible(prompt: str, spec: ModelSpec, temperature: float,
                                system: Optional[str]) -> str:
    """One client path for OpenRouter, Ollama, vLLM, SGLang, argo and Gemini.

    Retries are not OpenRouter-specific: any hosted endpoint rate-limits, and a busy vLLM
    node returns transient errors too. The 429-with-a-200-status case below is real — the
    OpenRouter free tier answers `choices: null` instead of an HTTP error, which without this
    check surfaces as an opaque `NoneType is not subscriptable` several frames away.
    """
    from openai import BadRequestError, OpenAI, RateLimitError

    client = OpenAI(base_url=spec.resolved_base_url(), api_key=_api_key_for(spec),
                    timeout=_timeout_for(spec))
    messages = _messages(prompt, system)
    body = _extra_body(spec)

    # Some models (gpt-5, claude-opus-5) reject any custom temperature. Detected lazily
    # per call instead of hardcoding a model list.
    send_temperature = True

    last_err: Optional[Exception] = None
    for attempt in range(4):
        if attempt:
            wait = 5 * (2 ** (attempt - 1))  # 5s, 10s, 20s
            print(f"  [llm] retrying in {wait}s (attempt {attempt + 1}/4)...")
            time.sleep(wait)
        kwargs: dict[str, Any] = {"model": spec.model, "messages": messages, "max_tokens": _max_tokens()}
        if send_temperature:
            kwargs["temperature"] = temperature
        if body:
            kwargs["extra_body"] = body
        try:
            resp = _call_with_deadline(lambda: client.chat.completions.create(**kwargs),
                                       _timeout_for(spec) + 60)
            if resp.choices:
                _report_usage(resp, spec, attempt + 1)
                return resp.choices[0].message.content or ""
            err_detail = getattr(resp, "error", None) or repr(resp)
            last_err = RuntimeError(f"{spec.backend} returned no choices: {err_detail}")
        except (RateLimitError, TimeoutError) as e:
            if isinstance(e, TimeoutError):
                print(f"  [llm] {spec.model}: {e}")
            last_err = e
        except BadRequestError as e:
            if send_temperature and "temperature" in str(e).lower():
                print(f"  [llm] {spec.model} rejected a custom temperature; "
                      f"retrying with the model default")
                send_temperature = False
                last_err = e
                continue
            instrument.record_llm_call(model=spec.tag(), attempts=attempt + 1, failed=True)
            raise
        except Exception:
            instrument.record_llm_call(model=spec.tag(), attempts=attempt + 1, failed=True)
            raise  # non-rate-limit errors bubble immediately
    instrument.record_llm_call(model=spec.tag(), attempts=4, failed=True)
    raise last_err  # type: ignore[misc]


def _complete_anthropic(prompt: str, spec: ModelSpec, temperature: float,
                        system: Optional[str]) -> str:
    """Claude via the native Messages API.

    Two shape differences from the OpenAI wire format, both handled here: the system prompt
    is a top-level parameter rather than a message, and `max_tokens` is required rather than
    optional. Assistant prefill is NOT used — see `_messages`.
    """
    import anthropic

    client = anthropic.Anthropic(api_key=_api_key_for(spec))
    kwargs: dict[str, Any] = {
        "model": spec.model,
        "max_tokens": _max_tokens(),
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        kwargs["system"] = system
    resp = client.messages.create(**kwargs)
    usage = getattr(resp, "usage", None)
    instrument.record_llm_call(
        model=spec.tag(),
        prompt_tokens=int(getattr(usage, "input_tokens", 0) or 0),
        completion_tokens=int(getattr(usage, "output_tokens", 0) or 0),
    )
    return "".join(getattr(b, "text", "") for b in resp.content)


# ── the deterministic stub ───────────────────────────────────────────────────────────
STUB_PROVENANCE = "rehearsal stub (deterministic; no model wrote this code)"

_PRIMES = (
    "```python\n"
    "def is_prime(n):\n"
    "    return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))\n"
    "primes = []\n"
    "x = 2\n"
    "while len(primes) < 10:\n"
    "    if is_prime(x):\n"
    "        primes.append(x)\n"
    "    x += 1\n"
    "print(sum(primes))\n"
    "```"
)

# Tools the stub retriever will select when the catalog offers them.
_STUB_EXPRESSION = {"gtex_profiles", "hpa_profiles", "concordance", "summarize"}


def _stub_retrieve(prompt: str) -> str:
    """Pick the expression tools out of the catalog embedded in the retrieval prompt.

    The catalog renders as `[N] tool_name`, so the indices can be read straight back out.
    Falls back to selecting everything, which is what the real retriever does on a parse
    failure — the stub should not be luckier than the thing it stands in for.
    """
    pairs = re.findall(r"^\s*\[(\d+)\]\s+(\w+)", prompt, re.MULTILINE)
    if not pairs:
        return "[]"
    wanted = [int(i) for i, name in pairs if name in _STUB_EXPRESSION]
    if not wanted:
        wanted = [int(i) for i, _ in pairs]
    return json.dumps(wanted)


def _stub_plan(prompt: str) -> str:
    """One step: the task itself. Mirrors depth=shallow rather than inventing a decomposition."""
    task = prompt.strip()
    marker = "TASK:"
    if marker in prompt:
        task = prompt.split(marker, 1)[1].strip()
    first = " ".join(task.splitlines()[0:1]).strip() or "Run the analysis"
    return json.dumps([first[:300]])


def _stub_expression_code() -> str:
    """A REAL analysis script that calls the frozen tools over the staged files.

    Every number this produces is genuine — it runs `expression_tools` against the actual
    mirrored GTEx/HPA data. Only the AUTHORSHIP is synthetic: a lookup table wrote it, not a
    model. Runs discover their own filenames rather than hardcoding them, so the script
    survives a change of staged dataset.
    """
    return '''```python
import glob, json, os, re
from expression_tools import gtex_profiles, hpa_profiles, concordance, summarize

gtex_path = next(iter(glob.glob("*gene_median_tpm.gct.gz")), "")
hpa_path = next(iter(glob.glob("*rna_tissue*.zip")), "")

genes = []
for src in ("task.txt", "step.txt"):
    if os.path.exists(src):
        genes = re.findall(r"\\b[A-Z][A-Z0-9]{2,9}\\b", open(src).read())
        break
if not genes:
    genes = [g for g in os.environ.get("BIOEXEC_STUB_GENES", "").split(",") if g]
if not genes:
    genes = ["ABCB9", "RSPRY1", "HMX1", "KIF3A", "ERBB2"]
genes = sorted(dict.fromkeys(genes))[:8]

gt = gtex_profiles(gtex_path, genes) if gtex_path else {}
hp = hpa_profiles(hpa_path, genes) if hpa_path else {}
if not gt:
    print("no GTEx file staged; nothing to profile")
    raise SystemExit(1)

metrics = summarize(gt)
payload = {k: metrics.get(k) for k in
           ("n_found", "n_tissue_restricted", "n_ubiquitous", "n_testis_restricted", "mean_tau")}
payload["n"] = payload.get("n_found") or 0  # Ralph's evidence contract requires numeric 'n'
payload["per_gene"] = {
    g: {"tau": p.get("tau"), "classification": p.get("classification"),
        "max_tissue": p.get("max_tissue"), "max_tpm": p.get("max_tpm"),
        "testis_restricted": p.get("testis_restricted")}
    for g, p in metrics.get("per_gene", {}).items() if p.get("found")}
if hp:
    agree = concordance(gt, hp)
    payload["agreement_rate"] = agree.get("agreement_rate")
    payload["n_agree"] = agree.get("n_agree")
    payload["n_comparable"] = agree.get("n_comparable")

print(f"Profiled {payload['n_found']}/{len(genes)} genes across staged sources.")
print("METRICS_JSON: " + json.dumps(payload))
```'''


def _complete_stub(prompt: str, model: str, temperature: float, system: Optional[str]) -> str:
    """Deterministic, network-free backend. Prompt-aware so a $0 run exercises the real chain.

    The original stub returned the same prime-number script for every call, which meant a
    stub run proved only that the plumbing moved bytes: the retriever "selected" variant
    tools for an expression task because its index parser scraped the integers out of that
    script. Dispatching on markers already present in the prompts lets a free run reach a
    genuine verdict computed by the frozen tools over the real staged data.

    This is a rehearsal harness, not a model. Anything it produces must be stamped with
    `STUB_PROVENANCE` wherever it surfaces, so a rehearsal can never be read as a model run.
    """
    sys_txt = system or ""
    if "JSON list of integer indices" in prompt:
        return _stub_retrieve(prompt)
    if "task decomposition expert" in sys_txt:
        return _stub_plan(prompt)
    if "research-infrastructure analyst" in prompt:
        return _stub_requirements()
    if "from expression_tools import" in sys_txt or "expression_tools" in prompt:
        return _stub_expression_code()
    if "results synthesizer" in sys_txt:
        return "Ran the staged expression analysis and emitted structured metrics."
    return _PRIMES


def _stub_requirements() -> str:
    """A valid, minimal Requirements triage for a rehearsal. Points at the expression catalog
    so the deterministic $0 run still exercises the GTEx/HPA tools end-to-end; `analyze()`
    backfills the gene list from the hypothesis. Not model reasoning — a fixed fixture."""
    return json.dumps({
        "triage": "needs_provisioning",
        "testable_claim": "Characterise the normal-tissue expression profile of the named genes "
                          "across GTEx and HPA (stub rehearsal).",
        "genes": [],
        "resource_ids": ["gtex_median_tpm", "hpa_rna_consensus"],
        "unmet": [],
        "analysis_plan": ["Load GTEx median TPM; compute tissue specificity; cross-check HPA."],
        "item_triage": [],
        "data_sufficiency": "", "data_gap": "", "reuses": [],
        "rationale": STUB_PROVENANCE,
    })


# ── the entrypoint ───────────────────────────────────────────────────────────────────
def complete(prompt: str, *, model: str | None = None, role: str | None = None,
             temperature: float = 0.1, system: str | None = None) -> str:
    """Get a completion from whichever model serves `role` (or the model named).

    `role` is the new path: the caller says what it *is* ("executor") and the registry says
    what serves it. `model` remains for explicit selection and for the legacy raw-id form.
    """
    spec = resolve_spec(model=model, role=role)
    if spec.backend == "stub":
        instrument.record_llm_call(model=spec.tag())
        return _complete_stub(prompt, spec.model, temperature, system)
    if spec.backend == "anthropic":
        return _complete_anthropic(prompt, spec, temperature, system)
    if spec.backend in OPENAI_COMPATIBLE:
        return _complete_openai_compatible(prompt, spec, temperature, system)
    raise ValueError(f"Unknown backend {spec.backend!r} for model {spec.key!r} "
                     f"(use {' | '.join(sorted(KNOWN_BACKENDS))})")


def check_reachable(*, model: str | None = None, role: str | None = None) -> ModelSpec:
    """Preflight: verify the configured model actually answers, or raise loudly.

    A run must never start against an unreachable model — that is precisely how a silent
    fallback slips in (a connection failure gets swallowed by a caller and the run proceeds on
    rule-based output that looks like the model's). This does one trivial round-trip and, on
    ANY failure, raises an error naming the model and the resolved endpoint. Model-agnostic;
    the `stub` backend needs no server, so it is skipped.
    """
    spec = resolve_spec(model=model, role=role)
    if spec.backend == "stub":
        return spec
    try:
        complete("Reply with the single word: ok.", model=model, role=role, temperature=0.0)
    except Exception as e:
        raise RuntimeError(
            f"LLM PREFLIGHT FAILED for {spec.tag()} at base_url={spec.resolved_base_url()!r}: "
            f"{type(e).__name__}: {e}\n"
            f"The run is aborting BEFORE any agent executes, so it cannot silently fall back to "
            f"rule-based output. Fix the endpoint/model (is the server up? the model pulled? "
            f"OLLAMA_HOST correct?) and retry."
        ) from e
    return spec


async def complete_async(prompt: str, **kwargs) -> str:
    """Run the (blocking) completion in a thread so Academy's event loop stays free.

    The context is copied across explicitly because `run_in_executor` does NOT propagate
    contextvars to the worker thread. Without this the active timing span is invisible inside
    the executor, so every call made by an async agent records against nothing — and the
    executor, the stage that makes the most calls, would report zero tokens and look free.
    """
    loop = asyncio.get_running_loop()
    ctx = contextvars.copy_context()
    call = functools.partial(complete, prompt, **kwargs)
    return await loop.run_in_executor(None, lambda: ctx.run(call))

"""Model registry — `models.yaml` parsed into per-role, per-backend model configs.

The switch this replaces was a hardcoded `if backend == "openrouter": ...` chain plus a
`default_model()` that guessed from an env var. That made a model a *code* change and made
"which model served the executor on this run?" unanswerable after the fact. Here a model is
one declarative line, every role resolves to a concrete `ModelSpec`, and the resolved spec is
what gets written into the run folder.

Three rules the rest of the system depends on:

  1. **Unknown keys fail loudly.** A typo in `--executor-model` must not silently fall back to
     a default; a benchmark sweep that quietly ran the wrong model produces numbers that look
     fine and mean nothing.
  2. **Env expansion is deferred to resolution.** `${VLLM_NODE}` is unset on a laptop, but the
     file must still parse there — otherwise no test can read the registry off a GPU node.
     The error arrives when you actually resolve that model, and it names the variable.
  3. **Precedence is CLI > env > yaml.** A sweep sets env per run; an operator overrides one
     role from the command line; the file is the default. Anything else and the sweep and the
     CLI fight over the same knob.

PyYAML is used when present and a small parser for this file's subset stands in when it is
not, so the registry stays importable on an HPC login node with a bare interpreter (the same
constraint `tools/contract.py` carries). `test_llm_registry.py` asserts the two agree on the
real file, so the fallback cannot drift into a different reading.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

# .../sovereign_biomedical_executor/biomedical_executor/loop/registry.py
#   parents[0]=loop  [1]=biomedical_executor  [2]=sovereign_biomedical_executor
_PKG_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_REGISTRY_PATH = _PKG_ROOT / "models.yaml"

#: Roles the pipeline resolves models for. Sub-agent roles fall through to their parent
#: (see `Registry.resolve`) so the common case is one line in `roles:`.
ROLES = ("generator", "requirements", "provider", "executor", "summarizer",
         "planner", "coder", "retriever", "router")

#: Sub-agent -> parent role. An unset sub-agent inherits rather than hitting `default`,
#: because "the coder" is part of "the executor" and should move with it by default.
ROLE_PARENT = {"planner": "executor", "coder": "executor", "retriever": "executor",
               "router": "requirements", "provider": "executor"}

#: Backends that speak the OpenAI chat-completions wire format. They differ only by
#: base_url, credential and a couple of extra body fields — one client path serves them all.
OPENAI_COMPATIBLE = {"openrouter", "ollama", "vllm", "sglang", "argo", "gemini", "openai"}

#: Every backend the client knows how to build. `anthropic` is native (Messages API).
KNOWN_BACKENDS = OPENAI_COMPATIBLE | {"anthropic", "stub"}

#: Default credential env var per backend, when a spec does not name one.
_DEFAULT_KEY_ENV = {
    "openrouter": "BIOMNI_CUSTOM_API_KEY",
    "argo": "ARGO_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
}

#: Backends whose endpoint is local and needs no real credential.
_NO_KEY_NEEDED = {"ollama", "vllm", "sglang", "stub"}


class RegistryError(RuntimeError):
    """The registry file is missing, malformed, or internally inconsistent."""


class UnknownModel(RegistryError):
    """A model key was requested that the registry does not define."""


class UnresolvedEnv(RegistryError):
    """A model's base_url references an environment variable that is not set."""


# ── env expansion ────────────────────────────────────────────────────────────────────
_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand_env(value: str, *, context: str = "") -> str:
    """Expand `${VAR}` and `${VAR:-default}`; raise naming the variable when unset.

    Deliberately strict: an unset `${VLLM_NODE}` silently becoming the empty string yields
    `http://:8000/v1`, which fails much later with a connection error that says nothing about
    the real cause. Failing here names the variable the operator has to set.
    """
    missing: list[str] = []

    def sub(m: re.Match) -> str:
        name, default = m.group(1), m.group(2)
        val = os.environ.get(name)
        if val:
            return val
        if default is not None:
            return default
        missing.append(name)
        return ""

    out = _VAR.sub(sub, value)
    if missing:
        where = f" (needed by {context})" if context else ""
        raise UnresolvedEnv(
            f"environment variable(s) {', '.join(sorted(set(missing)))} not set{where}. "
            f"Set it, or pick a model whose endpoint does not need it."
        )
    return out


def has_unset_env(value: str) -> bool:
    """True when `value` still needs a variable the environment does not provide."""
    try:
        expand_env(value)
        return False
    except UnresolvedEnv:
        return True


# ── the spec ─────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class ModelSpec:
    """One registry entry: everything needed to build a client and to audit a run."""
    key: str
    backend: str
    model: str
    base_url: Optional[str] = None
    ctx: Optional[int] = None
    sovereign: bool = False
    api_key_env: Optional[str] = None
    notes: str = ""

    def resolved_base_url(self) -> Optional[str]:
        """The endpoint with env vars expanded, or None for backends with a fixed endpoint.

        Collapses an accidental double scheme: the ollama template is
        `http://${OLLAMA_HOST:-localhost:11434}/v1`, so if OLLAMA_HOST already carries a scheme
        (`http://localhost:11434`, which the hypothesis generator's own client requires) the
        naive expansion yields `http://http://…`. One OLLAMA_HOST must serve both, so normalize
        here rather than make callers pick a scheme convention.
        """
        if not self.base_url:
            return _implicit_base_url(self.backend)
        url = expand_env(self.base_url, context=f"model {self.key!r}")
        return re.sub(r"^https?://(https?://)", r"\1", url)

    def key_env(self) -> Optional[str]:
        """Which env var holds this backend's credential (None when none is needed)."""
        if self.api_key_env:
            return self.api_key_env
        if self.backend in _NO_KEY_NEEDED:
            return None
        return _DEFAULT_KEY_ENV.get(self.backend)

    def host(self) -> Optional[str]:
        """Hostname of the endpoint, for the sovereignty guard's inference allowlist."""
        try:
            url = self.resolved_base_url()
        except UnresolvedEnv:
            return None
        if not url:
            return None
        parsed = urlparse(url if "://" in url else f"http://{url}")
        return (parsed.hostname or "").lower() or None

    def tag(self) -> str:
        """The stable identifier recorded in run logs: what actually served this role."""
        return f"{self.key} ({self.backend}/{self.model})"


def _implicit_base_url(backend: str) -> Optional[str]:
    """Endpoints that are fixed by the provider rather than configured per entry."""
    if backend == "openrouter":
        return os.environ.get("BIOMNI_CUSTOM_BASE_URL", "https://openrouter.ai/api/v1")
    if backend == "gemini":
        return os.environ.get("GEMINI_BASE_URL",
                              "https://generativelanguage.googleapis.com/v1beta/openai/")
    if backend == "openai":
        return os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    return None  # anthropic (native SDK) and stub have no OpenAI-style base_url


# ── the registry ─────────────────────────────────────────────────────────────────────
@dataclass
class Registry:
    models: dict[str, ModelSpec] = field(default_factory=dict)
    roles: dict[str, str] = field(default_factory=dict)
    path: Optional[Path] = None

    # -- lookup ----------------------------------------------------------------------
    def get(self, key: str) -> ModelSpec:
        """A spec by key. Unknown keys raise with the available keys listed."""
        spec = self.models.get(key)
        if spec is None:
            raise UnknownModel(
                f"unknown model key {key!r}. Known keys: {', '.join(sorted(self.models))}"
            )
        return spec

    def __contains__(self, key: object) -> bool:
        return key in self.models

    def keys(self) -> list[str]:
        return sorted(self.models)

    def sovereign_keys(self) -> list[str]:
        return sorted(k for k, s in self.models.items() if s.sovereign)

    # -- resolution ------------------------------------------------------------------
    def role_key(self, role: str, override: Optional[str] = None) -> str:
        """Which model key serves `role`. Precedence: CLI override > env > yaml > default.

        The env var is `BIOEXEC_<ROLE>_MODEL` (e.g. `BIOEXEC_EXECUTOR_MODEL`) — that is the
        knob the sweep harness turns, one role at a time, while everything else stays fixed.
        """
        if override:
            return override
        env = os.environ.get(f"BIOEXEC_{role.upper()}_MODEL")
        if env:
            return env
        if role in self.roles:
            return self.roles[role]
        parent = ROLE_PARENT.get(role)
        if parent:
            return self.role_key(parent)
        if "default" in self.roles:
            return self.roles["default"]
        raise RegistryError(
            f"no model configured for role {role!r} and no `roles.default` in "
            f"{self.path or 'the registry'}"
        )

    def resolve(self, role: str, override: Optional[str] = None) -> ModelSpec:
        """The `ModelSpec` serving `role`, honouring the override chain."""
        return self.get(self.role_key(role, override))

    def hosts(self) -> set[str]:
        """Every resolvable endpoint host — the inference allowlist for `netguard`.

        Models whose env vars are unset contribute nothing rather than raising: a laptop
        registry lists GPU-node models it cannot reach, and that must not break the guard.
        """
        out: set[str] = set()
        for spec in self.models.values():
            h = spec.host()
            if h:
                out.add(h)
        return out

    # -- audit -----------------------------------------------------------------------
    def role_table(self, overrides: Optional[dict[str, str]] = None) -> dict[str, str]:
        """role -> resolved tag, for `input/config.log`. Unresolvable roles say so."""
        overrides = overrides or {}
        out: dict[str, str] = {}
        for role in ("generator", "requirements", "provider", "executor", "summarizer"):
            try:
                out[role] = self.resolve(role, overrides.get(role)).tag()
            except RegistryError as e:
                out[role] = f"UNRESOLVED ({e})"
        return out


# ── parsing ──────────────────────────────────────────────────────────────────────────
def _coerce(value: Any) -> Any:
    """Scalars from the fallback parser: bools, ints, null, quoted strings."""
    if not isinstance(value, str):
        return value
    v = value.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
        return v[1:-1]
    low = v.lower()
    if low in ("true", "yes"):
        return True
    if low in ("false", "no"):
        return False
    if low in ("null", "~", ""):
        return None
    try:
        return int(v)
    except ValueError:
        return v


def _split_flow(body: str) -> list[str]:
    """Split `a: 1, b: "x, y"` on commas that are not inside quotes."""
    parts, buf, quote = [], [], ""
    for ch in body:
        if quote:
            if ch == quote:
                quote = ""
            buf.append(ch)
        elif ch in "\"'":
            quote = ch
            buf.append(ch)
        elif ch == ",":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf))
    return [p for p in (p.strip() for p in parts) if p]


def _parse_flow_map(text: str) -> dict[str, Any]:
    """`{backend: ollama, ctx: 32768}` -> dict. One level, which is all models.yaml uses."""
    body = text.strip()
    if body.startswith("{"):
        body = body[1:]
    if body.endswith("}"):
        body = body[:-1]
    out: dict[str, Any] = {}
    for part in _split_flow(body):
        k, sep, v = part.partition(":")
        if not sep:
            raise RegistryError(f"malformed entry {part!r} (expected `key: value`)")
        out[k.strip()] = _coerce(v)
    return out


def _strip_comment(line: str) -> str:
    """Drop a trailing `#` comment, respecting quotes and `${VAR:-x#y}` is not a case we use."""
    out, quote = [], ""
    for ch in line:
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
        elif ch == "#":
            break
        out.append(ch)
    return "".join(out)


def _mini_yaml(text: str) -> dict[str, Any]:
    """Parse the subset `models.yaml` uses: two-level mappings with flow-map values.

    Exists so the registry imports on a bare HPC interpreter without PyYAML. It is not a
    YAML implementation and does not pretend to be — anything outside the subset raises.
    A parity test pins it against PyYAML on the real file.
    """
    root: dict[str, Any] = {}
    section: Optional[dict[str, Any]] = None
    for raw in text.splitlines():
        line = _strip_comment(raw).rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        stripped = line.strip()
        key, sep, value = stripped.partition(":")
        if not sep:
            raise RegistryError(f"cannot parse line: {raw!r}")
        key, value = key.strip(), value.strip()
        if indent == 0:
            if value:
                root[key] = _coerce(value)
                section = None
            else:
                section = {}
                root[key] = section
        else:
            if section is None:
                raise RegistryError(f"indented line outside any section: {raw!r}")
            section[key] = _parse_flow_map(value) if value.startswith("{") else _coerce(value)
    return root


def _load_yaml(text: str) -> dict[str, Any]:
    try:
        import yaml  # type: ignore
    except ImportError:
        return _mini_yaml(text)
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise RegistryError("registry must be a mapping at the top level")
    return data


def parse_registry(text: str, path: Optional[Path] = None) -> Registry:
    """Build a `Registry` from YAML text. Validates backends and role targets."""
    data = _load_yaml(text)
    raw_models = data.get("models") or {}
    if not isinstance(raw_models, dict) or not raw_models:
        raise RegistryError(f"{path or 'registry'}: no `models:` section")

    models: dict[str, ModelSpec] = {}
    for key, entry in raw_models.items():
        if not isinstance(entry, dict):
            raise RegistryError(f"model {key!r}: expected a mapping, got {type(entry).__name__}")
        backend = str(entry.get("backend", "")).lower()
        if backend not in KNOWN_BACKENDS:
            raise RegistryError(
                f"model {key!r}: unknown backend {backend!r}. "
                f"Known: {', '.join(sorted(KNOWN_BACKENDS))}"
            )
        name = entry.get("model")
        if not name:
            raise RegistryError(f"model {key!r}: missing `model:` (the provider's model id)")
        ctx = entry.get("ctx")
        models[str(key)] = ModelSpec(
            key=str(key), backend=backend, model=str(name),
            base_url=entry.get("base_url"),
            ctx=int(ctx) if ctx is not None else None,
            sovereign=bool(entry.get("sovereign", False)),
            api_key_env=entry.get("api_key_env"),
            notes=str(entry.get("notes") or ""),
        )

    roles = {str(k): str(v) for k, v in (data.get("roles") or {}).items()}
    # A role pointing at a nonexistent model is a config bug that would otherwise only
    # surface mid-run, after the generator had already been paid for.
    for role, key in roles.items():
        if key not in models:
            raise RegistryError(
                f"role {role!r} points at unknown model {key!r}. "
                f"Known: {', '.join(sorted(models))}"
            )
    return Registry(models=models, roles=roles, path=path)


_CACHE: dict[str, Registry] = {}


def registry_path() -> Path:
    """Where the registry lives: `$BIOEXEC_MODELS` wins, else the package default."""
    override = os.environ.get("BIOEXEC_MODELS")
    return Path(override).expanduser() if override else DEFAULT_REGISTRY_PATH


def load_registry(path: Optional[str | Path] = None, *, reload: bool = False) -> Registry:
    """Load (and cache) the registry. `reload=True` re-reads from disk."""
    p = Path(path).expanduser() if path else registry_path()
    cache_key = str(p)
    if not reload and cache_key in _CACHE:
        return _CACHE[cache_key]
    if not p.exists():
        raise RegistryError(
            f"model registry not found at {p}. Set BIOEXEC_MODELS or create models.yaml."
        )
    reg = parse_registry(p.read_text(encoding="utf-8"), path=p)
    _CACHE[cache_key] = reg
    return reg


def clear_cache() -> None:
    """Drop the cached registries — tests that mutate env or file need a clean read."""
    _CACHE.clear()

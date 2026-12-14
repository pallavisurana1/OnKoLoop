"""Shared helpers for the manuscript 2026 experiment suite.

Model registry, onkoloop config construction, per-call stage tagging and retry
accounting, GPU sampling, and run records. Every runner writes a run_record.json
next to its outputs so collect.py can build the figure tables without guessing.
"""
from __future__ import annotations

import contextlib
import csv
import json
import os
import socket
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
GENERATOR = REPO / "generator"
if str(GENERATOR) not in sys.path:
    sys.path.insert(0, str(GENERATOR))

BACKENDS = {"ollama", "nim", "openrouter", "gemini", "mock"}
# gemini = Google AI Studio API (GEMINI_API_KEY; has a free tier). openrouter IDs ending in ':free' are free.
LITELLM_PREFIX = {"nim": "nvidia_nim", "openrouter": "openrouter", "gemini": "gemini"}


# --------------------------------------------------------------------------- registry
@dataclass(frozen=True)
class Model:
    key: str
    backend: str
    model: str
    label: str
    group: str
    vendor: str
    ngpus: int
    gres_type: str

    @property
    def litellm_id(self) -> str:
        return f"{LITELLM_PREFIX[self.backend]}/{self.model}" if self.backend in LITELLM_PREFIX else self.model

    @property
    def hosted(self) -> bool:
        return self.backend in LITELLM_PREFIX

    @property
    def free_tier(self) -> bool:
        return self.model.endswith(":free") or self.backend in {"gemini", "nim"}


def load_registry(path: Optional[str | Path] = None) -> Dict[str, Model]:
    path = Path(path or os.getenv("MS_MODELS_TSV") or HERE / "models.tsv")
    models: Dict[str, Model] = {}
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 8:
            raise ValueError(f"{path}:{lineno}: expected 8 tab-separated columns, got {len(parts)}")
        key, backend, model, label, group, vendor, ngpus, gres = [p.strip() for p in parts[:8]]
        if backend not in BACKENDS:
            raise ValueError(f"{path}:{lineno}: unknown backend {backend!r}")
        if key in models:
            raise ValueError(f"{path}:{lineno}: duplicate key {key!r}")
        models[key] = Model(key, backend, model, label, group, vendor, int(ngpus or 0),
                            "" if gres in {"", "-"} else gres)
    return models


def mock_model(key: str = "mock") -> Model:
    return Model(key, "mock", "mock", key, "local", "mock", 0, "")


def get_model(key: str, registry: Optional[str | Path] = None) -> Model:
    if key.startswith("mock"):
        return mock_model(key)
    models = load_registry(registry)
    if key not in models:
        raise SystemExit(f"Unknown model key {key!r}. Enabled keys: {', '.join(models)}")
    return models[key]


def pulled_ollama_tags(store: Optional[str] = None) -> Optional[set]:
    """Tags present in the Ollama model store (old 'manifests/registry.ollama.ai' and new
    'manifests-v2/ollama.com' layouts), read from disk so no server is needed."""
    root = Path(store or os.getenv("OLLAMA_MODELS") or "")
    if not str(root) or not root.is_dir():
        return None
    tags = set()
    for lib in (root / "manifests" / "registry.ollama.ai" / "library", root / "manifests-v2" / "ollama.com" / "library"):
        if lib.is_dir():
            for name in lib.iterdir():
                if name.is_dir():
                    tags |= {f"{name.name}:{t.name}" for t in name.iterdir()}
    return tags


# --------------------------------------------------------------------------- configs
def load_judge(path: Optional[str | Path] = None) -> Dict[str, Any]:
    path = Path(path or os.getenv("MS_JUDGE_JSON") or HERE / "judge.json")
    judge = json.loads(path.read_text())
    judge.pop("_comment", None)
    return judge


def onkoloop_config(model: Model, *, judge: Optional[Dict[str, Any]] = None,
                    temperature: float = 0.25, max_tokens: int = 16000,
                    internet: bool = True) -> Dict[str, Any]:
    """Config overrides for OnKoLoopRunner(config=...) / make_llm for one model.

    Generation settings are shared by local and hosted models so the comparison is
    about the model, not the decoding setup.
    """
    cfg: Dict[str, Any] = {"project_name": f"manuscript2026_{model.key}", "internet": internet}
    if model.backend == "mock":
        cfg.update(provider="mock", model_profile="dry_run")
        return cfg
    if model.backend == "ollama":
        cfg.update(provider="ollama", model_profile="local_open_weight")
        cfg["models"] = {r: model.model for r in ("local_general", "local_reasoning", "local_bio", "local_fast")}
        cfg["models"]["embedding"] = os.getenv("MS_EMBED_MODEL", "nomic-embed-text")
        cfg["ollama"] = {"generate_timeout": 3600, "embed_timeout": 600, "num_ctx": 8192,
                         "max_num_ctx": 32768, "num_predict": max_tokens, "temperature": temperature,
                         "endpoint": "chat", "force_json": True}
    else:
        cfg.update(provider="litellm", model_profile="api_best_available")
        cfg["models"] = {r: model.litellm_id for r in ("remote_general", "remote_reasoning", "remote_bio", "remote_fast")}
        cfg["litellm"] = {"temperature": temperature, "max_tokens": max_tokens, "timeout": 600}
    if judge:
        cfg["judge"] = judge
    return cfg


def make_model_llm(model: Model, *, temperature: float = 0.0, max_tokens: int = 16000):
    """A bare onkoloop LLM client for benchmark tasks (no hypothesis pipeline)."""
    from onkoloop.config import apply_model_profile, deep_update, load_config
    from onkoloop.llm import make_llm
    cfg = load_config(None)
    deep_update(cfg, onkoloop_config(model, temperature=temperature, max_tokens=max_tokens))
    apply_model_profile(cfg, cfg["model_profile"])
    if model.backend == "mock":
        from onkoloop.llm import MockLLM
        client = MockLLM()
        client.cfg = cfg  # lets instrument_llms record calls for dry runs
        return client, cfg
    return make_llm(cfg), cfg


def make_judge_llm(judge: Dict[str, Any], usage_cfg: Optional[Dict[str, Any]] = None):
    """LLM client for the fixed judge in judge.json; shares the usage ledger if given."""
    from onkoloop.config import load_config
    from onkoloop.llm import make_llm
    cfg = load_config(None)
    provider = judge.get("provider", "litellm")
    model = judge["model"]
    cfg["provider"] = provider
    prefix = "local" if provider == "ollama" else "remote"
    cfg["models"].update({f"{prefix}_{r}": model for r in ("general", "reasoning", "bio", "fast")})
    cfg["litellm"] = {**cfg.get("litellm", {}), **judge.get("litellm", {}), "temperature": 0}
    cfg["ollama"] = {**cfg.get("ollama", {}), **judge.get("ollama", {}), "temperature": 0}
    if usage_cfg is not None:
        cfg["_llm_usage"] = usage_cfg.setdefault("_llm_usage", [])
    if provider == "mock":
        from onkoloop.llm import MockLLM
        client = MockLLM(); client.cfg = cfg
        return client
    return make_llm(cfg)


def generator_id(model: Model) -> Optional[str]:
    if model.backend == "mock":
        return None
    return model.model if model.backend == "ollama" else model.litellm_id


def run_parallel(fn, items: List[Any], workers: int) -> List[Any]:
    if workers <= 1:
        return [fn(x) for x in items]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


def default_workers(model: Model) -> int:
    return int(os.getenv("MS_WORKERS", "4" if model.hosted else "1"))


def code_env() -> Dict[str, str]:
    """Environment for model-written code: same Python packages, no API keys or tokens."""
    secret = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")
    env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in secret)}
    env["MPLBACKEND"] = "Agg"
    return env


# --------------------------------------------------------------------------- instrumentation
_STATS = {"retries": 0, "failed_calls": 0}
_STATS_LOCK = threading.Lock()
_STAGE_BY_CLASS = {
    "DomainExpertAgent": "Hypothesis generation",
    "EvidenceAgent": "Evidence labeling",
    "CriticAgent": "Critical review",
    "ReproductionAgent": "Execution",
}
_STAGE_BY_MODULE = {
    "claim_ledger": "Claim ledger",
    "paper_extractor": "Paper extraction",
    "paper_analysis": "Paper extraction",
    "dataset_suitability": "Analysis contracts",
    "analysis_contract": "Analysis contracts",
    "reproduce": "Execution",
    "judge": "Critical review",
}
_STAGE_BY_FUNC = {"infer_agent_roles": "Agent selection"}


def _caller_stage() -> str:
    frame = sys._getframe(2)
    while frame is not None:
        module = frame.f_globals.get("__name__", "")
        if module.startswith("onkoloop.") and module != "onkoloop.llm":
            short = module.split(".", 1)[1]
            owner = frame.f_locals.get("self")
            if owner is not None and type(owner).__name__ in _STAGE_BY_CLASS:
                return _STAGE_BY_CLASS[type(owner).__name__]
            if frame.f_code.co_name in _STAGE_BY_FUNC:
                return _STAGE_BY_FUNC[frame.f_code.co_name]
            if short in _STAGE_BY_MODULE:
                return _STAGE_BY_MODULE[short]
            return short
        if module.startswith("manuscript2026") or module == "__main__" or "run_" in module:
            tag = (frame.f_globals.get("MS_STAGE_BY_FUNC") or {}).get(frame.f_code.co_name) \
                or frame.f_globals.get("MS_STAGE")
            if tag:
                return tag
        frame = frame.f_back
    return "other"


class QuotaExhausted(RuntimeError):
    """Daily free-tier quota used up: stop the job now (results so far are kept; resubmit later)."""


_DAILY = ("perday", "per day", "per-day", "free-models-per-day", "daily limit", "daily quota")
_THROTTLE = {"lock": threading.Lock(), "last": 0.0}


def _throttle() -> None:
    """Minimum spacing between calls in this process (MS_MIN_INTERVAL seconds; free tiers need it)."""
    gap = float(os.getenv("MS_MIN_INTERVAL", "0") or 0)
    if gap <= 0:
        return
    with _THROTTLE["lock"]:
        wait = _THROTTLE["last"] + gap - time.time()
        if wait > 0:
            time.sleep(wait)
        _THROTTLE["last"] = time.time()


def _is_daily_quota(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower().replace("_", "")
    return any(k.replace("_", "") in text for k in _DAILY)


def _is_retryable(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    if any(s in text for s in ("invalid api key", "authentication", "not found", "does not exist",
                               "unknown model", "context length", "context_length")):
        return False
    return any(s in text for s in ("timeout", "timed out", "rate", "429", "500", "502", "503", "504",
                                   "overloaded", "connection", "temporarily", "unavailable",
                                   "internalserver", "serviceunavailable", "apierror"))


def instrument_llms(max_retries: int = 3, backoff: Iterable[float] = (15, 45, 120)) -> None:
    """Wrap every onkoloop LLM.generate: tag the usage row with its pipeline stage and
    retry transient API/Ollama failures. Idempotent."""
    from onkoloop import llm as llm_mod
    waits = list(backoff)
    for cls in (llm_mod.OllamaLLM, llm_mod.LiteLLMLLM, llm_mod.MockLLM):
        if getattr(cls.generate, "_ms_wrapped", False):
            continue
        original = cls.generate

        def wrapped(self, *args, __original=original, **kwargs):
            stage = _caller_stage()
            cfg = getattr(self, "cfg", None)
            attempt = 0
            while True:
                before = len(cfg.get("_llm_usage", [])) if isinstance(cfg, dict) else 0
                started = time.perf_counter()
                try:
                    _throttle()
                    out = __original(self, *args, **kwargs)
                except Exception as exc:  # noqa: BLE001 - re-raised below
                    if _is_daily_quota(exc):
                        with _STATS_LOCK:
                            _STATS["failed_calls"] += 1
                        raise QuotaExhausted(f"daily free-tier quota reached: {str(exc)[:300]}") from exc
                    if attempt < max_retries and _is_retryable(exc):
                        with _STATS_LOCK:
                            _STATS["retries"] += 1
                        wait = waits[min(attempt, len(waits) - 1)]
                        print(f"[retry] {stage}: {type(exc).__name__}: {str(exc)[:160]} -> retry in {wait}s",
                              flush=True)
                        time.sleep(wait)
                        attempt += 1
                        continue
                    with _STATS_LOCK:
                        _STATS["failed_calls"] += 1
                    raise
                if isinstance(cfg, dict):
                    rows = cfg.setdefault("_llm_usage", [])
                    if len(rows) > before:
                        for row in rows[before:]:
                            row.setdefault("stage", stage)
                            row["attempts"] = attempt + 1
                    else:  # MockLLM does not record usage; keep the call visible anyway.
                        rows.append({"kind": "generate", "model": "mock", "role": kwargs.get("model_role", ""),
                                     "stage": stage, "attempts": attempt + 1, "prompt_tokens": None,
                                     "completion_tokens": None,
                                     "wall_seconds": round(time.perf_counter() - started, 4)})
                return out

        wrapped._ms_wrapped = True  # type: ignore[attr-defined]
        cls.generate = wrapped


def call_stats() -> Dict[str, int]:
    return dict(_STATS)


def reset_call_stats() -> None:
    _STATS.update(retries=0, failed_calls=0)


def usage_summary(usage: List[Dict[str, Any]], generator_model: Optional[str] = None) -> Dict[str, Any]:
    def total(rows, key):
        vals = [r.get(key) for r in rows]
        return sum(int(v) for v in vals if v is not None) if any(v is not None for v in vals) else None

    by_stage: Dict[str, Dict[str, Any]] = {}
    for row in usage:
        stage = row.get("stage") or ("Retrieval (embeddings)" if row.get("kind") == "embed" else "other")
        s = by_stage.setdefault(stage,
                                {"calls": 0, "wall_seconds": 0.0, "prompt_tokens": 0, "completion_tokens": 0})
        s["calls"] += 1
        s["wall_seconds"] = round(s["wall_seconds"] + float(row.get("wall_seconds") or 0), 3)
        s["prompt_tokens"] += int(row.get("prompt_tokens") or 0)
        s["completion_tokens"] += int(row.get("completion_tokens") or 0)
    embed_rows = [r for r in usage if r.get("kind") == "embed"]
    gen_rows = [r for r in usage if r.get("kind") != "embed"]
    judge_rows: List[Dict[str, Any]] = []
    if generator_model:
        judge_rows = [r for r in gen_rows if str(r.get("model", "")) != generator_model]
        gen_rows = [r for r in gen_rows if str(r.get("model", "")) == generator_model]
    return {
        "calls": len(usage),
        "generator_calls": len(gen_rows),
        "embedding_calls": len(embed_rows),
        "judge_calls": len(judge_rows),
        "prompt_tokens": total(gen_rows, "prompt_tokens"),
        "completion_tokens": total(gen_rows, "completion_tokens"),
        "judge_prompt_tokens": total(judge_rows, "prompt_tokens"),
        "judge_completion_tokens": total(judge_rows, "completion_tokens"),
        "llm_wall_seconds": round(sum(float(r.get("wall_seconds") or 0) for r in usage), 3),
        "by_stage": by_stage,
    }


# --------------------------------------------------------------------------- GPU sampling
class GpuSampler:
    """Polls nvidia-smi in a background thread. No-op where nvidia-smi is absent."""

    def __init__(self, interval: float = 5.0):
        self.interval = interval
        self.samples: List[List[Dict[str, float]]] = []
        self.names: List[str] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.started = 0.0
        self.stopped = 0.0

    @staticmethod
    def _query() -> List[Dict[str, float]]:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        rows = []
        for line in out.stdout.strip().splitlines():
            idx, name, used, totalm, util = [x.strip() for x in line.split(",")]
            rows.append({"index": int(idx), "name": name, "mem_used_mib": float(used),
                         "mem_total_mib": float(totalm), "util": float(util)})
        return rows

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                rows = self._query()
                if rows:
                    self.names = [r["name"] for r in rows]
                    self.samples.append(rows)
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self) -> "GpuSampler":
        self.started = time.perf_counter()
        from shutil import which
        if which("nvidia-smi"):
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stopped = time.perf_counter()
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=30)

    def summary(self, ngpus_allocated: int) -> Dict[str, Any]:
        wall = (self.stopped or time.perf_counter()) - self.started
        if not self.samples:
            return {"gpus_visible": 0, "gpu_names": [], "ngpus_allocated": ngpus_allocated,
                    "gpu_hours": round(wall * ngpus_allocated / 3600, 4) if ngpus_allocated else 0.0,
                    "peak_gpu_mem_gib": None, "peak_gpu_mem_gib_per_gpu": None, "mean_gpu_util": None}
        peak_total = max(sum(r["mem_used_mib"] for r in s) for s in self.samples)
        peak_per = max(max(r["mem_used_mib"] for r in s) for s in self.samples)
        utils = [r["util"] for s in self.samples for r in s]
        n = len(self.samples[0])
        return {"gpus_visible": n, "gpu_names": self.names, "ngpus_allocated": ngpus_allocated or n,
                "gpu_hours": round(wall * (ngpus_allocated or n) / 3600, 4),
                "peak_gpu_mem_gib": round(peak_total / 1024, 2),
                "peak_gpu_mem_gib_per_gpu": round(peak_per / 1024, 2),
                "mean_gpu_util": round(sum(utils) / len(utils), 1), "n_samples": len(self.samples)}


def allocated_gpus() -> int:
    for var in ("SLURM_GPUS_ON_NODE", "SLURM_GPUS"):
        val = os.getenv(var, "")
        if val.isdigit():
            return int(val)
    cvd = os.getenv("CUDA_VISIBLE_DEVICES", "")
    return len([x for x in cvd.split(",") if x.strip()]) if cvd and cvd != "NoDevFiles" else 0


# --------------------------------------------------------------------------- records
def job_context() -> Dict[str, Any]:
    return {"host": socket.gethostname(), "slurm_job_id": os.getenv("SLURM_JOB_ID"),
            "slurm_partition": os.getenv("SLURM_JOB_PARTITION"),
            "slurm_gres": os.getenv("SLURM_JOB_GPUS") or os.getenv("SLURM_GPUS_ON_NODE")}


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    tmp.replace(path)


@contextlib.contextmanager
def file_lock(lock_path: Path):
    """Advisory exclusive file lock (no-op fallback if fcntl is unavailable)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:
        yield
        return
    with lock_path.open("a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def done(record_path: Path) -> bool:
    try:
        return json.loads(record_path.read_text()).get("status") == "ok"
    except Exception:
        return False


def results_root(cli_value: Optional[str] = None) -> Path:
    root = cli_value or os.getenv("MS_RESULTS")
    if not root:
        hpc = os.getenv("ONKO_HPC_ROOT")
        root = f"{hpc}/manuscript2026/results" if hpc else str(REPO / "outputs" / "manuscript2026" / "results")
    return Path(root)


def model_record(model: Model) -> Dict[str, Any]:
    return {**asdict(model), "litellm_id": model.litellm_id}


def append_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

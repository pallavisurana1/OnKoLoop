"""Process verifier (Voyager §4) + environment-feedback channel (Voyager §5) — deterministic.

Voyager's self-verification is its single most important feedback channel (ablation −73%), but
we DELETED the old CriticAgent (2026-06-25) because it judged biological CORRECTNESS — which has
no runtime ground truth — and hallucinated failures on legitimate None (an unscored stop_gained
variant has no AlphaMissense score; None is CORRECT, not a bug). Voyager §4's fix: verify the
PROCESS, not the answer.

So this verifier is intentionally DETERMINISTIC (the project's "validate-your-judge" principle,
and the very reason the LLM Critic was cut): it checks completeness & integrity from the code +
stdout, and it CANNOT fire on a legitimate None. It is wired as a SOFT channel — an advisory that
feeds the Coder retry loop — never a hard gate, so `returncode == 0` stays the real verdict. A
narrow deterministic check that only ever costs one advisory retry is safe; an unvalidated LLM
judge that can block a correct result is not.

§5 environment-feedback: `extract_observations` pulls semantic runtime signals (rate-limiting,
zero-record lookups, timeouts) — distinct from stack traces — so a retry can fix LOGIC, not just
syntax. These ride along on both the process-incomplete advisory and hard-failure feedback.

stdlib-only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class ProcessVerdict:
    complete: bool
    issues: list[str] = field(default_factory=list)
    observations: list[str] = field(default_factory=list)

    def feedback(self) -> str:
        """The advisory string the Coder sees on a process-driven (soft) retry."""
        parts: list[str] = []
        if self.issues:
            parts.append(
                "PROCESS CHECK — the script exited 0 but the run looks INCOMPLETE. Fix the "
                "logic (do not just re-run the same code):\n- " + "\n- ".join(self.issues)
            )
        if self.observations:
            parts.append(_observations_block(self.observations))
        return "\n\n".join(parts)


# ── §4 integrity checks (deterministic) ─────────────────────────────────────────

# A silently-swallowed exception: an `except` whose body is only pass/continue (modulo
# comments). A failed API lookup hidden this way is exactly the "exits 0 but skipped 3/10
# variants" failure that returncode is blind to. Legitimate handling (print/log/raise/
# assign a sentinel) does NOT match, so this never punishes honest None handling.
_SILENT_EXCEPT = re.compile(r"except[^\n:]*:[ \t]*(?:\n[ \t]*(?:#[^\n]*)?)*\n?[ \t]*(pass|continue)\b")


def _swallows_exceptions(code: str) -> bool:
    return bool(_SILENT_EXCEPT.search(code))


def _count_result_rows(out: str) -> int:
    """Non-empty, non-separator lines — a conservative proxy for 'items reported'."""
    n = 0
    for line in out.splitlines():
        s = line.strip()
        if not s or not any(ch.isalnum() for ch in s):
            continue
        n += 1
    return n


# ── §5 environment-feedback patterns ────────────────────────────────────────────

_OBS_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b429\b|rate[ _-]?limit|too many requests", re.I),
     "API rate-limiting detected — add backoff / use the annotation cache / reduce call volume"),
    (re.compile(r"\b0 records\b|\bnot found\b|\bno results\b|\bno records\b", re.I),
     "some lookups returned no records — handle missing data explicitly, don't drop those items"),
    (re.compile(r"timed out|timeout|connection (?:reset|refused|error|aborted)", re.I),
     "network timeouts / connection errors — add retries or fall back to cached values"),
    (re.compile(r"\b(?:401|403)\b|unauthorized|forbidden|invalid api key", re.I),
     "auth failure on an API call — check credentials / endpoint, don't silently proceed"),
]


def extract_observations(stdout: str, stderr: str = "") -> list[str]:
    """Semantic runtime signals (not stack traces) worth feeding back to the Coder."""
    text = f"{stdout}\n{stderr}"
    obs: list[str] = []
    for pat, msg in _OBS_PATTERNS:
        if pat.search(text) and msg not in obs:
            obs.append(msg)
    return obs


def _observations_block(observations: list[str]) -> str:
    return ("OBSERVATIONS (runtime signals, not crashes — address these in the code):\n- "
            + "\n- ".join(observations))


def observations_feedback(stdout: str, stderr: str = "") -> str:
    """A ready-to-append OBSERVATIONS block, or '' if there are none (for the failure path)."""
    obs = extract_observations(stdout, stderr)
    return _observations_block(obs) if obs else ""


# ── the verifier ────────────────────────────────────────────────────────────────

def verify(code: str, stdout: str, *, expected_items: int | None = None) -> ProcessVerdict:
    """Deterministic process/completeness check over a step's code + stdout.

    `expected_items` (e.g. number of variants in the input VCF) enables the N-in/N-out check;
    when unknown, that check is skipped. Never inspects biological correctness."""
    issues: list[str] = []
    out = stdout.strip()

    if not out:
        issues.append("script produced no stdout — the step must print its result")

    if _swallows_exceptions(code):
        issues.append("code swallows exceptions silently (except: pass/continue) — a failed "
                      "lookup would be hidden; report or handle each failure explicitly instead")

    if expected_items is not None and expected_items > 0 and out:
        n = _count_result_rows(out)
        if 0 < n < expected_items:
            issues.append(f"printed {n} result rows for {expected_items} expected items — "
                          f"{expected_items - n} item(s) may have been silently skipped")

    return ProcessVerdict(complete=not issues, issues=issues,
                          observations=extract_observations(stdout))


# ── failure diagnosis (the recovery-loop router) ─────────────────────────────────
# When a step fails, WHY it failed decides the recovery: a missing library should be
# installed, missing data should be fetched (Executor->Provider), and a logic error should be
# retried with feedback. Blindly re-running the Coder on an ImportError just burns the retry
# budget rewriting code that fails identically. Deterministic first (the ImportError /
# FileNotFoundError patterns are unambiguous — more reliable than asking a model), with an LLM
# escalation ONLY for the genuinely ambiguous residue.

_IMPORT_RE = re.compile(r"(?:ModuleNotFoundError|ImportError):.*?['\"]([A-Za-z0-9_]+)['\"]")
_IMPORT_RE2 = re.compile(r"No module named ['\"]([A-Za-z0-9_.]+)['\"]")
_FILE_RE = re.compile(r"(?:FileNotFoundError|No such file or directory).*?['\"]([^'\"]+)['\"]")

# import-name -> pip package, where they differ (the common cases).
_PKG_ALIASES = {"sklearn": "scikit-learn", "cv2": "opencv-python", "bs4": "beautifulsoup4",
                "yaml": "pyyaml", "PIL": "pillow", "Bio": "biopython"}

_DIAGNOSE_PROMPT = """A generated analysis script failed. Classify the ROOT CAUSE into exactly one:
- "library": a required third-party package is not installed (an import failed).
- "data": a required input file/dataset is missing or was not provided.
- "logic": a bug in the code itself (wrong API use, bad value, shape mismatch, etc.).

STDERR:
{stderr}

Return ONLY JSON: {{"kind":"library|data|logic","detail":"the package name, the missing \
file/dataset, or a one-line description of the bug"}}"""


def diagnose_failure(stderr: str, *, llm_fn=None) -> dict:
    """Classify a step failure -> {"kind": library|data|logic, "detail": str, "by": ...}.

    Deterministic for the unambiguous cases (import / file-not-found); optional LLM only when
    those patterns do not match and a backend is available. Never raises."""
    s = stderr or ""
    m = _IMPORT_RE.search(s) or _IMPORT_RE2.search(s)
    if m:
        mod = m.group(1).split(".")[0]
        return {"kind": "library", "detail": _PKG_ALIASES.get(mod, mod), "by": "deterministic"}
    m = _FILE_RE.search(s)
    if m:
        return {"kind": "data", "detail": m.group(1), "by": "deterministic"}
    if llm_fn is not None and s.strip():
        try:
            import json as _j
            raw = llm_fn(_DIAGNOSE_PROMPT.format(stderr=s[:1500]))
            mm = re.search(r"\{.*\}", raw or "", re.DOTALL)
            if mm:
                obj = _j.loads(mm.group(0))
                kind = str(obj.get("kind", "")).lower()
                if kind in ("library", "data", "logic"):
                    return {"kind": kind, "detail": str(obj.get("detail", ""))[:200], "by": "llm"}
        except Exception:
            pass
    return {"kind": "logic", "detail": "", "by": "deterministic"}


__all__ = ["ProcessVerdict", "verify", "extract_observations", "observations_feedback",
           "diagnose_failure"]

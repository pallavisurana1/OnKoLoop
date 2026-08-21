"""MockLLM.embed must be deterministic ACROSS PROCESSES.

Regression: the bag-of-words embedding bucketed tokens with Python's `hash()`, which is
salted per process (PYTHONHASHSEED) — so "deterministic retrieval tests" ordered chunks
differently on every run, and LiteLLMLLM.embed (which delegates here) inherited the same
drift. The fix buckets via hashlib instead.

Run: python3 -m onko_loop.test_llm_determinism
"""
from __future__ import annotations

import json
import subprocess
import sys

_SNIPPET = (
    "from onko_loop.llm import MockLLM;"
    "import json;"
    "print(json.dumps(MockLLM().embed(['EGFR mutation drives lung adenocarcinoma',"
    " 'TP53 loss of function'])))"
)

_failures = 0
_total = 0


def check(label: str, cond: bool, detail: str = "") -> None:
    global _failures, _total
    _total += 1
    if not cond:
        _failures += 1
        print(f"  FAIL: {label}" + (f"  [{detail}]" if detail else ""))


def _embed_in_subprocess(hash_seed: str) -> list:
    import os
    env = dict(os.environ, PYTHONHASHSEED=hash_seed)
    proc = subprocess.run([sys.executable, "-c", _SNIPPET], env=env,
                          capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-500:])
    return json.loads(proc.stdout)


def _run() -> int:
    a = _embed_in_subprocess("1")
    b = _embed_in_subprocess("2")
    c = _embed_in_subprocess("random")
    check("embeddings identical across differently-salted processes", a == b == c)
    check("vectors are non-zero", any(x != 0.0 for x in a[0]))
    norm = sum(x * x for x in a[0]) ** 0.5
    check("vectors are unit-normalised", abs(norm - 1.0) < 1e-9, str(norm))
    check("different texts embed differently", a[0] != a[1])

    print(f"\n{_total - _failures}/{_total} passed")
    return 1 if _failures else 0


if __name__ == "__main__":
    raise SystemExit(_run())

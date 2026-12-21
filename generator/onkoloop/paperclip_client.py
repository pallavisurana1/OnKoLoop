"""GXL Paperclip (https://paperclip.gxl.ai) literature client for OnKoLoop.

Put this file at generator/onkoloop/paperclip_client.py and install the official SDK:
    pip install https://paperclip.gxl.ai/paperclip.whl   # hosted wheel (package gxl-paperclip is not on PyPI);
                                                           # NOT the unrelated PyPI package "paperclip"
Key: create one at https://paperclip.gxl.ai/keys and add to your secrets file:
    export PAPERCLIP_API_KEY="..."

What it does
- search(query): structured paper hits (title, ids, year, abstract/snippet, url) via the SDK's
  client.search(...) -> result.papers. Field names are read defensively because SDK versions differ.
- Request spacing (PAPERCLIP_MIN_INTERVAL, default 1 s), retries on rate limits / server errors,
  and an on-disk cache (PAPERCLIP_CACHE_DIR) so replicates and models see identical literature.
- Never raises on service trouble: returns [] and records `last_error`, so a hypothesis run
  continues without this optional context.

Discover what your installed SDK offers (needed to wire the Evidence API, whose calls are not
publicly documented yet):
    python -m onkoloop.paperclip_client --inspect
Live check:
    python -m onkoloop.paperclip_client "IDO1 epacadostat ovarian cancer"
"""
from __future__ import annotations

import hashlib
import inspect as _inspect
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_RETRYABLE = ("RateLimitError", "ServerError", "RequestTimeoutError", "NetworkError")


def _get(obj: Any, *names: str, default: Any = None) -> Any:
    """First present attribute/key among names (SDK objects or dicts)."""
    for n in names:
        if isinstance(obj, dict) and obj.get(n) not in (None, ""):
            return obj[n]
        v = getattr(obj, n, None)
        if v not in (None, ""):
            return v
    return default


def _to_plain(obj: Any) -> Any:
    for meth in ("model_dump", "dict", "to_dict"):
        f = getattr(obj, meth, None)
        if callable(f):
            try:
                return f()
            except Exception:
                pass
    return getattr(obj, "__dict__", obj)


def normalize_paper(p: Any) -> Dict[str, Any]:
    ids = _get(p, "ids", "external_ids", "externalIds", default={}) or {}
    ids = _to_plain(ids) if not isinstance(ids, dict) else ids
    return {
        "id": _get(p, "id", "paper_id", "paperId", "doc_id"),
        "title": _get(p, "title", default=""),
        "year": _get(p, "year", "publication_year", "pub_year"),
        "doi": _get(p, "doi") or (ids.get("doi") or ids.get("DOI") if isinstance(ids, dict) else None),
        "pmid": _get(p, "pmid") or (ids.get("pmid") or ids.get("PMID") if isinstance(ids, dict) else None),
        "pmcid": _get(p, "pmcid", "pmc_id") or (ids.get("pmcid") if isinstance(ids, dict) else None),
        "journal": _get(p, "journal", "venue", "source"),
        "abstract": _get(p, "abstract", "summary", default=""),
        "snippet": _get(p, "snippet", "text", "highlight", "passage", default=""),
        "score": _get(p, "score", "relevance"),
        "url": _get(p, "url", "link"),
        "source": "paperclip",
    }


class PaperclipClient:
    _lock = threading.Lock()
    _last = 0.0

    def __init__(self, *, min_interval: Optional[float] = None, max_retries: int = 4,
                 cache_dir: Optional[str] = None, client: Any = None):
        self.min_interval = float(os.getenv("PAPERCLIP_MIN_INTERVAL", min_interval if min_interval is not None else 1.0))
        self.max_retries = max_retries
        cache = cache_dir or os.getenv("PAPERCLIP_CACHE_DIR") or str(Path.home() / ".cache" / "onkoloop" / "paperclip")
        self.cache = None if cache.lower() in {"", "0", "off", "none"} else Path(cache)
        self.last_error: Optional[str] = None
        self.calls = 0
        self._client = client
        self.available = True
        if self._client is None:
            try:
                import gxl_paperclip  # noqa: F401
                self._sdk = gxl_paperclip
            except ImportError:
                self.available, self.last_error = False, "gxl-paperclip not installed (pip install https://paperclip.gxl.ai/paperclip.whl)"
                self._sdk = None

    # ------------------------------------------------------------------ plumbing
    @property
    def client(self):
        if self._client is None and self.available:
            sdk = self._sdk
            Client = getattr(sdk, "Client", None) or getattr(sdk, "Paperclip", None) or getattr(sdk, "PaperclipClient", None)
            if Client is None:
                self.available, self.last_error = False, "no Client class found in gxl_paperclip (run --inspect)"
                return None
            try:
                self._client = Client.from_env() if hasattr(Client, "from_env") else Client(api_key=os.getenv("PAPERCLIP_API_KEY"))
            except Exception as exc:
                self.available, self.last_error = False, f"{type(exc).__name__}: {exc}"
        return self._client

    def _wait_turn(self) -> None:
        with PaperclipClient._lock:
            gap = PaperclipClient._last + self.min_interval - time.time()
            if gap > 0:
                time.sleep(gap)
            PaperclipClient._last = time.time()

    def _cached_call(self, key_parts: List[Any], fn):
        cpath = None
        if self.cache:
            key = hashlib.sha256(json.dumps(key_parts, default=str).encode()).hexdigest()[:32]
            cpath = self.cache / f"{key}.json"
            if cpath.is_file():
                try:
                    return json.loads(cpath.read_text())
                except Exception:
                    pass
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            self._wait_turn()
            try:
                self.calls += 1
                out = fn()
                if cpath is not None:
                    cpath.parent.mkdir(parents=True, exist_ok=True)
                    cpath.write_text(json.dumps(out, default=str))
                self.last_error = None
                return out
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
                if type(exc).__name__ not in _RETRYABLE or attempt == self.max_retries:
                    return None
                time.sleep(delay); delay = min(delay * 2, 60)
        return None

    # ------------------------------------------------------------------ API
    def search(self, query: str, *, limit: int = 10, **kwargs) -> List[Dict[str, Any]]:
        """Paper search. Extra kwargs are passed to the SDK's search (e.g. source filters)."""
        c = self.client
        if c is None:
            return []

        def call():
            try:
                res = c.search(query, limit=limit, **kwargs)
            except TypeError:  # SDK versions name the size argument differently
                res = c.search(query, **kwargs)
            papers = _get(res, "papers", "results", "data", default=res) or []
            return [normalize_paper(p) for p in list(papers)[:limit]]
        return self._cached_call(["search", query, limit, sorted(kwargs.items())], call) or []


# ---------------------------------------------------------------------- Evidence API (CLI)
def _paperclip_bin() -> Optional[str]:
    import shutil
    cand = os.getenv("PAPERCLIP_BIN") or shutil.which("paperclip") or str(Path.home() / ".local" / "bin" / "paperclip")
    return cand if cand and Path(cand).exists() else None


def _stance(item: Any, side: Optional[str]) -> str:
    raw = str(_get(item, "stance", "label", "verdict", "direction", "judgment", default=side or "")).lower()
    if raw.startswith("sup") or raw in {"for", "pro", "positive", "+"}:
        return "supports"
    if raw.startswith("ref") or raw.startswith("contra") or raw in {"against", "con", "negative", "-"}:
        return "refutes"
    return "neutral" if raw else (side or "neutral")


def normalize_evidence(data: Any) -> List[Dict[str, Any]]:
    """Flatten `paperclip evidence --json` output into passages with a stance.
    Accepts {supporting: [...], refuting: [...]} / {supports, refutes} / {evidence|results|items: [...]}."""
    out: List[Dict[str, Any]] = []
    groups = []
    if isinstance(data, dict):
        for key, side in (("supporting", "supports"), ("supports", "supports"), ("support", "supports"),
                          ("for", "supports"), ("refuting", "refutes"), ("refutes", "refutes"),
                          ("against", "refutes"), ("contradicting", "refutes"), ("neutral", "neutral")):
            if isinstance(data.get(key), list):
                groups.append((data[key], side))
        if not groups:
            for key in ("evidence", "results", "items", "passages", "data"):
                if isinstance(data.get(key), list):
                    groups.append((data[key], None)); break
    elif isinstance(data, list):
        groups.append((data, None))
    for items, side in groups:
        for it in items:
            paper = _get(it, "paper", "source", "document", default={}) or {}
            paper = _to_plain(paper) if not isinstance(paper, dict) else paper
            out.append({
                "stance": _stance(it, side),
                "quote": _get(it, "evidence", "quote", "text", "passage", "snippet", default=""),
                "confidence": _get(it, "confidence", "score", "probability"),
                "weight": _get(it, "weight"),
                "section": _get(it, "section"),
                "study_design": _get(it, "study_design", "design", "study_type") or _get(paper, "design", "study_design"),
                "journal": _get(paper, "journal", "venue"),
                "citations": _get(paper, "citations", "citation_count"),
                "retracted": bool(_get(it, "retracted") or _get(paper, "retracted", default=False)),
                "paper_id": _get(paper, "id", "paper_id"),
                "title": _get(it, "title") or _get(paper, "title", default=""),
                "year": _get(it, "year") or _get(paper, "year"),
                "pmid": _get(it, "pmid") or _get(paper, "pmid"),
                "doi": _get(it, "doi") or _get(paper, "doi"),
                "url": _get(it, "url") or _get(paper, "url"),
                "source": "paperclip-evidence",
            })
    return out


def summarize_evidence(passages: List[Dict[str, Any]]) -> str:
    """supports / refutes / mixed / insufficient, same vocabulary as the Europe PMC claim check.
    Retracted papers never count."""
    live = [p for p in passages if not p.get("retracted")]
    sup = sum(p["stance"] == "supports" for p in live)
    ref = sum(p["stance"] == "refutes" for p in live)
    if sup and ref:
        return "mixed" if min(sup, ref) / max(sup, ref) >= 0.34 else ("supports" if sup > ref else "refutes")
    return "supports" if sup else "refutes" if ref else "insufficient"


def _add_check_claim(cls):
    def check_claim(self, claim: str, *, n: int = 5, deep: bool = False, timeout: int = 180) -> Dict[str, Any]:
        """Evidence API via `paperclip evidence --json`. Returns
        {"assessment": supports|refutes|mixed|insufficient|unavailable, "passages": [...], "error": ...}."""
        import subprocess
        binary = _paperclip_bin()
        if not binary:
            return {"assessment": "unavailable", "passages": [], "error": "paperclip CLI not found (set PAPERCLIP_BIN)"}

        def call():
            cmd = [binary, "evidence", "--json", "-n", str(max(1, min(n, 50)))] + (["--deep"] if deep else []) + [claim]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            if proc.returncode != 0:
                name = "RateLimitError" if "rate" in (proc.stderr + proc.stdout).lower() else "ServerError"
                raise type(name, (RuntimeError,), {})(proc.stderr.strip()[-400:] or proc.stdout.strip()[-400:])
            text = proc.stdout.strip()
            start = min([i for i in (text.find("{"), text.find("[")) if i >= 0] or [0])
            return json.loads(text[start:])
        raw = self._cached_call(["evidence", claim, n, deep], call)
        if raw is None:
            return {"assessment": "unavailable", "passages": [], "error": self.last_error}
        passages = normalize_evidence(raw)
        counts = raw.get("counts", {}) if isinstance(raw, dict) else {}
        return {"assessment": summarize_evidence(passages), "passages": passages, "error": None,
                "counts": counts, "model_version": raw.get("model_version") if isinstance(raw, dict) else None,
                "request_id": raw.get("id") if isinstance(raw, dict) else None}
    cls.check_claim = check_claim
    return cls


PaperclipClient = _add_check_claim(PaperclipClient)


def inspect_sdk() -> int:
    try:
        import gxl_paperclip as sdk
    except ImportError:
        print("gxl-paperclip is not installed: pip install https://paperclip.gxl.ai/paperclip.whl"); return 1
    print(f"gxl_paperclip version: {getattr(sdk, '__version__', '?')}  file: {getattr(sdk, '__file__', '?')}")
    print("top-level names:", [n for n in dir(sdk) if not n.startswith("_")])
    for cname in ("Client", "Paperclip", "PaperclipClient"):
        C = getattr(sdk, cname, None)
        if C is None:
            continue
        print(f"\n{cname} methods:")
        for name, fn in _inspect.getmembers(C, predicate=callable):
            if name.startswith("_"):
                continue
            try:
                sig = str(_inspect.signature(fn))
            except Exception:
                sig = "(...)"
            doc = (_inspect.getdoc(fn) or "").split("\n")[0][:110]
            print(f"  {name}{sig}   {doc}")
    print("\nPaste this output so the Evidence API (claim checking) can be wired to the real method names.")
    return 0


def main() -> int:
    import sys
    if "--inspect" in sys.argv:
        return inspect_sdk()
    if "--evidence" in sys.argv:
        claim = " ".join(a for a in sys.argv[1:] if not a.startswith("--")) or \
            "Epacadostat increases CD8+ T-cell infiltration in ovarian cancer"
        res = PaperclipClient(cache_dir="off").check_claim(claim, n=5)
        print(f"claim: {claim}\nassessment: {res['assessment']}  model={res.get('model_version')}  "
              f"counts={res.get('counts')}  {res['error'] or ''}")
        for p in res["passages"][:10]:
            print(f"  {p['stance'] + (' (RETRACTED, not counted)' if p.get('retracted') else ''):9s} conf={p['confidence']} {p['study_design'] or ''} | {str(p['title'])[:70]} "
                  f"(pmid={p['pmid']} doi={p['doi']})\n            \"{str(p['quote'])[:160]}\"")
        return 0
    q = " ".join(a for a in sys.argv[1:] if not a.startswith("--")) or "IDO1 epacadostat ovarian cancer"
    pc = PaperclipClient(cache_dir="off")
    print(f"PAPERCLIP_API_KEY: {'set' if os.getenv('PAPERCLIP_API_KEY') else 'NOT set'}")
    hits = pc.search(q, limit=5)
    print(f"search: {len(hits)} hits  {pc.last_error or ''}")
    for h in hits:
        print(f"  {h['year']}  {h['title'][:100]}  pmid={h['pmid']} doi={h['doi']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""The Biomni data lake as a CACHE the Provider consults — never a catalog (HYP-30/31).

On an ALCF compute node there is no internet, and Biomni's ~40 tool APIs are slow and
rate-limited even where there is. So the 76-file Biomni lake is pre-staged on `/eagle`, and the
Provider checks it FIRST: a hit is used with zero network, a miss falls through to browsing.

**The red edge — the whole reason this is its own module and not part of the catalog.** The
lake file list must NEVER be rendered into the Requirements prompt. Requirements reasons about
what a hypothesis *needs*; handing it a list of 76 files caps it at those 76 and turns an open
question ("what would decide this?") into a menu ("pick from these"), which is exactly the
hardcoded-capability failure `[[feedback-no-hardcoded-capability]]` warns against. The lake is
consulted by the Provider AFTER Requirements has stated a need — a cache lookup, not a menu.
So `LakeCache` is imported by `provider.py` only, and `test_lake.py` asserts the rendered
Requirements prompt contains no lake listing.

**Checksums are ours.** Biomni ships no manifest, so `mirror_lake.py` writes a sha256 manifest
and `LakeCache.verify()` checks the staged files against it — a silently-truncated mirror on a
node with no way to re-fetch is worse than a loud miss. Stdlib only; runs on a login node.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

#: sha256sum-style manifest line: `<hex>  <size>  <relative-path>`. Plain text, greppable,
#: and re-verifiable with standard tools — not JSON, because a human checks a mirror by eye.
_MANIFEST_NAME = "SHA256SUMS"

#: Data extensions the lake holds. Used to normalise a request to a bare stem for matching.
_DATA_EXTS = (".parquet", ".csv", ".tsv", ".txt", ".pkl", ".pickle", ".gz", ".zip", ".h5",
              ".h5ad", ".json", ".feather", ".gct")


@dataclass
class LakeHit:
    """A file found in the lake for a request. `verified` is its sha256 vs the manifest."""
    request: str
    name: str
    path: str
    sha256: str = ""
    size: int = 0
    verified: Optional[bool] = None      # None when no manifest entry exists to check against

    def to_dict(self) -> dict[str, Any]:
        return {"request": self.request, "name": self.name, "path": self.path,
                "sha256": self.sha256, "size": self.size, "verified": self.verified}


@dataclass
class VerifyReport:
    """Result of checking the staged lake against its manifest."""
    ok: list[str] = field(default_factory=list)
    mismatched: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)     # in manifest, not on disk
    unmanifested: list[str] = field(default_factory=list) # on disk, not in manifest

    @property
    def clean(self) -> bool:
        return not (self.mismatched or self.missing)

    def summary(self) -> str:
        return (f"{len(self.ok)} ok, {len(self.mismatched)} MISMATCHED, "
                f"{len(self.missing)} MISSING, {len(self.unmanifested)} unmanifested")


def _normalise(name: str) -> str:
    """Lower-case stem with data extensions stripped, for tolerant matching."""
    n = name.strip().lower()
    n = n.rsplit("/", 1)[-1]
    changed = True
    while changed:
        changed = False
        for ext in _DATA_EXTS:
            if n.endswith(ext):
                n = n[: -len(ext)]
                changed = True
    return re.sub(r"[^a-z0-9]+", "_", n).strip("_")


# Generic words that carry no matching signal — dropped before token-overlap so they cannot
# manufacture a spurious shared token between a request phrase and a filename.
_STOP_TOKENS = frozenset({
    "from", "the", "of", "for", "and", "a", "an", "with", "to", "in", "on", "by", "via",
    "data", "dataset", "database", "file", "files", "matrix", "table", "level", "public",
    "source", "human", "homo", "sapiens", "raw", "processed", "using",
})


def _tokens(name: str) -> set[str]:
    """Significant tokens of a normalised name (stopwords + <3-char tokens dropped)."""
    return {t for t in _normalise(name).split("_") if len(t) >= 3 and t not in _STOP_TOKENS}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def write_manifest(lake_dir: Path) -> Path:
    """Compute a sha256 manifest for every file under `lake_dir` (except the manifest itself).

    Shared by `mirror_lake.py` and the tests. The manifest is what makes a mirror on an
    offline node trustworthy rather than hoped-for.
    """
    lake_dir = Path(lake_dir)
    manifest = lake_dir / _MANIFEST_NAME
    lines = []
    for p in sorted(lake_dir.rglob("*")):
        if p.is_file() and p.name != _MANIFEST_NAME:
            rel = p.relative_to(lake_dir)
            lines.append(f"{sha256_file(p)}  {p.stat().st_size}  {rel}")
    manifest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return manifest


def read_manifest(lake_dir: Path) -> dict[str, tuple[str, int]]:
    """Parse the manifest into `{relative_path: (sha256, size)}`."""
    manifest = Path(lake_dir) / _MANIFEST_NAME
    out: dict[str, tuple[str, int]] = {}
    if not manifest.exists():
        return out
    for line in manifest.read_text().splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3:
            sha, size, rel = parts
            try:
                out[rel] = (sha, int(size))
            except ValueError:
                continue
    return out


class LakeCache:
    """A lookup over a pre-staged directory of lake files. Read-only, offline, no network.

    `lake_dir` defaults to `$BIOEXEC_LAKE` so a node points at its `/eagle` mirror by env.
    """

    def __init__(self, lake_dir: Optional[str | Path] = None, *, log=None):
        raw = lake_dir or os.environ.get("BIOEXEC_LAKE")
        self.lake_dir = Path(raw).expanduser() if raw else None
        self._log = log or (lambda m: None)
        self._index: dict[str, Path] = {}
        self._manifest: dict[str, tuple[str, int]] = {}
        self._descriptions: dict[str, str] = {}     # filename -> human description (for LLM match)
        if self.available():
            self._build_index()

    def available(self) -> bool:
        return bool(self.lake_dir and self.lake_dir.is_dir())

    def _build_index(self) -> None:
        self._manifest = read_manifest(self.lake_dir)
        try:
            from .lake_descriptions import LAKE_DESCRIPTIONS
            self._descriptions = dict(LAKE_DESCRIPTIONS)
        except Exception:
            self._descriptions = {}
        for p in self.lake_dir.rglob("*"):
            if p.is_file() and p.name != _MANIFEST_NAME:
                self._index.setdefault(_normalise(p.name), p)

    # ── lookup ──────────────────────────────────────────────────────────────────
    def lookup(self, request: str, *, aliases: tuple[str, ...] = (),
               llm_fn: Optional[Callable[[str], str]] = None) -> Optional[LakeHit]:
        """Find a lake file satisfying `request` (a resource id or a browse query).

        Four tiers, cheapest first: (1) exact normalised match; (2) containment either way;
        (3) token overlap (offline-safe, catches near-synonyms); (4) — only when `llm_fn` is
        given — a Biomni-style LLM match over the file DESCRIPTIONS, which handles phrasing a
        filename never will ("drug-target binding affinities" -> BindingDB). Tiers 1–3 are
        deterministic and sovereign; the LLM tier is a Provider-only escalation (the lake list
        is the Provider's cache, never shown to the Requirements agent — the red edge holds).
        Returns the match sha256-verified against the manifest.
        """
        if not self.available():
            return None
        keys = [_normalise(request)] + [_normalise(a) for a in aliases]
        keys = [k for k in keys if k]
        # 1) exact normalised match
        for k in keys:
            if k in self._index:
                return self._as_hit(request, self._index[k])
        # 2) containment either direction (request in filename, or filename in request)
        for k in keys:
            for norm, path in self._index.items():
                if len(k) >= 3 and (k in norm or norm in k):
                    return self._as_hit(request, path)
        # 3) token overlap — catches near-synonyms/phrases a reasoning agent emits, e.g.
        # "gtex tissue expression" -> gtex_tissue_gene_tpm (shared {gtex, tissue}). Conservative
        # by design: requires >=2 shared SIGNIFICANT tokens so a single generic word cannot
        # manufacture a hit (a wrong file served silently is worse than a miss — the same lesson
        # as the KG synonym check). Best (most-shared, then closest-sized) candidate wins.
        req_tokens = set().union(*[_tokens(x) for x in [request, *aliases]]) if keys else set()
        if len(req_tokens) >= 2:
            best, best_score = None, ()
            for norm, path in self._index.items():
                shared = req_tokens & _tokens(norm)
                if len(shared) >= 2:
                    score = (len(shared), -abs(len(_tokens(norm)) - len(req_tokens)))
                    if best is None or score > best_score:
                        best, best_score = path, score
            if best is not None:
                return self._as_hit(request, best)
        # 4) LLM match over descriptions (Provider-only escalation; Biomni's prompt_based_retrieval,
        # scoped to one request). Reads MEANING, so it catches what filename tokens cannot.
        if llm_fn is not None:
            path = self._llm_match(request, llm_fn)
            if path is not None:
                return self._as_hit(request, path)
        return None

    def _llm_match(self, request: str, llm_fn: Callable[[str], str]) -> Optional[Path]:
        """Ask the model which staged lake file (if any) satisfies the request, matching on the
        file descriptions. Returns a Path or None. Conservative: an unparseable/absent answer,
        or an index out of range, is a miss — never a guessed file."""
        items = sorted(self._index.items())               # (normalised_name, path), stable order
        if not items:
            return None
        lines = []
        for i, (_norm, path) in enumerate(items):
            desc = self._descriptions.get(path.name, "")
            lines.append(f"[{i}] {path.name} — {desc}" if desc else f"[{i}] {path.name}")
        prompt = (
            "You are matching a data REQUEST to a pre-staged local dataset, to avoid a network "
            "download. Below are the available files with descriptions. Reply with ONLY the "
            "single [index] of the file that SATISFIES the request, or -1 if none genuinely does. "
            "Do not guess: a wrong file is worse than -1.\n\n"
            f"REQUEST: {request}\n\nAVAILABLE FILES:\n" + "\n".join(lines) +
            '\n\nReply with JSON only: {"index": <int>}')
        try:
            raw = llm_fn(prompt)
        except Exception as e:
            self._log(f"  [LAKE] LLM match failed ({type(e).__name__}); treating as miss")
            return None
        m = re.search(r'-?\d+', raw or "")
        if not m:
            return None
        idx = int(m.group(0))
        if 0 <= idx < len(items):
            self._log(f"  [LAKE] LLM matched {request[:40]!r} -> {items[idx][1].name}")
            return items[idx][1]
        return None

    def _as_hit(self, request: str, path: Path) -> LakeHit:
        rel = str(path.relative_to(self.lake_dir))
        sha, size = self._manifest.get(rel, ("", 0))
        verified: Optional[bool] = None
        if sha:
            verified = (sha256_file(path) == sha)
        hit = LakeHit(request=request, name=path.name, path=str(path),
                      sha256=sha or "", size=path.stat().st_size, verified=verified)
        self._log(f"  [LAKE] hit for {request[:40]!r} -> {path.name} "
                  f"(verified={verified})")
        return hit

    def stage_into(self, hit: LakeHit, dest_dir: str | Path) -> Path:
        """Copy a lake file into the run's stage dir. The lake stays pristine; the run gets a copy."""
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / hit.name
        if not dest.exists():
            shutil.copy2(hit.path, dest)
        return dest

    # ── integrity ───────────────────────────────────────────────────────────────
    def verify(self) -> VerifyReport:
        """Check every staged file against the manifest. A truncated mirror fails LOUD."""
        rep = VerifyReport()
        if not self.available():
            return rep
        on_disk = {str(p.relative_to(self.lake_dir)): p
                   for p in self.lake_dir.rglob("*")
                   if p.is_file() and p.name != _MANIFEST_NAME}
        for rel, (sha, _size) in self._manifest.items():
            p = on_disk.get(rel)
            if p is None:
                rep.missing.append(rel)
            elif sha256_file(p) == sha:
                rep.ok.append(rel)
            else:
                rep.mismatched.append(rel)
        for rel in on_disk:
            if rel not in self._manifest:
                rep.unmanifested.append(rel)
        return rep

    def file_count(self) -> int:
        return len(self._index)

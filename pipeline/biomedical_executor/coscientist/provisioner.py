"""Provisioner — the one agent allowed to touch the network.

Takes a `ResourceRequest` and makes it real: mirrors bulk datasets to a stage directory,
installs the analysis libraries into an isolated target directory, and confirms the APIs the
plan depends on are reachable. Everything it does is recorded with provenance (URL, bytes,
sha256, tier, elapsed) so the run trace can be audited after the fact.

Two caching layers, split by size — this is the tiering from `docs/Data_Access_Tiering.md`
applied rather than described:

  bulk datasets -> a FILE MIRROR under the stage dir, with a sidecar recording the source
                   URL and digest. Re-running is free and offline. Bulk blobs do not belong
                   in a sqlite row, which is why `http_cache` deliberately bypasses streams.
  API calls     -> `http_cache`, installed here. This is the first place in the codebase
                   that actually calls `install()`; the shim has been built and tested but
                   inert since 2026-07-13.

Libraries install with `pip --target` into a staging directory rather than into the active
interpreter. The executor puts that directory on `sys.path`. Nothing mutates the user's
anaconda environment, the staged tree is disposable, and it matches how an ALCF job would
carry its dependencies in alongside its data.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from .resources import (CATALOG_BY_ID, CatalogSource, ProvisionedItem, ProvisionManifest,
                        ResourceRequest)

_CHUNK = 1 << 16


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _sha256_file(path: Path, limit: Optional[int] = None) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        read = 0
        while True:
            block = fh.read(_CHUNK)
            if not block:
                break
            h.update(block)
            read += len(block)
            if limit and read >= limit:
                break
    return h.hexdigest()


class Provisioner:
    """Resolves a ResourceRequest into staged files + installed libraries."""

    def __init__(self, stage_dir: str, *, offline: bool = False, install_libs: bool = True,
                 timeout: float = 300.0, log=None):
        self.stage = Path(stage_dir)
        self.data_dir = self.stage / "data"
        self.lib_dir = self.stage / "lib"
        self.offline = offline
        self.install_libs = install_libs
        self.timeout = timeout
        self._log = log or (lambda msg: None)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.lib_dir.mkdir(parents=True, exist_ok=True)
        self._http_cache_on = False

    # ── the http_cache seam (finally wired) ────────────────────────────────────
    def _ensure_http_cache(self) -> None:
        if self._http_cache_on or not os.environ.get("BIOEXEC_CACHE"):
            return
        try:
            from ..http_cache import install
            install()
            self._http_cache_on = True
            self._log("http_cache installed (API calls now cached + tier-aware)")
        except Exception as e:                        # pragma: no cover - optional path
            self._log(f"http_cache unavailable: {type(e).__name__}: {e}")

    # ── datasets: file mirror ──────────────────────────────────────────────────
    def _provision_dataset(self, src: CatalogSource) -> ProvisionedItem:
        target = self.data_dir / Path(src.url).name
        meta = target.with_suffix(target.suffix + ".meta")
        started = time.time()

        if target.exists() and meta.exists():
            size = target.stat().st_size
            digest = ""
            try:
                digest = json.loads(meta.read_text()).get("sha256", "")
            except Exception:
                pass
            self._log(f"  {src.id}: already mirrored ({size:,} bytes) — reusing")
            return ProvisionedItem(src.id, "dataset", "cached", url=src.url,
                                   path=str(target), bytes=size, sha256=digest,
                                   tier=src.tier, elapsed_s=0.0,
                                   detail="file mirror hit (no network)")

        if self.offline:
            return ProvisionedItem(src.id, "dataset", "unmet", url=src.url, tier=src.tier,
                                   detail="offline mode and not in the local mirror")

        try:
            import requests
        except ImportError:
            return ProvisionedItem(src.id, "dataset", "error", url=src.url, tier=src.tier,
                                   detail="requests not installed")

        self._log(f"  {src.id}: downloading {src.url}")
        try:
            # stream=True deliberately bypasses http_cache — bulk belongs in the file mirror
            with requests.get(src.url, stream=True, timeout=self.timeout) as resp:
                resp.raise_for_status()
                tmp = target.with_suffix(target.suffix + ".part")
                written = 0
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=_CHUNK):
                        if chunk:
                            fh.write(chunk)
                            written += len(chunk)
                tmp.replace(target)
        except Exception as e:
            return ProvisionedItem(src.id, "dataset", "error", url=src.url, tier=src.tier,
                                   elapsed_s=round(time.time() - started, 2),
                                   detail=f"{type(e).__name__}: {e}")

        digest = _sha256_file(target)
        elapsed = round(time.time() - started, 2)
        meta.write_text(json.dumps({
            "source_id": src.id, "url": src.url, "sha256": digest,
            "bytes": written, "tier": src.tier, "staged_at": _now(),
        }, indent=2))
        self._log(f"  {src.id}: staged {written:,} bytes in {elapsed}s (sha256 {digest[:12]}…)")
        return ProvisionedItem(src.id, "dataset", "staged", url=src.url, path=str(target),
                               bytes=written, sha256=digest, tier=src.tier,
                               elapsed_s=elapsed, detail="downloaded to file mirror")

    # ── libraries: pip --target, never the active env ──────────────────────────
    def _provision_library(self, src: CatalogSource) -> ProvisionedItem:
        name = src.id
        try:
            __import__(name)
            self._log(f"  {name}: already importable — no install needed")
            return ProvisionedItem(name, "library", "present", tier=src.tier,
                                   detail="importable in the active interpreter")
        except ImportError:
            pass

        staged = list(self.lib_dir.glob(f"{name}*"))
        if staged:
            return ProvisionedItem(name, "library", "cached", path=str(self.lib_dir),
                                   tier=src.tier, detail="already in the staged lib dir")

        if self.offline or not self.install_libs:
            return ProvisionedItem(name, "library", "unmet", tier=src.tier,
                                   detail="offline or installs disabled")

        started = time.time()
        self._log(f"  {name}: pip install --target {self.lib_dir}")
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pip", "install", "--quiet",
                 "--target", str(self.lib_dir), name],
                capture_output=True, text=True, timeout=self.timeout)
        except subprocess.TimeoutExpired:
            return ProvisionedItem(name, "library", "error", tier=src.tier,
                                   detail=f"pip timed out after {self.timeout}s")
        elapsed = round(time.time() - started, 2)
        if proc.returncode != 0:
            return ProvisionedItem(name, "library", "error", tier=src.tier, elapsed_s=elapsed,
                                   detail=f"pip rc={proc.returncode}: "
                                          f"{(proc.stderr or '').strip()[:200]}")
        self._log(f"  {name}: installed in {elapsed}s")
        return ProvisionedItem(name, "library", "staged", path=str(self.lib_dir),
                               tier=src.tier, elapsed_s=elapsed,
                               detail="pip --target (active env untouched)")

    # ── APIs: reachability probe, cached through http_cache ───────────────────
    def _provision_api(self, src: CatalogSource) -> ProvisionedItem:
        if self.offline:
            return ProvisionedItem(src.id, "api", "unmet", url=src.url, tier=src.tier,
                                   detail="offline mode; API not probed")
        self._ensure_http_cache()
        try:
            import requests
        except ImportError:
            return ProvisionedItem(src.id, "api", "error", url=src.url, tier=src.tier,
                                   detail="requests not installed")
        probe = {"ensembl_rest": f"{src.url}/lookup/symbol/homo_sapiens/TP53"
                                 "?content-type=application/json",
                 "mygene_info": f"{src.url}/query?q=TP53&species=human"}.get(src.id, src.url)
        started = time.time()
        try:
            resp = requests.get(probe, timeout=30)
            elapsed = round(time.time() - started, 2)
            ok = resp.status_code < 400
            return ProvisionedItem(src.id, "api", "staged" if ok else "error", url=probe,
                                   tier=src.tier, elapsed_s=elapsed,
                                   detail=f"probe HTTP {resp.status_code}"
                                          + ("" if ok else " — API unhealthy"))
        except Exception as e:
            return ProvisionedItem(src.id, "api", "error", url=probe, tier=src.tier,
                                   elapsed_s=round(time.time() - started, 2),
                                   detail=f"{type(e).__name__}: {e}")

    # ── gene symbol adjudication ───────────────────────────────────────────────
    def resolve_genes(self, candidates: list[str]) -> tuple[dict[str, str], list[str]]:
        """Deprecated shim. Gene resolution moved to the PROVIDER agent.

        This used to be one hardcoded Ensembl symbol lookup in a loop, which rejected every
        alias a paper actually uses — BORIS, NY-ESO-1, MAGE-A1, SCP-1 — and logged the false
        claim "not a human gene symbol". See `gene_resolve.resolve_genes`, which asks the
        agent and verifies the answer.

        Kept so callers without a model still get the old behaviour rather than nothing.
        """
        from .gene_resolve import resolve_genes as _agent_resolve
        rep = _agent_resolve(candidates, llm_fn=None, log=self._log)
        return rep.resolved, rep.rejected

    # ── driver ─────────────────────────────────────────────────────────────────
    def provision(self, req: ResourceRequest) -> ProvisionManifest:
        man = ProvisionManifest(hypothesis_id=req.hypothesis_id,
                                stage_dir=str(self.stage), lib_dir=str(self.lib_dir),
                                started_at=_now())
        self._ensure_http_cache()
        for item in req.items:
            if not item.in_catalog:
                man.items.append(ProvisionedItem(
                    item.id, item.kind, "unmet", required=False,
                    detail="not in the resource catalog — no resolver exists for it"))
                self._log(f"  {item.id}: UNMET (no resolver)")
                continue
            src = CATALOG_BY_ID.get(item.id)
            if src is None:
                man.items.append(ProvisionedItem(item.id, item.kind, "unmet",
                                                 detail="unknown catalog id"))
                continue
            if src.kind == "dataset":
                man.items.append(self._provision_dataset(src))
            elif src.kind == "library":
                man.items.append(self._provision_library(src))
            else:
                man.items.append(self._provision_api(src))
        if req.genes:
            man.genes_resolved, man.genes_rejected = self.resolve_genes(req.genes)
        man.finished_at = _now()
        return man

    def sys_path_entry(self) -> str:
        return str(self.lib_dir)

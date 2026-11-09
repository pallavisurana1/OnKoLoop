"""Agent 3 — PROVIDER: fetch what the requirements agent asked for, and put it where the
executor can actually use it.

Deliberately thin. `Provisioner` already mirrors bulk datasets with sha256 sidecars, installs
libraries with `pip --target`, probes APIs and adjudicates gene symbols against Ensembl. The
genuinely new part is the second half of the job — **provisioning the executor's
environment** — which had never run:

- staged data files reach the sandbox because `runner.run(files=…)` copies them in by
  basename, and that already worked;
- staged **libraries** did not reach anything. `pip --target` writes to a directory that the
  sandbox subprocess never saw, because it inherited `os.environ` with no `PYTHONPATH` entry
  for it. The gap was invisible in testing because pandas/numpy/scipy are already importable
  in the interpreter the sandbox runs, so `_provision_library` returned `present` and the
  install path never fired.

`ExecutorInputs` is the handoff: the files to copy in, the paths to make importable, and the
library names to tell the Coder about. Naming the libraries matters — the Coder prompt lists
files but never listed libraries, so it had to guess whether an import would resolve.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .provisioner import Provisioner
from .resources import ProvisionedItem, ProvisionManifest, ResourceRequest


@dataclass
class ExecutorInputs:
    """Everything agent 4 needs in order to run generated code against staged resources."""
    files: list[Path] = field(default_factory=list)
    sys_path: list[str] = field(default_factory=list)
    libraries: list[str] = field(default_factory=list)

    def describe(self) -> str:
        parts = [f"{len(self.files)} file(s)"]
        if self.sys_path:
            parts.append(f"PYTHONPATH += {', '.join(self.sys_path)}")
        if self.libraries:
            parts.append(f"libs: {', '.join(self.libraries)}")
        return "; ".join(parts)


class Provider:
    """The only agent permitted to touch the network."""

    def __init__(self, stage_dir: str, *, offline: bool = False, install_libs: bool = True,
                 timeout: float = 300.0, log=None, llm_fn=None,
                 max_browse_steps: int = 12, max_download_bytes: Optional[int] = None,
                 lake=None, acq_model: Optional[str] = None, acq_timeout: float = 900.0):
        self._p = Provisioner(stage_dir, offline=offline, install_libs=install_libs,
                              timeout=timeout, log=log)
        self._log = log or (lambda msg: None)
        self._llm_fn = llm_fn
        self._max_steps = max_browse_steps
        # Accessions and repositories named in the source paper; tried before keyword search.
        self.paper_leads: list[str] = []
        self._max_bytes = max_download_bytes
        self._offline = offline
        # Provider v3 part 2 — the acquisition codegen loop. `acq_model` is the codegen model
        # (the executor's; None → the loop's default_model()/$EXECUTOR_LLM). The bigger timeout
        # is for stream-filtering a multi-GB matrix once, here, instead of under the analysis step.
        self._acq_model = acq_model
        self._acq_timeout = acq_timeout
        # The pre-staged Biomni lake (HYP-31), consulted BEFORE browsing. A cache, never a
        # catalog — it is used here in the Provider, and is never shown to Requirements.
        # Defaults to a LakeCache reading $BIOEXEC_LAKE; a null lake (no dir) is a clean no-op.
        if lake is None:
            from .lake import LakeCache
            lake = LakeCache(log=self._log)
        self._lake = lake

    def provision(self, req: ResourceRequest) -> ProvisionManifest:
        """Provision everything, then (Provider v3) shape it into analysis-ready data.

        Thin wrapper: the fetch tiers run in `_provision_impl`, then the acquisition codegen
        loop turns raw staged data into a small verified table. The loop is fully fail-safe —
        any problem is a no-op that leaves the fetched files staged exactly as before — so this
        can never regress a run that provisioning already got right.
        """
        man = self._provision_impl(req)
        try:
            self._maybe_acquire(man, req)
        except Exception as e:                 # acquisition must never break provisioning
            self._log(f"  [PROVIDER] acquisition step skipped ({type(e).__name__}: {e})")
        return man

    def _provision_impl(self, req: ResourceRequest) -> ProvisionManifest:
        """Provision everything asked for — catalog first, then go and find the rest.

        Catalog entries resolve as before. Anything else used to stop at `unmet`, which made
        the PROVIDER a gatekeeper: a correct request for TCGA GBM RNA-seq failed not because
        the data was missing but because nobody had written a resolver. Now those go to the
        browsing agent, which searches, navigates and downloads.
        """
        man = self._p.provision(req)

        # Gene symbols go to the agent too. The old path was one Ensembl symbol lookup in a
        # loop, so every alias a paper actually uses — BORIS, NY-ESO-1, MAGE-A1, SCP-1 — came
        # back "not a human gene symbol", which is false, and that false label propagated into
        # a wrong verdict. Adding MyGene as a second hardcoded call would just be a second
        # table with the same failure one alias further out.
        if req.genes and self._llm_fn is not None and not self._offline:
            from .gene_resolve import ensembl_verifier, resolve_genes as agent_resolve
            rep = agent_resolve(req.genes, llm_fn=self._llm_fn,
                                verify=ensembl_verifier(), log=self._log)
            man.genes_resolved = rep.resolved
            man.genes_rejected = rep.rejected
            man.genes_unresolved = rep.unresolved
            man.gene_resolution = [g.to_dict() for g in rep.details]

        # rsid hypotheses: stage aggregate variant annotation (Ensembl REST) so the executor
        # has REAL public data to test at the scale that is actually public — alleles, MAF,
        # consequence, phenotype associations. Never individual-level data; the detail says so.
        if not self._offline:
            from . import variant_annotation as VA
            rsids = VA.extract_rsids(f"{req.testable_claim} {req.statement}")
            if rsids:
                import time as _t
                t0 = _t.monotonic()
                va_path = VA.fetch(rsids, self._p.data_dir, log=self._log)
                if va_path is not None:
                    man.items.append(ProvisionedItem(
                        id="variant_annotation", kind="dataset", status="staged",
                        url=VA._ENSEMBL_URL.format(rsid=rsids[0]), path=str(va_path),
                        bytes=va_path.stat().st_size, tier="T2",
                        elapsed_s=round(_t.monotonic() - t0, 2), required=False,
                        detail=f"Ensembl variation REST for {', '.join(rsids)} "
                               f"(aggregate annotation, not individual-level data)"))

        unresolved = [i for i in man.items
                      if i.status == "unmet" and not i.required]
        if not unresolved:
            return man

        # Provider v3 — the verify yardstick. What must a fetched file contain to be *usable*
        # for this claim (the requested transcripts / genes / a survival column)? Computed once
        # from the requirement + resolved genes; each tier below checks its file against it, so
        # a stub or a wrong-granularity file never counts as "staged". Empty targets (a generic
        # dataset) means verify falls back to a structural check and never blocks.
        from . import verify as V
        targets = V.extract_targets(req, man)
        if not targets.empty():
            self._log(f"  [PROVIDER] verify targets — {len(targets.transcripts)} transcript(s), "
                      f"{len(targets.genes)} gene(s), clinical={targets.clinical}")

        # HYP-31: lake-lookup-FIRST. Before browsing (and before we even consider the network),
        # check the pre-staged lake. A hit is satisfied with ZERO network — which is what makes
        # an offline compute node work — and is preferred even when online, because the local
        # mirror is faster and reproducible. Only genuine misses fall through to browsing.
        if self._lake is not None and self._lake.available():
            still_unmet = []
            for item in unresolved:
                # llm_fn escalates lake matching to a description-based LLM pass (Biomni-style)
                # when a model is available — Provider-only, so the lake list never reaches
                # Requirements. Offline/no-model runs use the deterministic tiers only.
                hit = self._lake.lookup(
                    item.id, aliases=tuple(getattr(item, "aliases", None) or ()),
                    llm_fn=(self._llm_fn if not self._offline else None))
                if hit is None:
                    still_unmet.append(item)
                    continue
                if hit.verified is False:
                    # A corrupt mirror is worse than a miss — do not stage it, say so, and let
                    # it fall through so a live browse can replace it.
                    self._log(f"  [PROVIDER] LAKE hit for {item.id[:40]} FAILED sha256 — "
                              f"not using it")
                    still_unmet.append(item)
                    continue
                dest = self._lake.stage_into(hit, self._p.data_dir)
                item.status = "staged"
                item.required = True
                item.path = str(dest)
                item.bytes = hit.size
                item.sha256 = hit.sha256
                item.tier = "T0"          # pre-staged mirror; the most reproducible tier
                item.detail = f"served from the pre-staged lake ({hit.name}, no network)"
                self._log(f"  [PROVIDER] LAKE {item.id[:40]} -> {hit.name} "
                          f"({hit.size:,} bytes, no network)")
                if not self._verify_staged(item, targets):
                    # A mirror at the wrong granularity is a real risk (the lake is a cache, not
                    # a claim-aware index) — let it fall through to a live browse.
                    still_unmet.append(item)
                    continue
                man.lake_hits += 1
            unresolved = still_unmet
            if not unresolved:
                return man

        if self._offline:
            self._log(f"  [PROVIDER] {len(unresolved)} unmet item(s); offline, not browsing")
            return man
        if self._llm_fn is None:
            self._log(f"  [PROVIDER] {len(unresolved)} unmet item(s); no model backend, "
                      f"cannot browse (discovery is a reasoning task)")
            return man

        # DATABASE-API resolver (the second half of Biomni's lake): before blind browsing, try a
        # vetted query tool that knows the source's API — query_cbioportal for TCGA cancer genomics,
        # query_ucsc/opentarget/clinvar/... — which is far more reliable than guessing GDC URLs.
        #
        # NOT gated on DBR.available() (whether Biomni's package is importable): that check only
        # matters for the Biomni query_* tool routing INSIDE db_resolver.resolve(), which already
        # checks it itself before going there. OUR OWN accessors (xena_resolve/g1k_resolve/
        # fantom5_resolve/hocomoco_resolve, tried first inside resolve()) need no Biomni at all —
        # xena_resolve's own docstring says "works with or without Biomni". Gating the whole tier
        # here silently disabled every one of our own accessors on any machine without Biomni
        # installed (e.g. a laptop) — found live when the new PanCanAtlas manifest entries never
        # got a chance to run in a Biomni-less ablation comparison.
        from . import db_resolver as DBR
        still_unmet = []
        # A named-isoform signal (e.g. "ERBB2Δ16") often lives in the hypothesis's own
        # statement/testable_claim, not in this specific item's text (found live 2026-07-29 —
        # two different models both phrased items generically even when the hypothesis itself
        # named the skip explicitly). Passed as context ONLY for isoform_junction_resolve's
        # parsing; every other accessor still routes on item.id alone, unchanged.
        req_context = f"{req.statement} {req.testable_claim}"
        for item in unresolved:
            dbr = DBR.resolve(item.id, self._p.data_dir, log=self._log,
                              llm_fn=self._llm_fn, context=req_context)
            if dbr is not None and dbr.ok:
                item.status = "staged"
                item.required = True
                item.path = dbr.path
                item.bytes = dbr.n_bytes
                item.tier = "T3"          # live API query
                item.detail = dbr.detail
                if not self._verify_staged(item, targets):
                    # The query returned *something*, but not the right thing (e.g. the
                    # 679-byte cBioPortal stub) — fall through to a browse.
                    man.discovery.append({"requirement": item.id, "resolver": dbr.tool,
                                          "ok": False, "path": dbr.path,
                                          "note": "failed verify"})
                    still_unmet.append(item)
                    continue
                man.discovery.append({"requirement": item.id, "resolver": dbr.tool,
                                      "ok": True, "path": dbr.path})
            else:
                still_unmet.append(item)
        unresolved = still_unmet
        if not unresolved:
            return man

        from . import discovery as D
        from . import literature as LIT
        self._log(f"  [PROVIDER] browsing for {len(unresolved)} item(s) not in the catalog")
        for item in unresolved:
            kwargs = {"llm_fn": self._llm_fn, "max_steps": self._max_steps,
                      "log": self._log}
            if self._max_bytes is not None:
                # Provider policy: never let a per-run download cap fall below a realistic cohort
                # matrix (~52 MB for TCGA-GBM), or a CORRECT fetch is silently killed mid-stream.
                kwargs["max_bytes"] = max(self._max_bytes, D._MIN_DOWNLOAD_CEILING)
            # Literature-driven discovery: ask real papers WHERE this data type lives, before
            # browsing. Leads are hints for the browser's judgement, not a hardcoded source map —
            # this is what lets an isoform-level request find UCSC Xena Toil instead of dying on GDC.
            try:
                leads = LIT.dataset_leads(item.id, llm_fn=self._llm_fn)
            except Exception:
                leads = []
            leads = self.paper_leads + [l for l in leads if l not in self.paper_leads]
            if leads:
                kwargs["hints"] = leads
                self._log(f"  [PROVIDER] literature leads for {item.id[:40]}: "
                          + "; ".join(l[:60] for l in leads[:3]))
            res = D.discover(item.id, self._p.data_dir, **kwargs)
            man.discovery.append(res.to_dict())
            if res.found:
                item.status = "staged"
                item.required = True      # it is real data now; the analysis may depend on it
                item.path = res.path
                item.bytes = res.bytes
                item.sha256 = res.sha256
                item.url = res.url
                item.tier = "T3"          # fetched live; not a versioned mirror
                item.detail = (f"found by browsing in {len(res.steps)} step(s): "
                               f"{res.reason[:120]}")
                self._log(f"  [PROVIDER] FOUND {item.id[:50]} -> "
                          f"{res.bytes:,} bytes (sha256 {res.sha256[:12]}…)")
                self._verify_staged(item, targets)   # last tier: no further fall-through, but
                                                     # verify still records honestly (staged→unmet
                                                     # if unusable) so no false success survives
            else:
                item.detail = f"browsed and did not find it: {res.reason[:160]}"
                self._log(f"  [PROVIDER] not found: {item.id[:50]} — {res.reason[:80]}")
        return man

    def _verify_staged(self, item, targets) -> bool:
        """Provider v3 verify contract: a fetched file counts as *staged* only if it is
        actually usable for the claim (non-empty, parseable, contains the requested
        entities at the right granularity). A miss reverts the item to `unmet` so the next
        tier is tried, or — at the last tier — is reported honestly instead of as a false
        success. Verification must never crash provisioning; on an unexpected error it
        fails *open* (accepts the file, logs loudly) so a weird-but-real file is not dropped.
        """
        from . import verify as V
        path = getattr(item, "path", None)
        if not path:
            return True                    # nothing fetched to check (e.g. an API endpoint)
        try:
            vr = V.verify_staged(path, targets, requirement=str(getattr(item, "id", "")),
                                 log=self._log)
        except Exception as e:
            self._log(f"  [PROVIDER] verify raised {type(e).__name__} on {item.id[:40]}; "
                      f"accepting the file unchecked")
            return True
        if vr.ok:
            note = f"verified ({vr.summary})"
            item.detail = (item.detail + " | " + note) if item.detail else note
            self._log(f"  [PROVIDER] VERIFY ok   {item.id[:40]} — {vr.summary}")
            return True
        self._log(f"  [PROVIDER] VERIFY FAIL {item.id[:40]} — {vr.reason}")
        item.status = "unmet"
        item.required = False
        item.detail = f"fetched but failed verification: {vr.reason}"
        return False

    def _maybe_acquire(self, man: ProvisionManifest, req: ResourceRequest) -> None:
        """Provider v3 part 2 — the acquisition codegen loop.

        After the fetch tiers, if the staged data is not analysis-ready — a big matrix that
        must be stream-filtered, or ≥2 files that must be joined — reuse the Executor's
        Planner→Coder→sandbox→retry loop to shape it into ONE small, VERIFIED table, so the
        Executor receives clean data and only does statistics. Guarded so it never surprises a
        run: needs a model + online, is off under the stub backend, has a `BIOEXEC_ACQUIRE=0`
        kill switch, only fires when there is real shaping to do, and is verify-gated + fail-
        safe (a failure leaves the raw files staged exactly as before).
        """
        import os
        if self._offline or self._llm_fn is None:
            return
        if os.environ.get("BIOEXEC_ACQUIRE", "1") == "0":
            return
        try:
            from ..loop import llm as _llm
            if _llm.backend() == "stub":       # canned codegen carries no repair signal
                return
        except Exception:
            pass

        from . import verify as V
        from . import acquisition as ACQ
        targets = V.extract_targets(req, man)

        staged = [i for i in man.items
                  if getattr(i, "kind", "") == "dataset" and i.status in ("staged", "cached")
                  and getattr(i, "path", "")]
        raw_files: list[Path] = []
        sizes: list[tuple[str, int]] = []
        seen_paths: set[str] = set()
        for i in staged:
            p = Path(i.path)
            # Only TABULAR data is a shaping candidate — a genome FASTA / interval BED / motif
            # PWM cannot be filtered into an analysis-ready table, and feeding it to the
            # acquisition codegen just burns a cycle that fail-verifies and no-ops.
            if V.nontabular_by_suffix(p):
                continue
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            # Several requirements may legitimately resolve to the same cached artifact.  Hand
            # the physical file to acquisition once: duplicate inputs waste context and can make
            # the Planner mistake one source for independent corroboration.
            key = str(p.resolve())
            if key in seen_paths:
                continue
            seen_paths.add(key)
            raw_files.append(p)
            sizes.append((p.name, sz))
        if not raw_files or not ACQ.shaping_needed(sizes):
            return

        self._log(f"  [PROVIDER] acquisition loop: {len(raw_files)} staged file(s) not yet "
                  f"analysis-ready (big matrix or multi-file join) — shaping")
        # Per-hypothesis workspace: a shared 'acquired/' dir would let one hypothesis's stale
        # table be recovered for another (a shared stage dir is the norm across a top-k run),
        # which the verify gate cannot always catch if the entities overlap. Isolate by id.
        hid = "".join(c if c.isalnum() or c in "-_" else "_"
                      for c in (getattr(man, "hypothesis_id", "") or "h"))[:40]
        out_dir = Path(self._p.data_dir) / "acquired" / hid
        # Deterministic schema note (real column names, read off disk) -- no LLM call needed
        # here, and this is the site that actually reads the RAW file (e.g. a GTEx GCT), so it
        # is the more likely home of the Task #25 class of bug (codegen assuming a column name
        # that isn't real). build_task()'s brief_block already renders any non-empty `brief`.
        from . import literature as LIT
        schema_txt = LIT._schema_note([str(p) for p in raw_files])
        res = ACQ.acquire(req, raw_files, targets, out_dir, model=self._acq_model,
                          timeout=self._acq_timeout, log=self._log, brief=schema_txt)
        if not res.ok:
            self._log(f"  [PROVIDER] acquisition loop did not improve the data ({res.reason}); "
                      f"leaving the raw file(s) staged")
            return

        from .resources import ProvisionedItem
        try:
            n_bytes = Path(res.path).stat().st_size
        except OSError:
            n_bytes = 0
        man.items.append(ProvisionedItem(
            id="analysis_ready_table", kind="dataset", status="staged", path=res.path,
            bytes=n_bytes, tier="T3", required=True,
            detail=(f"acquisition loop: shaped {len(raw_files)} raw file(s) into a verified "
                    f"analysis-ready table ({res.verify_summary})")))
        man.discovery.append({"requirement": "analysis_ready_table", "resolver": "acquisition_loop",
                              "ok": True, "path": res.path, "rows": res.n_rows})
        self._log(f"  [PROVIDER] acquisition loop -> {Path(res.path).name} ({res.n_rows} rows), "
                  f"handed to the executor as analysis-ready")

    def resolve_genes(self, candidates: list[str]):
        return self._p.resolve_genes(candidates)

    def executor_inputs(self, man: ProvisionManifest) -> ExecutorInputs:
        """Turn a manifest into the executor's environment.

        A library counts as available when it was staged into the lib dir OR is already
        importable in the interpreter the sandbox runs. Both are reported to the Coder: the
        distinction matters to us (one we provisioned, one we inherited) but not to the code,
        which just needs to know the import will resolve.
        """
        # ABSOLUTE paths, always. The sandbox runs with cwd set to its own temp directory, so
        # a relative PYTHONPATH entry resolves against that temp dir and the import fails —
        # while provisioning still reports success. Verified: the same lib dir fails as
        # "outputs/demo/stage/lib" and succeeds as an absolute path.
        files = [Path(p).resolve() for p in man.staged_files()]

        sys_path: list[str] = []
        lib_dir = Path(man.lib_dir).resolve() if man.lib_dir else None
        # Only add the directory if something actually landed in it — an empty entry on
        # PYTHONPATH is noise in the trace and invites "did provisioning work?" confusion.
        if lib_dir and lib_dir.exists() and any(lib_dir.iterdir()):
            sys_path.append(str(lib_dir))

        libraries = [i.id for i in man.items
                     if i.kind == "library" and i.status in ("staged", "cached", "present")]

        inputs = ExecutorInputs(files=files, sys_path=sys_path, libraries=sorted(libraries))
        self._log(f"  [PROVIDER] executor environment — {inputs.describe()}")
        for f in files:
            self._log(f"  [PROVIDER]   file  {f.name}")
        for p in sys_path:
            self._log(f"  [PROVIDER]   path  {p}")
        return inputs

    @property
    def stage(self) -> Path:
        return self._p.stage

    def sys_path_entry(self) -> str:
        return self._p.sys_path_entry()

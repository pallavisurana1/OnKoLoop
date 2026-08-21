"""Grounding regression suite — the run_260821_102353 failure mode must stay dead.

What broke live: the requirements LLM wrote an analysis plan around fictional files
(metadata.csv, bisulfite_coverage.tsv), declared nothing unmet, the executor task pasted the
plan verbatim under a non-exclusive FILES line, and all hypotheses burned their rounds on
FileNotFoundError -> EXECUTION_FAILED. Three deterministic fixes are pinned here:

  1. derive_executor_task states staged files are the ONLY files, annotates plan steps that
     name unstaged files, and no longer invites "fetch/derive within your code".
  2. requirements.analyze deterministically declares plan-named-but-unstaged files as unmet
     items (in_catalog=False) so the Provider's browse loop actually engages.
  3. variant_annotation stages labelled aggregate rsid data (Ensembl REST) with provenance.

Run: python3 -m biomedical_executor.coscientist.test_grounding
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from . import requirements as RQ
from . import variant_annotation as VA
from .demo_pipeline import derive_executor_task
from .resources import (ProvisionedItem, ProvisionManifest, ResourceRequest,
                        plan_filenames)


def check(name: str, cond: bool, detail: str = "") -> int:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  [{detail}]" if detail and not cond else ""))
    return 0 if cond else 1


def _llm(analysis_plan):
    """A valid triage reply whose plan is caller-chosen. Declares nothing unmet itself."""
    import json
    reply = {
        "triage": "needs_provisioning",
        "testable_claim": "rs757210 genotype associates with HNF1B promoter methylation",
        "genes": ["HNF1B"], "resource_ids": [], "unmet": [],
        "analysis_plan": analysis_plan, "item_triage": [],
        "data_sufficiency": "", "data_gap": "", "reuses": [], "rationale": "r",
    }
    return lambda _p: json.dumps(reply)


class _NullKB:
    def available(self):
        return False

    def context_block(self, genes):
        return ""

    def annotate(self, req):
        pass


def _run() -> int:  # noqa: C901
    failures = 0
    tmp = Path(tempfile.mkdtemp(prefix="onkoloop_grounding_"))

    # ── 1. derive_executor_task grounding ───────────────────────────────────────────
    print("== executor task grounding ==")
    staged = tmp / "paper_public_data.tsv"
    staged.write_text("rsid\tpvalue\tor_beta\trelation\nrs757210\t1e-9\t1.2\tsource_publication\n")
    man = ProvisionManifest(hypothesis_id="h")
    man.items.append(ProvisionedItem(id="user_data", kind="dataset", status="staged",
                                     path=str(staged), tier="user"))
    req = ResourceRequest(hypothesis_id="h1", statement="rs757210 alters HNF1B methylation")
    req.testable_claim = "rs757210 genotype associates with HNF1B promoter methylation"
    req.analysis_plan = [
        "Read the GWAS sample metadata CSV (metadata.csv) and keep genotyped samples",
        "Compute B-values from bisulfite_coverage.tsv for HNF1B promoter CpGs",
        "Cross-check association p-values in paper_public_data.tsv",
    ]
    task = derive_executor_task(req, man)
    failures += check("staged files are declared the ONLY files",
                      "ONLY files that exist" in task and "NO network access" in task)
    failures += check("step naming metadata.csv gets a NOT-staged warning",
                      "'metadata.csv'" in task and "NOT staged" in task)
    failures += check("step naming bisulfite_coverage.tsv gets a warning too",
                      "'bisulfite_coverage.tsv'" in task)
    failures += check("the staged file itself is NOT flagged",
                      "'paper_public_data.tsv'" not in task)
    failures += check("warnings point at DATA-GAP, not silent skipping",
                      "DATA-GAP" in task)
    failures += check("the fetch/derive invitation is gone",
                      "fetch/derive within your code" not in task)

    empty_task = derive_executor_task(
        ResourceRequest(hypothesis_id="h2", statement="s"), ProvisionManifest(hypothesis_id="h"))
    failures += check("empty manifest forbids simulation instead of inviting fetching",
                      "never simulated" in empty_task
                      and "fetch/derive within your code" not in empty_task)

    # ── 2. requirements deterministic unmet declaration ─────────────────────────────
    print("== deterministic unmet declaration ==")
    hyp = {"statement": "rs757210 alters HNF1B promoter methylation",
           "discriminating_prediction": "p", "decisive_test": "t"}
    ctx = RQ.RequirementsContext(
        data_inventory="paper_public_data.tsv — tabular — columns: rsid, pvalue, or_beta, relation",
        staged_datasets=["gtex_median_tpm"])
    req2, _ = RQ.analyze(hyp, _llm([
        "Load metadata.csv and keep genotyped samples",
        "Cross-check paper_public_data.tsv associations",
    ]), kb=_NullKB(), context=ctx, guard=False)
    unmet_ids = [i.id for i in req2.unmet()]
    failures += check("plan-named unstaged file becomes an unmet item (Provider will browse)",
                      "metadata.csv" in unmet_ids, str(unmet_ids))
    failures += check("…marked with the deterministic why",
                      any("deterministic check" in i.why for i in req2.unmet()
                          if i.id == "metadata.csv"))
    failures += check("files present in the inventory are NOT declared unmet",
                      "paper_public_data.tsv" not in unmet_ids)
    req3, _ = RQ.analyze(hyp, _llm(["Cross-check paper_public_data.tsv associations"]),
                         kb=_NullKB(), context=ctx, guard=False)
    failures += check("fully grounded plan adds no unmet items",
                      not [i for i in req3.unmet() if "deterministic" in i.why])

    # ── 3. variant annotation (web lookup as labelled staged data) ──────────────────
    print("== variant annotation ==")
    failures += check("rsids extracted, deduped, lowercased",
                      VA.extract_rsids("rs757210 and RS757210 plus rs12345") ==
                      ["rs757210", "rs12345"])
    failures += check("no rsids -> empty", VA.extract_rsids("no variants here") == [])

    canned = {"mappings": [{"allele_string": "A/G"}], "MAF": 0.31,
              "most_severe_consequence": "intron_variant", "var_class": "SNP",
              "phenotypes": [{"trait": "Endometrial carcinoma", "genes": "HNF1B"}]}
    path = VA.fetch(["rs757210"], tmp / "va", http_get=lambda url: canned)
    failures += check("fetch stages variant_annotation.tsv", path is not None and path.exists())
    body = path.read_text() if path else ""
    failures += check("row carries the answer AND its provenance",
                      "intron_variant" in body and "rest.ensembl.org" in body
                      and "accessed_utc" in body and "Endometrial carcinoma" in body)
    failures += check("lookup failure returns None without raising",
                      VA.fetch(["rs1"], tmp / "va2",
                               http_get=lambda url: (_ for _ in ()).throw(OSError("down"))) is None)
    failures += check("empty record returns None",
                      VA.fetch(["rs1"], tmp / "va3", http_get=lambda url: None) is None)

    # ── shared helper ────────────────────────────────────────────────────────────────
    print("== plan_filenames ==")
    failures += check("finds basenames incl. paths and .gz, deduped",
                      plan_filenames("read /a/b/counts.tsv.gz then counts.tsv.gz and meta.csv")
                      == ["counts.tsv.gz", "meta.csv"])
    failures += check("prose without filenames yields nothing",
                      plan_filenames("compute B-values and adjust p-values") == [])

    print(f"\n{'ALL PASSED' if failures == 0 else f'{failures} FAILURE(S)'}")
    return failures


if __name__ == "__main__":
    raise SystemExit(_run())

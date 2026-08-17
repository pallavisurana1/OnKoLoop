"""Offline contract for the database-API resolver (the second half of Biomni's lake).

Deterministic + no network: pins the routing, the graceful degradation when Biomni is absent,
and the sovereignty guard (never call a query tool without a local model configured). The live
query_cbioportal fetch is validated separately on the DGX (where Biomni is installed).

Run: python -m biomedical_executor.coscientist.test_db_resolver
"""
from __future__ import annotations

import sys

from . import db_resolver as R

_ok = _fail = 0


def check(name, cond):
    global _ok, _fail
    if cond:
        _ok += 1
    else:
        _fail += 1
        print(f"  FAIL: {name}")


def main():
    # ── routing: requirement -> the query tool that serves it ──
    check("TCGA clinical/survival -> cbioportal",
          R.route("TCGA-GBM clinical data (grade, overall survival) from GDC") == "query_cbioportal")
    check("glioblastoma mutation -> cbioportal",
          R.route("tumor mutation counts in glioblastoma") == "query_cbioportal")
    check("gene-disease association -> opentarget",
          R.route("gene-disease association evidence from Open Targets") == "query_opentarget")
    check("clinvar significance -> clinvar",
          R.route("ClinVar clinical significance for BRCA1 variants") == "query_clinvar")
    check("gnomad frequency -> gnomad",
          R.route("gnomAD population allele frequency") == "query_gnomad")
    check("gwas -> gwas_catalog",
          R.route("GWAS catalog trait associations") == "query_gwas_catalog")
    check("an unmatched requirement routes to None (falls through to browse)",
          R.route("cryo-EM structures of the ribosome") is None)
    check("empty requirement -> None", R.route("") is None)

    # ── the tool set is DISCOVERED, not hand-listed (no capability cap) ──
    cat = R.catalog()
    if R.available():
        check("catalog() discovers the full query_* tool set (37 in this Biomni)", len(cat) >= 30)
        check("  …and every entry is a query_ tool with a description",
              all(n.startswith("query_") for n in cat))
        check("cbioportal is discovered", "query_cbioportal" in cat)
    else:
        check("catalog() is empty (and safe) when Biomni is absent", cat == {})

    # ── LLM routing over the discovered catalog (all tools, by their own docstrings) ──
    if R.available():
        picked = {}

        def _llm(prompt):
            picked["prompt"] = prompt
            return "query_pride"        # a tool the keyword table would NOT pick for this text
        got = R.route("mass-spectrometry proteomics identifications for a cohort", llm_fn=_llm)
        check("LLM routing can select any discovered tool", got == "query_pride")
        check("the routing prompt lists the tools with descriptions",
              "query_cbioportal" in picked.get("prompt", ""))
        check("an LLM 'NONE' answer routes to None (falls through to browse)",
              R.route("a wet-lab CRISPR knockout experiment", llm_fn=lambda p: "NONE") is None)
        check("a broken llm_fn falls back to keywords, never raises",
              R.route("TCGA-GBM clinical overall survival",
                      llm_fn=lambda p: (_ for _ in ()).throw(RuntimeError("down")))
              == "query_cbioportal")

    # ── routing robustness (from the live mis-route) ──
    # The live run sent "TCGA GBM RNA-seq isoform-level expression (GDC) using Salmon/Kallisto"
    # to query_synapse, which returned an empty payload and starved the Coder. A TCGA cohort ask
    # is cBioPortal's by construction, so it is a HARD route the model cannot override.
    tcga_req = "TCGA GBM RNA-seq isoform-level expression (GDC) using Salmon/Kallisto"
    check("a TCGA ask hard-routes to cbioportal even with no model",
          R.route(tcga_req) == "query_cbioportal")
    check("  …and the model cannot override the hard route",
          R.route(tcga_req, llm_fn=lambda p: "query_synapse") == "query_cbioportal")
    check("non-TCGA asks are still model-routed (hard routes are narrow)",
          R.route("mass-spectrometry proteomics identifications",
                  llm_fn=lambda p: "query_pride") in ("query_pride", None))

    # ── HYP-42: the model must not use query_synapse as a catch-all ──
    # These are verbatim from the live PanCan run, where all three routed to query_synapse.
    cptac = "CPTAC GBM phospho-proteomics data (phospho-AKT S473) from the CPTAC portal"
    glass = "GLASS cohort RNA-seq and clinical data (age, MGMT methylation, PFS)"
    fastq = "TCGA-GBM RNA-seq (Illumina HiSeq) raw FASTQ files from GDC, to quantify ERBB2 isoforms"
    # The contract is "never the synapse catch-all" — NOT "must be None". A defensible
    # alternative route (e.g. proteomics -> query_pride via the keyword tier) is fine.
    check("a CPTAC ask is NOT routed to synapse even if the model says so",
          R.route(cptac, llm_fn=lambda p: "query_synapse") != "query_synapse")
    check("a GLASS ask is NOT routed to synapse either",
          R.route(glass, llm_fn=lambda p: "query_synapse") != "query_synapse")

    # Task #12: a guard-rejected LLM pick used to be treated as "no route exists" and returned
    # None immediately, even when the keyword tier — tried on every OTHER no-route path — would
    # have found a real, valid tool. `cptac` mentions "GBM", which the keyword tier maps to
    # query_cbioportal; the guard-rejection fallback should now recover it instead of giving up.
    check("guard-rejected pick now falls through to the keyword tier and recovers a real route",
          R.route(cptac, llm_fn=lambda p: "query_synapse") == "query_cbioportal")

    # A dedicated, synthetic proof of the general mechanism (not relying on cptac's incidental
    # keyword overlap): an LLM that ALWAYS answers with the guarded tool, over a requirement
    # whose only keyword match is a different, real tool.
    check("mechanism check: guard rejection falls through, not just for this one real case",
          R.route("GWAS catalog trait associations for this locus",
                  llm_fn=lambda p: "query_synapse") == "query_gwas_catalog")
    check("raw FASTQ is not a database query at all -> None (guard B)",
          R.route(fastq, llm_fn=lambda p: "query_cbioportal") is None)
    check("  …guard B beats even the TCGA hard route (raw files are unfetchable by API)",
          R.route(fastq) is None)
    check("synapse IS allowed when the requirement names Synapse",
          R.route("expression matrix hosted on Synapse (syn12345)",
                  llm_fn=lambda p: "query_synapse") == "query_synapse")
    check("the guards do not block a legitimate non-synapse route",
          R.route("gene-disease associations from Open Targets",
                  llm_fn=lambda p: "query_opentarget") == "query_opentarget")
    check("keyword fallback is validated too (no synapse without a mention)",
          R.route("some consortium dataset", llm_fn=None) != "query_synapse")

    # ── an empty payload is a MISS, not a hit (the 306-byte Synapse case) ──
    check("None payload is empty", R._is_empty_payload(None))
    check("empty list/dict/str are empty",
          R._is_empty_payload([]) and R._is_empty_payload({}) and R._is_empty_payload("  "))
    check("a Biomni 'List with 0 items' wrapper is empty",
          R._is_empty_payload({"_summary": "List with 0 items", "_sample": []}))
    check("a dict whose every value is empty is empty",
          R._is_empty_payload({"records": [], "meta": None}))
    check("a SMALL BUT REAL answer is NOT rejected",
          not R._is_empty_payload({"gene": "KIF3A", "value": 3.2}))
    check("a real list payload is NOT rejected",
          not R._is_empty_payload({"_summary": "List with 9506 items", "_sample": [{"a": 1}]}))

    # ── graceful degradation: no Biomni -> clean None, never raises ──
    if not R.available():
        # a NON-Xena, non-Biomni req: xena_resolve returns None (no match, no network) then the
        # Biomni gate returns None. (A Xena-matchable req would now be served by query_xena even
        # without Biomni — that is the point of the accessor.)
        check("resolve() returns None when Biomni is unavailable (fall through to browse)",
              R.resolve("cryo-EM structures of the ribosome", "/tmp") is None)
    else:
        check("(Biomni present) available() is True", R.available() is True)

    # ── sovereignty guard: no local model configured -> do NOT call a query tool ──
    import os
    prev_backend = os.environ.get("EXECUTOR_LLM_BACKEND")
    prev_model = os.environ.get("EXECUTOR_LLM")
    try:
        os.environ["EXECUTOR_LLM_BACKEND"] = "openrouter"   # a NON-local backend
        os.environ.pop("EXECUTOR_LLM", None)
        R._configured = False
        check("sovereignty guard: non-local backend is NOT auto-configured",
              R._configure_sovereign_llm() is False)
        os.environ["EXECUTOR_LLM_BACKEND"] = "ollama"
        os.environ.pop("EXECUTOR_LLM", None)               # ollama but no model named
        R._configured = False
        check("sovereignty guard: ollama with no model is NOT configured",
              R._configure_sovereign_llm() is False)
    finally:
        R._configured = False
        for k, v in (("EXECUTOR_LLM_BACKEND", prev_backend), ("EXECUTOR_LLM", prev_model)):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # ── query_xena accessor (OUR code — the source Biomni misses) ──────────────────
    import tempfile, os
    print("  -- query_xena --")
    check("transcript/isoform TCGA req -> the Toil isoform matrix",
          (R._pick_xena_dataset("TCGA-GBM isoform-level RNA-seq TPM for ERBB2 transcripts") or {})
          .get("id") == "TcgaTargetGtex_rsem_isoform_tpm.gz")
    check("gene-level TCGA+GTEx expression req -> the Toil gene matrix",
          (R._pick_xena_dataset("TCGA and GTEx gene expression TPM pan-cancer") or {})
          .get("id") == "TcgaTargetGtex_rsem_gene_tpm.gz")
    check("a non-expression req (ClinVar) is NOT force-routed to Xena",
          R._pick_xena_dataset("ClinVar pathogenic variants in BRCA1") is None)
    check("clinical/survival req WITH a TCGA project IS now Xena-served (survival file)",
          (R._pick_xena_dataset("TCGA-GBM clinical survival and grade") or {})
          .get("id") == "TCGA-GBM.survival.tsv.gz")
    check("TRANSCRIPT tcga is NOT hard-routed to cbioportal (it cannot serve it)",
          R._hard_route("TCGA-GBM isoform transcript TPM") is None)
    check("GENE-level tcga still hard-routes to cbioportal",
          R._hard_route("TCGA-GBM mutations and clinical") == "query_cbioportal")

    # xena_resolve end-to-end with a fake HEAD + fake download (offline)
    orig_head, orig_disc = R._head, None
    import biomedical_executor.coscientist.discovery as _D
    orig_dl = _D.download
    R._head = lambda url, timeout=20.0: (True, 4_467_218_883)          # pretend it's live
    _D.download = lambda url, dest, max_bytes=0: (__import__("pathlib").Path(dest)
                    .write_text("transcript\tsampleA\nENST_ERBB2\t5.1\n") or True,
                    "downloaded", 42, "deadbeef")                       # fake staged file
    try:
        td = tempfile.mkdtemp()
        res = R.xena_resolve("TCGA-GBM isoform-level TPM for ERBB2 transcripts", td)
        check("xena_resolve stages the transcript matrix (ok=True, path set)",
              res is not None and res.ok and res.tool == "query_xena" and os.path.exists(res.path))
        none_res = R.xena_resolve("ClinVar variants in TP53", td)
        check("xena_resolve returns None for a non-Xena req (falls through)", none_res is None)
        R._head = lambda url, timeout=20.0: (False, 0)                  # HEAD fails -> fall through
        dead = R.xena_resolve("TCGA-GBM isoform TPM", td)
        check("a dead/moved Xena URL -> None (fall through to browse, no garbage staged)",
              dead is None)
    finally:
        R._head, _D.download = orig_head, orig_dl

    # xena_resolve end-to-end for the NEW PanCanAtlas entries (mutation, pan-cohort survival) —
    # not just the _pick_xena_dataset matching logic above, but the full stage-to-disk path.
    R._head = lambda url, timeout=20.0: (True, 43_599_997)
    _D.download = lambda url, dest, max_bytes=0: (__import__("pathlib").Path(dest)
                    .write_text("Sample\tHugo_Symbol\nTCGA-01\tTP53\n") or True,
                    "downloaded", 42, "deadbeef")
    try:
        td = tempfile.mkdtemp()
        mut_res = R.xena_resolve("pan-cancer somatic mutation calls (MC3 MAF)", td)
        check("xena_resolve stages the NEW mutation entry end-to-end",
              mut_res is not None and mut_res.ok
              and mut_res.path.endswith("mc3.v0.2.8.PUBLIC.xena.gz")
              and os.path.exists(mut_res.path))
        surv_res = R.xena_resolve("pan-cancer overall survival across all TCGA cohorts", td)
        check("xena_resolve stages the NEW pan-cohort survival entry end-to-end",
              surv_res is not None and surv_res.ok
              and surv_res.path.endswith("Survival_SupplementalTable_S1_20171025_xena_sp"))
    finally:
        R._head, _D.download = orig_head, orig_dl

    # clinical / survival — the SURVIVAL half (per-project GDC-hub files)
    print("  -- query_xena clinical/survival --")
    check("clinical req w/ survival cues -> the survival file (carries OS)",
          (R._pick_xena_dataset("TCGA-GBM clinical: grade, overall survival, vital status") or {})
          .get("id") == "TCGA-GBM.survival.tsv.gz")
    check("clinical req w/o survival cue -> the clinical file",
          (R._pick_xena_dataset("TCGA-LGG clinical grade and stage") or {})
          .get("id") == "TCGA-LGG.clinical.tsv.gz")
    check("survival req with NO resolvable TCGA project -> None (can't be a per-project file)",
          R._pick_xena_dataset("overall survival analysis of a cohort") is None)
    check("a transcript-expression req is NOT hijacked by the clinical path",
          (R._pick_xena_dataset("TCGA-GBM isoform transcript TPM") or {})
          .get("granularity") == "transcript")

    # PanCanAtlas manifest extension — mutation / protein / pan-cohort survival
    # (HEAD-verified live 2026-07-28; see the module comment on _XENA_PANCANATLAS)
    print("  -- query_xena PanCanAtlas manifest (mutation/protein/pan-survival) --")
    check("a pan-cancer mutation req -> the MC3 MAF file",
          (R._pick_xena_dataset("pan-cancer somatic mutation calls (MC3 MAF)") or {})
          .get("id") == "mc3.v0.2.8.PUBLIC.xena.gz")
    check("an RPPA/protein req -> the pan-cancer RPPA matrix",
          (R._pick_xena_dataset("pan-cancer RPPA protein expression") or {})
          .get("id") == "TCGA-RPPA-pancan-clean.xena.gz")
    check("mutation is checked BEFORE expression (a 'pan-cancer' mutation req isn't hijacked)",
          (R._pick_xena_dataset("pan-cancer TCGA mutation burden") or {})
          .get("granularity") == "mutation")
    check("a pan-cancer survival req with NO specific project -> the pan-cohort survival table",
          (R._pick_xena_dataset("pan-cancer overall survival across all TCGA cohorts") or {})
          .get("id") == "Survival_SupplementalTable_S1_20171025_xena_sp")
    check("a per-project survival req is UNCHANGED (still the GDC per-project file, not pan-cohort)",
          (R._pick_xena_dataset("TCGA-GBM clinical survival and grade") or {})
          .get("id") == "TCGA-GBM.survival.tsv.gz")
    check("a non-Xena-scope req is still NOT force-routed (mutation cue alone isn't enough)",
          R._pick_xena_dataset("ClinVar pathogenic mutation in BRCA1") is None)

    # Regression (found live 2026-07-28): a clinical/survival req that mentions "mutation" once
    # as a minor covariate must NOT be misrouted to the MC3 mutation file — cue-count, not fixed
    # order, decides. Exact text that misfired in a real run:
    check("clinical/survival wins over an incidental single 'mutation' covariate mention",
          (R._pick_xena_dataset(
              "TCGA-GBM and TCGA-LGG clinical data (overall survival time, vital status, age, "
              "IDH mutation status, histologic grade)") or {})
          .get("id") == "TCGA-GBM.survival.tsv.gz")
    check("...but a request that's actually mostly ABOUT mutation still gets the MC3 file",
          (R._pick_xena_dataset(
              "pan-cancer MC3 somatic mutation calls (MAF) for variant burden analysis") or {})
          .get("granularity") == "mutation")

    # ── query_1000genomes ─────────────────────────────────────────────────────────────
    print("  -- query_1000genomes --")
    check("1000G + chr19 + reference-panel cue -> chromosome '19'",
          R._pick_1000g_target("1000 Genomes Phase 3 EUR reference panel (VCF/PLINK) for chr19") == "19")
    check("1000G mentioned without a chromosome -> None",
          R._pick_1000g_target("1000 Genomes Phase 3 EUR reference panel (VCF/PLINK)") is None)
    check("a chromosome mentioned without 1000G scope -> None (not force-routed)",
          R._pick_1000g_target("GTEx eQTL summary statistics for chr19") is None)
    check("chrX -> None (autosomes only; X uses a different Phase3 naming scheme)",
          R._pick_1000g_target("1000 Genomes reference panel VCF for chrX") is None)

    orig_head2 = R._head
    orig_dl2 = _D.download
    dl_calls = []

    def _fake_dl(url, dest, max_bytes=0):
        dl_calls.append(url)
        from pathlib import Path
        Path(dest).write_text("##fileformat=VCFv4.1\n#CHROM\tPOS\n19\t100\n")
        return True, "downloaded", 55, "cafef00d"

    R._head = lambda url, timeout=20.0: (True, 900_000_000)
    _D.download = _fake_dl
    try:
        td2 = tempfile.mkdtemp()
        res = R.g1k_resolve("1000 Genomes Phase 3 EUR reference panel (VCF/PLINK) for chr19", td2)
        check("g1k_resolve stages the chr19 VCF (ok=True, path set)",
              res is not None and res.ok and res.tool == "query_1000genomes"
              and os.path.exists(res.path) and "chr19" in res.path)
        check("g1k_resolve co-stages the population panel alongside the VCF",
              any("integrated_call_samples" in u for u in dl_calls))
        check("g1k_resolve returns None for a non-1000G req (falls through)",
              R.g1k_resolve("ClinVar variants in TP53", td2) is None)
        R._head = lambda url, timeout=20.0: (False, 0)
        dead2 = R.g1k_resolve("1000 Genomes reference panel for chr19", td2)
        check("a dead/moved 1000G URL -> None (falls through, no garbage staged)", dead2 is None)
    finally:
        R._head, _D.download = orig_head2, orig_dl2

    # ── query_fantom5 (Task #20) ────────────────────────────────────────────────────────
    print("  -- query_fantom5 --")
    from pathlib import Path
    orig_head3 = R._head
    orig_dl3 = _D.download
    R._head = lambda url, timeout=20.0: (True, 300_000_000)
    _D.download = lambda url, dest, max_bytes=0: (Path(dest)
                                                   .write_text("chr1\t100\t200\tp1\n") or True,
                                                   "downloaded", 40, "f00dcage")
    try:
        td3 = tempfile.mkdtemp()
        res = R.fantom5_resolve(
            "FANTOM5 human robust CAGE peaks (hg38) with per-tissue promoter activity", td3)
        check("fantom5_resolve stages the CAGE peaks file (ok=True, path set)",
              res is not None and res.ok and res.tool == "query_fantom5"
              and os.path.exists(res.path))
        check("fantom5_resolve returns None for a non-FANTOM5 req (falls through)",
              R.fantom5_resolve("ClinVar variants in TP53", td3) is None)
        R._head = lambda url, timeout=20.0: (False, 0)
        check("a dead/moved FANTOM5 URL -> None (falls through, no garbage staged)",
              R.fantom5_resolve("FANTOM5 CAGE peak atlas", td3) is None)
    finally:
        R._head, _D.download = orig_head3, orig_dl3

    # ── query_hocomoco (Task #21) ───────────────────────────────────────────────────────
    print("  -- query_hocomoco --")
    orig_head4 = R._head
    orig_dl4 = _D.download
    R._head = lambda url, timeout=20.0: (True, 840_744)
    _D.download = lambda url, dest, max_bytes=0: (Path(dest)
                                                   .write_text(">SP5_HUMAN.H11MO.0.A\n1 2 3 4\n")
                                                   or True, "downloaded", 30, "cafe0011")
    try:
        td4 = tempfile.mkdtemp()
        res = R.hocomoco_resolve(
            "HOCOMOCO v11 motif PWMs for SP5, ZNF460, and representative C2H2 zinc-fingers", td4)
        check("hocomoco_resolve stages the PWM bundle (ok=True, path set)",
              res is not None and res.ok and res.tool == "query_hocomoco"
              and os.path.exists(res.path))
        check("hocomoco_resolve returns None for a non-HOCOMOCO req (falls through)",
              R.hocomoco_resolve("JASPAR 2024 CORE PFM for MYC", td4) is None)
        R._head = lambda url, timeout=20.0: (False, 0)
        check("a dead/moved HOCOMOCO URL -> None (falls through, no garbage staged)",
              R.hocomoco_resolve("HOCOMOCO PWMs", td4) is None)
    finally:
        R._head, _D.download = orig_head4, orig_dl4

    # ── ENCODE metadata-to-download chaining ────────────────────────────────────────────
    print("  -- ENCODE metadata->download chaining --")
    # a File-search endpoint: verbose re-query returns real objects (unlike the summarized
    # natural-language-mode result), _encode_pick_file must choose the best PEAK call.
    orig_getjson = R._encode_get_json
    orig_dl3 = _D.download
    encode_dl_calls = []

    json_calls = []

    def _fake_encode_json(url, timeout=20.0):
        json_calls.append(url)
        if "type=File" in url:
            return {"@graph": [
                {"accession": "ENCFF001", "status": "released", "file_format": "bigWig",
                 "output_type": "fold change over control", "href": "/files/ENCFF001/@@download/x.bw"},
                {"accession": "ENCFF002", "status": "released", "file_format": "bed",
                 "output_type": "conservative IDR thresholded peaks",
                 "href": "/files/ENCFF002/@@download/ENCFF002.bed.gz"},
                {"accession": "ENCFF003", "status": "released", "file_format": "bed",
                 "output_type": "IDR thresholded peaks",
                 "href": "/files/ENCFF003/@@download/ENCFF003.bed.gz"},
            ]}
        if "type=Experiment" in url:
            return {"@graph": [{"accession": "ENCSR999XYZ"}]}
        return None

    def _fake_encode_dl(url, dest, max_bytes=0):
        encode_dl_calls.append(url)
        from pathlib import Path
        Path(dest).write_text("chr1\t100\t200\tpeak1\t500\n")
        return True, "downloaded", 30, "0ff1ce00"

    R._encode_get_json = _fake_encode_json
    _D.download = _fake_encode_dl
    try:
        td3 = tempfile.mkdtemp()
        biomni_result = {"query_info": {"endpoint": ("https://www.encodeproject.org/search/"
                          "?type=File&dataset.target.label=ESR1&file_format=bed&format=json")}}
        er = R.encode_resolve("ESR1 ChIP-seq peaks in MCF-7", biomni_result, td3)
        check("encode_resolve stages a real peak file (ok=True)",
              er is not None and er.ok and er.tool == "query_encode" and os.path.exists(er.path))
        check("_encode_pick_file prefers 'IDR thresholded peaks' over 'conservative IDR' "
              "over a non-peak bigWig",
              "ENCFF003" in (er.detail if er else ""))
        # an Experiment-search endpoint needs the extra hop (get accession -> list its files)
        biomni_result2 = {"query_info": {"endpoint": ("https://www.encodeproject.org/search/"
                          "?type=Experiment&target.label=ESR1&format=json")}}
        er2 = R.encode_resolve("ESR1 ChIP-seq experiments in MCF-7", biomni_result2, td3)
        check("encode_resolve follows an Experiment-search endpoint via the extra File hop",
              er2 is not None and er2.ok)
        check("  ...by re-querying THAT SPECIFIC experiment's files (accession threaded through)",
              any("dataset=/experiments/ENCSR999XYZ/" in u for u in json_calls))
        # a non-File/Experiment endpoint (or no endpoint at all) can't be chained -> None
        check("an unrecognized endpoint shape -> None (falls through to raw metadata staging)",
              R.encode_resolve("x", {"query_info": {"endpoint": ""}}, td3) is None)
        check("no biomni_result at all -> None", R.encode_resolve("x", {}, td3) is None)
    finally:
        R._encode_get_json, _D.download = orig_getjson, orig_dl3

    check("_encode_pick_file returns None when nothing qualifies as a released peak call",
          R._encode_pick_file([{"accession": "A", "status": "released", "file_format": "bigWig",
                                "output_type": "signal", "href": "/x"}]) is None)
    check("_encode_pick_file ignores an unreleased (e.g. 'in progress') file even if it's a peak call",
          R._encode_pick_file([{"accession": "A", "status": "in progress", "file_format": "bed",
                                "output_type": "IDR thresholded peaks", "href": "/x"}]) is None)

    # ── isoform_junction_resolve — named exon-skipping isoform -> real per-sample junction reads ──
    # Fixes the actual blocker found in the pancan-literature-kg ablation: a named isoform (e.g.
    # "ERBB2Δ16") has no path to a transcript ID whose TPM was ever computed, because the modern
    # Ensembl transcript for it postdates the reference annotation the staged expression matrix
    # was quantified against. Annotation-agnostic fix: query real per-sample splice-junction reads
    # (Snaptron) directly, which doesn't require a transcript model to have existed at all. All
    # network calls mocked through the `_http_get` seam — no live network in this suite (the real
    # live behaviour, incl. the actual ERBB2Δ16/ENST00000863102 discovery, was verified separately
    # against the real Ensembl + Snaptron APIs on 2026-07-29; see the module comment).
    print("  -- isoform_junction_resolve --")

    check("parses an explicit delta-number naming ('ERBB2Δ16')",
          R._parse_isoform_skip("ERBB2Δ16 isoform-level expression in GBM") == ("ERBB2", 16))
    check("parses 'delta 16' / 'd16' spelled out",
          R._parse_isoform_skip("ERBB2 delta 16 splice isoform") == ("ERBB2", 16))
    check("parses explicit 'exon 16' wording",
          R._parse_isoform_skip("ERBB2 exon 16 skipping isoform") == ("ERBB2", 16))
    check("parses the cited domain-loss alias ('ERBB2-ΔECD') via the small alias table",
          R._parse_isoform_skip(
              "isoform lacking the extracellular domain (ERBB2-ΔECD)") == ("ERBB2", 16))
    check("an unrelated requirement -> None (no gene+exon-skip signal)",
          R._parse_isoform_skip("KRAS G12D mutation burden across PanCan cohorts") is None)
    check("a gene alone with no exon-skip signal -> None",
          R._parse_isoform_skip("ERBB2 gene-level expression in GBM") is None)

    # + strand synthetic gene: 5 exons, transcription order == genomic order
    plus_gene = {"chrom": "1", "strand": 1, "transcript_id": "ENST_FAKE_PLUS", "exons": [
        {"id": "E1", "start": 100, "end": 150}, {"id": "E2", "start": 200, "end": 250},
        {"id": "E3", "start": 300, "end": 350}, {"id": "E4", "start": 400, "end": 450},
        {"id": "E5", "start": 500, "end": 550},
    ]}
    j = R._junction_for_exon_skip(plus_gene, 3)
    check("+ strand: skip junction spans exon2's end to exon4's start",
          j is not None and j["skip"] == (251, 399))
    check("+ strand: wt_upstream is exon2->exon3, wt_downstream is exon3->exon4",
          j["wt_upstream"] == (251, 299) and j["wt_downstream"] == (351, 399))
    check("exon 1 (no upstream flank) -> None", R._junction_for_exon_skip(plus_gene, 1) is None)
    check("last exon (no downstream flank) -> None",
          R._junction_for_exon_skip(plus_gene, 5) is None)

    # - strand synthetic gene: exon 1 is at the HIGHEST genomic coordinate (already sorted that
    # way by _ensembl_canonical_exons's reverse-sort — this fixture mimics that pre-sorted order)
    minus_gene = {"chrom": "1", "strand": -1, "transcript_id": "ENST_FAKE_MINUS", "exons": [
        {"id": "E1", "start": 500, "end": 550}, {"id": "E2", "start": 400, "end": 450},
        {"id": "E3", "start": 300, "end": 350}, {"id": "E4", "start": 200, "end": 250},
        {"id": "E5", "start": 100, "end": 150},
    ]}
    jm = R._junction_for_exon_skip(minus_gene, 3)
    check("- strand: skip junction still expressed as a valid (low, high) genomic range",
          jm is not None and jm["skip"][0] < jm["skip"][1])
    check("- strand: skip junction is exon4's end to exon2's start (genomic coordinates)",
          jm["skip"] == (251, 399))

    fake_rows = [
        {"start": "251", "end": "399", "strand": "+", "samples": ",1:2,2:5"},
        {"start": "251", "end": "299", "strand": "+", "samples": ",1:10,3:7"},
        {"start": "9999", "end": "9999", "strand": "-", "samples": ",4:1"},
    ]
    check("_snaptron_find_junction matches within tolerance on the right strand",
          R._snaptron_find_junction(fake_rows, 253, 397, 1) is fake_rows[0])
    check("_snaptron_find_junction returns None when strand doesn't match",
          R._snaptron_find_junction(fake_rows, 9999, 9999, 1) is None)
    check("_snaptron_sample_counts parses the packed ',id:count,id:count' field",
          R._snaptron_sample_counts(fake_rows[0]) == {"1": 2, "2": 5})

    class _FakeResp:
        def __init__(self, status_code=200, text="", json_obj=None):
            self.status_code, self.text = status_code, text
            self._json = json_obj
        def json(self):
            return self._json

    ensembl_payload = {"Transcript": [{
        "is_canonical": 1, "id": "ENST_FAKE",
        "Exon": [
            {"id": "E1", "start": 100, "end": 150, "strand": 1, "seq_region_name": "17"},
            {"id": "E2", "start": 200, "end": 250, "strand": 1, "seq_region_name": "17"},
            {"id": "E3", "start": 300, "end": 350, "strand": 1, "seq_region_name": "17"},
            {"id": "E4", "start": 400, "end": 450, "strand": 1, "seq_region_name": "17"},
        ],
    }]}
    snaptron_tsv = (
        "start\tend\tstrand\tsamples\n"
        "251\t399\t+\t,1:6,2:9\n"      # the skip junction (exon2->exon4, skips exon3)
        "251\t299\t+\t,1:20,3:4\n"     # wt exon2->exon3
        "351\t399\t+\t,1:22,3:5\n"     # wt exon3->exon4
    )
    samples_tsv = {
        "tcga": ("rail_id\tgdc_cases.project.project_id\tgdc_cases.samples.sample_type\n"
                 "1\tTCGA-GBM\tPrimary Tumor\n2\tTCGA-LGG\tPrimary Tumor\n3\tTCGA-BRCA\tPrimary Tumor\n"),
        "gtex": ("rail_id\tSMTS\tSMTSD\n1\tBrain\tBrain - Cortex\n2\tBrain\tBrain - Cortex\n"
                 "3\tLung\tLung\n"),
    }

    def _fake_http_get(url, timeout=20.0):
        if "rest.ensembl.org" in url:
            return _FakeResp(200, json_obj=ensembl_payload)
        if "/snaptron?" in url:
            return _FakeResp(200, text=snaptron_tsv)
        if "samples.tsv" in url:
            inst = "tcga" if "/tcga/" in url else "gtex"
            return _FakeResp(200, text=samples_tsv[inst])
        return _FakeResp(404)

    orig_http_get = R._http_get
    R._http_get = _fake_http_get
    R._ensembl_exon_cache.clear()
    R._sample_metadata_cache.clear()
    try:
        td_iso = tempfile.mkdtemp()
        res = R.isoform_junction_resolve("FAKE gene FAKEΔ3 isoform-level expression", td_iso)
        check("isoform_junction_resolve returns ok=True on a mocked full round-trip",
              res is not None and res.ok)
        check("...combines both instances into ONE file (a single DbResult.path can't drop one)",
              "tcga=" in res.detail and "gtex=" in res.detail)
        combined_out = (Path(td_iso) / "FAKE_exon3_skip_junction_reads.tsv").read_text()
        check("that ONE file is exactly what DbResult.path points at",
              res.path == str(Path(td_iso) / "FAKE_exon3_skip_junction_reads.tsv"))
        check("staged file carries the real cohort label for rail_id 1 (TCGA-GBM)",
              "TCGA-GBM" in combined_out)
        check("...and both a tcga row and a gtex row are present (nothing dropped)",
              "tcga\t1\tTCGA-GBM" in combined_out and "gtex\t1\tBrain" in combined_out)
        check("...and the skip-junction/wt-junction read counts from the mocked Snaptron rows",
              "6\t20\t22" in combined_out.replace(" ", ""))
        check("a non-isoform-skip requirement never calls the network at all (returns None)",
              R.isoform_junction_resolve("TCGA-GBM gene-level expression", td_iso) is None)
        # Regression (found live 2026-07-29): two different real Requirements-agent runs
        # (gpt-4.1-mini AND Kimi K3) both phrased the resource-requirement ITEM text generically
        # ("transcript/isoform-level expression data") even though the hypothesis's OWN
        # statement/testable_claim explicitly named "ERBB2-ΔECD"/"ERBB2Δ16" — so the accessor
        # never fired in either live run. `context` fixes this by letting the caller pass the
        # fuller hypothesis text alongside the item text.
        generic_item = "TCGA-GBM and TCGA-LGG isoform-level RNA-seq expression data with clinical survival metadata from GDC"
        hyp_context = ("A glioma-specific isoform of ERBB2 lacking the extracellular domain "
                       "(ERBB2-ΔECD) drives mesenchymal transition. ERBB2-ΔECD isoform-level "
                       "expression is elevated specifically in glioma tumors.")
        check("a generic item alone (no Δ/exon signal) does not trigger the accessor",
              R.isoform_junction_resolve(generic_item, td_iso) is None)
        check("...but the SAME item + the hypothesis's own context now does",
              R.isoform_junction_resolve(generic_item, td_iso, context=hyp_context) is not None)
    finally:
        R._http_get = orig_http_get
        R._ensembl_exon_cache.clear()
        R._sample_metadata_cache.clear()

    # resolve() waterfall: isoform-skip wording is tried BEFORE the generic Xena transcript
    # matrix, so an isoform-skip requirement gets the more specific accessor first.
    R._http_get = _fake_http_get
    orig_head5, orig_dl5 = R._head, _D.download
    R._head = lambda url, timeout=20.0: (False, 0)   # xena_resolve must not be what answers this
    R._ensembl_exon_cache.clear()
    R._sample_metadata_cache.clear()
    try:
        td_iso2 = tempfile.mkdtemp()
        res2 = R.resolve("FAKE gene FAKEΔ3 isoform-level expression", td_iso2)
        check("resolve() reaches isoform_junction_resolve before falling to a dead xena_resolve",
              res2 is not None and res2.ok and res2.tool == "query_isoform_junction")
    finally:
        R._http_get, R._head, _D.download = orig_http_get, orig_head5, orig_dl5
        R._ensembl_exon_cache.clear()
        R._sample_metadata_cache.clear()

    total = _ok + _fail
    print(f"db_resolver tests: {_ok}/{total} passed" + ("" if not _fail else f"  — {_fail} FAILURE(S)"))
    return 1 if _fail else 0


if __name__ == "__main__":
    sys.exit(main())

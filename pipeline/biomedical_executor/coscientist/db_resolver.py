"""Database-API resolver — the SECOND half of Biomni's data lake (the API/tool group).

Biomni's data lake has two parts: the pre-parsed FILES (integrated as `lake.LakeCache`) and a
group of vetted **database query tools** (`biomni.tool.database`: `query_cbioportal`, `query_ucsc`,
`query_opentarget`, `query_clinvar`, `query_gnomad`, `query_geo`, `query_ensembl`, …). Each knows
its API's base URL + schema, so it fetches from a source by an informed query rather than the blind
URL-guessing our browse agent falls back to. Wiring them in dissolves the measured bottleneck: a
"TCGA-GBM expression / clinical / survival" request routes to `query_cbioportal` instead of failing
after N blind GDC browse steps.

**Reuse, not vendor** (soft dependency): `import biomni.tool.database`. If Biomni is not installed
the resolver is a clean no-op and the Provider falls through to browsing.

**Sovereign.** The query tools' natural-language mode uses Biomni's own LLM (`_query_llm_for_api` ->
`biomni.config.default_config`), which DEFAULTS TO CLAUDE. We repoint it at the run's local Ollama
model before any call, so URL-generation stays inside the trust boundary. The HTTP fetch itself is a
public-API GET — Provider-only (the sole networked agent), routed through `http_cache` tiering; it is
never exposed to a reasoning agent or the sandbox.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


def available() -> bool:
    """True when Biomni's database tools can be imported."""
    try:
        import biomni.tool.database  # noqa: F401
        return True
    except Exception:
        return False


# ── query_xena — OUR accessor for UCSC Xena (the source Biomni's tools miss) ───────────
# Biomni's DB tools cover ~37 sources but NOT Xena expression: `query_cbioportal` is gene-level
# only (it returned a 679-byte stub for isoform requests) and `query_ucsc` is the Genome Browser,
# not Xena. Xena is the open home of TRANSCRIPT/ISOFORM-level TCGA/GTEx TPM — exactly the data that
# hit the "n=0 ceiling". This is ONE accessor for the whole Xena source (not a per-dataset URL in a
# prompt — the anti-pattern we avoid): it matches by DATA TYPE, resolves the canonical dataset, and
# HEAD-VERIFIES the URL is live before committing (a reality check, so a moved path fails to browse
# rather than staging garbage). All Xena datasets share one download shape: `<hub-bucket>/download/
# <dataset_id>`; the accessor's knowledge is the small set of canonical cohort matrices + the hubs.
_XENA_TOIL = "https://toil-xena-hub.s3.us-east-1.amazonaws.com/download"   # pan-cohort recompute
_XENA_GDC = "https://gdc-hub.s3.us-east-1.amazonaws.com/download"          # per-TCGA-project (GDC)
# PanCanAtlas hub (Liu et al. 2018 Cell) — a DIFFERENT S3 bucket from the Toil recompute hub
# above (redirects to tcga-pancan-atlas-hub.s3.dualstack.us-east-1.amazonaws.com). Carries the
# non-expression PanCanAtlas modalities: mutation, protein, and a pan-cohort clinical/survival
# table. Every id below is a real, live, HEAD-verified filename (2026-07-28) — GISTIC2 copy-
# number was searched for (several plausible filenames tried) and NOT found under this hub; left
# out rather than guessed. A real fix needs the xenaPython client's dataset listing API, not more
# URL guessing — this is an honest gap, not an oversight.
_XENA_PANCANATLAS = "https://pancanatlas.xenahubs.net/download"

# Canonical Xena expression matrices, chosen by (granularity, scope). Verified live 2026-07-24.
_XENA_DATASETS: list[dict] = [
    {"id": "TcgaTargetGtex_rsem_isoform_tpm.gz", "hub": _XENA_TOIL, "granularity": "transcript",
     "scope": "pan", "desc": "TCGA+TARGET+GTEx transcript-level RSEM TPM (Toil recompute)"},
    {"id": "TcgaTargetGtex_rsem_gene_tpm.gz", "hub": _XENA_TOIL, "granularity": "gene",
     "scope": "pan", "desc": "TCGA+TARGET+GTEx gene-level RSEM TPM (Toil recompute)"},
    # PanCanAtlas modalities beyond expression. Verified live 2026-07-28 (HEAD, following the
    # hub's redirect). Each covers ALL cohorts in one file (scope: "pan"), same as the two above.
    {"id": "mc3.v0.2.8.PUBLIC.xena.gz", "hub": _XENA_PANCANATLAS, "granularity": "mutation",
     "scope": "pan", "desc": "MC3 pan-cancer somatic mutation calls (MAF, PanCanAtlas)"},
    {"id": "TCGA-RPPA-pancan-clean.xena.gz", "hub": _XENA_PANCANATLAS, "granularity": "protein",
     "scope": "pan", "desc": "Pan-cancer RPPA protein expression matrix (PanCanAtlas)"},
    {"id": "Survival_SupplementalTable_S1_20171025_xena_sp", "hub": _XENA_PANCANATLAS,
     "granularity": "survival", "scope": "pan",
     "desc": "Pan-cancer combined clinical/survival table, all cohorts (PanCanAtlas, Liu et al. 2018)"},
]

_TRANSCRIPT_CUES = ("transcript", "isoform", "iso-", "splice", "rsem isoform", "star_transcript")
_XENA_SCOPE_CUES = ("tcga", "gtex", "target", "pan-cancer", "pancancer", "pan cancer", "xena", "toil")
_EXPR_CUES = ("expression", "tpm", "fpkm", "rna-seq", "rna seq", "rnaseq", "transcriptome")
_MUTATION_CUES = ("mutation", "somatic mutation", "maf", "mc3", "variant call", "variant calls")
_PROTEIN_CUES = ("rppa", "protein expression", "reverse phase protein array", "proteomic",
                 "proteomics")
# Clinical / survival cues. The GDC hub serves these per-TCGA-project as small files:
#   <gdc-hub>/download/TCGA-<PROJ>.survival.tsv.gz   (OS, OS.time, vital status)
#   <gdc-hub>/download/TCGA-<PROJ>.clinical.tsv.gz   (grade, stage, demographics)
# so no ceiling issue. This is the SURVIVAL half of a claim (query_xena's expression files can't
# carry it) — the piece that left the isoform run's log-rank p-value "unknown".
_SURVIVAL_CUES = ("survival", "overall survival", "vital status", "os.time", " os ", "prognos",
                  "outcome", "kaplan", "log-rank", "logrank")
_CLINICAL_CUES = ("clinical", "grade", "histologic", "stage", "phenotype", "purity")
import re as _re
# No trailing `\b`: `_` is a word character, so `TCGA_BRCA_counts.tsv` would never match.
# {2,7} not {2,5}: the longest code in _GDC_PROJECTS is "gbmlgg" (6 chars).
_TCGA_PROJ_RE = _re.compile(r"tcga[-_. ]?([a-z]{2,7})(?![a-z0-9])", _re.IGNORECASE)


def _head(url: str, timeout: float = 20.0) -> tuple[bool, int]:
    """HEAD a URL — the live reality check. Returns (ok, content_length). Never raises."""
    try:
        import requests
        r = requests.head(url, timeout=timeout, allow_redirects=True,
                          headers={"User-Agent": "sovereign-biomedical-executor/0.1"})
        if r.status_code < 400:
            return True, int(r.headers.get("Content-Length", 0) or 0)
    except Exception:
        pass
    return False, 0


def _http_get(url: str, timeout: float = 20.0) -> Optional[Any]:
    """GET a URL — the one seam every isoform_junction_resolve helper reads through, so tests can
    monkeypatch this instead of the network. Returns a `requests.Response`-like object (needs only
    `.status_code`, `.text`, `.json()`) or None on any failure. Never raises."""
    try:
        import requests
        return requests.get(url, timeout=timeout, allow_redirects=True,
                            headers={"User-Agent": "sovereign-biomedical-executor/0.1"})
    except Exception:
        return None


_GDC_PROJECTS = ("gbm", "lgg", "gbmlgg", "brca", "luad", "lusc", "coad", "read", "prad", "skcm",
                 "ov", "ucec", "kirc", "kirp", "hnsc", "thca", "stad", "blca", "cesc", "lihc",
                 "paad", "pcpg", "sarc", "tgct", "acc", "chol", "dlbc", "esca", "kich", "laml",
                 "meso", "uvm", "ucs", "thym")


def _pick_xena_dataset(requirement: str) -> Optional[dict]:
    """Match a requirement to a Xena dataset by DATA TYPE — mutation / protein (pan-cohort
    PanCanAtlas matrices), clinical/survival (per-TCGA-project GDC-hub files, or the pan-cohort
    PanCanAtlas survival table when no specific project is named), or expression (pan-cohort Toil
    matrices) — or None (fall through). Requires a Xena-scope signal so unrelated requests are
    not force-routed here."""
    hay = (requirement or "").lower()
    if not any(c in hay for c in _XENA_SCOPE_CUES):
        return None
    # mutation / protein / survival+clinical — pan-cohort PanCanAtlas matrices (or per-project
    # clinical/survival), checked before expression so e.g. a "pan-cancer mutation" requirement
    # isn't swallowed by the expression branch below. Which one wins is decided by CUE COUNT, not
    # fixed order: a request that mentions "mutation" once as a minor covariate (e.g. "IDH
    # mutation status") inside an otherwise clearly clinical/survival ask must not outrank the
    # several explicit survival/clinical cues around it. Found live 2026-07-28: "TCGA-GBM/LGG
    # clinical data (overall survival time, vital status, age, IDH mutation status, histologic
    # grade)" was misrouted to the MC3 mutation file under fixed mutation-first priority.
    n_mutation = sum(1 for c in _MUTATION_CUES if c in hay)
    n_protein = sum(1 for c in _PROTEIN_CUES if c in hay)
    is_survival = any(c in hay for c in _SURVIVAL_CUES)
    is_clinical = any(c in hay for c in _CLINICAL_CUES)
    n_survival_clinical = sum(1 for c in _SURVIVAL_CUES if c in hay) + \
        sum(1 for c in _CLINICAL_CUES if c in hay)
    strongest = max(n_mutation, n_protein, n_survival_clinical)
    if strongest > 0 and n_mutation == strongest:
        return next((d for d in _XENA_DATASETS if d["granularity"] == "mutation"), None)
    if strongest > 0 and n_protein == strongest:
        return next((d for d in _XENA_DATASETS if d["granularity"] == "protein"), None)
    # clinical / survival — per-project GDC-hub files (small) when a TCGA project is named.
    if (is_survival or is_clinical) and not any(c in hay for c in _TRANSCRIPT_CUES):
        m = _TCGA_PROJ_RE.search(hay)
        proj = (m.group(1).upper() if m and m.group(1).lower() in _GDC_PROJECTS else "")
        if proj:
            kind = "survival" if is_survival else "clinical"   # survival wins (it carries OS)
            return {"id": f"TCGA-{proj}.{kind}.tsv.gz", "hub": _XENA_GDC, "granularity": kind,
                    "scope": proj, "desc": f"TCGA-{proj} {kind} table (GDC hub)"}
        # No specific project named. A pan-cohort SURVIVAL table is real and HEAD-verified (unlike
        # the per-project template above, which is never itself HEAD-checked) — use it. Clinical
        # alone (no survival signal, no project) has no pan-cohort equivalent in this manifest.
        if is_survival:
            return next((d for d in _XENA_DATASETS if d["granularity"] == "survival"), None)
        return None
    # expression — pan-cohort Toil matrices (needs an expression cue)
    if not any(c in hay for c in _EXPR_CUES):
        return None
    want_transcript = any(c in hay for c in _TRANSCRIPT_CUES)
    for d in _XENA_DATASETS:
        if d["granularity"] == ("transcript" if want_transcript else "gene"):
            return d
    return None


def xena_resolve(requirement: str, dest_dir: str | Path, *, log=None,
                 max_bytes: Optional[int] = None) -> Optional["DbResult"]:
    """Resolve a pan-cancer requirement (expression, mutation, protein, or clinical/survival) to
    a Xena matrix, verify it is live (HEAD), download it (via `discovery.download`, 10 GB
    ceiling), and stage it. Returns a DbResult on a genuine attempt, or None when the requirement
    is not Xena-servable / no live match (so the caller falls through). OUR code — works with or
    without Biomni. Never raises."""
    _log = log or (lambda m: None)
    ds = _pick_xena_dataset(requirement)
    if ds is None:
        return None
    url = f"{ds['hub']}/{ds['id']}"
    ok, size = _head(url)
    if not ok:
        _log(f"  [DB-RESOLVER/xena] {ds['id']} not live (HEAD failed) — falling through")
        return None
    _log(f"  [DB-RESOLVER/xena] matched {ds['granularity']}-level -> {ds['id']} "
         f"({size:,} bytes); downloading")
    try:
        from . import discovery as D
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        cap = max(max_bytes or D.MAX_BYTES_DEFAULT, D._MIN_DOWNLOAD_CEILING)
        dest = dest_dir / ds["id"]
        dok, detail, nbytes, digest = D.download(url, dest, max_bytes=cap)
    except Exception as e:
        return DbResult("query_xena", requirement, ok=False, detail=f"{type(e).__name__}: {e}")
    if not dok:
        _log(f"  [DB-RESOLVER/xena] download failed: {detail[:80]} — falling through")
        return DbResult("query_xena", requirement, ok=False, detail=f"xena download failed: {detail[:120]}")
    _log(f"  [DB-RESOLVER/xena] staged {dest.name} ({nbytes:,} bytes, sha256 {digest[:12]}…)")
    return DbResult("query_xena", requirement, ok=True, path=str(dest), n_bytes=nbytes,
                    detail=f"UCSC Xena — {ds['desc']} (transcript/gene-level TPM by reference)")


# ── query_gdc — OUR accessor for the GDC Data Portal's clinical + biospecimen API ──────
# Why this exists alongside xena_resolve, which already serves TCGA-<PROJ>.clinical.tsv.gz:
# the Xena GDC hub is a periodic MIRROR keyed by case, and the file it serves does not carry
# the SAMPLE-level rows. A differential-expression question ("primary tumour vs solid tissue
# normal") is answered at the sample barcode, not the case: one case contributes both a -01A
# tumour aliquot and a -11A normal aliquot, and a case-level table cannot distinguish them.
# The GDC `cases` endpoint with `samples.sample_type` requested is the authoritative source
# for that mapping, so the agent can DERIVE the group split instead of being told it.
#
# Barcode positions 14-15 also encode sample type (01 = primary tumour, 11 = solid tissue
# normal), and `tcga_sample_type` in tools/ decodes them. That is a fallback, not a
# replacement: the code table is a convention, the GDC response is the record. When both are
# available the resolver reports disagreements rather than silently preferring one.
_GDC_API = "https://api.gdc.cancer.gov"
_GDC_SCOPE_CUES = ("gdc", "data portal", "genomic data commons", "tcga")
_GDC_TYPE_CUES = ("clinical", "phenotype", "biospecimen", "sample type", "sample-type",
                  "vital status", "survival", "tumour vs normal", "tumor vs normal",
                  "primary tumor", "primary tumour", "solid tissue normal", "adjacent normal",
                  "metadata", "covariate", "stage", "smoking")
# Case-level demographics/diagnosis PLUS the sample rows. `fields` is flat and dotted; GDC
# returns the nested objects and we flatten them ourselves so the column order is ours.
_GDC_FIELDS = ",".join((
    "submitter_id",
    "project.project_id",
    # `demographic.gender` was retired; GDC now publishes `demographic.sex_at_birth`.
    # `samples.sample_type_id` no longer exists at all — `samples.sample_type` is the only
    # sample-type field, and it is the one the group split uses. `exposures.years_smoked`
    # became `exposures.pack_years_smoked`. Confirmed against /cases/_mapping (1,118 fields)
    # on 2026-08-11; _gdc_select_fields drops anything that disappears next.
    "demographic.sex_at_birth",
    "demographic.race",
    "demographic.vital_status",
    "demographic.age_at_index",
    "demographic.days_to_death",
    "diagnoses.ajcc_pathologic_stage",
    "diagnoses.days_to_last_follow_up",
    "diagnoses.primary_diagnosis",
    "diagnoses.tissue_or_organ_of_origin",
    "exposures.cigarettes_per_day",
    "exposures.pack_years_smoked",
    "exposures.tobacco_smoking_status",
    "samples.submitter_id",
    "samples.sample_type",
    "samples.tissue_type",
))
_GDC_COLUMNS = ("sample_barcode", "case_barcode", "project_id", "sample_type",
                "tissue_type", "sex_at_birth", "race", "vital_status",
                "age_at_index", "days_to_death", "days_to_last_follow_up",
                "ajcc_pathologic_stage", "primary_diagnosis", "tissue_or_organ_of_origin",
                "cigarettes_per_day", "pack_years_smoked", "tobacco_smoking_status")


# GDC renames fields between releases. A hardcoded `fields=` list is a guess with a shelf
# life: on 2026-08-11 it rejected `demographic.gender`, `samples.sample_type_id` and
# `exposures.years_smoked`, and because GDC answers a bad field list with HTTP 200 plus a
# `warnings` block, the only reason that surfaced at all is that `_gdc_fetch_cases` treats
# warnings as fatal. Rather than chase renames, ask the server which fields exist and send
# only those. The two fields the group split actually depends on are checked explicitly.
_GDC_REQUIRED_FIELDS = ("samples.submitter_id", "samples.sample_type")
_GDC_MAPPING_CACHE: dict[str, set[str]] = {}


def _gdc_valid_fields(log=None) -> set[str]:
    """Field names `/cases` will accept, from GDC's own `_mapping` endpoint. Cached.

    Returns an empty set when the endpoint is unreachable or unparseable — the caller then
    sends the full wish-list and lets GDC judge it, which is the old behaviour and no worse.
    """
    if "cases" in _GDC_MAPPING_CACHE:
        return _GDC_MAPPING_CACHE["cases"]
    fields: set[str] = set()
    resp = _http_get(f"{_GDC_API}/cases/_mapping", timeout=60.0)
    if resp is not None and getattr(resp, "status_code", 0) < 400:
        try:
            body = resp.json() or {}
            raw = list(body.get("fields") or []) + list((body.get("_mapping") or {}).keys())
            # `_mapping` keys arrive prefixed ("cases.demographic.gender"); `fields` does not.
            fields = {f[6:] if f.startswith("cases.") else f for f in raw if isinstance(f, str)}
        except Exception:
            fields = set()
    (log or (lambda m: None))(
        f"  [DB-RESOLVER/gdc] /cases/_mapping published {len(fields)} field name(s)"
        if fields else "  [DB-RESOLVER/gdc] /cases/_mapping unavailable — sending full field list")
    _GDC_MAPPING_CACHE["cases"] = fields
    return fields


def _gdc_select_fields(log=None) -> tuple[str, list[str], str]:
    """(fields_param, dropped, fatal_error). Keeps only field names GDC recognises."""
    wanted = _GDC_FIELDS.split(",")
    valid = _gdc_valid_fields(log=log)
    if not valid:
        return _GDC_FIELDS, [], ""
    keep = [f for f in wanted if f in valid]
    dropped = [f for f in wanted if f not in valid]
    missing = [f for f in _GDC_REQUIRED_FIELDS if f not in keep]
    if missing:
        # Without these there is no sample-level row and therefore no tumour/normal split.
        # That is a hard failure, not a degraded table.
        return "", dropped, (f"GDC does not recognise {', '.join(missing)} — the sample-level "
                             f"join is impossible; the API contract has changed")
    return ",".join(keep), dropped, ""


def _pick_gdc_project(requirement: str) -> Optional[str]:
    """A TCGA project code mentioned alongside GDC-scope AND clinical/biospecimen cues.

    Both cue families are required: "TCGA-LUAD expression matrix" is not a clinical request
    and must fall through to the expression resolvers, while "clinical covariates" with no
    named project has no single project to query.
    """
    hay = (requirement or "").lower()
    if not any(c in hay for c in _GDC_SCOPE_CUES):
        return None
    if not any(c in hay for c in _GDC_TYPE_CUES):
        return None
    m = _TCGA_PROJ_RE.search(hay)
    if not m or m.group(1).lower() not in _GDC_PROJECTS:
        return None
    return f"TCGA-{m.group(1).upper()}"


def _gdc_fetch_cases(project: str, *, page_size: int = 500, max_pages: int = 20,
                     log=None) -> tuple[list[dict], str, list[str]]:
    """Page through /cases for one project. Returns (case_records, error_detail, dropped_fields).

    An empty list with an EMPTY error means the API answered and the project genuinely has
    no cases — which for a real TCGA project is itself a failure worth reporting, not a
    quiet zero. Any transport or shape problem comes back as a non-empty error string.
    """
    _log = log or (lambda m: None)
    from urllib.parse import quote as _urlquote
    fields, dropped, fatal = _gdc_select_fields(log=_log)
    if fatal:
        return [], fatal, dropped
    if dropped:
        # Visible, not silent: these columns will be blank in the staged table, and a reader
        # must be able to tell "GDC no longer publishes this" from "the patients had no value".
        _log(f"  [DB-RESOLVER/gdc] GDC no longer recognises {len(dropped)} field(s), dropped: "
             f"{', '.join(dropped)}")
    filters = json.dumps({"op": "in",
                          "content": {"field": "cases.project.project_id",
                                      "value": [project]}})
    out: list[dict] = []
    for page in range(max_pages):
        url = (f"{_GDC_API}/cases?filters={_urlquote(filters)}&fields={fields}"
               f"&format=JSON&size={page_size}&from={page * page_size}")
        resp = _http_get(url, timeout=60.0)
        if resp is None:
            return out, "GDC unreachable (no response)", dropped
        if getattr(resp, "status_code", 0) >= 400:
            return out, f"GDC returned HTTP {resp.status_code}", dropped
        try:
            body = resp.json()
        except Exception as e:
            return out, f"GDC response was not JSON: {type(e).__name__}", dropped
        data = (body or {}).get("data") or {}
        hits = data.get("hits") or []
        # A `warnings` block is GDC telling us a field name was wrong. It still returns 200
        # with the remaining fields, so ignoring it yields a silently truncated table.
        # Pre-filtering against /_mapping should prevent this, so reaching here means GDC
        # published a field name it will not actually serve — still fatal, still loud.
        warn = (body or {}).get("warnings") or {}
        if warn:
            return out, (f"GDC rejected fields it published in /_mapping: "
                         f"{json.dumps(warn)[:200]}"), dropped
        out.extend(h for h in hits if isinstance(h, dict))
        total = ((data.get("pagination") or {}).get("total") or 0)
        _log(f"  [DB-RESOLVER/gdc] page {page + 1}: {len(hits)} case(s), {len(out)}/{total}")
        if not hits or len(out) >= int(total or 0):
            break
    return out, "", dropped


def _gdc_flatten(cases: list[dict], project: str) -> list[dict]:
    """One row per SAMPLE (not per case) — the granularity a group split needs."""
    rows: list[dict] = []
    for c in cases:
        demo = c.get("demographic") or {}
        diags = c.get("diagnoses") or [{}]
        diag = diags[0] if isinstance(diags, list) and diags else {}
        exps = c.get("exposures") or [{}]
        exp = exps[0] if isinstance(exps, list) and exps else {}
        base = {
            "case_barcode": c.get("submitter_id", ""),
            "project_id": ((c.get("project") or {}).get("project_id") or project),
            "sex_at_birth": demo.get("sex_at_birth", ""),
            "race": demo.get("race", ""),
            "vital_status": demo.get("vital_status", ""),
            "age_at_index": demo.get("age_at_index", ""),
            "days_to_death": demo.get("days_to_death", ""),
            "days_to_last_follow_up": diag.get("days_to_last_follow_up", ""),
            "ajcc_pathologic_stage": diag.get("ajcc_pathologic_stage", ""),
            "primary_diagnosis": diag.get("primary_diagnosis", ""),
            "tissue_or_organ_of_origin": diag.get("tissue_or_organ_of_origin", ""),
            "cigarettes_per_day": exp.get("cigarettes_per_day", ""),
            "pack_years_smoked": exp.get("pack_years_smoked", ""),
            "tobacco_smoking_status": exp.get("tobacco_smoking_status", ""),
        }
        for s in (c.get("samples") or []):
            if not isinstance(s, dict):
                continue
            row = dict(base)
            row.update(sample_barcode=s.get("submitter_id", ""),
                       sample_type=s.get("sample_type", ""),
                       tissue_type=s.get("tissue_type", ""))
            if row["sample_barcode"]:
                rows.append(row)
    return rows


def gdc_resolve(requirement: str, dest_dir: str | Path, *, log=None) -> Optional["DbResult"]:
    """Fetch TCGA clinical + biospecimen metadata from the GDC Data Portal API and stage it
    as a SAMPLE-level TSV. Returns None when the requirement is not GDC-clinical-servable
    (so the caller falls through to Xena and then to browsing). Never raises.

    The staged file is keyed on `sample_barcode`, which is what joins to the columns of a
    Xena STAR-counts matrix, so the Executor can group tumour vs normal without being told
    the split. The sample-type breakdown is written into the DbResult detail so the run log
    records what the groups actually were.

    OUTBOUND: this sends a project id to api.gdc.cancer.gov. That is a public cohort name,
    not a hypothesis-derived term, so it leaks nothing about the research direction — which
    is why the Provider may do it and the Generator may not.
    """
    _log = log or (lambda m: None)
    project = _pick_gdc_project(requirement)
    if project is None:
        return None
    _log(f"  [DB-RESOLVER/gdc] {project} clinical + biospecimen via {_GDC_API}/cases")
    cases, err, dropped = _gdc_fetch_cases(project, log=_log)
    if err:
        _log(f"  [DB-RESOLVER/gdc] {err} — falling through")
        return DbResult("query_gdc", requirement, ok=False, detail=f"GDC: {err}")
    if not cases:
        # A real TCGA project with zero cases means the filter or the field name is wrong,
        # not that the cohort is empty. Reported as a failure so it cannot pass as "no data".
        return DbResult("query_gdc", requirement, ok=False,
                        detail=f"GDC returned 0 cases for {project} — filter is wrong, "
                               f"the cohort is not empty")
    rows = _gdc_flatten(cases, project)
    if not rows:
        return DbResult("query_gdc", requirement, ok=False,
                        detail=f"GDC returned {len(cases)} case(s) but no sample rows — "
                               f"'samples.submitter_id' was not populated")
    try:
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"{project}.gdc_clinical_biospecimen.tsv"
        with dest.open("w", encoding="utf-8") as fh:
            fh.write("\t".join(_GDC_COLUMNS) + "\n")
            for r in rows:
                fh.write("\t".join(str(r.get(c, "") or "").replace("\t", " ")
                                   for c in _GDC_COLUMNS) + "\n")
        nbytes = dest.stat().st_size
    except Exception as e:
        return DbResult("query_gdc", requirement, ok=False, detail=f"{type(e).__name__}: {e}")

    counts: dict[str, int] = {}
    for r in rows:
        counts[r["sample_type"] or "(blank)"] = counts.get(r["sample_type"] or "(blank)", 0) + 1
    breakdown = ", ".join(f"{k}={v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
    _log(f"  [DB-RESOLVER/gdc] staged {dest.name} ({len(rows)} samples from "
         f"{len(cases)} cases; {breakdown})")
    # Name the blank columns. A column that is empty because GDC stopped publishing the field
    # must not read as "these patients had no value recorded".
    gap = (f"; columns blank because GDC no longer publishes them: "
           f"{', '.join(f.split('.')[-1] for f in dropped)}") if dropped else ""
    return DbResult("query_gdc", requirement, ok=True, path=str(dest), n_bytes=nbytes,
                    detail=f"GDC Data Portal — {project} sample-level clinical + biospecimen "
                           f"({len(rows)} samples / {len(cases)} cases; {breakdown}){gap}")


# ── query_1000genomes — OUR accessor for the 1000 Genomes Phase 3 reference panel ──────
# 1000 Genomes is fully open (no accessor of Biomni's 37 covers it) — the failure mode isn't
# access, it's that a bulk FTP file-tree isn't well suited to the generic browse loop (finding
# one chr-specific VCF among many similarly-named files, PLUS cross-referencing a separate
# population-panel file to filter to one ancestry, in a 4-step budget). ONE accessor for the
# whole source (not a per-chromosome URL table): match by "1000 genomes"/reference-panel/LD
# cues, extract the chromosome from the text, HEAD-verify live, and co-stage the population
# panel (needed for ANY ancestry-filtered use) alongside it.
_G1K_RELEASE = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502"
_G1K_PANEL = f"{_G1K_RELEASE}/integrated_call_samples_v3.20130502.ALL.panel"
_G1K_SCOPE_CUES = ("1000 genomes", "1000g", "thousand genomes", "phase 3", "phase3")
_G1K_TYPE_CUES = ("reference panel", "ld reference", "ld expansion", " ld ", "vcf", "plink",
                  "genotype", "fine-mapping", "fine mapping")
_CHR_RE = _re.compile(r"\bchr(?:omosome)?[\s:_-]?(\d{1,2}|x|y)\b", _re.IGNORECASE)


def _pick_1000g_target(requirement: str) -> Optional[str]:
    """A chromosome number (1-22) mentioned alongside 1000G/reference-panel cues, or None."""
    hay = (requirement or "").lower()
    if not any(c in hay for c in _G1K_SCOPE_CUES):
        return None
    if not any(c in hay for c in _G1K_TYPE_CUES):
        return None
    m = _CHR_RE.search(hay)
    if not m:
        return None
    chrom = m.group(1).lower()
    if chrom in ("x", "y") or not (1 <= int(chrom) <= 22):
        return None            # autosomes only — the phase3 X/Y files use a different naming scheme
    return chrom


def g1k_resolve(requirement: str, dest_dir: str | Path, *, log=None,
                max_bytes: Optional[int] = None) -> Optional["DbResult"]:
    """Resolve a 1000-Genomes-Phase-3-reference-panel requirement to the matching chromosome VCF,
    HEAD-verify it live, download it, and best-effort co-stage the population panel (sample_id ->
    ancestry, needed to filter to one population) alongside it. Returns None when the requirement
    doesn't name 1000G + a resolvable autosome (falls through), or a DbResult on a genuine
    attempt. Never raises."""
    _log = log or (lambda m: None)
    chrom = _pick_1000g_target(requirement)
    if chrom is None:
        return None
    url = f"{_G1K_RELEASE}/ALL.chr{chrom}.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz"
    ok, size = _head(url)
    if not ok:
        _log(f"  [DB-RESOLVER/1000g] chr{chrom} VCF not live (HEAD failed) — falling through")
        return None
    _log(f"  [DB-RESOLVER/1000g] matched chr{chrom} Phase 3 VCF ({size:,} bytes); downloading")
    try:
        from . import discovery as D
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        cap = max(max_bytes or D.MAX_BYTES_DEFAULT, D._MIN_DOWNLOAD_CEILING)
        dest = dest_dir / url.rsplit("/", 1)[-1]
        dok, detail, nbytes, digest = D.download(url, dest, max_bytes=cap)
    except Exception as e:
        return DbResult("query_1000genomes", requirement, ok=False, detail=f"{type(e).__name__}: {e}")
    if not dok:
        _log(f"  [DB-RESOLVER/1000g] download failed: {detail[:80]} — falling through")
        return DbResult("query_1000genomes", requirement, ok=False,
                        detail=f"1000G download failed: {detail[:120]}")
    # Best-effort co-stage: the panel is small (~60 KB) and needed for ANY ancestry filter, so
    # fetch it too without letting its failure affect the primary (already successful) result.
    panel_dest = dest_dir / _G1K_PANEL.rsplit("/", 1)[-1]
    if not panel_dest.exists():
        try:
            D.download(_G1K_PANEL, panel_dest, max_bytes=10 * 1024 * 1024)
            _log(f"  [DB-RESOLVER/1000g] co-staged the population panel ({panel_dest.name})")
        except Exception:
            pass
    _log(f"  [DB-RESOLVER/1000g] staged {dest.name} ({nbytes:,} bytes, sha256 {digest[:12]}…)")
    return DbResult("query_1000genomes", requirement, ok=True, path=str(dest), n_bytes=nbytes,
                    detail=f"1000 Genomes Phase 3 chr{chrom} genotypes "
                           f"(+ population panel co-staged for ancestry filtering)")


# ── FANTOM5 CAGE promoter atlas — OUR accessor (Path_To_Decisive_Verdicts.md) ──────────
# Recurring unmet item across TSProm runs: a CAGE-defined promoter/TSS atlas. Live, stable,
# well-known single-file convention (no Biomni tool covers it) — one accessor for the whole
# source, HEAD-verified, not a per-requirement URL.
_FANTOM5_URL = ("https://fantom.gsc.riken.jp/5/datafiles/reprocessed/hg38_latest/extra/"
               "CAGE_peaks/hg38_fair+new_CAGE_peaks_phase1and2.bed.gz")
_FANTOM5_CUES = ("fantom5", "fantom 5", "cage peak", "cage-defined", "cage promoter",
                 "robust cage", "cage atlas", "cage tss", "cage-tss")


def fantom5_resolve(requirement: str, dest_dir: str | Path, *, log=None,
                    max_bytes: Optional[int] = None) -> Optional["DbResult"]:
    """Resolve a FANTOM5 CAGE-promoter-atlas requirement to the hg38 robust CAGE peaks file,
    HEAD-verify it live, download it. None when the requirement doesn't name FANTOM5/CAGE
    (falls through), a DbResult on a genuine attempt. Never raises."""
    _log = log or (lambda m: None)
    hay = (requirement or "").lower()
    if not any(c in hay for c in _FANTOM5_CUES):
        return None
    ok, size = _head(_FANTOM5_URL)
    if not ok:
        _log("  [DB-RESOLVER/fantom5] CAGE peaks file not live (HEAD failed) — falling through")
        return None
    _log(f"  [DB-RESOLVER/fantom5] matched hg38 robust CAGE peaks ({size:,} bytes); downloading")
    try:
        from . import discovery as D
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        cap = max(max_bytes or D.MAX_BYTES_DEFAULT, D._MIN_DOWNLOAD_CEILING)
        dest = dest_dir / _FANTOM5_URL.rsplit("/", 1)[-1]
        dok, detail, nbytes, digest = D.download(_FANTOM5_URL, dest, max_bytes=cap)
    except Exception as e:
        return DbResult("query_fantom5", requirement, ok=False, detail=f"{type(e).__name__}: {e}")
    if not dok:
        _log(f"  [DB-RESOLVER/fantom5] download failed: {detail[:80]} — falling through")
        return DbResult("query_fantom5", requirement, ok=False,
                        detail=f"FANTOM5 download failed: {detail[:120]}")
    _log(f"  [DB-RESOLVER/fantom5] staged {dest.name} ({nbytes:,} bytes, sha256 {digest[:12]}…)")
    return DbResult("query_fantom5", requirement, ok=True, path=str(dest), n_bytes=nbytes,
                    detail="FANTOM5 hg38 robust CAGE peaks (phase 1+2, TSS coordinates)")


# ── HOCOMOCO v11 motif PWMs — OUR accessor (Path_To_Decisive_Verdicts.md) ──────────────
# Recurring unmet item: motif PWMs when JASPAR doesn't cover a specific TF. v11's full-human
# mono-matrix bundle is live and stable; v12's bundle path 404s (checked live), so v11 is the
# one to build against. One accessor for the whole source.
_HOCOMOCO_URL = ("https://hocomoco11.autosome.org/final_bundle/hocomoco11/full/HUMAN/mono/"
                 "HOCOMOCOv11_full_pwms_HUMAN_mono.txt")
_HOCOMOCO_CUES = ("hocomoco",)


def hocomoco_resolve(requirement: str, dest_dir: str | Path, *, log=None,
                     max_bytes: Optional[int] = None) -> Optional["DbResult"]:
    """Resolve a HOCOMOCO-motif-PWM requirement to the v11 full human mono-matrix bundle,
    HEAD-verify it live, download it. None when the requirement doesn't name HOCOMOCO (falls
    through), a DbResult on a genuine attempt. Never raises."""
    _log = log or (lambda m: None)
    hay = (requirement or "").lower()
    if not any(c in hay for c in _HOCOMOCO_CUES):
        return None
    ok, size = _head(_HOCOMOCO_URL)
    if not ok:
        _log("  [DB-RESOLVER/hocomoco] PWM bundle not live (HEAD failed) — falling through")
        return None
    _log(f"  [DB-RESOLVER/hocomoco] matched v11 full human mono-matrix bundle "
         f"({size:,} bytes); downloading")
    try:
        from . import discovery as D
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        cap = max(max_bytes or D.MAX_BYTES_DEFAULT, D._MIN_DOWNLOAD_CEILING)
        dest = dest_dir / _HOCOMOCO_URL.rsplit("/", 1)[-1]
        dok, detail, nbytes, digest = D.download(_HOCOMOCO_URL, dest, max_bytes=cap)
    except Exception as e:
        return DbResult("query_hocomoco", requirement, ok=False, detail=f"{type(e).__name__}: {e}")
    if not dok:
        _log(f"  [DB-RESOLVER/hocomoco] download failed: {detail[:80]} — falling through")
        return DbResult("query_hocomoco", requirement, ok=False,
                        detail=f"HOCOMOCO download failed: {detail[:120]}")
    _log(f"  [DB-RESOLVER/hocomoco] staged {dest.name} ({nbytes:,} bytes, sha256 {digest[:12]}…)")
    return DbResult("query_hocomoco", requirement, ok=True, path=str(dest), n_bytes=nbytes,
                    detail="HOCOMOCO v11 full human mono-matrix PWM bundle")


# ── ENCODE: close the metadata-vs-download gap ─────────────────────────────────────
# `query_encode`'s own docstring says it is built to "help users FIND and EXPLORE" data and
# return "data location information" — it is a SEARCH tool, not a downloader. Verified live: it
# correctly finds the right experiment/files (an 8-item @graph match for "ESR1 ChIP-seq MCF-7
# peaks bed"), but its natural-language mode SUMMARIZES large results (`{"_summary": "List with
# 8 items", "_sample": [{"_keys": [...]}]}` — real field VALUES, including the download `href`,
# are stripped). So even when it finds the right data, nothing ever downloads it — step 1 (locate)
# works, step 2 (fetch) was never wired. `verbose=True` on the SAME endpoint Biomni's own
# NL-to-query translation already decided on returns the full, un-summarized objects — reusing
# its endpoint-construction intelligence, not re-implementing it, then doing the missing fetch.
_PEAK_FORMATS = ("bed", "narrowPeak", "broadPeak")
# Priority order for output_type — the standard IDR-thresholded call is the canonical peak set;
# "optimal" beats "conservative" beats a bare "IDR ranked" (unthresholded) call.
_PEAK_OUTPUT_PRIORITY = ("optimal idr thresholded peaks", "idr thresholded peaks",
                         "conservative idr thresholded peaks", "peaks")


def _encode_get_json(url: str, timeout: float = 20.0) -> Optional[dict]:
    try:
        import requests
        r = requests.get(url, timeout=timeout,
                         headers={"Accept": "application/json",
                                  "User-Agent": "sovereign-biomedical-executor/0.1"})
        if r.status_code < 400:
            return r.json()
    except Exception:
        pass
    return None


def _encode_pick_file(files: list[dict]) -> Optional[dict]:
    """Choose the best peak file from an ENCODE File @graph: released, a text peak format
    (bed/narrowPeak/broadPeak — directly parseable, unlike binary bigBed/bigWig), ranked by the
    standard IDR-thresholding priority. None if nothing in `files` qualifies."""
    candidates = [f for f in files
                  if isinstance(f, dict) and f.get("status") == "released"
                  and str(f.get("file_format", "")).lower() in [p.lower() for p in _PEAK_FORMATS]
                  and f.get("href")]
    if not candidates:
        return None

    def rank(f: dict) -> int:
        # EXACT match, not substring — ENCODE's output_type is a fixed vocabulary, and a
        # substring check wrongly ties "conservative idr thresholded peaks" with the plain
        # "idr thresholded peaks" entry (the former CONTAINS the latter as text).
        ot = str(f.get("output_type", "")).lower()
        if ot in _PEAK_OUTPUT_PRIORITY:
            return _PEAK_OUTPUT_PRIORITY.index(ot)
        if "peak" in ot:
            return len(_PEAK_OUTPUT_PRIORITY)       # some other recognized-as-a-peak call
        return len(_PEAK_OUTPUT_PRIORITY) + 1       # not a peak call at all — lowest priority

    candidates.sort(key=rank)
    best = candidates[0]
    # require an actual peak call: accept an exact priority match OR a recognized-but-non-
    # canonical peak type ("IDR ranked peaks" etc); reject only a true non-peak file (bigWig
    # signal tracks, alignments) — rank() puts those at len(_PEAK_OUTPUT_PRIORITY) + 1.
    return best if rank(best) <= len(_PEAK_OUTPUT_PRIORITY) else None


def _encode_files_for_endpoint(endpoint: str, log) -> list[dict]:
    """Resolve Biomni's chosen endpoint to a concrete file list, re-querying verbose (un-
    summarized). Handles both shapes: a direct File search, or an Experiment search (one more
    hop: take the first experiment's accession, then list ITS files)."""
    base = "https://www.encodeproject.org"
    # normalize: force frame=object (full field values) and a real limit, keep the caller's filters
    def _reissue(ep: str) -> Optional[dict]:
        url = ep if ep.startswith("http") else f"{base}{ep}"
        for old, new in (("&frame=embedded", ""), ("&limit=25", "&limit=100")):
            url = url.replace(old, new)
        if "frame=" not in url:
            url += "&frame=object"
        if "limit=" not in url:
            url += "&limit=100"
        return _encode_get_json(url)

    doc = _reissue(endpoint)
    if doc is None:
        return []
    graph = doc.get("@graph")
    if not isinstance(graph, list):
        return []
    if "type=File" in endpoint:
        return graph
    if "type=Experiment" in endpoint and graph:
        acc = graph[0].get("accession") or graph[0].get("@id", "").strip("/").split("/")[-1]
        if not acc:
            return []
        log(f"  [DB-RESOLVER/encode] endpoint searched Experiments -> using {acc}'s files")
        files_doc = _encode_get_json(
            f"{base}/search/?type=File&dataset=/experiments/{acc}/&format=json&frame=object&limit=100")
        fg = (files_doc or {}).get("@graph")
        return fg if isinstance(fg, list) else []
    return []


def encode_resolve(requirement: str, biomni_result: Any, dest_dir: str | Path,
                   *, log=None, max_bytes: Optional[int] = None) -> Optional["DbResult"]:
    """Given Biomni's query_encode result (which located the right search but not a file), fetch
    the endpoint again verbose (un-summarized), pick a real peak file, and download it. Returns
    None when the endpoint isn't a File/Experiment search or no qualifying file is found (falls
    through to the raw-metadata staging, then to browsing)."""
    _log = log or (lambda m: None)
    endpoint = ((biomni_result or {}).get("query_info") or {}).get("endpoint", "")
    if not endpoint or ("type=File" not in endpoint and "type=Experiment" not in endpoint):
        return None
    files = _encode_files_for_endpoint(endpoint, _log)
    if not files:
        _log("  [DB-RESOLVER/encode] verbose re-query found no files — falling through")
        return None
    picked = _encode_pick_file(files)
    if picked is None:
        _log(f"  [DB-RESOLVER/encode] {len(files)} file(s) found but none is a released "
             f"bed/narrowPeak peak call — falling through")
        return None
    href = picked["href"]
    url = href if href.startswith("http") else f"https://www.encodeproject.org{href}"
    name = url.rsplit("/", 1)[-1] or f"{picked.get('accession','encode')}.bed.gz"
    _log(f"  [DB-RESOLVER/encode] picked {picked.get('accession','')} "
         f"({picked.get('output_type','')}, {picked.get('file_format','')}) -> downloading")
    try:
        from . import discovery as D
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        cap = max(max_bytes or D.MAX_BYTES_DEFAULT, D._MIN_DOWNLOAD_CEILING)
        dest = dest_dir / name
        ok, detail, nbytes, digest = D.download(url, dest, max_bytes=cap)
    except Exception as e:
        return DbResult("query_encode", requirement, ok=False, detail=f"{type(e).__name__}: {e}")
    if not ok:
        return DbResult("query_encode", requirement, ok=False,
                        detail=f"encode file download failed: {detail[:120]}")
    _log(f"  [DB-RESOLVER/encode] staged {dest.name} ({nbytes:,} bytes, sha256 {digest[:12]}…)")
    return DbResult("query_encode", requirement, ok=True, path=str(dest), n_bytes=nbytes,
                    detail=f"ENCODE {picked.get('accession','')} — {picked.get('output_type','')} "
                           f"({picked.get('file_format','')})")


# ── routing: a requirement -> the query tool that can serve it ────────────────────
# The tool set is DISCOVERED from the module (all 37 `query_*` functions), never hand-listed —
# a hand-written subset would cap capability at whatever we happened to think of, the exact
# anti-pattern removed from the Requirements agent. Routing is by LLM over each tool's own
# docstring (Biomni's own retrieval philosophy); a small keyword table is the offline fallback
# for when no model is available. An unrouted requirement returns None and falls through to the
# Provider's general browse agent.

def catalog() -> dict[str, str]:
    """Every `query_*` tool in biomni.tool.database -> its one-line description. {} if absent."""
    try:
        import inspect
        import biomni.tool.database as DB
    except Exception:
        return {}
    out: dict[str, str] = {}
    for name in sorted(n for n in dir(DB) if n.startswith("query_")):
        doc = (inspect.getdoc(getattr(DB, name)) or "").strip().splitlines()
        out[name] = doc[0][:160] if doc else ""
    return out


# Offline fallback only: obvious source-name cues. NOT the capability list — `catalog()` is.
_KEYWORD_HINTS: list[tuple[str, tuple[str, ...]]] = [
    ("query_cbioportal", ("tcga", "cbioportal", "cancer genomics", "glioma", "glioblastoma",
                          "gbm", "lgg", "tumor mutation", "overall survival", "molecular profile")),
    ("query_ucsc", ("ucsc", "xena", "genome browser")),
    ("query_opentarget", ("open target", "opentarget", "gene-disease association", "drug target")),
    ("query_clinvar", ("clinvar", "clinical significance", "pathogenic variant")),
    ("query_gnomad", ("gnomad", "allele frequency", "population frequency")),
    ("query_geo", ("geo dataset", "gse", "gene expression omnibus")),
    ("query_gwas_catalog", ("gwas",)),
    ("query_ensembl", ("ensembl", "transcript annotation")),
    ("query_uniprot", ("uniprot", "protein sequence", "proteome")),
    ("query_pdb", ("pdb", "crystal structure", "protein structure")),
    ("query_alphafold", ("alphafold", "predicted structure")),
    ("query_stringdb", ("string-db", "stringdb", "protein-protein interaction", "interactome")),
    ("query_reactome", ("reactome", "pathway")),
    ("query_kegg", ("kegg",)),
    ("query_chembl", ("chembl", "bioactivity")),
    ("query_pubchem", ("pubchem", "compound", "smiles")),
    ("query_clinicaltrials", ("clinical trial", "clinicaltrials")),
    ("query_dbsnp", ("dbsnp", "rsid", "rs number")),
    ("query_encode", ("encode", "chip-seq", "atac-seq", "functional genomics")),
    ("query_pride", ("pride", "proteomics", "mass spectrometry data")),
    ("query_monarch", ("monarch", "phenotype ontology", "hpo")),
    ("query_quickgo", ("gene ontology", "quickgo", " go term")),
    ("query_regulomedb", ("regulomedb", "regulatory variant")),
    ("query_remap", ("remap", "transcription factor binding")),
    ("query_jaspar", ("jaspar", "motif", "pwm")),
    ("query_interpro", ("interpro", "protein domain")),
    ("query_openfda", ("fda", "adverse event", "drug label")),
    ("query_synapse", ("synapse",)),
]

_ROUTE_PROMPT = """A data requirement must be satisfied by querying ONE biomedical database API.
Below are the available query tools with what each one serves.

REQUIREMENT: {requirement}

TOOLS:
{tools}

Pick by WHICH DATABASE HOSTS THE DATA, not by which words appear in the requirement — a request \
may name a pipeline (Salmon/Kallisto), an assay (RNA-seq, RPPA) or a portal it was derived from, \
none of which is the database you should query.
Guidance for the common confusions:
- Any TCGA cohort data (expression, isoform/transcript, protein/RPPA, mutations, clinical, \
survival) -> query_cbioportal. It is the queryable TCGA source; do NOT route TCGA to a general \
repository just because the requirement mentions GDC, Salmon/Kallisto or a file format.
- query_synapse is only for data explicitly hosted on Synapse (e.g. a named synID or a consortium \
that states Synapse), never as a generic fallback.
- query_geo only for a named GEO series/GSE; query_encode for ENCODE functional-genomics tracks.

Reply with ONLY the exact tool name that can serve this requirement, or the single word NONE if \
no listed database is the right source (e.g. it needs a bulk file download, or bench work)."""

# Unambiguous routes that OVERRIDE the model. A requirement naming a TCGA cohort is cBioPortal's
# by construction; the live run showed the model sending exactly that to query_synapse (which
# returned an empty payload and starved the Coder). Deterministic where the answer is not a
# judgement call — the same discipline as the failure diagnoser.
_HARD_ROUTES: list[tuple[tuple[str, ...], str]] = [
    (("tcga",), "query_cbioportal"),
    (("cbioportal",), "query_cbioportal"),
]


def _hard_route(requirement: str) -> Optional[str]:
    hay = (requirement or "").lower()
    # cBioPortal is gene-level: never hard-route a TRANSCRIPT/ISOFORM request to it (that was the
    # 679-byte-stub failure). Such requests are Xena's (handled earlier in resolve) — if Xena
    # didn't serve it, browsing is the honest fallback, not a source that can't hold the data.
    if any(c in hay for c in _TRANSCRIPT_CUES):
        return None
    for needles, tool in _HARD_ROUTES:
        if any(n in hay for n in needles):
            return tool
    return None


# ── two general guards on the model's choice (HYP-42) ────────────────────────────
# The routing prompt already says "query_synapse is only for data explicitly hosted on Synapse,
# never as a generic fallback" — and the model routed CPTAC / GLASS / raw-FASTQ requirements
# there anyway. Guidance is not enough, so the choice is VALIDATED after the fact. Both guards
# are general mechanisms, not another per-source hard route.

# Guard A: a tool whose description is broad enough to attract fallback routing may only be
# chosen when the requirement actually names that source.
_REQUIRES_EXPLICIT_MENTION: dict[str, tuple[str, ...]] = {
    "query_synapse": ("synapse", "syn:", "synid"),
}

# Guard B: shapes that are NOT a database query at all — raw/bulk/controlled-access files. A
# database API cannot serve these, so the honest answer is NONE (fall through to browsing or
# report it unfetchable) rather than a query that returns an unrelated payload.
_NOT_QUERYABLE = (
    "raw fastq", "fastq file", ".fastq", "fastq files", "raw sequencing read", "raw reads",
    "bam file", ".bam", "cram file", "controlled access", "dbgap", "bulk download",
)


def _reject_route(tool: Optional[str], requirement: str) -> Optional[str]:
    """Validate the model's pick. Returns the tool, or None when a guard rejects it."""
    if tool is None:
        return None
    hay = (requirement or "").lower()
    if any(p in hay for p in _NOT_QUERYABLE):
        return None                               # guard B: no database serves raw/bulk files
    needles = _REQUIRES_EXPLICIT_MENTION.get(tool)
    if needles and not any(n in hay for n in needles):
        return None                               # guard A: not chosen without naming the source
    return tool


def route(requirement: str, llm_fn=None) -> Optional[str]:
    """Pick the query tool for a requirement. LLM over the discovered catalog when a model is
    given (all 37 tools, routed by their own descriptions); keyword fallback otherwise."""
    hay = (requirement or "").lower().strip()
    if not hay:
        return None
    tools = catalog()
    # Guard B first: a raw/bulk/controlled-access requirement is not a database query at all,
    # so no route — not even a hard one — is appropriate.
    if any(p in hay for p in _NOT_QUERYABLE):
        return None
    hard = _hard_route(hay)
    if hard and (not tools or hard in tools):
        return hard                                 # unambiguous: do not let the model second-guess
    if llm_fn is not None and tools:
        listing = "\n".join(f"  {n}: {d}" for n, d in tools.items())
        try:
            raw = str(llm_fn(_ROUTE_PROMPT.format(requirement=requirement, tools=listing)))
            picked = next((name for name in tools if name in raw), None)
            if picked is not None:
                validated = _reject_route(picked, hay)   # no fallback-bias picks
                if validated is not None:
                    return validated
                # A guard rejected the model's own pick (e.g. query_synapse chosen without the
                # requirement naming Synapse) — that invalidates THIS pick, not "no route
                # exists". Fall through to the keyword tier below instead of giving up: it may
                # independently land on a different, valid tool the model didn't consider.
            elif "NONE" in raw.upper():
                return None                          # the model explicitly said no tool fits
        except Exception:
            pass                                    # fall through to keywords
    best, best_hits = None, 0
    for tool, kws in _KEYWORD_HINTS:
        if tools and tool not in tools:
            continue                                # never route to a tool this Biomni lacks
        hits = sum(1 for k in kws if k in hay)
        if hits > best_hits:
            best, best_hits = tool, hits
    return _reject_route(best, hay)


# ── sovereignty: point Biomni's query-LLM at the local model ──────────────────────
_configured = False


def _configure_sovereign_llm(log=None) -> bool:
    """Repoint Biomni's global LLM config at the run's local Ollama model, so the query tools'
    URL-generation is sovereign (they default to Claude otherwise). Returns True if a local model
    was configured. Idempotent."""
    global _configured
    if _configured:
        return True
    backend = os.environ.get("EXECUTOR_LLM_BACKEND", "").lower()
    model = os.environ.get("EXECUTOR_LLM") or os.environ.get("BIOMNI_LLM")
    if backend != "ollama" or not model:
        # Only the sovereign local path is auto-configured; anything else is left to the operator
        # (so we never silently send a query prompt to a cloud model).
        return False
    # The pipeline accepts a registry key (e.g. nemotron-nano-30b-dgx), while Biomni's
    # OpenAI-compatible client needs the actual Ollama tag (e.g. nemotron-3-nano:30b).
    # Resolve the key before assigning Biomni's global config; otherwise its first query returns
    # a misleading model-not-found 404 and the Provider silently degrades.
    try:
        from ..loop.registry import load_registry
        spec = load_registry().get(model)
        model = spec.model
    except Exception:
        pass
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    if "://" not in host:
        host = f"http://{host}"
    base_url = host if host.endswith("/v1") else f"{host}/v1"
    try:
        from biomni.config import default_config
        default_config.source = "Ollama"
        default_config.llm = model
        default_config.base_url = base_url
        _configured = True
        if log:
            log(f"  [DB-RESOLVER] Biomni query-LLM -> sovereign {model} @ {base_url}")
        return True
    except Exception:
        return False


# ── query_isoform_junction — OUR accessor for named exon-skipping isoforms ─────────────
# The real, previously-unsolved blocker from the pancan-literature-kg ablation
# (docs/PanCan_Pipeline_Gap_Analysis.html §03): hypotheses name a splice isoform informally
# (e.g. "ERBB2Δ16", "ERBB2-ΔECD") with no path to a transcript-level TPM value. Two dead ends,
# verified live 2026-07-29 before building this: (1) the modern Ensembl transcript for this exact
# splice event (ENST00000863102 for ERBB2Δ16, found by diffing the gene's 49 transcripts against
# canonical and matching the flanking exon coordinates) was only added in Ensembl release 116 —
# release history confirmed via /archive/id/; (2) the Xena isoform TPM matrix
# (TcgaTargetGtex_rsem_isoform_tpm.gz) was quantified against GENCODE v23 (~2015, ~35 releases
# earlier), so it has no row for a transcript that didn't exist yet — resolving the name to that
# ID doesn't help, because the specific expression matrix in this pipeline can't have quantified
# against it.
#
# The fix is annotation-agnostic: Snaptron (snaptron.cs.jhu.edu) indexes real per-sample
# spliced-read JUNCTION counts across all of TCGA (~11k samples) and GTEx (~10k samples),
# discovered directly from alignments — a junction is counted if reads support it, independent of
# whether any transcript model was ever assigned to it. Verified live: the exact ERBB2 exon-15-to-
# 17 junction (skipping exon 16, chr17:39717481-39723318, GRCh38) shows real, substantial support —
# TCGA samples_count=7260/coverage_sum=67,257; GTEx samples_count=6463/coverage_sum=24,452 — so the
# underlying biology IS present in public bulk RNA-seq; the blocker was purely how we asked for it.
_ENSEMBL_REST = "https://rest.ensembl.org"
_SNAPTRON_BASE = "http://snaptron.cs.jhu.edu"
_SNAPTRON_INSTANCES = ("tcga", "gtex")
_SNAPTRON_SAMPLES_URL = {
    "tcga": "http://snaptron.cs.jhu.edu/data/tcga/samples.tsv",
    "gtex": "http://snaptron.cs.jhu.edu/data/gtex/samples.tsv",
}
# Columns worth keeping from each ~20-65MB metadata file (the rest is GDC/SRA/GTEx phenotype
# bookkeeping this accessor has no use for) — trimmed at fetch time so what reaches the Executor
# is a small, schema-note-friendly table, not a wide file it has to guess column names in.
_SNAPTRON_SAMPLE_COLS = {
    "tcga": ("rail_id", "gdc_cases.project.project_id", "gdc_cases.samples.sample_type"),
    "gtex": ("rail_id", "SMTS", "SMTSD"),
}

_EXON_SKIP_RE = _re.compile(
    r"\b([A-Z][A-Z0-9]{1,9})[\s\-]*(?:delta|Δ|d)[\s\-]*(\d{1,3})\b", _re.IGNORECASE)
_EXON_WORD_RE = _re.compile(r"\b([A-Z][A-Z0-9]{1,9})\b.{0,40}?\bexon[\s\-]?(\d{1,3})\b",
                            _re.IGNORECASE)
# Small, EXPLICITLY-CITED alias table for named domain-loss phrasing that doesn't itself state an
# exon number — NOT a general domain->exon inference engine (that would be the knowledge-not-fact
# anti-pattern). Each entry is a real, published exon assignment, not a guess:
#   ERBB2 ΔECD / "lacking the extracellular domain" = exon 16 skip (d16HER2): loses 16 aa
#   (positions 634-649) of the ECD via a exon-15-to-17 splice junction. Mitra et al. 2009 (Mol Cell
#   Biol); corroborated live via literature search 2026-07-29 (PMC6678616, PMC6401102, PMC3084693).
_KNOWN_DOMAIN_SKIP_ALIASES: dict[str, dict[str, int]] = {
    "ERBB2": {"ecd": 16, "extracellular domain": 16, "extracellular ligand-binding domain": 16,
              "extracellular ligand binding domain": 16},
}


def _parse_isoform_skip(requirement: str) -> Optional[tuple[str, int]]:
    """Extract (gene_symbol, skipped_exon_number) from free text, or None. Handles the two
    namings actually seen in the wild: an explicit number ("ERBB2Δ16", "ERBB2 delta 16", "ERBB2
    exon 16 skipping") via regex, or a known cited domain-loss phrase ("ERBB2-ΔECD", "ERBB2
    lacking the extracellular domain") via the small alias table above."""
    if not requirement:
        return None
    m = _EXON_SKIP_RE.search(requirement)
    if m:
        return m.group(1).upper(), int(m.group(2))
    m = _EXON_WORD_RE.search(requirement)
    if m:
        return m.group(1).upper(), int(m.group(2))
    hay = requirement.lower()
    for gene, aliases in _KNOWN_DOMAIN_SKIP_ALIASES.items():
        if gene.lower() not in hay:
            continue
        for phrase, exon_n in aliases.items():
            if phrase in hay:
                return gene, exon_n
    return None


_ensembl_exon_cache: dict[str, Optional[dict]] = {}


def _ensembl_canonical_exons(gene_symbol: str, *, log=None) -> Optional[dict]:
    """Live Ensembl REST lookup (real, verifiable, not cached data we ship) for a gene's canonical
    transcript, returning {chrom, strand, transcript_id, exons: [sorted 5'->3' by transcription
    direction]}. None on any failure (network, gene not found, no canonical flag) — never raises.
    In-process memoized so a run touching the same gene twice doesn't refetch."""
    if gene_symbol in _ensembl_exon_cache:
        return _ensembl_exon_cache[gene_symbol]
    _log = log or (lambda m: None)
    result = None
    try:
        url = (f"{_ENSEMBL_REST}/lookup/symbol/homo_sapiens/{gene_symbol}"
               "?expand=1;content-type=application/json")
        r = _http_get(url)
        if r is not None and r.status_code == 200:
            d = r.json()
            transcripts = d.get("Transcript") or []
            canon = next((t for t in transcripts if t.get("is_canonical") == 1), None)
            if canon and canon.get("Exon"):
                exons = list(canon["Exon"])
                strand = exons[0].get("strand", 1)
                # Sort by transcription direction: for a minus-strand gene, exon 1 is at the
                # HIGHEST genomic coordinate, not the lowest.
                exons.sort(key=lambda e: e["start"], reverse=(strand == -1))
                result = {
                    "chrom": exons[0]["seq_region_name"],
                    "strand": strand,
                    "transcript_id": canon["id"],
                    "exons": [{"id": e["id"], "start": e["start"], "end": e["end"]}
                              for e in exons],
                }
                _log(f"  [DB-RESOLVER/isoform_junction] {gene_symbol} canonical "
                     f"{canon['id']} ({len(exons)} exons) resolved live via Ensembl")
    except Exception as e:
        _log(f"  [DB-RESOLVER/isoform_junction] Ensembl lookup failed for {gene_symbol}: "
             f"{type(e).__name__}: {e}")
        result = None
    _ensembl_exon_cache[gene_symbol] = result
    return result


def _junction_for_exon_skip(gene_info: dict, exon_number: int) -> Optional[dict]:
    """Given canonical exon structure + a 1-indexed exon number to skip, compute the skip-junction
    (donor/acceptor either side of the skipped exon) and the two flanking WT junctions used to
    normalize it (an isoform-fraction / PSI-style signal, not a raw count alone). General — any
    gene, any exon index; not specific to ERBB2."""
    exons = gene_info["exons"]
    n = len(exons)
    if not (2 <= exon_number <= n - 1):
        return None   # need a flanking exon on both sides to define a skip junction
    strand = gene_info["strand"]
    before, skipped, after = exons[exon_number - 2], exons[exon_number - 1], exons[exon_number]
    if strand == 1:
        skip = (before["end"] + 1, after["start"] - 1)
        wt_upstream = (before["end"] + 1, skipped["start"] - 1)
        wt_downstream = (skipped["end"] + 1, after["start"] - 1)
    else:
        # minus strand: genomic coordinates run opposite to transcription direction
        skip = (after["end"] + 1, before["start"] - 1)
        wt_upstream = (skipped["end"] + 1, before["start"] - 1)
        wt_downstream = (after["end"] + 1, skipped["start"] - 1)
    return {"chrom": gene_info["chrom"], "strand": strand, "skip": skip,
            "wt_upstream": wt_upstream, "wt_downstream": wt_downstream,
            "skipped_exon_id": skipped["id"]}


def _snaptron_query_region(instance: str, chrom: str, start: int, end: int,
                           *, log=None) -> list[dict]:
    """Live Snaptron REST query for junctions overlapping a genomic region. Returns a list of raw
    row-dicts (parsed TSV, header-driven so column order changes can't silently misalign fields).
    Empty list on any failure — never raises."""
    _log = log or (lambda m: None)
    try:
        pad = 10
        url = (f"{_SNAPTRON_BASE}/{instance}/snaptron?"
               f"regions=chr{chrom}:{start - pad}-{end + pad}")
        r = _http_get(url, timeout=30)
        if r is None or r.status_code != 200 or not r.text:
            return []
        lines = r.text.strip().split("\n")
        if len(lines) < 2:
            return []
        header = lines[0].split("\t")
        return [dict(zip(header, ln.split("\t"))) for ln in lines[1:]]
    except Exception as e:
        _log(f"  [DB-RESOLVER/isoform_junction] Snaptron query failed ({instance}): "
             f"{type(e).__name__}: {e}")
        return []


def _snaptron_find_junction(rows: list[dict], don: int, acc: int, strand: int,
                            tol: int = 5) -> Optional[dict]:
    """Find the row matching an exact (donor, acceptor) junction within a small coordinate
    tolerance (Snaptron's intron-start/end convention is off-by-a-few from a naive exon-boundary
    computation) and the expected strand. None if no row matches."""
    want_strand = "+" if strand == 1 else "-"
    for row in rows:
        try:
            rs, re_ = int(row["start"]), int(row["end"])
        except (KeyError, ValueError):
            continue
        if row.get("strand") == want_strand and abs(rs - don) <= tol and abs(re_ - acc) <= tol:
            return row
    return None


def _snaptron_sample_counts(row: dict) -> dict[str, int]:
    """Parse Snaptron's packed `samples` field (",id:count,id:count,...") into {rail_id: count}."""
    out: dict[str, int] = {}
    for pair in (row.get("samples") or "").split(","):
        if ":" not in pair:
            continue
        sid, _, cnt = pair.partition(":")
        sid = sid.strip()
        if sid.isdigit():
            out[sid] = int(cnt)
    return out


_sample_metadata_cache: dict[str, dict[str, tuple]] = {}


def _snaptron_sample_metadata(instance: str, rail_ids: set[str], *, dest_dir: Path,
                              log=None) -> dict[str, tuple]:
    """Download (once per process) + trim the instance's bulk sample-metadata TSV to just the
    rail_id -> cohort/tissue columns this accessor needs, then return the subset for the rail_ids
    actually observed in this query. Never raises; returns {} on any failure (the junction counts
    still stage without cohort labels rather than losing the whole item)."""
    _log = log or (lambda m: None)
    if instance not in _sample_metadata_cache:
        table: dict[str, tuple] = {}
        try:
            r = _http_get(_SNAPTRON_SAMPLES_URL[instance], timeout=60)
            if r is not None and r.status_code == 200:
                cols = _SNAPTRON_SAMPLE_COLS[instance]
                lines = r.text.split("\n")
                header = lines[0].split("\t")
                idx = [header.index(c) for c in cols if c in header]
                if len(idx) == len(cols):
                    for ln in lines[1:]:
                        if not ln:
                            continue
                        parts = ln.split("\t")
                        if len(parts) <= max(idx):
                            continue
                        table[parts[idx[0]]] = tuple(parts[i] for i in idx[1:])
                    _log(f"  [DB-RESOLVER/isoform_junction] {instance} sample metadata: "
                         f"{len(table):,} rows trimmed to {cols}")
        except Exception as e:
            _log(f"  [DB-RESOLVER/isoform_junction] {instance} sample metadata fetch failed: "
                 f"{type(e).__name__}: {e}")
        _sample_metadata_cache[instance] = table
    full = _sample_metadata_cache[instance]
    return {rid: full[rid] for rid in rail_ids if rid in full}


def isoform_junction_resolve(requirement: str, dest_dir: str | Path, *,
                             log=None, context: str = "") -> Optional["DbResult"]:
    """Resolve a named exon-skipping isoform (e.g. "ERBB2Δ16", "ERBB2-ΔECD") to real, per-sample
    splice-junction read support across TCGA and GTEx — annotation-agnostic (works even when no
    transcript ID was ever assigned to the skip event, or when one was assigned only recently, long
    after the reference matrices in this pipeline were quantified; see the module comment above).
    Stages one TSV per instance with real cohort/tissue labels joined in. Returns None when the
    requirement doesn't name a resolvable gene+exon-skip (falls through to browsing), a DbResult on
    a genuine attempt. Never raises.

    `context` — found live 2026-07-29: two different Requirements-agent runs (gpt-4.1-mini AND
    Kimi K3) both phrased the resource-requirement ITEM text generically ("transcript-level
    expression data", "UniProt feature annotation") even though the hypothesis's own
    statement/testable_claim explicitly named "ERBB2Δ16"/"ERBB2-ΔECD". Since `resolve()` only sees
    one item's text at a time, the skip-isoform signal was there in the hypothesis but invisible at
    the point this function needed it. `context` lets the caller pass the fuller
    statement/testable_claim text alongside the item text so parsing isn't hostage to which exact
    string the item happened to be phrased as. Never used for anything but parsing (no leakage —
    same free-text the Requirements stage already produced, not a finding)."""
    _log = log or (lambda m: None)
    parsed = _parse_isoform_skip(f"{requirement} {context}")
    if parsed is None:
        return None
    gene, exon_n = parsed
    gene_info = _ensembl_canonical_exons(gene, log=_log)
    if gene_info is None:
        return DbResult("query_isoform_junction", requirement, ok=False,
                        detail=f"could not resolve {gene}'s canonical exon structure via Ensembl")
    junc = _junction_for_exon_skip(gene_info, exon_n)
    if junc is None:
        return DbResult("query_isoform_junction", requirement, ok=False,
                        detail=f"exon {exon_n} has no flanking exon on both sides in "
                               f"{gene_info['transcript_id']} — cannot define a skip junction")
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    # ONE combined output file, not one per instance (tcga/gtex) — `DbResult.path` is a single
    # field, and Provider hands the Executor only that one path per item. Two separate files
    # silently dropped the second one from what the Executor ever saw (found live 2026-07-29: the
    # gtex file was genuinely staged on disk but never appeared in the executor's file list).
    # "source"/"cohort"/"subtype" normalize tcga's (project_id, sample_type) and gtex's
    # (SMTS, SMTSD) onto the same three columns so one file covers both.
    rows_out: list[tuple] = []
    n_by_instance: dict[str, int] = {}
    for instance in _SNAPTRON_INSTANCES:
        rows = _snaptron_query_region(instance, junc["chrom"], junc["skip"][0], junc["skip"][1],
                                      log=_log)
        skip_row = _snaptron_find_junction(rows, *junc["skip"], junc["strand"])
        if skip_row is None:
            _log(f"  [DB-RESOLVER/isoform_junction] no {instance} reads support the "
                 f"{gene}Δ{exon_n} skip junction — genuinely absent, not a fetch failure")
            continue
        up_row = _snaptron_find_junction(rows, *junc["wt_upstream"], junc["strand"])
        down_row = _snaptron_find_junction(rows, *junc["wt_downstream"], junc["strand"])
        skip_counts = _snaptron_sample_counts(skip_row)
        up_counts = _snaptron_sample_counts(up_row) if up_row else {}
        down_counts = _snaptron_sample_counts(down_row) if down_row else {}
        all_rail_ids = set(skip_counts) | set(up_counts) | set(down_counts)
        meta = _snaptron_sample_metadata(instance, all_rail_ids, dest_dir=dest_dir, log=_log)
        for rid in sorted(all_rail_ids):
            cohort, subtype = meta.get(rid, ("", ""))
            rows_out.append((instance, rid, cohort, subtype, skip_counts.get(rid, 0),
                             up_counts.get(rid, 0), down_counts.get(rid, 0)))
        n_supporting = sum(1 for v in skip_counts.values() if v > 0)
        n_by_instance[instance] = n_supporting
        _log(f"  [DB-RESOLVER/isoform_junction] {instance}: {gene}Δ{exon_n} skip junction "
             f"chr{junc['chrom']}:{junc['skip'][0]}-{junc['skip'][1]} supported by "
             f"{n_supporting:,} samples ({sum(skip_counts.values()):,} reads total)")
    if not rows_out:
        return DbResult("query_isoform_junction", requirement, ok=False,
                        detail=f"no TCGA or GTEx sample shows read support for the {gene}Δ{exon_n} "
                               f"skip junction (chr{junc['chrom']}:{junc['skip'][0]}-"
                               f"{junc['skip'][1]}) — a real absence, not a lookup failure")
    dest = dest_dir / f"{gene}_exon{exon_n}_skip_junction_reads.tsv"
    with open(dest, "w") as fh:
        fh.write("source\trail_id\tcohort\tsubtype\tskip_junction_reads\t"
                 "wt_upstream_reads\twt_downstream_reads\n")
        for r in rows_out:
            fh.write("\t".join(str(x) for x in r) + "\n")
    total_supporting = sum(n_by_instance.values())
    return DbResult("query_isoform_junction", requirement, ok=True,
                    path=str(dest), n_bytes=dest.stat().st_size,
                    detail=f"{gene}Δ{exon_n} skip-junction read support (annotation-agnostic, "
                           f"Snaptron/recount): {total_supporting:,} samples across "
                           f"{len(n_by_instance)} instance(s) ("
                           + ", ".join(f"{k}={v:,}" for k, v in n_by_instance.items()) + ")")


def _is_empty_payload(result: Any) -> bool:
    """True when a query 'succeeded' but carries no usable records.

    Conservative: only obviously-empty shapes count. A small-but-real answer (one gene record,
    a scalar) must NOT be rejected, so this checks structure rather than size — except for the
    degenerate case of a dict whose every value is empty."""
    if result is None:
        return True
    if isinstance(result, (list, tuple, set)):
        return len(result) == 0
    if isinstance(result, str):
        return not result.strip()
    if isinstance(result, dict):
        if not result:
            return True
        # Biomni wraps list results as {"_summary": "List with N items", "_sample": [...]} — an
        # N of 0, or a body whose every value is empty, means nothing came back.
        summary = str(result.get("_summary", ""))
        if "with 0 item" in summary or "0 items" in summary:
            return True
        payload = {k: v for k, v in result.items() if not str(k).startswith("_")}
        body = payload or result
        return all(v in (None, "", [], {}, 0) for v in body.values())
    return False


@dataclass
class DbResult:
    tool: str
    requirement: str
    ok: bool
    path: str = ""
    n_bytes: int = 0
    detail: str = ""


def resolve(requirement: str, dest_dir: str | Path, *, log=None, llm_fn=None,
           context: str = "") -> Optional[DbResult]:
    """Try to satisfy `requirement` with a Biomni database query tool. Returns a DbResult on a
    genuine attempt (ok True/False), or None when no tool matched / Biomni is unavailable (so the
    caller falls through to browsing). `llm_fn` routes over all discovered tools. `context`
    (optional, e.g. the hypothesis's statement/testable_claim) is passed ONLY to
    `isoform_junction_resolve` — a named-isoform signal often lives in the hypothesis text, not
    necessarily in this one item's string (see that function's docstring). Never raises."""
    _log = log or (lambda m: None)
    # Xena FIRST — our accessor, tried before Biomni's tools and before the tcga->cbioportal hard
    # route, because cBioPortal cannot serve transcript/isoform-level TPM (it returned the 679-byte
    # stub). Works with or without Biomni. A None means "not Xena-servable / no live match" -> fall
    # through to the Biomni tools / browse.
    # Named exon-skipping isoforms FIRST — more specific than the generic Xena transcript matrix
    # below, which cannot answer an isoform-skip question at all when the transcript in question
    # postdates the matrix's reference annotation (see the module comment on
    # isoform_junction_resolve). Falls through to the generic transcript/gene matrix on a genuine
    # miss, so a request that isn't isoform-skip-specific is unaffected.
    ijr = isoform_junction_resolve(requirement, dest_dir, log=_log, context=context)
    if ijr is not None and ijr.ok:
        return ijr
    # GDC BEFORE Xena for clinical/biospecimen. Xena's TCGA-<PROJ>.clinical.tsv.gz is a
    # case-level mirror; it cannot separate the -01A tumour aliquot from the -11A normal
    # aliquot of the same case, which is exactly the split a tumour-vs-normal comparison
    # needs. `_pick_gdc_project` requires both a GDC/TCGA scope cue and a clinical cue, so
    # an expression requirement is untouched and still falls through to Xena below.
    gdc = gdc_resolve(requirement, dest_dir, log=_log)
    if gdc is not None and gdc.ok:
        return gdc
    xr = xena_resolve(requirement, dest_dir, log=_log)
    if xr is not None and xr.ok:
        return xr
    gr = g1k_resolve(requirement, dest_dir, log=_log)
    if gr is not None and gr.ok:
        return gr
    fr = fantom5_resolve(requirement, dest_dir, log=_log)
    if fr is not None and fr.ok:
        return fr
    hr = hocomoco_resolve(requirement, dest_dir, log=_log)
    if hr is not None and hr.ok:
        return hr
    if not available():
        return None
    tool_name = route(requirement, llm_fn=llm_fn)
    if tool_name is None:
        return None
    if not _configure_sovereign_llm(log=_log):
        _log(f"  [DB-RESOLVER] no sovereign local model configured; not calling {tool_name} "
             f"(refusing to send a query prompt to a non-local model)")
        return None
    try:
        import biomni.tool.database as DB
        fn = getattr(DB, tool_name, None)
        if fn is None:
            return None
        _log(f"  [DB-RESOLVER] {tool_name}(prompt=…) for: {requirement[:70]}")
        # Pass only kwargs the tool actually accepts — biomni's query_* signatures vary by
        # version (0.0.8's `query_gwas_catalog(prompt, endpoint, max_results)` has no `verbose`),
        # and an unexpected kwarg raises TypeError and silently drops the item to browsing.
        import inspect as _insp
        _params = _insp.signature(fn).parameters
        _kw = {"prompt": requirement}
        if "verbose" in _params:
            _kw["verbose"] = False
        result = fn(**_kw)
    except Exception as e:
        return DbResult(tool_name, requirement, ok=False, detail=f"{type(e).__name__}: {e}")

    if isinstance(result, dict) and result.get("error"):
        return DbResult(tool_name, requirement, ok=False, detail=str(result["error"])[:200])

    # A near-EMPTY payload is a MISS, not a hit. The live run staged a 306-byte Synapse response
    # as "satisfied", so the Coder ran against no samples and reported n_samples=0 — a fetch
    # failure disguised as data. Refusing it lets the item fall through to browsing instead.
    if _is_empty_payload(result):
        return DbResult(tool_name, requirement, ok=False,
                        detail="query returned no usable records (empty payload) — treated as a miss")

    # ENCODE: query_encode LOCATES the right data (verified non-empty above) but never fetches
    # it — its natural-language mode summarizes large results, stripping the download `href`.
    # Chain the missing step: re-issue Biomni's own chosen endpoint verbose (un-summarized) and
    # actually download a real peak file. A None means the endpoint shape doesn't support this
    # (not a File/Experiment search) or no qualifying file was found — fall through to staging
    # the raw metadata JSON as before, which is still useful context even without the file.
    if tool_name == "query_encode" and isinstance(result, dict):
        er = encode_resolve(requirement, result, dest_dir, log=_log)
        if er is not None and er.ok:
            return er

    # Stage the response as a file the Executor can read. A DB query returns structured JSON;
    # write it verbatim (the Coder parses it like any staged dataset).
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() else "_" for c in tool_name)
    dest = dest_dir / f"{safe}_result.json"
    try:
        dest.write_text(json.dumps(result, indent=2, default=str))
    except Exception as e:
        return DbResult(tool_name, requirement, ok=False, detail=f"write failed: {type(e).__name__}: {e}")
    n = dest.stat().st_size
    _log(f"  [DB-RESOLVER] {tool_name} -> {dest.name} ({n:,} bytes)")
    return DbResult(tool_name, requirement, ok=True, path=str(dest), n_bytes=n,
                    detail=f"served by biomni {tool_name}")

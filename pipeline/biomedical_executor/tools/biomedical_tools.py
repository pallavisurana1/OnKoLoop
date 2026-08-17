"""biomedical_tools — self-contained bundle of variant analysis functions.

This file is copied into the executor sandbox alongside the user's VCF so that
generated scripts can import and call these functions directly:

    from biomedical_tools import parse_vcf, query_clinvar, query_gnomad, score_missense

No relative imports. No Tool registration boilerplate. Just the callables.
"""

from __future__ import annotations

import csv
import json as _json
import os
import time as _time
from typing import Any, Optional

# ── Annotation cache (Phase 0.4) ───────────────────────────────────────────────
# A deterministic key-value cache over the live annotation APIs (ClinVar/gnomAD/VEP),
# keyed by (namespace, args). Fixes NCBI/gnomAD/VEP rate-limit noise, dedups repeated
# lookups within and across runs, and makes the harness reproducible. Enabled only when
# BIOEXEC_CACHE points to a writable SQLite path (else a no-op). stdlib-only so the bundle
# stays self-contained in the sandbox. Transient failures (exceptions) are NEVER cached —
# only genuine results (including a genuine "absent" None) are stored.

_CACHE_MISS = object()
_CACHE_TTL = float(os.environ.get("BIOEXEC_CACHE_TTL", 30 * 86400))  # 30 days default


def _cache_conn():
    path = os.environ.get("BIOEXEC_CACHE")
    if not path:
        return None
    try:
        import sqlite3
        conn = sqlite3.connect(path, timeout=5)
        conn.execute("CREATE TABLE IF NOT EXISTS annotations "
                     "(namespace TEXT, key TEXT, value TEXT, ts REAL, "
                     "PRIMARY KEY(namespace, key))")
        return conn
    except Exception:
        return None


def _cache_get(namespace: str, key: str):
    conn = _cache_conn()
    if conn is None:
        return _CACHE_MISS
    try:
        row = conn.execute("SELECT value, ts FROM annotations WHERE namespace=? AND key=?",
                           (namespace, str(key))).fetchone()
        if row is None:
            return _CACHE_MISS
        value, ts = row
        if _CACHE_TTL > 0 and (_time.time() - float(ts)) > _CACHE_TTL:
            return _CACHE_MISS
        return _json.loads(value)
    except Exception:
        return _CACHE_MISS
    finally:
        conn.close()


def _cache_set(namespace: str, key: str, value) -> None:
    conn = _cache_conn()
    if conn is None:
        return
    try:
        conn.execute("INSERT OR REPLACE INTO annotations(namespace, key, value, ts) VALUES(?,?,?,?)",
                     (namespace, str(key), _json.dumps(value), _time.time()))
        conn.commit()
    except Exception:
        pass
    finally:
        conn.close()


def _cached_call(namespace: str, key: str, producer):
    """Return producer() with (namespace,key) memoized. A raised exception (transient
    network/HTTP failure) is returned as None but NOT cached; a genuine result — including
    a genuine `None` (absent from the source) — is cached."""
    hit = _cache_get(namespace, key)
    if hit is not _CACHE_MISS:
        return hit
    try:
        value = producer()
    except Exception:
        return None
    _cache_set(namespace, key, value)
    return value

# ── Offline fallback tables ───────────────────────────────────────────────────
# Used when there is no network, or when the variant is not found via live APIs.
# Keyed by canonical variant ID: "chrom-pos-ref-alt" (e.g. "17-43093464-A-G").

_ALPHAMISSENSE: dict[str, float] = {
    "17-43093464-A-G": 0.971,   # BRCA1 — pathogenic
    "11-5227002-T-A":  0.402,   # HBB (HbS sickle-cell) — moderate
    "1-55039974-G-T":  0.081,   # PCSK9 — common benign
    "13-32339000-C-T": 0.553,   # BRCA2 — ambiguous (conflicting lab interpretations)
    "2-178432185-G-A": 0.118,   # TTN — common benign
}

_GNOMAD_AF: dict[str, float] = {
    "17-43093464-A-G": 0.000008,
    "11-5227002-T-A":  0.0121,
    "1-55039974-G-T":  0.214,
    "13-32339000-C-T": 0.00047,
    "2-178432185-G-A": 0.301,
    "7-117559593-G-A": 0.00012,
}

_CLINVAR: dict[str, dict] = {
    "17-43093464-A-G": {
        "clinical_significance": "Pathogenic",
        "review_status": "criteria provided, multiple submitters",
        "condition": "Hereditary breast and ovarian cancer",
    },
    "11-5227002-T-A": {
        "clinical_significance": "Pathogenic",
        "review_status": "reviewed by expert panel",
        "condition": "Sickle cell anemia",
    },
    "1-55039974-G-T": {
        "clinical_significance": "Benign",
        "review_status": "criteria provided, multiple submitters",
        "condition": "Familial hypercholesterolemia (protective)",
    },
    "13-32339000-C-T": {
        "clinical_significance": "Conflicting interpretations",
        "review_status": "criteria provided, conflicting",
        "condition": "Hereditary breast and ovarian cancer",
    },
}

# ── parse_vcf ─────────────────────────────────────────────────────────────────

def _norm_chrom(c: str) -> str:
    c = c.strip()
    return c[3:] if c.lower().startswith("chr") else c


def _variant_id(chrom: str, pos: Any, ref: str, alt: str) -> str:
    return f"{_norm_chrom(chrom)}-{pos}-{ref.upper()}-{alt.upper()}"


def _parse_vcf_lines(lines: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for line in lines:
        if not line.strip() or line.startswith("##") or line.startswith("#CHROM"):
            continue
        cols = line.rstrip("\n").split("\t")
        if len(cols) < 5:
            cols = line.split()
        if len(cols) < 5:
            continue
        chrom, pos, _id, ref, alt_field = cols[0], cols[1], cols[2], cols[3], cols[4]
        info = cols[7] if len(cols) > 7 else ""

        # Extract INFO fields that are commonly useful for pathogenicity reasoning.
        gene = ""
        extra: dict[str, str] = {}
        for field in info.split(";"):
            if "=" in field:
                k, _, v = field.partition("=")
                extra[k.upper()] = v
                if k.upper() in ("GENE", "GENEINFO"):
                    gene = v
            else:
                extra[field.upper()] = "1"

        for a in alt_field.split(","):
            record: dict[str, Any] = {
                "variant_id": _variant_id(chrom, pos, ref, a),
                "chrom": _norm_chrom(chrom),
                "pos": int(pos),
                "ref": ref.upper(),
                "alt": a.upper(),
                "gene": gene,
            }
            # Carry through any additional INFO fields (AF_EXAC, MC, CLNSIG, etc.)
            # so scripts can inspect them if present.
            for k, v in extra.items():
                if k not in record:
                    record[k] = v
            out.append(record)
    return out


def _parse_csv_lines(lines: list[str]) -> list[dict[str, Any]]:
    reader = csv.DictReader(lines)
    out: list[dict[str, Any]] = []
    for row in reader:
        row = {k.lower().strip(): (v or "").strip() for k, v in row.items()}
        chrom = row.get("chrom") or row.get("chr")
        pos, ref, alt = row.get("pos"), row.get("ref"), row.get("alt")
        if not (chrom and pos and ref and alt):
            continue
        out.append({
            "variant_id": _variant_id(chrom, pos, ref, alt),
            "chrom": _norm_chrom(chrom),
            "pos": int(pos),
            "ref": ref.upper(),
            "alt": alt.upper(),
            "gene": row.get("gene", ""),
        })
    return out


def parse_vcf(path: str) -> dict[str, Any]:
    """Parse a VCF or CSV variant file into a normalized list.

    Accepts standard VCF (#CHROM header) or a CSV with columns chrom, pos, ref, alt.
    Returns a dict with:
        variants   — list of dicts, each with: variant_id, chrom, pos, ref, alt, gene,
                     plus any INFO sub-fields present in the file (MC, AF_EXAC, CLNSIG, etc.)
        n_variants — count of variants parsed

    Example:
        result = parse_vcf("my_variants.vcf")
        for v in result["variants"]:
            print(v["variant_id"], v["chrom"], v["pos"], v.get("MC", ""))
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Variant file not found: {path}")
    with open(path) as fh:
        lines = fh.readlines()
    is_vcf = path.endswith(".vcf") or any(
        ln.startswith("#CHROM") or ln.startswith("##") for ln in lines[:5]
    )
    variants = _parse_vcf_lines(lines) if is_vcf else _parse_csv_lines(lines)
    return {"variants": variants, "n_variants": len(variants)}


# ── query_clinvar ──────────────────────────────────────────────────────────────

_EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def _normalize_sig(raw: str) -> str:
    """Normalize a raw ClinVar string to a standard ACMG 5-tier value.

    ClinVar returns compound strings like "Pathogenic/Likely pathogenic" or
    "Benign/Likely benign". Resolve to the most pathogenically severe tier so
    downstream code can use simple equality checks against standard values:
    Pathogenic | Likely pathogenic | Uncertain significance |
    Likely benign | Benign | Conflicting interpretations | not_in_clinvar
    """
    s = raw.lower()
    if "pathogenic" in s and "benign" not in s:
        return "Pathogenic" if "likely" not in s or "pathogenic/likely" in s else "Likely pathogenic"
    if "benign" in s and "pathogenic" not in s:
        return "Benign" if "likely" not in s or "benign/likely" in s else "Likely benign"
    if "conflicting" in s:
        return "Conflicting interpretations"
    if "uncertain" in s or "vus" in s:
        return "Uncertain significance"
    return raw


def _live_clinvar(chrom: str, pos: int, ref: str, alt: str) -> Optional[dict[str, Any]]:
    """Hit the NCBI ClinVar E-utilities API to get a clinical classification.

    Uses esearch to find ClinVar record IDs at the given chromosome + position,
    then esummary to fetch the germline_classification from the first matching record.
    Returns None if the variant is not found or the network call fails.
    """
    if os.environ.get("BIOEXEC_OFFLINE") == "1":
        return None

    def _producer():
        import requests  # ImportError propagates -> not cached
        params = {"db": "clinvar", "retmode": "json"}
        if os.environ.get("NCBI_API_KEY"):
            params["api_key"] = os.environ["NCBI_API_KEY"]
        # [Chromosome] and [Base Position] are the correct ClinVar E-utilities field qualifiers.
        term = f"{chrom}[Chromosome] AND {pos}[Base Position]"
        es = requests.get(f"{_EUTILS}/esearch.fcgi",
                          params={**params, "term": term, "retmax": "5"}, timeout=15)
        es.raise_for_status()   # HTTP/network error propagates -> not cached
        ids = es.json().get("esearchresult", {}).get("idlist", [])
        if not ids:
            return None         # genuine: no ClinVar record -> cached as absent
        su = requests.get(f"{_EUTILS}/esummary.fcgi",
                          params={**params, "id": ",".join(ids)}, timeout=15)
        su.raise_for_status()
        res = su.json().get("result", {})
        for uid in res.get("uids", []):
            rec = res.get(uid, {})
            germ = rec.get("germline_classification", {})
            sig = germ.get("description") or rec.get("clinical_significance", {}).get("description")
            if sig:
                return {"clinical_significance": sig,
                        "review_status": germ.get("review_status", ""),
                        "condition": "", "clinvar_uid": uid}
        return None

    return _cached_call("clinvar", f"{chrom}-{pos}-{ref}-{alt}", _producer)


def query_clinvar(
    variant_id: str,
    chrom: str = "",
    pos: int = 0,
    ref: str = "",
    alt: str = "",
) -> dict[str, Any]:
    """Look up the ClinVar germline clinical classification for a variant.

    Tries the live NCBI ClinVar E-utilities API first (needs internet), then falls
    back to a small bundled table. Pass chrom + pos to enable the live lookup.

    Returns a dict with:
        variant_id            — the variant_id you passed in
        clinical_significance — "Pathogenic", "Likely pathogenic", "Benign",
                                "Uncertain significance", "Conflicting interpretations",
                                or "not_in_clinvar"
        review_status         — ClinVar review star level / description
        condition             — associated disease name (if available)
        source                — "clinvar_eutils" | "offline_table" | "not_found"

    Example:
        for v in variants:
            cv = query_clinvar(v["variant_id"], v["chrom"], v["pos"], v["ref"], v["alt"])
            print(v["variant_id"], cv["clinical_significance"])
    """
    rec = None
    if chrom and pos:
        rec = _live_clinvar(chrom, int(pos), ref, alt)
    source = "clinvar_eutils"

    if rec is None:
        off = _CLINVAR.get(variant_id)
        if off is not None:
            rec = dict(off)
            source = "offline_table"

    if rec is None:
        return {
            "variant_id": variant_id,
            "clinical_significance": "not_in_clinvar",
            "review_status": "",
            "condition": "",
            "source": "not_found",
        }

    rec["clinical_significance"] = _normalize_sig(rec.get("clinical_significance", ""))
    rec.update({"variant_id": variant_id, "source": source})
    return rec


# ── query_gnomad ───────────────────────────────────────────────────────────────

_GNOMAD_API = "https://gnomad.broadinstitute.org/api"
_GNOMAD_QUERY = """
query($q: String!, $ds: DatasetId!) {
  variant(variantId: $q, dataset: $ds) { genome { af } exome { af } }
}
"""


def _live_gnomad_af(variant_id: str, dataset: str = "gnomad_r4") -> Optional[float]:
    """Post a GraphQL query to gnomAD for the allele frequency of a variant.

    gnomAD uses the same chrom-pos-ref-alt format as our variant_id.
    Returns the max of genome AF and exome AF (whichever is higher), or None.
    """
    if os.environ.get("BIOEXEC_OFFLINE") == "1":
        return None

    def _producer():
        import requests
        r = requests.post(_GNOMAD_API,
                          json={"query": _GNOMAD_QUERY, "variables": {"q": variant_id, "ds": dataset}},
                          timeout=20)
        r.raise_for_status()
        v = (r.json().get("data") or {}).get("variant")
        if not v:
            return None
        afs = [src["af"] for src in (v.get("genome"), v.get("exome"))
               if src and src.get("af") is not None]
        return max(afs) if afs else None

    return _cached_call("gnomad_af", f"{variant_id}:{dataset}", _producer)


def query_gnomad(variant_id: str) -> dict[str, Any]:
    """Look up the population allele frequency (gnomAD) for a variant.

    High allele frequency is strong evidence against pathogenicity: a variant seen
    in 5%+ of the healthy population cannot be the sole cause of a rare disease.

    Returns a dict with:
        variant_id       — the variant_id you passed in
        allele_frequency — float (fraction of population carrying the variant), or None
        frequency_band   — "common" (>=5%), "low_freq" (0.1–5%), "rare" (<0.1%), "absent"
        source           — "gnomad_api" | "offline_table" | "not_found"

    Example:
        gn = query_gnomad(v["variant_id"])
        print(gn["allele_frequency"], gn["frequency_band"])
    """
    af = _live_gnomad_af(variant_id)
    source = "gnomad_api"

    if af is None:
        af = _GNOMAD_AF.get(variant_id)
        source = "offline_table" if af is not None else "not_found"

    band = (
        "absent" if af is None else
        "common" if af >= 0.05 else
        "low_freq" if af >= 0.001 else
        "rare"
    )
    return {
        "variant_id": variant_id,
        "allele_frequency": af,
        "frequency_band": band,
        "source": source,
    }


# ── score_missense ─────────────────────────────────────────────────────────────

def _am_interpret(score: float) -> str:
    if score >= 0.564:
        return "likely_pathogenic"
    if score <= 0.340:
        return "likely_benign"
    return "ambiguous"


def _ensembl_vep_score(chrom: str, pos: int, ref: str, alt: str) -> Optional[float]:
    """Query the Ensembl VEP REST API for the AlphaMissense pathogenicity score.

    Passes the variant in HGVS notation (e.g. "17:g.43093464A>G") to
    https://rest.ensembl.org/vep/human/hgvs/{hgvs} and returns the first
    alphamissense_score found in any transcript_consequence.
    Returns None if the variant is non-missense, not annotated, or the call fails.
    """
    if os.environ.get("BIOEXEC_OFFLINE") == "1":
        return None

    chrom_clean = chrom[3:] if chrom.lower().startswith("chr") else chrom
    hgvs = f"{chrom_clean}:g.{pos}{ref}>{alt}"

    def _producer():
        import requests
        # AlphaMissense is NOT in the default VEP output — it must be requested explicitly.
        r = requests.get(f"https://rest.ensembl.org/vep/human/hgvs/{hgvs}",
                         params={"AlphaMissense": 1},
                         headers={"Content-Type": "application/json"}, timeout=25)
        r.raise_for_status()   # non-200 -> exception -> not cached (transient)
        for hit in r.json():
            for tc in hit.get("transcript_consequences", []):
                # Field name varies by VEP version: alphamissense_score or am_pathogenicity.
                score = tc.get("alphamissense_score")
                if score is None:
                    score = tc.get("am_pathogenicity")
                if score is not None:
                    return float(score)
        return None            # genuine: no AlphaMissense for this variant -> cached

    return _cached_call("vep_score", hgvs, _producer)


def classify_variant(
    clinical_significance: str,
    allele_frequency: Optional[float] = None,
    missense_score: Optional[float] = None,
) -> str:
    """Reduce multi-evidence to a binary Pathogenic / Benign / Uncertain call.

    Rules (applied in order — first match wins):
      1. ClinVar Pathogenic or Likely pathogenic → Pathogenic
      2. ClinVar Benign or Likely benign         → Benign
      3. AlphaMissense score >= 0.564            → Pathogenic
      4. AlphaMissense score <= 0.340            → Benign
      5. gnomAD allele_frequency > 0.01 (>1%)   → Benign  (too common for rare disease)
      6. Everything else                         → Uncertain

    Example:
        call = classify_variant(
            cv["clinical_significance"],
            gn["allele_frequency"],
            ms["score"],
        )
    """
    sig = clinical_significance.lower()
    if "pathogenic" in sig and "benign" not in sig:
        return "Pathogenic"
    if "benign" in sig and "pathogenic" not in sig:
        return "Benign"
    if missense_score is not None and missense_score >= 0.564:
        return "Pathogenic"
    if missense_score is not None and missense_score <= 0.340:
        return "Benign"
    if allele_frequency is not None and allele_frequency > 0.01:
        return "Benign"
    return "Uncertain"


def score_missense(variant_id: str, ref: str = "", alt: str = "",
                   consequence: str = "") -> dict[str, Any]:
    """Score a missense variant's pathogenicity using AlphaMissense (0–1).

    AlphaMissense (Google DeepMind, 2023) predicts whether a single amino acid
    substitution is harmful. **Only applies to missense variants** — pass the known
    `consequence` (e.g. from annotate_consequence) and non-missense variants return
    `not_applicable` immediately, without a wasted VEP call.
    Thresholds: >=0.564 → likely pathogenic, <=0.340 → likely benign.

    Lookup order: consequence gate → offline table → Ensembl VEP REST API → score_unavailable.

    Returns a dict with:
        variant_id — the variant_id you passed in
        score      — float 0–1, or None if unavailable
        call       — "likely_pathogenic" | "ambiguous" | "likely_benign"
                     | "not_applicable" (non-missense / indels) | "score_unavailable"
        source     — "alphamissense_table" | "ensembl_vep" | "consequence" | "rule" | "not_found"

    Example:
        ms = score_missense(v["variant_id"], consequence="stop_gained")
        print(ms["score"], ms["call"])   # -> None not_applicable
    """
    # If the consequence is known and it is not missense, AlphaMissense does not apply.
    if consequence and "missense" not in consequence.strip().lower():
        return {
            "variant_id": variant_id, "score": None, "call": "not_applicable",
            "source": "consequence",
            "note": f"{consequence}: AlphaMissense only scores missense substitutions",
        }

    parts = variant_id.split("-")
    if len(parts) == 4:
        chrom, pos_str = parts[0], parts[1]
        ref = ref or parts[2]
        alt = alt or parts[3]
    else:
        chrom, pos_str = "", "0"

    if ref and alt:
        is_snv = len(ref) == 1 and len(alt) == 1 and ref.upper() != alt.upper()
        if not is_snv:
            return {
                "variant_id": variant_id,
                "score": None,
                "call": "not_applicable",
                "source": "rule",
                "note": "AlphaMissense only scores single-nucleotide missense — not indels",
            }

    if variant_id in _ALPHAMISSENSE:
        score = float(_ALPHAMISSENSE[variant_id])
        return {
            "variant_id": variant_id,
            "score": round(score, 3),
            "call": _am_interpret(score),
            "source": "alphamissense_table",
        }

    if chrom and pos_str.isdigit():
        live = _ensembl_vep_score(chrom, int(pos_str), ref, alt)
        if live is not None:
            return {
                "variant_id": variant_id,
                "score": round(live, 3),
                "call": _am_interpret(live),
                "source": "ensembl_vep",
            }

    return {
        "variant_id": variant_id,
        "score": None,
        "call": "score_unavailable",
        "source": "not_found",
        "note": "Not in offline table; Ensembl VEP returned no AlphaMissense score",
    }


# ── ACMG/AMP classification (Richards et al. 2015) ──────────────────────────────
# A FROZEN, VETTED tool (Development_Path.md P3, tier-1): deterministic, no network.
# `acmg_combine` encodes the authoritative ACMG/AMP 2015 Table 5 combining rules and is
# validated by tools/test_acmg.py against that table. The evidence->criteria thresholds
# below are the standard automatable subset (know-how, made explicit and tunable).
#
# This is the LEAKAGE-FREE classification path: it reasons from primary evidence
# (molecular consequence + gnomAD allele frequency + AlphaMissense) and NEVER looks up
# ClinVar. Do NOT let the coding agent regenerate this on the fly — regenerating it
# forfeits the validation that makes it trustworthy.

import re as _re

# Evidence -> criteria thresholds (know-how; tunable knobs, documented):
_ACMG_BA1_AF = 0.05      # >=5%  population frequency -> stand-alone benign (BA1)
_ACMG_BS1_AF = 0.01      # >=1% (but <5%)            -> strong benign (BS1)
_ACMG_PM2_AF = 0.0001    # absent / <0.01%           -> moderate pathogenic (PM2)
_ACMG_PP3_AM = 0.564     # AlphaMissense >= this     -> computational pathogenic (PP3)
_ACMG_BP4_AM = 0.340     # AlphaMissense <= this     -> computational benign (BP4)
# NOTE: ClinGen SVI (2020) recommends applying PM2 at *Supporting* strength; we keep it
# at the 2015 Moderate strength for consistency with the Table-5 gold standard. To switch,
# have acmg_criteria_from_evidence() append "PM2_Supporting" instead of "PM2".

_ACMG_LOF_CONSEQUENCES = {
    "stop_gained", "frameshift_variant", "splice_donor_variant",
    "splice_acceptor_variant", "start_lost", "transcript_ablation",
}

# Criterion base-code -> (side, strength). An optional "_Strength" suffix overrides the
# strength, e.g. "PM2_Supporting" or "PVS1_Moderate" (ClinGen SVI strength modulation).
_ACMG_BASE = {
    "PVS": ("P", "very_strong"), "PS": ("P", "strong"),
    "PM": ("P", "moderate"), "PP": ("P", "supporting"),
    "BA": ("B", "stand_alone"), "BS": ("B", "strong"), "BP": ("B", "supporting"),
}
_ACMG_STRENGTHS = {"very_strong", "strong", "moderate", "supporting", "stand_alone"}


def _acmg_parse_criterion(code: str) -> tuple[str, str]:
    """'PM2' or 'PM2_Supporting' -> (side, strength). Raises ValueError on unknown code."""
    base, _, override = code.strip().partition("_")
    m = _re.match(r"[A-Za-z]+", base)
    key = m.group(0).upper() if m else ""
    if key not in _ACMG_BASE:
        raise ValueError(f"Unknown ACMG criterion '{code}'")
    side, strength = _ACMG_BASE[key]
    if override:
        ov = override.strip().lower()
        if ov not in _ACMG_STRENGTHS:
            raise ValueError(f"Unknown strength override in '{code}'")
        strength = ov
    return side, strength


def _acmg_pathogenic_tier(pvs: int, ps: int, pm: int, pp: int) -> Optional[str]:
    """ACMG/AMP 2015 Table 5 — pathogenic side. Returns Pathogenic | Likely pathogenic | None."""
    # Pathogenic
    if pvs >= 1 and (ps >= 1 or pm >= 2 or (pm >= 1 and pp >= 1) or pp >= 2):
        return "Pathogenic"
    if ps >= 2:
        return "Pathogenic"
    if ps == 1 and (pm >= 3 or (pm >= 2 and pp >= 2) or (pm >= 1 and pp >= 4)):
        return "Pathogenic"
    # Likely pathogenic
    if pvs >= 1 and pm >= 1:
        return "Likely pathogenic"
    if ps == 1 and 1 <= pm <= 2:
        return "Likely pathogenic"
    if ps == 1 and pp >= 2:
        return "Likely pathogenic"
    if pm >= 3:
        return "Likely pathogenic"
    if pm == 2 and pp >= 2:
        return "Likely pathogenic"
    if pm == 1 and pp >= 4:
        return "Likely pathogenic"
    return None


def _acmg_benign_tier(ba: int, bs: int, bp: int) -> Optional[str]:
    """ACMG/AMP 2015 Table 5 — benign side. Returns Benign | Likely benign | None."""
    if ba >= 1 or bs >= 2:
        return "Benign"
    if (bs == 1 and bp >= 1) or bp >= 2:
        return "Likely benign"
    return None


def acmg_combine(criteria: list) -> dict[str, Any]:
    """Apply the ACMG/AMP 2015 combining rules (Table 5) to a list of met criteria.

    THE frozen vetted core — pure, deterministic, no network. Validated by test_acmg.py.

    criteria: list of codes, e.g. ["PVS1", "PM2", "PP3"], with optional strength override
              suffix ("PM2_Supporting"). Unknown codes raise ValueError.

    Returns:
        classification — ACMG 5-tier (Pathogenic | Likely pathogenic |
                         Uncertain significance | Likely benign | Benign)
        binary         — Pathogenic | Benign | Uncertain
        criteria       — the (normalized) criteria that were applied
        counts         — {pathogenic:{...}, benign:{...}} strength tallies
        rationale      — which combining outcome fired
    """
    p = {"very_strong": 0, "strong": 0, "moderate": 0, "supporting": 0}
    b = {"stand_alone": 0, "strong": 0, "supporting": 0}
    normalized = []
    for c in criteria or []:
        side, strength = _acmg_parse_criterion(c)
        (p if side == "P" else b)[strength] += 1
        normalized.append(c.strip())

    path = _acmg_pathogenic_tier(p["very_strong"], p["strong"], p["moderate"], p["supporting"])
    ben = _acmg_benign_tier(b["stand_alone"], b["strong"], b["supporting"])

    if path and ben:
        classification, why = "Uncertain significance", "contradictory pathogenic and benign criteria"
    elif path:
        classification, why = path, "meets ACMG pathogenic combining rule"
    elif ben:
        classification, why = ben, "meets ACMG benign combining rule"
    else:
        classification, why = "Uncertain significance", "criteria insufficient for a benign or pathogenic call"

    binary = ("Pathogenic" if classification in ("Pathogenic", "Likely pathogenic")
              else "Benign" if classification in ("Benign", "Likely benign")
              else "Uncertain")
    return {"classification": classification, "binary": binary, "criteria": normalized,
            "counts": {"pathogenic": p, "benign": b}, "rationale": why}


def acmg_criteria_from_evidence(consequence: str = "", gnomad_af: Optional[float] = None,
                                alphamissense_score: Optional[float] = None,
                                gene_lof_intolerant: bool = False) -> list:
    """Map primary, LEAKAGE-FREE evidence to the automatable ACMG criteria subset.

    Uses molecular consequence + gnomAD AF + AlphaMissense — NOT ClinVar labels. Only
    the criteria we can derive without expert curation are emitted:
        PVS1  — null variant (LOF) in a gene where LOF is a known disease mechanism
        BA1   — allele frequency >= 5% (stand-alone benign)
        BS1   — allele frequency >= 1% (strong benign)
        PM2   — absent / <0.01% in gnomAD (moderate pathogenic)
        PP3   — AlphaMissense >= 0.564 (computational pathogenic)
        BP4   — AlphaMissense <= 0.340 (computational benign)
    """
    crit: list[str] = []
    cons = (consequence or "").strip().lower()
    if cons in _ACMG_LOF_CONSEQUENCES and gene_lof_intolerant:
        crit.append("PVS1")
    if gnomad_af is not None and gnomad_af >= _ACMG_BA1_AF:
        crit.append("BA1")
    elif gnomad_af is not None and gnomad_af >= _ACMG_BS1_AF:
        crit.append("BS1")
    elif gnomad_af is None or gnomad_af < _ACMG_PM2_AF:
        crit.append("PM2")
    if alphamissense_score is not None:
        if alphamissense_score >= _ACMG_PP3_AM:
            crit.append("PP3")
        elif alphamissense_score <= _ACMG_BP4_AM:
            crit.append("BP4")
    return crit


def acmg_classify(consequence: str = "", gnomad_af: Optional[float] = None,
                  alphamissense_score: Optional[float] = None,
                  gene_lof_intolerant: bool = False) -> dict[str, Any]:
    """Leakage-free ACMG/AMP classification from primary evidence (NO ClinVar lookup).

    Maps molecular consequence + gnomAD allele frequency + AlphaMissense score to ACMG
    criteria, then applies the 2015 combining rules. This is the leakage-free replacement
    for the query_clinvar -> classify_variant path, for use in benchmarking (see
    docs/Validation_Protocol.md §6).

    Example:
        r = acmg_classify(consequence="stop_gained", gnomad_af=None,
                          alphamissense_score=None, gene_lof_intolerant=True)
        print(r["classification"], r["binary"], r["criteria"])
        # -> Likely pathogenic Pathogenic ['PVS1', 'PM2']

    Returns the acmg_combine() dict plus an "evidence" echo of the inputs.
    """
    crit = acmg_criteria_from_evidence(consequence, gnomad_af, alphamissense_score, gene_lof_intolerant)
    out = acmg_combine(crit)
    out["evidence"] = {
        "consequence": consequence, "gnomad_af": gnomad_af,
        "alphamissense_score": alphamissense_score, "gene_lof_intolerant": gene_lof_intolerant,
    }
    return out


# ── annotate_consequence ────────────────────────────────────────────────────────
# Molecular consequence (SO term) for a variant — feeds ACMG PVS1. Live Ensembl VEP,
# with a deterministic offline indel-length heuristic as fallback. NOT the pathogenicity
# label; this is evidence, so it is leakage-free to use in a reasoning benchmark.

def _ensembl_vep_consequence(chrom: str, pos: int, ref: str, alt: str) -> Optional[str]:
    """Ensembl VEP REST -> most_severe_consequence (SO term). None on failure/offline."""
    if os.environ.get("BIOEXEC_OFFLINE") == "1":
        return None
    chrom_clean = chrom[3:] if str(chrom).lower().startswith("chr") else chrom
    hgvs = f"{chrom_clean}:g.{pos}{ref}>{alt}"

    def _producer():
        import requests
        r = requests.get(f"https://rest.ensembl.org/vep/human/hgvs/{hgvs}",
                         headers={"Content-Type": "application/json"}, timeout=20)
        r.raise_for_status()
        data = r.json()
        if isinstance(data, list) and data:
            return data[0].get("most_severe_consequence")
        return None

    return _cached_call("vep_consequence", hgvs, _producer)


# ClinVar/legacy consequence vocabulary -> SO/VEP standard terms (so 'MC' hints are usable).
_SO_TERM_NORMALIZE = {
    "nonsense": "stop_gained",
    "initiator_codon_variant": "start_lost",
    "stop_gain": "stop_gained",
}


def _normalize_consequence_term(term: str) -> str:
    t = (term or "").strip().lower().replace(" ", "_")
    return _SO_TERM_NORMALIZE.get(t, t)


def _offline_consequence(ref: str, alt: str) -> Optional[str]:
    """Deterministic partial annotation without a reference genome: indels by length.
    SNV consequence needs codon context and is unknowable offline (returns None)."""
    ref, alt = (ref or "").upper(), (alt or "").upper()
    if not ref or not alt:
        return None
    if len(ref) == 1 and len(alt) == 1 and ref != alt:
        return None  # SNV — unknown offline
    diff = abs(len(ref) - len(alt))
    if diff == 0:
        return None  # MNV / complex — unknown offline
    if diff % 3 != 0:
        return "frameshift_variant"
    return "inframe_deletion" if len(ref) > len(alt) else "inframe_insertion"


def annotate_consequence(variant_id: str, chrom: str = "", pos: int = 0,
                         ref: str = "", alt: str = "", consequence_hint: str = "") -> dict[str, Any]:
    """Molecular consequence (SO term) for a variant, for ACMG PVS1 / evidence.

    Order: caller hint (e.g. the VCF 'MC' field, 'SO:xxxx|term' or plain term) ->
    live Ensembl VEP (most_severe_consequence) -> offline indel length heuristic.

    Returns:
        consequence — SO term (e.g. missense_variant, stop_gained), or "unknown"
        is_lof      — True if it is a loss-of-function class used by ACMG PVS1
        source      — hint | ensembl_vep | offline_heuristic | not_found
    """
    if not (chrom and pos and ref and alt):
        parts = variant_id.split("-")
        if len(parts) == 4:
            chrom = chrom or parts[0]
            if not pos and str(parts[1]).isdigit():
                pos = int(parts[1])
            ref = ref or parts[2]
            alt = alt or parts[3]

    cons, source = "", "not_found"
    if consequence_hint:
        h = consequence_hint.strip()
        # A multi-consequence field ("SO:x|termA,SO:y|termB") -> take the first (most severe).
        h = h.split(",")[0]
        if "|" in h:
            h = h.split("|")[-1]
        cons, source = _normalize_consequence_term(h), "hint"
    if not cons and chrom and pos:
        live = _ensembl_vep_consequence(str(chrom), int(pos), ref, alt)
        if live:
            cons, source = live, "ensembl_vep"
    if not cons:
        off = _offline_consequence(ref, alt)
        if off:
            cons, source = off, "offline_heuristic"

    return {"variant_id": variant_id, "consequence": cons or "unknown",
            "is_lof": cons in _ACMG_LOF_CONSEQUENCES, "source": source}


# ── gene_lof_intolerance ────────────────────────────────────────────────────────
# Is loss-of-function an established disease mechanism for this gene? (gates ACMG PVS1)
# Primary: a small CURATED table (ClinGen dosage / OMIM knowledge — the truth). Fallback:
# live gnomAD gene constraint (pLI >= 0.9 or LOEUF < 0.35 => intolerant — a proxy).
# NOTE: gnomAD population constraint != clinical LOF mechanism (e.g. BRCA1 has low pLI but
# LOF is clearly pathogenic), so the curated boolean wins when present.

_GENE_LOF_MECHANISM: dict[str, bool] = {
    "BRCA1": True, "BRCA2": True, "TP53": True, "PTEN": True, "APC": True,
    "MLH1": True, "MSH2": True, "MSH6": True, "PMS2": True, "NF1": True,
    "NF2": True, "RB1": True, "VHL": True, "DMD": True, "SCN1A": True, "MECP2": True,
    "TTN": False, "PCSK9": False,   # LOF tolerated / not a haploinsufficiency-disease gene
}

_GNOMAD_GENE_QUERY = """
query($g: String!) {
  gene(gene_symbol: $g, reference_genome: GRCh38) {
    gnomad_constraint { pli oe_lof_upper }
  }
}
"""


def _live_gnomad_constraint(gene: str) -> Optional[dict[str, Any]]:
    """gnomAD GraphQL gene constraint -> {pli, loeuf}. None on failure/offline."""
    if os.environ.get("BIOEXEC_OFFLINE") == "1":
        return None

    def _producer():
        import requests
        r = requests.post(_GNOMAD_API,
                          json={"query": _GNOMAD_GENE_QUERY, "variables": {"g": gene}},
                          timeout=20)
        r.raise_for_status()
        g = (r.json().get("data") or {}).get("gene") or {}
        con = g.get("gnomad_constraint") or {}
        if con.get("pli") is None and con.get("oe_lof_upper") is None:
            return None
        return {"pli": con.get("pli"), "loeuf": con.get("oe_lof_upper")}

    return _cached_call("gnomad_constraint", (gene or "").strip().upper(), _producer)


def gene_lof_intolerance(gene: str) -> dict[str, Any]:
    """Whether loss-of-function is an established disease mechanism for a gene (ACMG PVS1 gate).

    Returns:
        gene           — normalized symbol
        lof_intolerant — True | False | None (unknown)
        pli, loeuf     — gnomAD constraint metrics when the live path is used
        source         — curated_table | gnomad_constraint | unknown | no_gene
    """
    g = (gene or "").strip().upper()
    if not g:
        return {"gene": gene, "lof_intolerant": None, "pli": None, "loeuf": None, "source": "no_gene"}
    if g in _GENE_LOF_MECHANISM:
        return {"gene": g, "lof_intolerant": _GENE_LOF_MECHANISM[g],
                "pli": None, "loeuf": None, "source": "curated_table"}
    con = _live_gnomad_constraint(g)
    if con is not None:
        pli, loeuf = con.get("pli"), con.get("loeuf")
        intolerant = (pli is not None and pli >= 0.9) or (loeuf is not None and loeuf < 0.35)
        return {"gene": g, "lof_intolerant": intolerant, "pli": pli, "loeuf": loeuf, "source": "gnomad_constraint"}
    return {"gene": g, "lof_intolerant": None, "pli": None, "loeuf": None, "source": "unknown"}


# ── acmg_pipeline ───────────────────────────────────────────────────────────────

def acmg_pipeline(variant_id: str, chrom: str = "", pos: int = 0, ref: str = "",
                  alt: str = "", gene: str = "", consequence_hint: str = "") -> dict[str, Any]:
    """End-to-end LEAKAGE-FREE ACMG classification for one variant (NEVER queries ClinVar).

    Chains annotate_consequence + gene_lof_intolerance + query_gnomad + score_missense
    -> acmg_classify. This is the recommended one-shot leakage-free classifier for the
    validation harness (docs/Validation_Protocol.md §6).

    Returns the acmg_classify() dict, with evidence sources filled in.
    """
    cons = annotate_consequence(variant_id, chrom, pos, ref, alt, consequence_hint)
    glof = gene_lof_intolerance(gene)
    gn = query_gnomad(variant_id)
    ms = score_missense(variant_id, ref, alt, consequence=cons["consequence"])
    result = acmg_classify(
        consequence=cons["consequence"],
        gnomad_af=gn["allele_frequency"],
        alphamissense_score=ms.get("score"),
        gene_lof_intolerant=bool(glof["lof_intolerant"]),
    )
    result["evidence"].update({
        "consequence": cons["consequence"], "consequence_source": cons["source"],
        "gene": glof["gene"], "gene_lof_source": glof["source"],
        "gnomad_source": gn["source"], "alphamissense_source": ms.get("source"),
    })
    return result


# ── Galaxy hybrid (HYP-23) ──────────────────────────────────────────────────────
# The Coder writes glue in Python and delegates HEAVY STANDARD STEPS to Galaxy, where the
# data lives. This is the resolution of D3: neither pure codegen (which reimplements DESeq2)
# nor a pure Galaxy executor (which cannot write the bespoke tertile/join/decision glue that
# is half of any real claim test, and scored 0/3 as a sole executor). The Coder is the right
# driver because it already inspects data and iterates on errors — and it skips Galaxy for
# trivial glue (`df.loc['LDHC']`).
#
# Self-contained by necessity: this bundle is copied into the sandbox as a lone file, so it
# imports `bioblend` lazily (an installed package, like `requests` elsewhere here) rather than
# the sibling galaxy client. Talks to $GALAXY_URL — which in a sovereign deployment is
# localhost, the ONLY host the sandbox netguard permits, so a hybrid step cannot silently
# egress data. Job state is the verdict, matching the rest of the Galaxy layer.

_GALAXY_TERMINAL_OK = "ok"
_GALAXY_TERMINAL_BAD = frozenset({"error", "deleted", "paused"})


def _galaxy_instance():
    """Connect to the configured Galaxy. Raises a clear error when it is unreachable/unset."""
    url = (os.environ.get("GALAXY_URL") or "").rstrip("/")
    if not url:
        raise RuntimeError("galaxy_run: no GALAXY_URL set (a self-hosted Galaxy is required)")
    try:
        from bioblend.galaxy import GalaxyInstance
    except ImportError as e:
        raise RuntimeError("galaxy_run: bioblend is not installed in this environment") from e
    return GalaxyInstance(url=url, key=os.environ.get("GALAXY_API_KEY") or "")


def galaxy_available() -> bool:
    """True when a Galaxy server is configured AND reachable — so generated code can branch
    (use a Galaxy tool if up, else fall through to local primitives / its own glue) without
    a try/except around every call."""
    if not (os.environ.get("GALAXY_URL") or "").strip():
        return False
    try:
        _galaxy_instance().config.get_version()
        return True
    except Exception:
        return False


def galaxy_find_tool(query: str, *, dataset_ext: str = "", limit: int = 10) -> list:
    """Search the Galaxy tool registry for a vetted tool matching `query`.

    Returns a list of {id, name, description, accepted_datatypes} dicts, best-first. When
    `dataset_ext` is given (e.g. "tabular", "vcf", "h5ad"), tools that cannot consume that
    datatype are dropped — so the caller does not pick a tool that will reject its input.
    NEVER assume the top hit is right (a search for "samtools" returns samtools_stats first);
    read the descriptions/datatypes and choose. Returns [] when Galaxy is unavailable, so
    generated code can fall through to local primitives.

    Matching is case-INSENSITIVE and substring-based. `gi.tools.get_tools(name=...)` is not
    usable here: bioblend implements it as an exact, case-sensitive `==` on the display name
    and never sends Galaxy's `q=` parameter, so `deseq2` found nothing while `DESeq2` found
    16. The search logic is duplicated from galaxy/bioblend_client.py rather than imported,
    because this module is copied into the sandbox as a single file and must not import
    `..galaxy` (asserted by test_analysis_artifacts.py).
    """
    try:
        gi = _galaxy_instance()
    except Exception:
        return []
    needle = (query or "").strip()
    low = needle.lower()
    hits = []
    if needle:
        try:                                      # Galaxy's own ranked search
            raw = gi.tools._get(params={"q": needle})
            if isinstance(raw, dict):
                raw = raw.get("hits") or raw.get("tools") or []
            hits = [h for h in (raw or []) if isinstance(h, dict)]
        except Exception:
            hits = []
        if not hits:                              # case-folded scan over the full registry
            try:
                hits = [t for t in (gi.tools.get_tools() or [])
                        if isinstance(t, dict)
                        and (low in str(t.get("name", "")).lower()
                             or low in str(t.get("id", "")).lower()
                             or low in str(t.get("description", "")).lower())]
            except Exception:
                return []
    out = []
    for t in hits[: max(limit * 3, limit)]:
        tid = t.get("id", "")
        accepted: list = []
        if dataset_ext:
            try:
                detail = gi.tools.show_tool(tid, io_details=True) or {}
                for inp in detail.get("inputs", []) or []:
                    exts = inp.get("extensions") or inp.get("edam_formats") or []
                    accepted.extend(exts if isinstance(exts, list) else [exts])
                accepted = [str(x).lower() for x in accepted]
                if accepted and dataset_ext.lower() not in accepted and "data" not in accepted:
                    continue                      # this tool cannot consume the input — skip it
            except Exception:
                pass
        out.append({"id": tid, "name": t.get("name", ""),
                    "description": (t.get("description") or "")[:200],
                    "accepted_datatypes": sorted(set(accepted))})
        if len(out) >= limit:
            break
    return out


def galaxy_new_history(name: str = "bioexec-run", gi=None) -> str:
    """Create a Galaxy history to hold this run's datasets. Returns the history id."""
    gi = gi or _galaxy_instance()
    return (gi.histories.create_history(name=name) or {}).get("id", "")


def galaxy_stage_file(history_id: str, path: str, gi=None) -> str:
    """Upload a LOCAL file into Galaxy so a Galaxy tool can consume it. Returns the dataset id.

    Use this for a file already on disk in the sandbox; use `galaxy_import_url` when Galaxy can
    fetch the bytes itself (preferred — the bytes then never pass through this process)."""
    gi = gi or _galaxy_instance()
    data = gi.tools.upload_file(path, history_id)
    outputs = (data or {}).get("outputs") or []
    if not outputs:
        raise RuntimeError(f"galaxy_stage_file: upload returned no dataset ({str(data)[:200]})")
    return outputs[0].get("id", "")


def galaxy_import_url(history_id: str, url: str, gi=None) -> str:
    """Have Galaxy fetch a dataset by URL (bytes never touch this process). Returns dataset id."""
    gi = gi or _galaxy_instance()
    data = gi.tools.put_url(content=url, history_id=history_id,
                            file_name=url.rsplit("/", 1)[-1] or "imported",
                            auto_decompress=True)
    outputs = (data or {}).get("outputs") or []
    if not outputs:
        raise RuntimeError(f"galaxy_import_url: no dataset returned ({str(data)[:200]})")
    return outputs[0].get("id", "")


def galaxy_run(tool_id: str, history_id: str, inputs: dict, *, gi=None,
               download_dir: Optional[str] = None, timeout: float = 1800.0) -> dict:
    """Run ONE Galaxy tool by resolved id and block on its job. Job state IS the verdict.

    `inputs` are the tool's parameters, with data inputs given as `{"src": "hda", "id": ds_id}`
    — the data stays in Galaxy, referenced by id. The CALLER chooses the exact `tool_id`
    (resolve it with the client's `applicable_tools`, never the top hit for a suite name).

    Returns `{ok, state, outputs: [{id,name,ext}], stderr, downloaded: {name: path}}`. When
    `download_dir` is set, `ok` outputs are downloaded so the Coder's glue can read them.
    """
    gi = gi or _galaxy_instance()
    submitted = gi.tools.run_tool(history_id, tool_id, inputs or {})
    jobs = (submitted or {}).get("jobs") or []
    if not jobs:
        raise RuntimeError(f"galaxy_run: {tool_id} returned no job")
    job_id = jobs[0]["id"]
    outputs = [{"id": o.get("id"), "name": o.get("name"), "ext": o.get("extension")}
               for o in (submitted.get("outputs") or [])]
    state = str((gi.jobs.wait_for_job(job_id, maxwait=timeout, check=False) or {}).get("state",
                                                                                       "unknown"))
    result = {"ok": state == _GALAXY_TERMINAL_OK, "state": state, "job_id": job_id,
              "outputs": outputs, "stderr": "", "downloaded": {}}
    if not result["ok"]:
        detail = gi.jobs.show_job(job_id, full_details=True) or {}
        result["stderr"] = str(detail.get("stderr") or detail.get("tool_stderr") or "")[:2000]
        return result
    if download_dir:
        for o in outputs:
            if not o.get("id"):
                continue
            dest = os.path.join(download_dir, str(o.get("name") or o["id"]))
            gi.datasets.download_dataset(o["id"], file_path=dest, use_default_filename=False)
            result["downloaded"][o.get("name") or o["id"]] = dest
    return result


# ── OptimusKG identity resolution (HYP-33, Executor scope) ───────────────────────
# The Executor gets IDENTITY ONLY from the knowledge graph — resolve a symbol to a stable id,
# expand a named gene set — and NEVER the asserted relationship edges. That is the leakage
# guard from `kg_subset.py` made usable: a run testing "LDHC is associated with survival" must
# not be able to read that association out of the graph, or it would be grading its own prior.
# These functions read the Executor's role subset ($BIOEXEC_KG_EXEC or $BIOEXEC_KG), which by
# construction has a `nodes.parquet` and NO `edges.parquet` — so there is no edge for them to
# expose even if they tried. Self-contained (lazy pyarrow import) so the bundle stays a lone
# sandbox file.

def _kg_exec_dir() -> Optional[str]:
    return os.environ.get("BIOEXEC_KG_EXEC") or os.environ.get("BIOEXEC_KG")


def _kg_nodes():
    """Load the Executor KG subset's nodes as {SYMBOL: row}. Empty dict when unavailable."""
    root = _kg_exec_dir()
    if not root:
        return {}
    npath = os.path.join(root, "nodes.parquet")
    if not os.path.exists(npath):
        return {}
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return {}
    tbl = pq.read_table(npath).to_pydict()
    names = tbl.get("name") or tbl.get("symbol") or []
    out = {}
    for i, sym in enumerate(names):
        out[str(sym).upper()] = {k: (v[i] if i < len(v) else None) for k, v in tbl.items()}
    return out


def kg_resolve_id(symbol: str) -> dict:
    """Resolve a gene/entity symbol to its stable id via the KG identity subset.

    Returns {symbol, id, name, category, found}. This is the id-grounding that fixes the class
    of bug where a model confuses two similar identifiers — the KG supplies the identity, not
    the model's guess. Returns found=False rather than raising when the KG is absent or the
    symbol is unknown, so a script degrades to the model's own resolution.
    """
    nodes = _kg_nodes()
    row = nodes.get(str(symbol).upper())
    if row is None:
        # Synonyms: some subsets carry a 'synonyms' column (pipe- or comma-separated).
        for r in nodes.values():
            syns = str(r.get("synonyms") or "")
            if syns and str(symbol).upper() in [s.strip().upper()
                                                for s in syns.replace("|", ",").split(",")]:
                row = r
                break
    if row is None:
        return {"symbol": symbol, "id": None, "name": None, "category": None, "found": False}
    return {"symbol": symbol, "id": row.get("id"), "name": row.get("name"),
            "category": row.get("category") or row.get("type"), "found": True}


def kg_gene_set(name: str) -> dict:
    """Expand a named gene set (e.g. a pathway or category) to its member symbols.

    Reads the identity subset's `gene_set` membership column — a NOUN (which genes belong to a
    set), never a VERB (what a gene does). Returns {name, members, n, found}. Empty when the
    subset carries no gene-set column, which is a legitimate state, not an error.
    """
    nodes = _kg_nodes()
    members = []
    for sym, row in nodes.items():
        gs = row.get("gene_set")
        if gs is None:
            continue
        sets = gs if isinstance(gs, (list, tuple)) else str(gs).replace("|", ",").split(",")
        if any(str(s).strip().lower() == str(name).strip().lower() for s in sets):
            members.append(sym)
    return {"name": name, "members": sorted(members), "n": len(members),
            "found": bool(members)}

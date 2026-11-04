#!/usr/bin/env python3
"""Deterministic, database-only hypothesis checks. No LLM-written analysis code.

The LLM may only supply a structured query (gene, cancer study, direction). Every number
comes from a public API response or a fixed, tested function. If a source returns nothing
the result is NOT_TESTABLE; values are never simulated.

Endpoints follow the documented cBioPortal REST API (https://www.cbioportal.org/api).
NOTE: written without live network access; verify once on the cluster with --live.

    python lookup_validator.py --self-test
    python lookup_validator.py --live --gene TP53 --study ov_tcga_pan_can_atlas_2018 --direction worse
    python lookup_validator.py --live --variant rs80357906 --expected pathogenic
    python lookup_validator.py --live --gene-info IGF-I
    python lookup_validator.py --live --call open_targets_association '{"gene":"EGFR","disease":"lung adenocarcinoma"}'
    python lookup_validator.py --live --call hpa_tissue_expression '{"gene":"ALB","tissue":"liver","expected":"high"}'
    python lookup_validator.py --live --call gtex_eqtl '{"gene":"IGF1","tissue":"Liver"}'
    python lookup_validator.py --live --call geo_datasets '{"query":"ovarian cancer expression"}'
    python lookup_validator.py --live --call ucsc_locus_all_tracks '{"gene":"BRCA1","include":["clinvar","gnomad"],"max_tracks":20}'
    python lookup_validator.py --live --call harmonizome_gene_term '{"symbol":"BRCA1","term":"breast"}'
    python lookup_validator.py --live --call ucsc_gene_locus '{"gene":"BRCA1"}'
    python lookup_validator.py --live --call gene_constraint '{"gene":"TP53"}'
    python lookup_validator.py --live --call uniprot_info '{"gene":"TP53"}'
    python lookup_validator.py --live --call drug_gene_interactions '{"gene":"EGFR"}'
    python lookup_validator.py --live --gene IGF1 --tissue Liver --direction high     # tissue expression (GTEx)
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, sys, time, urllib.parse, urllib.request
from dataclasses import dataclass, asdict, field

CBIO = "https://www.cbioportal.org/api"
P_THRESHOLD = 0.05      # fixed in advance
MIN_GROUP = 10          # minimum patients per arm


_LAST_CALL = {}
_MIN_GAP = {"api.genome.ucsc.edu": 1.0}      # UCSC: "a maximum of one hit every second"


def _throttle(url):
    host = urllib.parse.urlparse(url).netloc
    gap = _MIN_GAP.get(host)
    if gap:
        wait = _LAST_CALL.get(host, 0) + gap - time.time()
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL[host] = time.time()


def _fetch(req, key, timeout):
    """Send a request with on-disk caching (API_CACHE_DIR) and retry on rate limiting (429/503)."""
    cache = os.environ.get("API_CACHE_DIR")
    path = None
    if cache:
        os.makedirs(cache, exist_ok=True)
        path = os.path.join(cache, hashlib.sha256(key.encode()).hexdigest() + ".json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    for attempt in range(4):
        try:
            _throttle(req.full_url)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read().decode())
            break
        except urllib.error.HTTPError as e:      # gnomAD ~10/min, Ensembl ~15/s: back off
            if e.code in (429, 503) and attempt < 3:
                time.sleep(min(60, float(e.headers.get("Retry-After", 2 ** (attempt + 1)))))
                continue
            raise
    if isinstance(data, dict) and data.get("errors") and not data.get("data"):
        raise RuntimeError(f"GraphQL error: {str(data['errors'])[:200]}")   # HTTP 200 but failed
    if path:
        with open(path + ".tmp", "w") as f:
            json.dump(data, f)
        os.replace(path + ".tmp", path)
    return data


def http_json(url, params=None, timeout=60):
    if params:
        url += "?" + urllib.parse.urlencode(params, doseq=True)
    return _fetch(urllib.request.Request(url, headers={"Accept": "application/json"}), url, timeout)


def http_post(url, payload, timeout=60):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body, headers={"Accept": "application/json", "Content-Type": "application/json"})
    return _fetch(req, url + "|" + json.dumps(payload, sort_keys=True), timeout)


@dataclass
class Result:
    lookup: str
    verdict: str          # SUPPORTED / REFUTED / UNCERTAIN / NOT_TESTABLE
    reason: str
    source: str = ""
    values: dict = field(default_factory=dict)
    retrieved: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))

    def dict(self):
        return asdict(self)


def logrank(group_a, group_b):
    """Two-group log-rank test. Each group is a list of (time, event). Returns (chi2, p, HR b/a)."""
    data = [(t, e, 0) for t, e in group_a] + [(t, e, 1) for t, e in group_b]
    o_a = sum(e for t, e in group_a)
    o_b = sum(e for t, e in group_b)
    e_a = var = 0.0
    for t in sorted({t for t, e, _ in data if e}):
        n = sum(1 for d in data if d[0] >= t)
        if n < 2:
            continue
        n_a = sum(1 for d in data if d[0] >= t and d[2] == 0)
        d_tot = sum(1 for d in data if d[0] == t and d[1])
        e_a += d_tot * n_a / n
        var += d_tot * (n_a / n) * (1 - n_a / n) * (n - d_tot) / (n - 1)
    if var <= 0:
        return 0.0, 1.0, float("nan")
    stat = (o_a - e_a) ** 2 / var
    e_b = (o_a + o_b) - e_a
    hr = (o_b / e_b) / (o_a / e_a) if e_a > 0 and e_b > 0 and o_a > 0 else float("nan")
    return stat, math.erfc(math.sqrt(stat / 2)), hr  # p from chi-square(1 df)


class CBio:
    def __init__(self, get=http_json):
        self.get = get

    def entrez(self, symbol):
        return self.get(f"{CBIO}/genes/{symbol}")["entrezGeneId"]

    def altered_patients(self, study, symbol):
        muts = self.get(f"{CBIO}/molecular-profiles/{study}_mutations/mutations",
                        {"sampleListId": f"{study}_all", "entrezGeneId": self.entrez(symbol),
                         "projection": "SUMMARY"})
        return {m["patientId"] for m in muts}

    def survival(self, study):
        rows = self.get(f"{CBIO}/studies/{study}/clinical-data",
                        {"clinicalDataType": "PATIENT", "projection": "SUMMARY"})
        pts = {}
        for r in rows:
            if r["clinicalAttributeId"] in ("OS_MONTHS", "OS_STATUS"):
                pts.setdefault(r["patientId"], {})[r["clinicalAttributeId"]] = r["value"]
        out = {}
        for pid, d in pts.items():
            try:
                out[pid] = (float(d["OS_MONTHS"]), 1 if str(d["OS_STATUS"]).startswith("1") else 0)
            except (KeyError, ValueError):
                pass
        return out


def outcome_association(gene, study, direction, client=None):
    """Altered vs unaltered overall survival; direction in {'worse','better'} for the altered group."""
    c = client or CBio()
    src = f"cBioPortal:{study}"
    try:
        surv = c.survival(study)
        alt = c.altered_patients(study, gene) & set(surv)
    except Exception as e:
        return Result("outcome_association", "NOT_TESTABLE", f"lookup failed: {e}", src)
    a = [surv[p] for p in alt]
    b = [v for p, v in surv.items() if p not in alt]
    if len(a) < MIN_GROUP or len(b) < MIN_GROUP:
        return Result("outcome_association", "NOT_TESTABLE",
                      f"too few patients (altered={len(a)}, unaltered={len(b)})", src)
    chi, p, hr = logrank(b, a)
    vals = {"n_altered": len(a), "n_unaltered": len(b), "logrank_chi2": chi, "p": p,
            "hr_altered_vs_unaltered": hr}
    if p >= P_THRESHOLD or hr != hr:
        return Result("outcome_association", "UNCERTAIN", f"p={p:.3g} not below {P_THRESHOLD}", src, vals)
    ok = (hr > 1) if direction == "worse" else (hr < 1)
    return Result("outcome_association", "SUPPORTED" if ok else "REFUTED", f"HR={hr:.2f}, p={p:.3g}", src, vals)


def alteration_frequency(gene, study, min_freq, client=None):
    c = client or CBio()
    src = f"cBioPortal:{study}"
    try:
        alt = c.altered_patients(study, gene)
        total = len(c.survival(study))
    except Exception as e:
        return Result("alteration_frequency", "NOT_TESTABLE", f"lookup failed: {e}", src)
    if total == 0:
        return Result("alteration_frequency", "NOT_TESTABLE", "no patients returned", src)
    f = len(alt) / total
    return Result("alteration_frequency", "SUPPORTED" if f >= min_freq else "REFUTED",
                  f"{len(alt)}/{total} = {f:.1%} vs threshold {min_freq:.1%}", src,
                  {"altered": len(alt), "total": total, "frequency": f})


# ---------------------------------------------------------------- variant evidence (ClinVar, dbSNP APIs)
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
DBSNP = "https://api.ncbi.nlm.nih.gov/variation/v0/refsnp"


def _classify(text):
    t = (text or "").lower()
    if "conflicting" in t or "uncertain" in t:
        return "uncertain"
    if "pathogenic" in t and "benign" not in t:
        return "pathogenic"
    if "benign" in t and "pathogenic" not in t:
        return "benign"
    return "uncertain" if t else ""


def clinvar_significance(query, get=http_json):
    """Look a variant up in ClinVar (NCBI E-utilities). query: rsID, HGVS, or 'GENE AND variant text'."""
    ids = get(f"{EUTILS}/esearch.fcgi", {"db": "clinvar", "term": query, "retmode": "json", "retmax": 5})
    uids = ids.get("esearchresult", {}).get("idlist", [])
    if not uids:
        return None, {}
    summ = get(f"{EUTILS}/esummary.fcgi", {"db": "clinvar", "id": ",".join(uids), "retmode": "json"})
    out = []
    for u in uids:
        rec = summ.get("result", {}).get(u, {})
        sig = (rec.get("germline_classification") or rec.get("clinical_significance") or {}).get("description", "")
        out.append({"uid": u, "title": rec.get("title", ""), "significance": sig})
    classes = {_classify(o["significance"]) for o in out} - {""}
    cls = classes.pop() if len(classes) == 1 else ("uncertain" if classes else "")
    return cls, {"records": out}


def dbsnp_clinical(rsid, get=http_json):
    """dbSNP Variation Services: clinical significance annotations for an rsID."""
    num = str(rsid).lower().lstrip("rs")
    data = get(f"{DBSNP}/{num}")
    sigs = set()
    for ann in data.get("primary_snapshot_data", {}).get("allele_annotations", []):
        for cl in ann.get("clinical", []):
            sigs.update(cl.get("clinical_significances", []))
    return _classify(" ".join(sigs)), {"rsid": f"rs{num}", "significances": sorted(sigs)}


def variant_evidence(variant, expected, get=http_json):
    """expected in {'pathogenic','benign'}. ClinVar first; dbSNP is used when the query is an rsID."""
    src = "ClinVar(E-utilities)"
    try:
        cls, vals = clinvar_significance(variant, get)
        if not cls and variant.lower().startswith("rs"):
            cls, vals = dbsnp_clinical(variant, get)
            src = "dbSNP(Variation Services)"
    except Exception as e:
        return Result("variant_evidence", "NOT_TESTABLE", f"lookup failed: {e}", src)
    if not cls:
        return Result("variant_evidence", "NOT_TESTABLE", "variant not found", src, vals)
    if cls == "uncertain":
        return Result("variant_evidence", "UNCERTAIN", "uncertain or conflicting classification", src, vals)
    return Result("variant_evidence", "SUPPORTED" if cls == expected else "REFUTED",
                  f"classified {cls}", src, vals)


# ---------------------------------------------------------------- gene info + tissue expression (MyGene.info, GTEx APIs)
MYGENE = "https://mygene.info/v3"
GTEX = "https://gtexportal.org/api/v2"


def resolve_gene(name, get=http_json):
    """Map a symbol or alias (e.g. 'IGF-I', 'p53') to the official human symbol. Returns dict or None."""
    r = get(f"{MYGENE}/query", {"q": name, "species": "human", "scopes": "symbol,alias",
                                 "fields": "symbol,name,entrezgene,ensembl.gene", "size": 1})
    hits = r.get("hits", [])
    if not hits:
        return None
    h = hits[0]
    ens = h.get("ensembl")
    ens = ens[0] if isinstance(ens, list) and ens else ens
    return {"symbol": h.get("symbol"), "name": h.get("name"), "entrez": h.get("entrezgene"),
            "ensembl": (ens or {}).get("gene") if isinstance(ens, dict) else None}


GTEX_TISSUE_IDS = ["Adipose_Subcutaneous", "Adipose_Visceral_Omentum", "Adrenal_Gland", "Artery_Aorta", "Artery_Coronary",
    "Artery_Tibial", "Bladder", "Brain_Amygdala", "Brain_Anterior_cingulate_cortex_BA24", "Brain_Caudate_basal_ganglia",
    "Brain_Cerebellar_Hemisphere", "Brain_Cerebellum", "Brain_Cortex", "Brain_Frontal_Cortex_BA9", "Brain_Hippocampus",
    "Brain_Hypothalamus", "Brain_Nucleus_accumbens_basal_ganglia", "Brain_Putamen_basal_ganglia",
    "Brain_Spinal_cord_cervical_c-1", "Brain_Substantia_nigra", "Breast_Mammary_Tissue", "Cells_Cultured_fibroblasts",
    "Cells_EBV-transformed_lymphocytes", "Cervix_Ectocervix", "Cervix_Endocervix", "Colon_Sigmoid", "Colon_Transverse",
    "Esophagus_Gastroesophageal_Junction", "Esophagus_Mucosa", "Esophagus_Muscularis", "Fallopian_Tube",
    "Heart_Atrial_Appendage", "Heart_Left_Ventricle", "Kidney_Cortex", "Kidney_Medulla", "Liver", "Lung",
    "Minor_Salivary_Gland", "Muscle_Skeletal", "Nerve_Tibial", "Ovary", "Pancreas", "Pituitary", "Prostate",
    "Skin_Not_Sun_Exposed_Suprapubic", "Skin_Sun_Exposed_Lower_leg", "Small_Intestine_Terminal_Ileum", "Spleen",
    "Stomach", "Testis", "Thyroid", "Uterus", "Vagina", "Whole_Blood"]


def _gtex_gencode_id(symbol, dataset, get):
    """Versioned GENCODE id that MATCHES the dataset. reference/gene defaults to GENCODE v26 while the expression
    endpoints default to gtex_v10 (newer GENCODE); a mismatch silently returns empty data (HTTP 200). So ask the
    metadata endpoint which GENCODE version/genome build the dataset uses and resolve the gene with that."""
    ds = get(f"{GTEX}/metadata/dataset", {"datasetId": dataset})
    ds = ds[0] if isinstance(ds, list) and ds else {}
    q = {"geneId": symbol}
    if ds.get("gencodeVersion"):
        q["gencodeVersion"] = ds["gencodeVersion"]
    if ds.get("genomeBuild"):
        q["genomeBuild"] = ds["genomeBuild"]
    rows = [r for r in get(f"{GTEX}/reference/gene", q).get("data", [])
            if str(r.get("geneSymbol", "")).upper() == symbol.upper()]
    return rows[0]["gencodeId"] if rows else None


def gtex_median_by_tissue(symbol, get=http_json, dataset="gtex_v10"):
    gid = _gtex_gencode_id(symbol, dataset, get)
    if not gid:
        return {}
    expr = get(f"{GTEX}/expression/medianGeneExpression", {"gencodeId": gid, "datasetId": dataset, "itemsPerPage": 250})
    return {d["tissueSiteDetailId"]: float(d["median"]) for d in expr.get("data", []) if d.get("median") is not None}


def gtex_variant_id(snp_id, dataset="gtex_v10", get=http_json):
    """dbSNP rsID -> GTEx variant id (chr_pos_ref_alt_b38)."""
    r = get(f"{GTEX}/dataset/variant", {"snpId": snp_id, "datasetId": dataset})
    rows = r.get("data", [])
    return rows[0]["variantId"] if rows else None


def gtex_eqtl(gene, tissue, variant_id=None, snp_id=None, dataset="gtex_v10", get=http_json):
    """Significant single-tissue cis-eQTLs for a gene (optionally one variant) in GTEx. SUPPORTED if at least one exists.
    No significant eQTL is UNCERTAIN, not REFUTED (GTEx power depends on tissue sample size)."""
    src = f"GTEx API v2 significant eQTLs ({dataset})"
    try:
        sym = (resolve_gene(gene, get) or {}).get("symbol") or gene
        gid = _gtex_gencode_id(sym, dataset, get)
        if not gid:
            return Result("gtex_eqtl", "NOT_TESTABLE", f"{sym} not found in GTEx {dataset}", src)
        tids = [t for t in GTEX_TISSUE_IDS if tissue.lower().replace(" ", "_") in t.lower()]
        if not tids:
            return Result("gtex_eqtl", "NOT_TESTABLE", f"no GTEx tissue matching '{tissue}'", src, {"tissues": GTEX_TISSUE_IDS})
        if snp_id and not variant_id:
            variant_id = gtex_variant_id(snp_id, dataset, get)
            if not variant_id:
                return Result("gtex_eqtl", "NOT_TESTABLE", f"{snp_id} not in GTEx {dataset}", src)
        q = {"gencodeId": gid, "tissueSiteDetailId": tids, "datasetId": dataset, "itemsPerPage": 1000}
        if variant_id:
            q["variantId"] = variant_id
        r = get(f"{GTEX}/association/singleTissueEqtl", q)
    except Exception as e:
        return Result("gtex_eqtl", "NOT_TESTABLE", f"lookup failed: {e}", src)
    rows = r.get("data", [])
    if not rows:
        return Result("gtex_eqtl", "UNCERTAIN", "no significant eQTL found (absence is not refutation)", src,
                      {"gene": sym, "tissues": tids, "variant": variant_id})
    best = min(rows, key=lambda x: x["pValue"])
    return Result("gtex_eqtl", "SUPPORTED", f"{len(rows)} significant eQTL(s); top p={best['pValue']:.2e}", src,
                  {"gene": sym, "n_eqtl": (r.get("paging_info") or {}).get("totalNumberOfItems", len(rows)),
                   "top_variant": best["variantId"], "top_snp": best.get("snpId"), "top_nes": best["nes"],
                   "top_p": best["pValue"], "tissue": best["tissueSiteDetailId"]})


def tissue_expression(gene, tissue, expected, min_tpm=10.0, top_n=5, get=http_json):
    """expected in {'high','low'}. 'high' = median TPM >= min_tpm OR tissue is in the gene's top_n tissues;
    'low' = median TPM < 1 and tissue not in top_n. Gene aliases are resolved first."""
    src = "GTEx API v2 (median TPM)"
    try:
        g = resolve_gene(gene, get)
        sym = (g or {}).get("symbol") or gene
        med = gtex_median_by_tissue(sym, get)
    except Exception as e:
        return Result("tissue_expression", "NOT_TESTABLE", f"lookup failed: {e}", src)
    if not med:
        return Result("tissue_expression", "NOT_TESTABLE", f"no GTEx expression for {sym}", src)
    hits = [t for t in med if tissue.lower().replace(" ", "_") in t.lower()]
    if not hits:
        return Result("tissue_expression", "NOT_TESTABLE", f"no GTEx tissue matching '{tissue}'", src,
                      {"tissues": sorted(med)})
    t = max(hits, key=lambda x: med[x])
    tpm = med[t]
    top = sorted(med, key=med.get, reverse=True)[:top_n]
    vals = {"gene": sym, "tissue": t, "median_tpm": tpm, "rank": sorted(med, key=med.get, reverse=True).index(t) + 1,
            "top_tissues": top}
    is_high = tpm >= min_tpm or t in top
    is_low = tpm < 1.0 and t not in top
    if expected == "high":
        v = "SUPPORTED" if is_high else ("REFUTED" if is_low else "UNCERTAIN")
    else:
        v = "SUPPORTED" if is_low else ("REFUTED" if is_high else "UNCERTAIN")
    return Result("tissue_expression", v, f"{sym} median TPM in {t}: {tpm:.1f}", src, vals)


# ------------------------------------------------- Open Targets, gnomAD, Ensembl, UniProt, DGIdb, CIViC
# NOTE: GraphQL/REST shapes below follow public docs/recall and have NOT been run live; verify with
#   python lookup_validator.py --live --call <function> '<json args>'
# A response that does not match the expected shape raises and becomes NOT_TESTABLE (never evidence).
OT = "https://api.platform.opentargets.org/api/v4/graphql"
GNOMAD = "https://gnomad.broadinstitute.org/api"
ENSEMBL = "https://rest.ensembl.org"
UNIPROT = "https://rest.uniprot.org/uniprotkb/search"
DGIDB = "https://dgidb.org/api/graphql"
CIVIC = "https://civicdb.org/api/graphql"


def _gql(post, url, query, variables=None):
    return post(url, {"query": query, "variables": variables or {}})["data"]


def open_targets_association(gene, disease, expected="associated", min_score=0.3, get=http_json, post=http_post):
    """Target-disease evidence score from Open Targets. SUPPORTED if score >= min_score (expected='associated')."""
    src = "Open Targets Platform v4"
    try:
        g = resolve_gene(gene, get) or {}
        ens = g.get("ensembl")
        if not ens:
            return Result("disease_association", "NOT_TESTABLE", f"no Ensembl id for {gene}", src)
        q = """query($id:String!){target(ensemblId:$id){approvedSymbol
               associatedDiseases(page:{index:0,size:200}){rows{score disease{id name}}}}}"""
        rows = _gql(post, OT, q, {"id": ens})["target"]["associatedDiseases"]["rows"]
    except Exception as e:
        return Result("disease_association", "NOT_TESTABLE", f"lookup failed: {e}", src)
    hit = [r for r in rows if disease.lower() in r["disease"]["name"].lower()]
    if not hit:
        return Result("disease_association", "UNCERTAIN",
                      f"'{disease}' not among the top {len(rows)} associated diseases", src, {"gene": g.get("symbol")})
    best = max(hit, key=lambda r: r["score"])
    vals = {"gene": g.get("symbol"), "disease": best["disease"]["name"], "score": best["score"]}
    ok = best["score"] >= min_score
    if expected == "associated":
        v = "SUPPORTED" if ok else "UNCERTAIN"
    else:
        v = "REFUTED" if ok else "UNCERTAIN"
    return Result("disease_association", v, f"score {best['score']:.2f} (threshold {min_score})", src, vals)


def gene_constraint(gene, expected="intolerant", loeuf_cut=0.6, post=http_post):
    """gnomAD LoF constraint. intolerant = LOEUF < loeuf_cut (fixed in advance)."""
    src = "gnomAD GraphQL (v4)"
    q = """query($s:String!){gene(gene_symbol:$s, reference_genome:GRCh38){gnomad_constraint{oe_lof_upper pli lof_z}}}"""
    try:
        c = _gql(post, GNOMAD, q, {"s": gene})["gene"]["gnomad_constraint"]
        loeuf = c["oe_lof_upper"]
    except Exception as e:
        return Result("gene_constraint", "NOT_TESTABLE", f"lookup failed: {e}", src)
    if loeuf is None:
        return Result("gene_constraint", "NOT_TESTABLE", "no constraint value", src)
    intolerant = loeuf < loeuf_cut
    ok = intolerant if expected == "intolerant" else not intolerant
    return Result("gene_constraint", "SUPPORTED" if ok else "REFUTED", f"LOEUF={loeuf:.2f} (cut {loeuf_cut})", src,
                  {"loeuf": loeuf, "pli": c.get("pli"), "lof_z": c.get("lof_z")})


def variant_frequency(variant_id, expected="rare", max_af=1e-4, dataset="gnomad_r4", post=http_post):
    """gnomAD allele frequency for 'CHR-POS-REF-ALT' (GRCh38). rare = AF < max_af; absent counts as rare."""
    src = f"gnomAD GraphQL ({dataset})"
    q = """query($v:String!,$d:DatasetId!){variant(variantId:$v, dataset:$d){exome{af} genome{af}}}"""
    try:
        d = _gql(post, GNOMAD, q, {"v": variant_id, "d": dataset})["variant"]
    except Exception as e:
        return Result("variant_frequency", "NOT_TESTABLE", f"lookup failed: {e}", src)
    afs = [x["af"] for x in ((d or {}).get("exome"), (d or {}).get("genome")) if x and x.get("af") is not None]
    af = max(afs) if afs else 0.0
    rare = af < max_af
    ok = rare if expected == "rare" else not rare
    return Result("variant_frequency", "SUPPORTED" if ok else "REFUTED", f"AF={af:.2e} (cut {max_af:.0e})", src,
                  {"af": af, "in_gnomad": bool(afs)})


def ensembl_gene(symbol, get=http_json):
    """Ensembl gene record (id, biotype, location, description). Utility lookup, no verdict."""
    r = get(f"{ENSEMBL}/lookup/symbol/homo_sapiens/{symbol}", {"content-type": "application/json"})
    return {k: r.get(k) for k in ("id", "display_name", "biotype", "seq_region_name", "start", "end", "description")}


def protein_function(gene, keywords, get=http_json):
    """UniProt (reviewed, human) function annotation. SUPPORTED if all keywords appear in the function text."""
    src = "UniProt REST"
    try:
        r = get(UNIPROT, {"query": f"gene_exact:{gene} AND organism_id:9606 AND reviewed:true",
                          "fields": "accession,protein_name,cc_function", "format": "json", "size": 1})
        hit = r["results"][0]
        text = " ".join(t["value"] for c in hit.get("comments", []) if c.get("commentType") == "FUNCTION"
                        for t in c.get("texts", []))
    except Exception as e:
        return Result("protein_function", "NOT_TESTABLE", f"lookup failed: {e}", src)
    if not text:
        return Result("protein_function", "NOT_TESTABLE", "no function annotation", src, {"accession": hit.get("primaryAccession")})
    found = [k for k in keywords if k.lower() in text.lower()]
    v = "SUPPORTED" if len(found) == len(keywords) else ("UNCERTAIN" if found else "REFUTED")
    return Result("protein_function", v, f"keywords found: {found}", src, {"accession": hit.get("primaryAccession")})


def uniprot_info(gene, get=http_json):
    """UniProt (reviewed, human) record: accession, name, function, locations, diseases, keywords. Utility, no verdict.
    Uses the official symbol; resolve aliases with resolve_gene first."""
    r = get(UNIPROT, {"query": f"gene_exact:{gene} AND organism_id:9606 AND reviewed:true",
                      "fields": "accession,protein_name,cc_function,cc_subcellular_location,cc_disease,keyword",
                      "format": "json", "size": 1})
    if not r.get("results"):
        return None
    h = r["results"][0]

    def texts(kind):
        return [t["value"] for c in h.get("comments", []) if c.get("commentType") == kind for t in c.get("texts", [])]
    locs = [l["location"]["value"] for c in h.get("comments", []) if c.get("commentType") == "SUBCELLULAR LOCATION"
            for l in c.get("subcellularLocations", []) if l.get("location")]
    dis = [c["disease"]["diseaseId"] for c in h.get("comments", []) if c.get("commentType") == "DISEASE" and c.get("disease")]
    name = (h.get("proteinDescription", {}).get("recommendedName", {}).get("fullName", {}) or {}).get("value")
    return {"accession": h.get("primaryAccession"), "protein_name": name, "function": " ".join(texts("FUNCTION")),
            "locations": locs, "diseases": dis, "keywords": [k["name"] for k in h.get("keywords", [])]}


def protein_disease_link(gene, disease, get=http_json):
    """SUPPORTED if UniProt lists a disease annotation for the gene whose name contains `disease`."""
    src = "UniProt REST"
    try:
        info = uniprot_info(gene, get)
    except Exception as e:
        return Result("protein_disease_link", "NOT_TESTABLE", f"lookup failed: {e}", src)
    if not info:
        return Result("protein_disease_link", "NOT_TESTABLE", f"no reviewed human entry for {gene}", src)
    hit = [d for d in info["diseases"] if disease.lower() in d.lower()]
    return Result("protein_disease_link", "SUPPORTED" if hit else "UNCERTAIN",   # absence is not refutation
                  f"matching annotation: {hit}" if hit else f"no UniProt annotation matching '{disease}'", src,
                  {"accession": info["accession"], "n_disease_annotations": len(info["diseases"])})


def drug_gene_interactions(gene, post=http_post):
    """DGIdb v5: known drugs that interact with the gene. SUPPORTED if at least one drug is listed."""
    src = "DGIdb GraphQL"
    q = """query($n:[String!]){genes(names:$n){nodes{name interactions{drug{name} interactionScore}}}}"""
    try:
        nodes = _gql(post, DGIDB, q, {"n": [gene]})["genes"]["nodes"]
    except Exception as e:
        return Result("drug_gene_interactions", "NOT_TESTABLE", f"lookup failed: {e}", src)
    inter = nodes[0]["interactions"] if nodes else []
    drugs = sorted({i["drug"]["name"] for i in inter})
    if not nodes:
        return Result("drug_gene_interactions", "NOT_TESTABLE", "gene not in DGIdb", src)
    return Result("drug_gene_interactions", "SUPPORTED" if drugs else "REFUTED",
                  f"{len(drugs)} interacting drug(s)", src, {"drugs": drugs[:50], "n_drugs": len(drugs)})


def civic_variants(gene, post=http_post):
    """CIViC: curated cancer variants for a gene. SUPPORTED if the gene has any curated variant."""
    src = "CIViC GraphQL"
    q = """query($s:[String!]){genes(entrezSymbols:$s){nodes{name variants{nodes{name}}}}}"""
    try:
        nodes = _gql(post, CIVIC, q, {"s": [gene]})["genes"]["nodes"]
    except Exception as e:
        return Result("civic_variants", "NOT_TESTABLE", f"lookup failed: {e}", src)
    if not nodes:
        return Result("civic_variants", "REFUTED", "gene has no CIViC entry", src)
    names = [v["name"] for v in nodes[0]["variants"]["nodes"]]
    return Result("civic_variants", "SUPPORTED" if names else "REFUTED", f"{len(names)} curated variant(s)", src,
                  {"variants": names[:50], "n_variants": len(names)})


# ---------------------------------------------------------------- Human Protein Atlas (search_download API)
# Column specifiers and names follow the HPA "Programmatic data access" page. The JSON response is assumed to key
# each row by the column NAME (e.g. "Tissue RNA - liver [nTPM]"); not run live -- verify with --live --call hpa_gene.
HPA_API = "https://www.proteinatlas.org/api/search_download.php"
HPA_TISSUES = ["adipose tissue", "adrenal gland", "amygdala", "appendix", "basal ganglia", "blood vessel", "bone marrow",
               "breast", "cerebellum", "cerebral cortex", "cervix", "choroid plexus", "colon", "duodenum", "endometrium 1",
               "epididymis", "esophagus", "fallopian tube", "gallbladder", "heart muscle", "hippocampal formation",
               "hypothalamus", "kidney", "liver", "lung", "lymph node", "midbrain", "ovary", "pancreas", "parathyroid gland",
               "pituitary gland", "placenta", "prostate", "rectum", "retina", "salivary gland", "seminal vesicle",
               "skeletal muscle", "skin 1", "small intestine", "smooth muscle", "spinal cord", "spleen", "stomach 1",
               "testis", "thymus", "thyroid gland", "tongue", "tonsil", "urinary bladder", "vagina"]
HPA_PROGNOSTIC = ["Bladder_Urothelial_Carcinoma_(TCGA)", "Breast_Invasive_Carcinoma_(TCGA)", "Breast_Invasive_Carcinoma_(validation)",
                  "Cervical_Squamous_Cell_Carcinoma_and_Endocervical_Adenocarcinoma_(TCGA)", "Colon_Adenocarcinoma_(TCGA)",
                  "Glioblastoma_Multiforme_(TCGA)", "Head_and_Neck_Squamous_Cell_Carcinoma_(TCGA)",
                  "Kidney_Renal_Clear_Cell_Carcinoma_(TCGA)", "Liver_Hepatocellular_Carcinoma_(TCGA)",
                  "Lung_Adenocarcinoma_(TCGA)", "Lung_Squamous_Cell_Carcinoma_(TCGA)", "Ovary_Serous_Cystadenocarcinoma_(TCGA)",
                  "Pancreatic_Adenocarcinoma_(TCGA)", "Prostate_Adenocarcinoma_(TCGA)", "Rectum_Adenocarcinoma_(TCGA)",
                  "Skin_Cutaneous_Melanoma_(TCGA)", "Stomach_Adenocarcinoma_(TCGA)", "Thyroid_Carcinoma_(TCGA)",
                  "Uterine_Corpus_Endometrial_Carcinoma_(TCGA)"]


def _hpa_row(gene, columns, get):
    rows = get(HPA_API, {"search": gene, "format": "json", "columns": columns, "compress": "no"})
    if not isinstance(rows, list):
        raise RuntimeError("unexpected HPA response shape")
    g = gene.lower()
    for r in rows:
        if str(r.get("Gene", "")).lower() == g or str(r.get("Ensembl", "")).lower() == g:
            return r
    return None


def hpa_gene(gene, get=http_json):
    """HPA summary: description, UniProt, disease involvement, RNA tissue specificity/distribution, location, class."""
    r = _hpa_row(gene, "g,gs,eg,gd,up,di,rnats,rnatd,rnatss,scl,pc", get)
    return r


def hpa_tissue_expression(gene, tissue, expected, min_ntpm=10.0, top_n=5, get=http_json):
    """HPA RNA tissue expression (nTPM). high: >= min_ntpm or among the gene's top_n tissues; low: < 1 and not top_n."""
    src = "Human Protein Atlas (RNA nTPM)"
    cols = "g,eg," + ",".join("t_RNA_" + t.replace(" ", "_") for t in HPA_TISSUES)
    try:
        r = _hpa_row(gene, cols, get)
    except Exception as e:
        return Result("hpa_tissue_expression", "NOT_TESTABLE", f"lookup failed: {e}", src)
    if not r:
        return Result("hpa_tissue_expression", "NOT_TESTABLE", f"{gene} not found in HPA", src)
    vals = {}
    for k, v in r.items():
        if k.startswith("Tissue RNA - "):
            try:
                vals[k[len("Tissue RNA - "):].rsplit(" [", 1)[0]] = float(v)
            except (TypeError, ValueError):
                pass
    hit = [t for t in vals if tissue.lower() in t.lower()]
    if not vals or not hit:
        return Result("hpa_tissue_expression", "NOT_TESTABLE", f"no HPA tissue matching '{tissue}'", src,
                      {"tissues": sorted(vals)})
    t = max(hit, key=lambda x: vals[x])
    order = sorted(vals, key=vals.get, reverse=True)
    ntpm, top = vals[t], order[:top_n]
    is_high, is_low = ntpm >= min_ntpm or t in top, ntpm < 1.0 and t not in top
    if expected == "high":
        v = "SUPPORTED" if is_high else ("REFUTED" if is_low else "UNCERTAIN")
    else:
        v = "SUPPORTED" if is_low else ("REFUTED" if is_high else "UNCERTAIN")
    return Result("hpa_tissue_expression", v, f"{gene} in {t}: {ntpm:.1f} nTPM (rank {order.index(t) + 1})", src,
                  {"gene": gene, "tissue": t, "ntpm": ntpm, "rank": order.index(t) + 1, "top_tissues": top})


def hpa_cancer_prognostic(gene, cancer, expected="unfavorable", get=http_json):
    """HPA pathology prognostics per TCGA cancer: SUPPORTED if the annotation matches expected ('unfavorable'|'favorable').
    Values are interpreted by keyword; unrecognised text is returned raw as UNCERTAIN."""
    src = "Human Protein Atlas (cancer prognostics)"
    spec = [c for c in HPA_PROGNOSTIC if cancer.lower().replace(" ", "_") in c.lower()]
    if not spec:
        return Result("hpa_cancer_prognostic", "NOT_TESTABLE", f"no HPA prognostic dataset matching '{cancer}'", src,
                      {"datasets": HPA_PROGNOSTIC})
    try:
        r = _hpa_row(gene, "g,eg," + ",".join("prognostic_" + c for c in spec), get)
    except Exception as e:
        return Result("hpa_cancer_prognostic", "NOT_TESTABLE", f"lookup failed: {e}", src)
    if not r:
        return Result("hpa_cancer_prognostic", "NOT_TESTABLE", f"{gene} not found in HPA", src)
    anns = {k: str(v) for k, v in r.items() if k.startswith("Cancer prognostics")}
    text = " ".join(anns.values()).lower()
    if "unfavo" in text:
        got = "unfavorable"
    elif "favo" in text:
        got = "favorable"
    elif not text.strip() or "not prognostic" in text or "no prognostic" in text:
        got = "none"
    else:
        return Result("hpa_cancer_prognostic", "UNCERTAIN", "unrecognised annotation text", src, {"raw": anns})
    if got == "none":
        return Result("hpa_cancer_prognostic", "UNCERTAIN", "not annotated as prognostic", src, {"raw": anns})
    return Result("hpa_cancer_prognostic", "SUPPORTED" if got == expected else "REFUTED", f"HPA: {got}", src, {"raw": anns})


# --------------------------------------------- UCSC Genome Browser REST API + GEO (dataset discovery)
# UCSC: https://api.genome.ucsc.edu  (<= 1 request/second; throttled automatically). Response shapes follow the API
# page and are not verified live. GEO holds metadata + raw files only, so it is used for DISCOVERY of datasets
# ("does a relevant public dataset exist?"), never for hypothesis verdicts.
UCSC = "https://api.genome.ucsc.edu"


def ucsc_gene_locus(gene, genome="hg38", get=http_json):
    """Genomic coordinates of a gene from the UCSC search endpoint. Utility, no verdict."""
    import re
    r = get(f"{UCSC}/search", {"search": gene, "genome": genome})
    pat = re.compile(r"^(chr[0-9XYM]+):(\d[\d,]*)-(\d[\d,]*)$")

    def walk(o):
        if isinstance(o, dict):
            pos = o.get("position")
            if isinstance(pos, str) and pat.match(pos.replace(" ", "")):
                yield o
            for v in o.values():
                yield from walk(v)
        elif isinstance(o, list):
            for v in o:
                yield from walk(v)
    hits = list(walk(r))
    exact = [h for h in hits if gene.upper() in str(h.get("name", h.get("posName", ""))).upper()]
    h = (exact or hits or [None])[0]
    if not h:
        return None
    c, a, b = pat.match(h["position"].replace(" ", "")).groups()
    return {"genome": genome, "chrom": c, "start": int(a.replace(",", "")), "end": int(b.replace(",", "")),
            "name": h.get("name") or h.get("posName")}


def ucsc_region_features(genome, track, chrom, start, end, expected="overlap", get=http_json):
    """Does an annotation track have features in chrom:start-end (0-based start)? SUPPORTED if expected='overlap' and any
    feature is returned; an empty, successfully queried region is REFUTED for 'overlap'."""
    src = f"UCSC Genome Browser API ({genome}/{track})"
    try:
        r = get(f"{UCSC}/getData/track", {"genome": genome, "track": track, "chrom": chrom, "start": start, "end": end,
                                          "maxItemsOutput": 100})
        if "error" in r:
            raise RuntimeError(r["error"])
        items = r.get(track)
        n = r.get("itemsReturned", len(items) if isinstance(items, list) else 0)
    except Exception as e:
        return Result("region_features", "NOT_TESTABLE", f"lookup failed: {e}", src)
    ok = n > 0
    v = ("SUPPORTED" if ok else "REFUTED") if expected == "overlap" else ("REFUTED" if ok else "SUPPORTED")
    return Result("region_features", v, f"{n} feature(s) in {chrom}:{start}-{end}", src,
                  {"n_features": n, "first_items": (items if isinstance(items, list) else [])[:5]})


def ucsc_list_tracks(genome="hg38", get=http_json):
    """All queryable tracks of a genome, with composite/super tracks flattened to their leaf tracks.
    Returns {track_name: {"label":..., "type":..., "parent":...}}."""
    r = get(f"{UCSC}/list/tracks", {"genome": genome})
    root = r.get(genome, r) if isinstance(r, dict) else {}
    out = {}

    def walk(d, parent=None):
        for name, meta in d.items():
            if not isinstance(meta, dict):
                continue
            kids = {k: v for k, v in meta.items() if isinstance(v, dict) and ("type" in v or "shortLabel" in v)}
            if kids:
                walk(kids, name)
            if "type" in meta:
                out[name] = {"label": meta.get("longLabel") or meta.get("shortLabel", ""),
                             "type": meta.get("type", ""), "parent": parent}
    walk(root)
    return out


def ucsc_locus_all_tracks(gene=None, genome="hg38", chrom=None, start=None, end=None, include=None, exclude=None,
                          types=None, max_tracks=60, max_items=25, get=http_json):
    """Query many/all tracks over one locus (a gene symbol, or chrom/start/end) and report per track how many features overlap
    plus a sample. A discovery summary (no verdict): SUPPORTED if any track has features, UNCERTAIN if none, NOT_TESTABLE if
    the locus or track list could not be obtained. UCSC is limited to ~1 request/s, so max_tracks bounds the runtime
    (60 tracks ~ 1 min). Use include=['clinvar','gnomad','gtex'] (substring match on track name/label) to focus, or
    max_tracks=0 for every track (hundreds of calls). Tracks that are not queryable (error responses) are listed in 'skipped'."""
    src = f"UCSC Genome Browser API ({genome}, all tracks)"
    try:
        if gene:
            loc = ucsc_gene_locus(gene, genome, get=get)
            if not loc:
                return Result("locus_all_tracks", "NOT_TESTABLE", f"UCSC could not locate {gene}", src)
            chrom, start, end = loc["chrom"], loc["start"] - 1, loc["end"]
        if chrom is None or start is None or end is None:
            return Result("locus_all_tracks", "NOT_TESTABLE", "need gene or chrom/start/end", src)
        tracks = ucsc_list_tracks(genome, get=get)
    except Exception as e:
        return Result("locus_all_tracks", "NOT_TESTABLE", f"lookup failed: {e}", src)
    inc = [x.lower() for x in (include or [])]
    exc = [x.lower() for x in (exclude or [])]
    names = []
    for n, m in tracks.items():
        text = f"{n} {m['label']}".lower()
        if inc and not any(x in text for x in inc):
            continue
        if any(x in text for x in exc):
            continue
        if types and not any(m["type"].lower().startswith(t.lower()) for t in types):
            continue
        names.append(n)
    truncated = bool(max_tracks) and len(names) > max_tracks
    if max_tracks:
        names = names[:max_tracks]
    hits, empty, skipped = {}, [], {}
    for n in names:
        try:
            r = get(f"{UCSC}/getData/track", {"genome": genome, "track": n, "chrom": chrom, "start": start, "end": end,
                                              "maxItemsOutput": max_items})
            if "error" in r:
                skipped[n] = str(r["error"])[:120]
                continue
            items = r.get(n)
            if items is None:                       # some tracks key the data differently
                items = next((v for k, v in r.items() if isinstance(v, list)), [])
            cnt = r.get("itemsReturned", len(items))
            if cnt:
                hits[n] = {"label": tracks[n]["label"], "type": tracks[n]["type"], "n": cnt, "sample": items[:3]}
            else:
                empty.append(n)
        except Exception as e:
            skipped[n] = str(e)[:120]
    vals = {"locus": f"{chrom}:{start}-{end}", "tracks_total": len(tracks), "tracks_queried": len(names),
            "truncated": truncated, "tracks_with_features": hits, "tracks_empty": empty, "skipped": skipped}
    if not names or (not hits and len(skipped) == len(names)):
        return Result("locus_all_tracks", "NOT_TESTABLE", "no track could be queried", src, vals)
    return Result("locus_all_tracks", "SUPPORTED" if hits else "UNCERTAIN",
                  f"{len(hits)}/{len(names)} tracks have features at {chrom}:{start}-{end}"
                  + (" (track list truncated by max_tracks)" if truncated else ""), src, vals)


def geo_ftp_url(accession):
    """GEO series accession -> FTP folder with matrix files (download is a separate step; E-utilities return metadata only)."""
    a = accession.upper()
    return f"https://ftp.ncbi.nlm.nih.gov/geo/series/{a[:-3]}nnn/{a}/matrix/"


def geo_datasets(query, organism="Homo sapiens", entry_type="gse", max_results=20, get=http_json):
    """Find GEO series (Entrez db=gds) for a topic, e.g. 'ovarian cancer expression'. SUPPORTED if at least one dataset is found.
    Finding none is UNCERTAIN (GEO search is keyword based). Returns accession, title, platform, sample count, FTP folder."""
    src = "NCBI GEO DataSets (E-utilities, db=gds)"
    term = f"({query})" + (f' AND "{organism}"[Organism]' if organism else "") + (f" AND {entry_type}[Entry Type]" if entry_type else "")
    try:
        ids = get(f"{EUTILS}/esearch.fcgi", {"db": "gds", "term": term, "retmode": "json", "retmax": max_results,
                                               "sort": "relevance"})["esearchresult"]
        uids = ids.get("idlist", [])
        if not uids:
            return Result("geo_datasets", "UNCERTAIN", "no GEO series matched (keyword search)", src, {"term": term, "n_found": 0})
        summ = get(f"{EUTILS}/esummary.fcgi", {"db": "gds", "id": ",".join(uids), "retmode": "json"})["result"]
    except Exception as e:
        return Result("geo_datasets", "NOT_TESTABLE", f"lookup failed: {e}", src)
    rows = []
    for u in uids:
        rec = summ.get(u, {})
        acc = rec.get("accession") or ("GSE" + str(rec.get("gse", "")))
        rows.append({"accession": acc, "title": rec.get("title", ""), "platform": rec.get("gpl", ""),
                     "n_samples": rec.get("n_samples"), "organism": rec.get("taxon", ""), "date": rec.get("pdat", ""),
                     "ftp": geo_ftp_url(acc) if str(acc).upper().startswith("GSE") else None})
    return Result("geo_datasets", "SUPPORTED", f"{len(rows)} GEO series found (top {len(rows)} by relevance)", src,
                  {"term": term, "n_found": int(ids.get("count", len(rows))), "datasets": rows})


# ------------------------------------------------------------------ Harmonizome (Ma'ayan Lab; CC-BY-NC-SA-4.0)
# https://maayanlab.cloud/Harmonizome/api/1.0  - gene -> functional terms/gene sets from 100+ resources. Response shapes follow
# the SmartAPI listing and my recollection of the API; NOT verified live. Association = membership, not causation, so the
# most a lookup can say is SUPPORTED (association present) or UNCERTAIN (absent); it never REFUTES.
HARMONIZOME = "https://maayanlab.cloud/Harmonizome/api/1.0"


def harmonizome_gene(symbol, get=http_json):
    """Gene summary plus its associated gene sets (term, dataset). Utility, no verdict."""
    src = "Harmonizome API"
    try:
        r = get(f"{HARMONIZOME}/gene/{urllib.parse.quote(symbol)}", {"showAssociations": "true"})
        if not isinstance(r, dict) or not (r.get("name") or r.get("symbol")):
            raise ValueError("no gene record in response")
    except Exception as e:
        return Result("harmonizome_gene", "NOT_TESTABLE", f"lookup failed: {e}", src)
    assoc = []
    for a in r.get("associations", []) or []:
        gs = a.get("geneSet", a) if isinstance(a, dict) else {}
        href = gs.get("href", "")
        parts = [x for x in href.split("/") if x]
        # href looks like /Harmonizome/api/1.0/gene_set/<term>/<dataset>
        term = urllib.parse.unquote(parts[-2]) if len(parts) >= 2 and "gene_set" in parts else gs.get("name", "")
        dataset = urllib.parse.unquote(parts[-1]) if len(parts) >= 2 and "gene_set" in parts else ""
        assoc.append({"term": term, "dataset": dataset, "standardized": a.get("standardizedValue"),
                      "threshold": a.get("thresholdValue")})
    return Result("harmonizome_gene", "SUPPORTED", f"{r.get('name') or r.get('symbol')}: {len(assoc)} associations", src,
                  {"response_keys": sorted(r), "symbol": r.get("symbol") or r.get("name"), "description": r.get("description", ""),
                   "synonyms": r.get("synonyms", []), "n_associations": len(assoc), "associations": assoc})


def harmonizome_gene_term(symbol, term, dataset=None, get=http_json):
    """Is the gene associated with a term (case-insensitive substring, e.g. 'breast', 'apoptosis') in Harmonizome, optionally
    within one dataset (substring, e.g. 'GTEx', 'CCLE')? SUPPORTED if so, UNCERTAIN if not (absence is not refutation)."""
    g = harmonizome_gene(symbol, get=get)
    if g.verdict == "NOT_TESTABLE":
        return Result("harmonizome_gene_term", "NOT_TESTABLE", g.reason, g.source)
    hits = [a for a in g.values["associations"] if term.lower() in a["term"].lower()
            and (not dataset or dataset.lower() in a["dataset"].lower())]
    if hits:
        return Result("harmonizome_gene_term", "SUPPORTED", f"{symbol} associated with '{term}' in {len(hits)} gene set(s)",
                      g.source, {"hits": hits[:20], "n_hits": len(hits)})
    return Result("harmonizome_gene_term", "UNCERTAIN", f"no '{term}' association found for {symbol} (absence is not refutation)",
                  g.source, {"n_associations": g.values["n_associations"], "response_keys": g.values["response_keys"]})


def harmonizome_datasets(get=http_json):
    """List Harmonizome datasets (name, href) for choosing a dataset filter. Utility, no verdict."""
    src = "Harmonizome API"
    try:
        r = get(f"{HARMONIZOME}/dataset", {})
        names = [e.get("name") for e in r.get("entities", r.get("datasets", [])) if isinstance(e, dict)]
        if not names:
            raise ValueError("no datasets in response")
    except Exception as e:
        return Result("harmonizome_datasets", "NOT_TESTABLE", f"lookup failed: {e}", src)
    return Result("harmonizome_datasets", "SUPPORTED", f"{len(names)} datasets", src, {"datasets": names})


class _Fake:
    def __init__(self, altered_worse=True):
        import random
        rnd = random.Random(1)
        self.pts, self.alt = {}, set()
        for i in range(120):
            alt = i < 40
            scale = 12 if (alt and altered_worse) else 30
            self.pts[f"P{i}"] = (rnd.expovariate(1 / scale), 1 if rnd.random() < 0.8 else 0)
            if alt:
                self.alt.add(f"P{i}")

    def survival(self, study):
        return self.pts

    def altered_patients(self, study, gene):
        return self.alt if gene == "TP53" else set()


def _self_test():
    r = outcome_association("TP53", "fake", "worse", _Fake(True))
    assert r.verdict == "SUPPORTED" and r.values["hr_altered_vs_unaltered"] > 1, r
    assert outcome_association("TP53", "fake", "better", _Fake(True)).verdict == "REFUTED"
    assert outcome_association("TP53", "fake", "worse", _Fake(False)).verdict == "UNCERTAIN"
    assert outcome_association("NOGENE", "fake", "worse", _Fake(True)).verdict == "NOT_TESTABLE"
    r = alteration_frequency("TP53", "fake", 0.2, _Fake())
    assert r.verdict == "SUPPORTED" and abs(r.values["frequency"] - 40 / 120) < 1e-9, r

    class Broken:
        def survival(self, s): raise RuntimeError("down")
    assert outcome_association("TP53", "fake", "worse", Broken()).verdict == "NOT_TESTABLE"
    # variant evidence with a mocked E-utilities / dbSNP response
    def fake_get(url, params=None):
        if "esearch" in url:
            return {"esearchresult": {"idlist": ["1"]}}
        if "esummary" in url:
            return {"result": {"1": {"title": "t", "germline_classification": {"description": "Pathogenic"}}}}
        return {}
    assert variant_evidence("rs1", "pathogenic", fake_get).verdict == "SUPPORTED"
    assert variant_evidence("rs1", "benign", fake_get).verdict == "REFUTED"
    assert variant_evidence("rs1", "pathogenic", lambda u, p=None: {"esearchresult": {"idlist": []}} if "esearch" in u else
            {"primary_snapshot_data": {"allele_annotations": [{"clinical": [{"clinical_significances": ["benign"]}]}]}}
            ).verdict == "REFUTED"                          # falls back to dbSNP
    assert variant_evidence("nope", "pathogenic", lambda u, p=None: {"esearchresult": {"idlist": []}}).verdict == "NOT_TESTABLE"
    # gene resolution + GTEx tissue expression with mocked APIs
    seen = {}
    def gget(url, params=None):
        if "mygene" in url:
            return {"hits": [{"symbol": "IGF1", "name": "insulin like growth factor 1", "entrezgene": "3479",
                              "ensembl": {"gene": "ENSG00000017427"}}]}
        if "metadata/dataset" in url:
            return [{"datasetId": "gtex_v10", "gencodeVersion": "v39", "genomeBuild": "GRCh38/hg38"}]
        if "reference/gene" in url:
            seen["ref"] = dict(params)
            v = params.get("gencodeVersion")
            return {"data": [{"gencodeId": "ENSG00000017427.16" if v == "v39" else "ENSG00000017427.9", "geneSymbol": "IGF1"}]}
        if "dataset/variant" in url:
            return {"data": [{"variantId": "chr12_102395000_C_T_b38", "snpId": "rs1"}]}
        if "singleTissueEqtl" in url:
            seen["eqtl"] = dict(params)
            return {"data": [{"variantId": "chr12_102395000_C_T_b38", "snpId": "rs1", "pValue": 1e-9, "nes": 0.4,
                              "tissueSiteDetailId": "Liver"}], "paging_info": {"totalNumberOfItems": 1}}
        # expression: only the GENCODE-v39 id has data (mismatched ids return empty with HTTP 200, like the real API)
        if params.get("gencodeId") != "ENSG00000017427.16":
            return {"data": []}
        return {"data": [{"tissueSiteDetailId": "Liver", "median": 95.0}, {"tissueSiteDetailId": "Ovary", "median": 2.0},
                         {"tissueSiteDetailId": "Brain_Cortex", "median": 0.1}]}
    assert resolve_gene("IGF-I", gget)["symbol"] == "IGF1"
    r = tissue_expression("IGF-I", "Liver", "high", get=gget)
    assert r.verdict == "SUPPORTED" and r.values["gene"] == "IGF1", r
    assert tissue_expression("IGF-I", "Liver", "low", top_n=1, get=gget).verdict == "REFUTED"
    assert tissue_expression("IGF-I", "Brain Cortex", "low", top_n=1, get=gget).verdict == "SUPPORTED"
    assert tissue_expression("IGF-I", "Ovary", "high", min_tpm=50, top_n=1, get=gget).verdict == "UNCERTAIN"
    assert tissue_expression("IGF-I", "Spleen", "high", get=gget).verdict == "NOT_TESTABLE"
    assert seen["ref"]["gencodeVersion"] == "v39"        # gene resolved with the dataset's GENCODE version
    r = gtex_eqtl("IGF-I", "Liver", get=gget)
    assert r.verdict == "SUPPORTED" and r.values["top_variant"].startswith("chr12"), r
    assert seen["eqtl"]["tissueSiteDetailId"] == ["Liver"] and seen["eqtl"]["gencodeId"] == "ENSG00000017427.16"
    assert gtex_eqtl("IGF-I", "Liver", snp_id="rs1", get=gget).verdict == "SUPPORTED"
    assert seen["eqtl"]["variantId"] == "chr12_102395000_C_T_b38"
    assert gtex_eqtl("IGF-I", "Mars", get=gget).verdict == "NOT_TESTABLE"
    # Open Targets, gnomAD, UniProt, DGIdb, CIViC with mocked responses
    def pget(url, params=None):
        if "mygene" in url:
            return {"hits": [{"symbol": "EGFR", "ensembl": {"gene": "ENSG00000146648"}}]}
        return {"results": [{"primaryAccession": "P00533", "comments": [{"commentType": "FUNCTION",
                "texts": [{"value": "Receptor tyrosine kinase binding EGF; activates MAPK signalling"}]}]}]}
    def ppost(url, payload):
        if "opentargets" in url:
            return {"data": {"target": {"approvedSymbol": "EGFR", "associatedDiseases": {"rows": [
                {"score": 0.82, "disease": {"id": "EFO_1", "name": "lung adenocarcinoma"}}]}}}}
        if "gnomad" in url and "gnomad_constraint" in payload["query"]:
            return {"data": {"gene": {"gnomad_constraint": {"oe_lof_upper": 0.2, "pli": 1.0, "lof_z": 5.1}}}}
        if "gnomad" in url:
            return {"data": {"variant": {"exome": {"af": 2e-6}, "genome": None}}}
        if "dgidb" in url:
            return {"data": {"genes": {"nodes": [{"name": "EGFR", "interactions": [{"drug": {"name": "ERLOTINIB"}, "interactionScore": 1}]}]}}}
        return {"data": {"genes": {"nodes": [{"name": "EGFR", "variants": {"nodes": [{"name": "L858R"}]}}]}}}
    assert open_targets_association("EGFR", "lung adenocarcinoma", get=pget, post=ppost).verdict == "SUPPORTED"
    assert open_targets_association("EGFR", "melanoma", get=pget, post=ppost).verdict == "UNCERTAIN"   # absence is not refutation
    assert gene_constraint("EGFR", "intolerant", post=ppost).verdict == "SUPPORTED"
    assert gene_constraint("EGFR", "tolerant", post=ppost).verdict == "REFUTED"
    assert variant_frequency("7-1-A-G", "rare", post=ppost).verdict == "SUPPORTED"
    assert protein_function("EGFR", ["kinase", "MAPK"], pget).verdict == "SUPPORTED"
    assert protein_function("EGFR", ["kinase", "apoptosis"], pget).verdict == "UNCERTAIN"
    assert drug_gene_interactions("EGFR", ppost).verdict == "SUPPORTED"
    assert civic_variants("EGFR", ppost).verdict == "SUPPORTED"
    def bad_post(url, payload): raise RuntimeError("GraphQL error: boom")
    for fn in (gene_constraint, drug_gene_interactions, civic_variants):
        a = ("EGFR",) if fn is not gene_constraint else ("EGFR", "intolerant")
        assert fn(*a, post=bad_post).verdict == "NOT_TESTABLE"                  # failure never becomes evidence
    def uget(url, params=None):
        return {"results": [{"primaryAccession": "P04637", "proteinDescription": {"recommendedName": {"fullName": {"value": "Cellular tumor antigen p53"}}},
                "keywords": [{"name": "Apoptosis"}], "comments": [
                {"commentType": "FUNCTION", "texts": [{"value": "Acts as a tumor suppressor"}]},
                {"commentType": "SUBCELLULAR LOCATION", "subcellularLocations": [{"location": {"value": "Nucleus"}}]},
                {"commentType": "DISEASE", "disease": {"diseaseId": "Li-Fraumeni syndrome"}}]}]}
    ui = uniprot_info("TP53", uget)
    assert ui["accession"] == "P04637" and ui["locations"] == ["Nucleus"] and "Apoptosis" in ui["keywords"], ui
    assert protein_disease_link("TP53", "Li-Fraumeni", uget).verdict == "SUPPORTED"
    assert protein_disease_link("TP53", "melanoma", uget).verdict == "UNCERTAIN"
    assert protein_disease_link("X", "y", lambda u, p=None: {"results": []}).verdict == "NOT_TESTABLE"
    # Human Protein Atlas with mocked search_download responses
    def hget(url, params=None):
        cols = params["columns"]
        if "t_RNA_liver" in cols:
            row = {"Gene": "ALB", "Ensembl": "ENSG00000163631", "Tissue RNA - liver [nTPM]": "5000.0",
                   "Tissue RNA - ovary [nTPM]": "0.2", "Tissue RNA - lung [nTPM]": "3.0"}
        elif "prognostic_" in cols:
            row = {"Gene": "ALB", "Ensembl": "ENSG00000163631",
                   "Cancer prognostics - Liver Hepatocellular Carcinoma (TCGA)": "unfavorable"}
        else:
            row = {"Gene": "ALB", "Gene description": "Albumin"}
        return [{"Gene": "ALBU", "Ensembl": "x"}, row]
    assert hpa_gene("ALB", hget)["Gene description"] == "Albumin"
    assert hpa_tissue_expression("ALB", "liver", "high", get=hget).verdict == "SUPPORTED"
    assert hpa_tissue_expression("ALB", "ovary", "low", top_n=1, get=hget).verdict == "SUPPORTED"
    assert hpa_tissue_expression("ALB", "ovary", "high", top_n=1, get=hget).verdict == "REFUTED"
    assert hpa_tissue_expression("ALB", "spleen", "high", get=hget).verdict == "NOT_TESTABLE"
    assert hpa_cancer_prognostic("ALB", "Liver Hepatocellular", "unfavorable", hget).verdict == "SUPPORTED"
    assert hpa_cancer_prognostic("ALB", "Liver Hepatocellular", "favorable", hget).verdict == "REFUTED"
    assert hpa_cancer_prognostic("ALB", "nonexistent cancer", get=hget).verdict == "NOT_TESTABLE"
    assert hpa_tissue_expression("ALB", "liver", "high", get=lambda u, p=None: {"oops": 1}).verdict == "NOT_TESTABLE"
    # UCSC + GEO with mocked responses
    def uget(url, params=None):
        if "api.genome.ucsc.edu/search" in url:
            return {"positionMatches": [{"trackName": "knownGene", "hgFindMatches": [
                {"name": "BRCA1", "position": "chr17:43044295-43170245"}]}]}
        if "getData/track" in url:
            return {"genome": "hg38", params["track"]: [{"chromStart": 1}, {"chromStart": 2}], "itemsReturned": 2} \
                if params["chrom"] == "chr17" else {"genome": "hg38", params["track"]: [], "itemsReturned": 0}
        if "esearch" in url:
            return {"esearchresult": {"idlist": ["200012345"] if "ovarian" in params["term"] else [], "count": "1"}}
        return {"result": {"200012345": {"accession": "GSE12345", "title": "Ovarian tumours", "gpl": "570",
                                         "n_samples": 40, "taxon": "Homo sapiens", "pdat": "2020/01/01"}}}
    loc = ucsc_gene_locus("BRCA1", get=uget)
    assert loc["chrom"] == "chr17" and loc["start"] == 43044295, loc
    assert ucsc_region_features("hg38", "gold", "chr17", 1, 100, get=uget).verdict == "SUPPORTED"
    assert ucsc_region_features("hg38", "gold", "chr1", 1, 100, get=uget).verdict == "REFUTED"
    assert ucsc_region_features("hg38", "gold", "chr1", 1, 100, get=lambda u, p=None: {"error": "bad"}).verdict == "NOT_TESTABLE"
    g = geo_datasets("ovarian cancer expression", get=uget)
    assert g.verdict == "SUPPORTED" and g.values["datasets"][0]["ftp"].endswith("GSE12nnn/GSE12345/matrix/"), g
    assert geo_datasets("nothing here", get=uget).verdict == "UNCERTAIN"
    assert geo_ftp_url("GSE100001") == "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE100nnn/GSE100001/matrix/"
    # UCSC all-tracks
    def tget(url, params=None):
        if "list/tracks" in url:
            return {"hg38": {"clinvar": {"type": "bigBed 12", "longLabel": "ClinVar"},
                             "comp": {"shortLabel": "c", "sub1": {"type": "bigWig", "longLabel": "Cons"},
                                      "sub2": {"type": "bed 6", "longLabel": "Bad"}}}}
        if "/search" in url:
            return {"positionMatches": [{"hgFindMatches": [{"name": "BRCA1", "position": "chr17:43044295-43170245"}]}]}
        t = params["track"]
        if t == "sub2":
            return {"error": "not supported"}
        return {t: [{"a": 1}], "itemsReturned": 1} if t == "clinvar" else {t: [], "itemsReturned": 0}
    tr = ucsc_list_tracks("hg38", get=tget)
    assert set(tr) == {"clinvar", "sub1", "sub2"} and tr["sub1"]["parent"] == "comp", tr
    a = ucsc_locus_all_tracks(gene="BRCA1", get=tget)
    assert a.verdict == "SUPPORTED" and list(a.values["tracks_with_features"]) == ["clinvar"] \
        and "sub2" in a.values["skipped"] and a.values["tracks_empty"] == ["sub1"], a
    assert ucsc_locus_all_tracks(chrom="chr1", start=0, end=5, include=["cons"], get=tget).verdict == "UNCERTAIN"
    assert ucsc_locus_all_tracks(get=tget).verdict == "NOT_TESTABLE"
    # Harmonizome
    def hget(url, params=None):
        if url.endswith("/gene/NOPE"):
            raise RuntimeError("404")
        if url.endswith("/dataset"):
            return {"entities": [{"name": "GTEx Tissue Expression"}, {"name": "CCLE"}]}
        return {"symbol": "BRCA1", "name": "BRCA1", "description": "d", "associations": [
            {"geneSet": {"href": "/Harmonizome/api/1.0/gene_set/breast/GTEx%20Tissue%20Expression"}, "standardizedValue": 2.1},
            {"geneSet": {"href": "/Harmonizome/api/1.0/gene_set/apoptosis/GO%20BP"}}]}
    assert harmonizome_gene("BRCA1", get=hget).values["n_associations"] == 2
    assert harmonizome_gene_term("BRCA1", "breast", dataset="gtex", get=hget).verdict == "SUPPORTED"
    assert harmonizome_gene_term("BRCA1", "liver", get=hget).verdict == "UNCERTAIN"
    assert harmonizome_gene_term("NOPE", "x", get=hget).verdict == "NOT_TESTABLE"
    assert harmonizome_datasets(get=hget).values["datasets"][1] == "CCLE"
    print("lookup_validator self-test: PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--gene"); ap.add_argument("--study"); ap.add_argument("--direction", default="worse")
    ap.add_argument("--call"); ap.add_argument("args", nargs="?", default="{}")
    ap.add_argument("--tissue"); ap.add_argument("--gene-info")
    ap.add_argument("--variant"); ap.add_argument("--expected", default="pathogenic")
    a = ap.parse_args()
    if a.self_test:
        _self_test()
    elif a.live and a.call:
        out = globals()[a.call](**json.loads(a.args))
        print(json.dumps(out.dict() if hasattr(out, "dict") else out, indent=2, default=str))
    elif a.live and a.gene_info:
        print(json.dumps(resolve_gene(a.gene_info), indent=2))
    elif a.live and a.gene and a.tissue:
        exp = "low" if a.direction == "low" else "high"
        print(json.dumps(tissue_expression(a.gene, a.tissue, exp).dict(), indent=2))
    elif a.live and a.variant:
        print(json.dumps(variant_evidence(a.variant, a.expected).dict(), indent=2))
    elif a.live:
        print(json.dumps(outcome_association(a.gene, a.study, a.direction).dict(), indent=2))
    else:
        ap.print_help(); sys.exit(2)

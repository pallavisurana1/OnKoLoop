"""Contract for the verify-staged-data module — now ONE general, format-agnostic check (the
deterministic anti-fabrication floor). No network, no model; real files on disk.

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.coscientist.test_verify
"""
from __future__ import annotations

import gzip
import pickle
import sys
import tempfile
import zipfile
from pathlib import Path

from . import verify as V


class _Item:
    def __init__(self, id="", why=""):
        self.id, self.why = id, why


class _Req:
    def __init__(self, statement="", testable_claim="", genes=None, analysis_plan=None,
                 items=None, data_gap="", rationale=""):
        self.statement = statement; self.testable_claim = testable_claim
        self.genes = genes or []; self.analysis_plan = analysis_plan or []
        self.items = items or []; self.data_gap = data_gap; self.rationale = rationale


class _Man:
    def __init__(self, genes_resolved=None):
        self.genes_resolved = genes_resolved or {}


def _w(d, name, text):
    p = d / name; p.write_text(text); return p


def _wgz(d, name, text):
    p = d / name
    with gzip.open(p, "wt") as fh:
        fh.write(text)
    return p


def _transcript_matrix(target="ENST00000456328", n=40):
    rows = [f"{target}.5\t1.1\t2.2"] + [f"ENST{900000+i:06d}.2\t0.{i}\t1.{i}" for i in range(n)]
    return "sample\tS1\tS2\n" + "\n".join(rows) + "\n"


def _gene_matrix(include=("TP53",), n=40):
    syms = ["EGFR", "MYC", "PTEN", "KRAS", "BRCA1"]
    rows = [f"{g}\t1.1\t2.2" for g in include] + [f"{syms[i%5]}\t0.{i}\t1.{i}" for i in range(n)]
    return "sample\tS1\tS2\n" + "\n".join(rows) + "\n"


def _json_real(gene="ESR1"):
    # a substantial, successful API response that mentions the target gene
    body = ",".join(f'{{"rsId":"rs{i}","mappedGenes":["{gene}"]}}' for i in range(400))
    return '{"success": true, "query_info": {"endpoint":"gwas/rest"}, "results": [' + body + "]}"


def _json_real_nogene():
    body = ",".join(f'{{"rsId":"rs{i}","chrom":"19","bp":{1000+i}}}' for i in range(400))
    return '{"success": true, "results": [' + body + "]}"


def _run() -> int:
    failures = 0; total = 0
    def check(name, cond):
        nonlocal failures, total
        total += 1; failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    tmp = Path(tempfile.mkdtemp(prefix="verify_test_"))

    # ══ extract_targets (unchanged) ═════════════════════════════════════════════════
    print("== extract_targets ==")
    req = _Req(testable_claim="ABCB9 isoform ENST00000456328.5 correlates with survival in GBM",
               genes=["ABCB9"])
    man = _Man(genes_resolved={"ABCB9": "ENSG00000150967"})
    t = V.extract_targets(req, man)
    check("transcript id extracted (versionless)", "ENST00000456328" in t.transcripts)
    check("gene symbol extracted", "ABCB9" in t.genes)
    check("resolved ENSG extracted", "ENSG00000150967" in t.ensembl_genes)
    check("clinical trigger detected", t.clinical is True)
    check("tokens() unions all ids", {"ABCB9", "ENST00000456328", "ENSG00000150967"} <= t.tokens())

    # ══ anti-fabrication floor: stubs & empties FAIL ════════════════════════════════
    print("== stubs / empties rejected ==")
    stub = _w(tmp, "cbio_stub.json", '{"error":"no data for query"}\n')
    check("679-byte-style error JSON stub FAILS", V.verify_staged(stub, t).ok is False)
    check("  ... reason names error/stub", "error" in V.verify_staged(stub, t).reason.lower())
    echo_stub = _w(tmp, "echo_stub.json", '{"error":"no data for ABCB9"}\n')
    check("an error payload cannot pass merely by echoing the requested target",
          V.verify_staged(echo_stub, t).ok is False)
    check("0-byte file FAILS", V.verify_staged(_w(tmp, "e.tsv", ""), t).ok is False)
    check("missing file FAILS", V.verify_staged(tmp / "nope", t).ok is False)
    check("empty API result ('count':0) FAILS",
          V.verify_staged(_w(tmp, "empty.json", '{"success":true,"count":0,"results":[]}'), t).ok is False)
    tiny = _w(tmp, "tiny.txt", "hi\n")
    check("tiny file with no target entities FAILS (stub)", V.verify_staged(tiny, t).ok is False)

    # ══ target entities present -> exact pass (format-agnostic) ═════════════════════
    print("== target entities present (any format) ==")
    check("transcript matrix w/ target ENST -> exact",
          (r := V.verify_staged(_w(tmp, "iso.tsv", _transcript_matrix()), t)).ok and r.exact)
    gt = V.extract_targets(_Req(testable_claim="TP53 expression", genes=["TP53"]))
    check("gene matrix w/ target gene -> exact",
          V.verify_staged(_w(tmp, "g.tsv", _gene_matrix(("TP53",))), gt).ok)
    esr = V.extract_targets(_Req(testable_claim="ESR1 ChIP-seq", genes=["ESR1"]))
    check("REAL GWAS-style JSON mentioning ESR1 -> PASS (the bug we just fixed)",
          V.verify_staged(_w(tmp, "gwas.json", _json_real("ESR1")), esr).ok)

    # ══ substantial real data, entity not in scan window -> structural pass ═════════
    print("== substantial content -> structural pass (fail only on positive wrongness) ==")
    check("substantial JSON (success, no gene) -> structural pass",
          (r := V.verify_staged(_w(tmp, "j2.json", _json_real_nogene()), esr)).ok and r.kind == "structural")
    fasta = _w(tmp, "hg38.fa", ">chr1\n" + "ACGTACGTAC\n" * 500)
    check("genome FASTA (no gene column) -> structural pass (not false-failed)",
          V.verify_staged(fasta, esr).ok)
    fagz = _wgz(tmp, "hg38.fa.gz", ">chr1\n" + "ACGT\n" * 500)
    check("gzipped FASTA -> structural pass", V.verify_staged(fagz, esr).ok)
    bed = _w(tmp, "cCREs.bed", "\n".join(f"chr1\t{i}\t{i+50}\tE{i}" for i in range(300)))
    check("interval BED -> structural pass", V.verify_staged(bed, esr).ok)
    big = _w(tmp, "big.tsv", _transcript_matrix(target="ENST00000999999", n=200000))
    check("big matrix, target ENST past the scan window -> structural pass",
          (r := V.verify_staged(big, t)).ok)
    check("  ... marked truncated", r.truncated is True)
    check("generic substantial file (no targets requested) -> structural pass",
          V.verify_staged(_w(tmp, "gen.tsv", "id\tv\n" + "\n".join(f"r{i}\t{i}" for i in range(300))),
                          V.extract_targets(_Req())).ok)

    # ══ Provider wiring: a rejected item reverts to unmet ═══════════════════════════
    print("== Provider._verify_staged wiring ==")
    from .provider import Provider
    from .resources import ProvisionedItem
    prov = Provider(str(tmp / "stage"), offline=True)
    bad = ProvisionedItem(id="clinical", kind="dataset", status="staged", path=str(stub),
                          tier="T3", required=True, detail="from cbioportal")
    check("provider reverts a stub -> returns False", prov._verify_staged(bad, t) is False)
    check("  ... status -> unmet", bad.status == "unmet")
    check("  ... required -> False (falls through)", bad.required is False)
    good = ProvisionedItem(id="iso", kind="dataset", status="staged",
                           path=str(_w(tmp, "iso2.tsv", _transcript_matrix())), tier="T3")
    check("provider keeps a good file -> True", prov._verify_staged(good, t) is True)
    check("  ... detail gains 'verified'", "verified" in good.detail)
    nopath = ProvisionedItem(id="api", kind="api", status="staged", path="")
    check("provider passes an item with no path", prov._verify_staged(nopath, t) is True)

    print("\n== semantic modality contract ==")
    aggregate = _w(tmp, "gtex_tissue_tpm.tsv",
                   "gene_id\ttissue\tmedian_tpm\nTIPARP\tOvary\t3.2\n")
    vr = V.verify_staged(
        aggregate, V.Targets(genes={"TIPARP"}),
        requirement="GTEx donor genotype calls and expression stratified by rs2665390 genotype")
    check("aggregate expression cannot satisfy an individual-genotype requirement", not vr.ok)
    check("semantic failure explains the missing genotype capability",
          "genotype" in vr.reason.lower() and "semantic mismatch" in vr.reason.lower())
    genotype = _w(tmp, "cohort.tsv",
                  "sample_id\tgenotype\tTIPARP_TPM\nS1\tTT\t2.1\nS2\tCC\t4.7\n")
    check("a table with an explicit genotype field satisfies the modality floor",
          V.verify_staged(genotype, V.Targets(genes={"TIPARP"}),
                          requirement="sample genotype and expression").ok)

    print("== format-aware artifact inspection ==")
    archive = tmp / "associations.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("release/associations.tsv",
                    "variant\tgene\tp_value\nrs1\tTIPARP\t1e-9\n")
    zipped = V.verify_staged(archive, V.Targets(genes={"TIPARP"}))
    check("ZIP member is inspected as a table, not decoded as archive bytes",
          zipped.ok and "gene" in zipped.columns)
    pickled = tmp / "trusted_cache.pkl"
    pickled.write_bytes(pickle.dumps({"TIPARP": [1, 2, 3]}) + b"x" * 3000)
    opaque = V.verify_staged(pickled, V.Targets(genes={"TIPARP"}))
    check("pickle remains an opaque structural artifact (never unpickled by schema probe)",
          opaque.ok and opaque.inspected is False and opaque.kind == "structural")

    print("== strict analysis-ready table contract ==")
    header_only = _w(tmp, "header_only.tsv", "gene\tvalue\n")
    check("header-only output fails", not V.verify_staged(
        header_only, V.Targets(), analysis_ready=True).ok)
    all_na = _w(tmp, "all_na.tsv", "gene\tvalue\nTIPARP\tNA\n")
    check("all-missing measurements fail even when the target identifier is present",
          not V.verify_staged(all_na, V.Targets(genes={"TIPARP"}), analysis_ready=True).ok)
    observed = _w(tmp, "observed.tsv", "gene\tvalue\nTIPARP\t3.2\n")
    check("a non-missing target measurement passes",
          V.verify_staged(observed, V.Targets(genes={"TIPARP"}), analysis_ready=True).ok)

    # ══ nontabular_by_suffix (routing helper, still used by the acquisition loop) ════
    print("== nontabular_by_suffix (acquisition routing helper) ==")
    check("fasta.gz is non-tabular", V.nontabular_by_suffix("hg38.fa.gz") is True)
    check("bed is non-tabular", V.nontabular_by_suffix("x.bed") is True)
    check("tsv is tabular", V.nontabular_by_suffix("m.tsv") is False)
    check("isoform matrix gz is tabular", V.nontabular_by_suffix("Tcga_rsem_isoform_tpm.gz") is False)

    print(f"\n{total - failures}/{total} passed" + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())

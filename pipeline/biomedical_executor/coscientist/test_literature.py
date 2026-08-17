"""Contract for the literature module (Provider v2): search primitive, source-paper exclusion,
and the corroboration axis. No live network — a fake Europe PMC fetcher and a stub LLM are
injected, so this runs offline and deterministically.

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.coscientist.test_literature
"""
from __future__ import annotations

import gzip
import sys
import tempfile
from pathlib import Path

from . import literature as L


# ── fake Europe PMC rows (shape mirrors the real API) ─────────────────────────────
def _rows():
    return [
        {"pmid": "39000001", "doi": "10.1000/indep.a", "source": "MED", "pubYear": "2023",
         "title": "ERBB2 delta-16 isoform is elevated in glioblastoma versus normal brain",
         "abstractText": "Using an independent TCGA cohort we found ERBB2Δ16 transcript TPM "
                         "significantly higher in GBM than normal brain (p<0.001).",
         "authorString": "Smith J, Doe A", "journalInfo": {"journal": {"title": "Neuro-Oncol"}}},
        {"pmid": "39000002", "doi": "10.1000/indep.b", "source": "MED", "pubYear": "2022",
         "title": "No association between an ERBB2 splice variant and glioma grade",
         "abstractText": "We observed no significant difference in the ERBB2 variant across "
                         "glioma grades in our dataset.",
         "authorString": "Rivera K", "journalInfo": {"journal": {"title": "J Neuropath"}}},
        {"pmid": "39000003", "doi": "10.1000/pancan.src", "source": "MED", "pubYear": "2024",
         "title": "STPCaT reveals collapse of tissue-specific isoform programs in pan-cancer",
         "abstractText": "We define cancer-high (CanHigh) and normal-high isoform groups and "
                         "uncover unannotated cancer-testis antigens.",
         "authorString": "Surana P, Author B", "journalInfo": {"journal": {"title": "Cell"}}},
    ]


def _fetch(query, limit, timeout):
    return _rows()[:limit]


def _stub_llm(hyp_marker_supports="delta-16", refutes_marker="No association"):
    """A stub relation-judge: reads the abstract embedded in the prompt and labels it."""
    def fn(prompt: str) -> str:
        if refutes_marker.lower() in prompt.lower() or "no significant difference" in prompt.lower():
            return '{"relation":"refutes","evidence":"no difference across grades","confidence":"medium"}'
        if "stpcat reveals" in prompt.lower() or "cancer-high" in prompt.lower():
            return '{"relation":"neutral","evidence":"different pan-cancer question","confidence":"high"}'
        if "higher in gbm" in prompt.lower():
            return '{"relation":"supports","evidence":"ERBB2d16 higher in GBM","confidence":"high"}'
        return '{"relation":"neutral","evidence":"unrelated","confidence":"low"}'
    return fn


def _run() -> int:
    failures = 0
    total = 0

    def check(name, cond):
        nonlocal failures, total
        total += 1
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    # ══ Phase 1 — search primitive returns real, checkable records ══════════════════
    print("== search_literature · real records only ==")
    recs = L.search("ERBB2 isoform glioblastoma", fetch=_fetch)
    check("returns records", len(recs) == 3)
    check("each has a resolvable id (pmid or doi)", all(r.pmid or r.doi for r in recs))
    check("citation is built from real fields", "Smith et al. 2023 (PMID 39000001)" == recs[0].citation)
    check("url resolves to doi/pubmed", recs[0].url == "https://doi.org/10.1000/indep.a")
    check("empty query -> no records (no fabrication)", L.search("", fetch=_fetch) == [])
    check("a fetch failure degrades to empty, never raises",
          L.search("x", fetch=lambda q, l, t: (_ for _ in ()).throw(RuntimeError())) == [])

    # ══ Phase 2 — source-paper exclusion ════════════════════════════════════════════
    print("\n== source-paper identity + independence ==")
    src = L.SourcePaper(stem="PanCanSurana",
                        claim_text="STPCaT reveals collapse of tissue-specific isoform programs; "
                                   "cancer-high (CanHigh) and normal-high isoform groups.",
                        authors=["Surana"])
    same = [r for r in recs if L.is_same_source(r, src)]
    check("the source paper (STPCaT/CanHigh) is identified as same-source",
          any(r.pmid == "39000003" for r in same))
    check("an independent paper is NOT flagged as same-source",
          not L.is_same_source(recs[0], src))
    check("shares_authors catches the same group (Surana)",
          L.shares_authors(recs[2], src) and not L.shares_authors(recs[0], src))
    check("no source paper -> nothing excluded (but caller must note it)",
          not L.is_same_source(recs[0], None))

    # ══ Query builder — a sentence ANDs too many terms; derive keywords (live-caught bug) ══
    print("\n== search_query_for · hypothesis sentence -> keyword query ==")
    def _q_llm(prompt):
        return '{"query": "ERBB2 isoform glioblastoma"}'
    q = L.search_query_for("A specific ERBB2 isoform lacking the extracellular domain is "
                           "elevated in glioblastoma and drives invasiveness.", llm_fn=_q_llm)
    check("LLM keyword query is used", q == "ERBB2 isoform glioblastoma")
    qh = L.search_query_for("ERBB2 isoform elevated in glioblastoma", llm_fn=None)
    check("no-llm heuristic still yields keywords (not the raw sentence)",
          qh and "ERBB2" in qh and len(qh.split()) <= 6)
    check("empty hypothesis -> empty query", L.search_query_for("", llm_fn=_q_llm) == "")

    # relaxation: an over-specific query (too many ANDed terms) returns nothing -> broaden
    def _narrow_fetch(query, limit, timeout):
        # mimics Europe PMC: only the 2-term core matches; more terms -> 0 (like 'delta16' live)
        return _rows()[:limit] if len(query.split()) <= 2 else []
    recs_relaxed, q_used = L._search_relaxed("ERBB2 glioblastoma delta16 invasiveness",
                                             limit=6, fetch=_narrow_fetch)
    check("relaxation broadens an over-specific query until it returns records",
          len(recs_relaxed) > 0 and q_used == "ERBB2 glioblastoma")

    # ══ Phase 5 — corroboration axis (independent only, cited) ══════════════════════
    print("\n== corroboration · independent, cited, source excluded ==")
    corr = L.corroborate("ERBB2Δ16 isoform is higher in GBM than normal brain",
                         llm_fn=_stub_llm(), source_paper=src, fetch=_fetch)
    check("the source paper was excluded from corroboration",
          corr.excluded_same_source >= 1)
    check("status reflects one support + one refute -> mixed", corr.status == "mixed")
    check("supporting cite is real + checkable",
          corr.supporting and corr.supporting[0]["pmid"] == "39000001"
          and corr.supporting[0]["url"].startswith("https://doi.org/"))
    check("refuting cite captured", corr.refuting and corr.refuting[0]["pmid"] == "39000002")
    check("considered counts only independent papers (source excluded)", corr.considered == 2)
    check("audit retains every fetched row, including the excluded source paper",
          len(corr.records_assessed) == 3)
    check("excluded records carry an explicit non-independence tag",
          any(r["relation"] == "excluded_not_independent" and r["pmid"] == "39000003"
              for r in corr.records_assessed))
    check("no llm -> empty corroboration, no crash",
          L.corroborate("h", llm_fn=None, fetch=_fetch).status == "none")

    corr_noident = L.corroborate("ERBB2Δ16 higher in GBM", llm_fn=_stub_llm(),
                                 source_paper=None, fetch=_fetch)
    check("no source identity -> independence flagged UNVERIFIED",
          "UNVERIFIED" in corr_noident.independence_note)
    check("neutral papers are retained in the audit rather than silently discarded",
          any(r["relation"] == "neutral" and r["pmid"] == "39000003"
              for r in corr_noident.records_assessed))

    # ══ Phase 3 — dataset leads grounded in real abstracts ══════════════════════════
    print("\n== dataset_leads · literature-driven, grounded, not a hardcoded map ==")
    def _leads_llm(prompt):
        return ('{"leads": ["UCSC Xena Toil (TcgaTargetGtex_rsem_isoform_tpm) — transcript-level '
                'TPM for TCGA/GTEx", "GDC — gene-level only, wrong granularity"]}')
    leads = L.dataset_leads("TCGA-GBM isoform-level (transcript) TPM",
                            llm_fn=_leads_llm, fetch=_fetch)
    check("leads extracted from the (real) abstracts", len(leads) == 2)
    check("a transcript-level source (Xena Toil) is surfaced",
          any("xena" in x.lower() and "toil" in x.lower() for x in leads))
    check("no records -> no leads (no fabrication)",
          L.dataset_leads("x", llm_fn=_leads_llm, fetch=lambda q, l, t: []) == [])
    check("no llm -> no leads", L.dataset_leads("x", llm_fn=None, fetch=_fetch) == [])

    # ══ Phase 4 — answer-stripped data-handling brief (the leakage guard) ═══════════
    print("\n== data-handling brief · method flows, findings do NOT ==")
    mixed = ("Load the isoform TPM matrix; transcripts are Ensembl IDs in column 1. "
             "Filter to primary tumors. Apply log2(TPM+1). "
             "ERBB2Δ16 expression is significantly higher in GBM (p<0.001). "
             "Compare groups with a Mann-Whitney U test. "
             "The hypothesis is strongly supported by the data.")
    clean, removed = L.strip_findings(mixed)
    check("method/shape sentences are kept",
          "log2(TPM+1)" in clean and "Mann-Whitney" in clean and "Ensembl IDs" in clean)
    check("the finding sentence (higher/p<0.001) is stripped",
          "significantly higher" not in clean and "p<0.001" not in clean)
    check("the conclusion sentence (supported) is stripped",
          "strongly supported" not in clean)
    check("stripped sentences are surfaced (leak visible)", len(removed) == 2)

    def _brief_llm(prompt):
        # a model that (wrongly) tries to sneak a finding into the brief
        return ("Read expr.tsv: transcripts in column 1, values are log2(TPM+1). "
                "Keep primary-tumor samples only. Use a Mann-Whitney U test on the two groups. "
                "GBM shows markedly elevated ERBB2 delta-16, confirming the hypothesis.")
    brief, stripped = L.build_brief(testable_claim="ERBB2Δ16 higher in GBM",
                                    analysis_plan=["compare groups"], files=["expr.tsv"],
                                    genes=["ERBB2"], llm_fn=_brief_llm)
    check("brief keeps the method (Mann-Whitney, log2)",
          "Mann-Whitney" in brief and "log2(TPM+1)" in brief)
    check("brief drops the smuggled finding (elevated/confirming)",
          "elevated" not in brief.lower() and "confirming" not in brief.lower())
    check("the smuggled finding was recorded as stripped", len(stripped) >= 1)
    check("no llm -> empty brief", L.build_brief(testable_claim="c", analysis_plan=[],
          files=[], genes=[], llm_fn=None) == ("", []))

    # #3 — memory-safety directive appended (deterministically) for a big staged matrix
    big_brief, _ = L.build_brief(testable_claim="ERBB2Δ16 higher in GBM",
        analysis_plan=["compare groups"], files=["TcgaTargetGtex_rsem_isoform_tpm.gz"],
        genes=["ERBB2"], llm_fn=_brief_llm,
        files_with_sizes=[("TcgaTargetGtex_rsem_isoform_tpm.gz", 4_467_218_883)])
    check("a large staged matrix appends a STREAM+filter directive (the #3 memory fix)",
          "MEMORY-CRITICAL" in big_brief and "STREAM" in big_brief
          and "version suffix" in big_brief and "ERBB2" in big_brief)
    small_brief, _ = L.build_brief(testable_claim="c", analysis_plan=["x"], files=["small.tsv"],
        genes=["ERBB2"], llm_fn=_brief_llm,
        files_with_sizes=[("small.tsv", 50_000)])
    check("a small staged file gets NO memory directive (no false alarm)",
          "MEMORY-CRITICAL" not in small_brief)

    # Task #25 fix — the schema note lists REAL columns, incl. the GCT-preamble quirk that
    # actually caused the bug (GTEx's median-TPM file is NOT a plain-header TSV).
    tmp = Path(tempfile.mkdtemp(prefix="bioexec_litschema_"))
    gct_path = tmp / "gtex_median_tpm.gct.gz"
    with gzip.open(gct_path, "wt") as fh:
        fh.write("#1.2\n56200\t54\n")
        fh.write("Name\tDescription\tBrain - Cortex\tBrain - Cerebellum\tAdipose - Subcutaneous\n")
        fh.write("ENSG00000141510.16\tTP53\t12.3\t8.1\t5.4\n")
    schema_brief, _ = L.build_brief(testable_claim="c", analysis_plan=["x"], files=["gtex.gct.gz"],
        genes=["TP53"], llm_fn=_brief_llm, staged_paths=[str(gct_path)])
    check("the schema note skips the GCT preamble and reads the REAL header",
          "Brain - Cortex" in schema_brief and "Brain - Cerebellum" in schema_brief)
    check("the naive wrong guess ('Brain' alone, no region) is not what's listed",
          "'Brain'" not in schema_brief)
    check("no staged_paths -> no schema note (backward compatible, no false alarm)",
          "STAGED FILE SCHEMA" not in small_brief)

    # a PLAIN (non-gzipped) CSV — the other real-world shape, no GCT preamble
    csv_path = tmp / "clinical.csv"
    csv_path.write_text("patient_id,age,vital_status,tumor_stage\nTCGA-01,54,Alive,Stage II\n")
    csv_note = L._schema_note([str(csv_path)])
    check("a plain comma-delimited file is read correctly (delimiter auto-detected)",
          "vital_status" in csv_note and "tumor_stage" in csv_note)

    # a wide file (>60 columns) is capped, not dumped in full
    wide_path = tmp / "wide.tsv"
    cols = [f"sample_{i}" for i in range(80)]
    wide_path.write_text("gene\t" + "\t".join(cols) + "\n")
    wide_note = L._schema_note([str(wide_path)])
    check("a very wide file's column list is capped with a '+N more' summary",
          "sample_0" in wide_note and "+" in wide_note and "more" in wide_note
          and "sample_79" not in wide_note)

    # an unreadable/nonexistent path never raises — degrades to no note for that file only
    ok_note = L._schema_note([str(tmp / "does_not_exist.tsv"), str(csv_path)])
    check("a missing file is skipped silently; a sibling real file still gets its note",
          "vital_status" in ok_note)

    # REGRESSION (found live on the DGX against real UCSC Xena downloads, 2026-07-28): the
    # extension whitelist matched none of Xena's actual filenames -- a gzipped file with a
    # non-standard suffix, and a file with NO extension at all -- so every real staged PanCan
    # file silently produced an empty note. Content-sniffing (gzip magic bytes + a real
    # delimiter, not the filename) must handle both.
    xena_gz_path = tmp / "TCGA-RPPA-pancan-clean.xena.gz"   # real Xena naming: not .tsv.gz/.csv.gz
    with gzip.open(xena_gz_path, "wt") as fh:
        fh.write("SampleID\tHER2\tEGFR\tAKT1\n")
        fh.write("TCGA-01\t0.5\t1.2\t-0.3\n")
    xena_gz_note = L._schema_note([str(xena_gz_path)])
    check("a gzipped file with a non-standard suffix (.xena.gz) is still read (gzip sniffed by "
          "magic bytes, not the filename)", "HER2" in xena_gz_note and "EGFR" in xena_gz_note)

    xena_noext_path = tmp / "Survival_SupplementalTable_S1_20171025_xena_sp"   # NO extension
    xena_noext_path.write_text("sample\tOS\tOS.time\n" "TCGA-01\t1\t425\n")
    xena_noext_note = L._schema_note([str(xena_noext_path)])
    check("a file with NO extension at all is still read (tabular-ness is sniffed from content)",
          "OS.time" in xena_noext_note)

    # a non-tabular extension (e.g. a genome FASTA) is not misread as a header
    fasta_path = tmp / "genome.fasta"
    fasta_path.write_text(">chr1\nACGTACGT\n")
    check("a non-tabular extension yields no note (nothing to report, not a false parse)",
          L._schema_note([str(fasta_path)]) == "")

    # parquet schema (pyarrow already a project dependency)
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq_path = tmp / "expr.parquet"
        pq.write_table(pa.table({"gene_id": ["TP53"], "Brain_Cortex": [12.3],
                                 "Brain_Cerebellum": [8.1]}), pq_path)
        pq_note = L._schema_note([str(pq_path)])
        check("parquet schema names are read via pyarrow, no data materialized",
              "Brain_Cortex" in pq_note and "Brain_Cerebellum" in pq_note)
    except ImportError:
        print("  pyarrow absent — skipping the parquet schema check")

    print(f"\n{total - failures}/{total} passed"
          + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())

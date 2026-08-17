"""Contract for the lake cache, the mirror manifest, and the RED EDGE (HYP-30, HYP-31).

The load-bearing assertion is the red edge: the lake file list must NEVER be rendered into the
Requirements prompt. The lake is a cache the Provider consults AFTER a need is stated, not a
menu Requirements picks from — showing it 76 filenames would cap the reasoning at those 76.
The rest proves the cache does its job: a hit is served locally with no network and a verified
checksum; a corrupt file is refused rather than staged; a miss falls through to browsing; and
the manifest catches a truncated mirror.

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.coscientist.test_lake
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from . import lake as LK


# Biomni-realistic, DISTINCTIVE lake filenames — chosen so a substring cannot coincidentally
# appear in the expression-focused catalog (an earlier fixture used `gene_info`, which is a
# substring of the real `mygene_info` catalog entry and produced a false red-edge failure).
_F_GENE = "DisGeNET_gene_disease.csv"
_F_PATH = "Reactome_pathways.parquet"
_F_EXPR = "GDC_pancancer_matrix.tsv"
_F_DRUG = "BindingDB_targets.txt"


def _make_lake(tmp: Path) -> Path:
    d = tmp / "biomni_lake"
    d.mkdir(parents=True)
    (d / _F_GENE).write_bytes(b"disease,gene\ncancer,TP53\n" * 8)
    (d / _F_PATH).write_bytes(b"PAR1-fake-pathways" * 10)
    (d / _F_EXPR).write_text("gene\tsample1\nLDHC\t7.3\n")
    (d / _F_DRUG).write_text("drug\ttarget\naspirin\tPTGS1\n")
    LK.write_manifest(d)
    return d


def _run() -> int:  # noqa: C901
    failures = 0
    total = 0

    def check(name, cond):
        nonlocal failures, total
        total += 1
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    def _boom(_prompt):    # an llm_fn that must never be called when a cheap tier already matched
        raise AssertionError("LLM tier invoked though a deterministic tier should have matched")

    tmp = Path(tempfile.mkdtemp(prefix="bioexec_lake_"))
    lake_dir = _make_lake(tmp)

    # ══ HYP-30 · the manifest ═════════════════════════════════════════════════════════
    print("== HYP-30 · sha256 manifest ==")
    manifest = LK.read_manifest(lake_dir)
    check("a manifest is written for every file", len(manifest) == 4)
    check("  …with a sha256 and size per file",
          all(len(sha) == 64 and size > 0 for sha, size in manifest.values()))
    cache = LK.LakeCache(lake_dir)
    rep = cache.verify()
    check("a freshly-written mirror verifies clean", rep.clean and len(rep.ok) == 4)

    print("\n== HYP-30 · verify catches a truncated / corrupt mirror ==")
    (lake_dir / _F_PATH).write_bytes(b"TRUNCATED")   # corrupt one manifested file
    rep2 = LK.LakeCache(lake_dir).verify()
    check("a corrupted file is reported MISMATCHED, not silently accepted",
          _F_PATH in rep2.mismatched and not rep2.clean)
    (lake_dir / "extra_unmanifested.csv").write_text("x\n")
    rep3 = LK.LakeCache(lake_dir).verify()
    check("a file not in the manifest is reported unmanifested",
          "extra_unmanifested.csv" in rep3.unmanifested)
    # Rebuild clean for the lookup tests.
    (lake_dir / "extra_unmanifested.csv").unlink()
    (lake_dir / _F_PATH).write_bytes(b"PAR1-fake-pathways" * 10)
    LK.write_manifest(lake_dir)
    cache = LK.LakeCache(lake_dir)

    # ══ HYP-31 · lookup ═══════════════════════════════════════════════════════════════
    print("\n== HYP-31 · lookup matches by normalised stem ==")
    check("exact id resolves to the file",
          cache.lookup("Reactome_pathways").name == _F_PATH)
    check("extension-agnostic (a request WITH the extension still matches)",
          cache.lookup(_F_PATH) is not None)
    check("underscore/space tolerant",
          cache.lookup("DisGeNET gene disease").name == _F_GENE)
    check("containment: a longer query matches a lake file it contains",
          cache.lookup("GDC pancancer matrix, tumour vs normal").name == _F_EXPR)
    check("an alias widens the net",
          cache.lookup("expression", aliases=("GDC_pancancer_matrix",)) is not None)
    check("a genuine miss returns None", cache.lookup("cryo_em_structures") is None)

    print("\n== token overlap · a near-synonym phrase finds the file (offline, no LLM) ==")
    # 'reactome signalling pathways' shares {reactome, pathways} with Reactome_pathways -> hit,
    # with NO llm_fn (deterministic tier 3). A single generic word must NOT manufacture a hit.
    check(">=2 shared significant tokens hits", cache.lookup("Reactome signalling pathways") is not None
          and cache.lookup("Reactome signalling pathways").name == _F_PATH)
    check("one generic shared word does NOT hit (conservative)",
          cache.lookup("some other matrix") is None)

    print("\n== LLM tier · description match (Provider-only escalation, Biomni-style) ==")
    cache._descriptions = {_F_EXPR: "GDC pan-cancer RNA-seq expression matrix, tumour vs normal.",
                           _F_GENE: "DisGeNET gene-disease associations.",
                           _F_PATH: "Reactome canonical biological pathways."}
    items = sorted(cache._index.items())
    idx_of = lambda name: next(i for i, (n, p) in enumerate(items) if p.name == name)  # noqa: E731
    # A phrasing filename tokens cannot catch, but the DESCRIPTION can:
    llm_expr = lambda p: '{"index": %d}' % idx_of(_F_EXPR)  # noqa: E731
    hit_llm = cache.lookup("transcriptome profiling of cancer versus healthy samples", llm_fn=llm_expr)
    check("LLM tier matches on description where tokens fail",
          hit_llm is not None and hit_llm.name == _F_EXPR)
    check("the LLM hit is still sha256-verified", hit_llm.verified is True)
    check("LLM -1 is an honest miss, never a guessed file",
          cache.lookup("mass-spec proteomics raw spectra", llm_fn=lambda p: '{"index": -1}') is None)
    check("an out-of-range LLM index is a miss, not a crash",
          cache.lookup("anything", llm_fn=lambda p: '{"index": 999}') is None)
    check("unparseable LLM output is a miss",
          cache.lookup("anything", llm_fn=lambda p: "no json here") is None)
    check("the deterministic tiers run WITHOUT ever calling the LLM",
          cache.lookup("Reactome_pathways", llm_fn=_boom).name == _F_PATH)

    print("\n== HYP-31 · a hit is verified against the manifest ==")
    hit = cache.lookup("Reactome_pathways")
    check("a hit carries its sha256", len(hit.sha256) == 64)
    check("  …and is verified True against the manifest", hit.verified is True)

    print("\n== HYP-31 · staging copies out; the lake stays pristine ==")
    stage = tmp / "stage"
    dest = cache.stage_into(hit, stage)
    check("the file is copied into the run's stage dir", dest.exists() and dest.parent == stage)
    check("the lake original is untouched", (lake_dir / _F_PATH).exists())

    print("\n== HYP-31 · a null lake (no dir) is a clean no-op ==")
    null = LK.LakeCache(tmp / "does_not_exist")
    check("an absent lake is simply unavailable", not null.available())
    check("  …and lookup returns None rather than raising",
          null.lookup("Reactome_pathways") is None)

    # ══ HYP-31 · the Provider consults the lake FIRST ═════════════════════════════════
    print("\n== HYP-31 · the Provider serves an unmet item from the lake, no network ==")
    from .provider import Provider
    from .resources import ResourceRequest, ResourceItem

    # An item NOT in the catalog (would normally go to browsing) but present in the lake.
    req = ResourceRequest(hypothesis_id="h", statement="s",
                          triage="needs_provisioning")
    req.items = [ResourceItem("GDC_pancancer_matrix", "dataset",
                              why="need pancancer expression", in_catalog=False)]
    logs: list[str] = []
    # offline=True proves the lake path takes NO network: browsing is disabled offline, so a
    # staged result can only have come from the lake.
    prov = Provider(str(tmp / "provstage"), offline=True, install_libs=False,
                    llm_fn=None, lake=cache, log=logs.append)
    man = prov.provision(req)
    staged = [i for i in man.items if i.status == "staged"]
    check("the unmet item was satisfied from the lake while OFFLINE",
          len(staged) == 1 and man.lake_hits == 1)
    check("  …tagged tier T0 (pre-staged, the most reproducible)", staged[0].tier == "T0")
    check("  …with a 'no network' provenance note", "no network" in staged[0].detail)
    check("  …and the log says LAKE", any("LAKE" in m for m in logs))

    print("\n== HYP-31 · a corrupt lake hit is refused, not staged ==")
    (lake_dir / _F_PATH).write_bytes(b"CORRUPT")     # break it, keep the old manifest
    bad_cache = LK.LakeCache(lake_dir)
    req2 = ResourceRequest(hypothesis_id="h", statement="s", triage="needs_provisioning")
    req2.items = [ResourceItem("Reactome_pathways", "dataset", in_catalog=False)]
    logs2: list[str] = []
    prov2 = Provider(str(tmp / "ps2"), offline=True, install_libs=False, lake=bad_cache,
                     log=logs2.append)
    man2 = prov2.provision(req2)
    check("a sha256-failing lake file is NOT staged (corrupt is worse than a miss)",
          man2.lake_hits == 0 and not any(i.status == "staged" for i in man2.items))
    check("  …and the failure is logged", any("FAILED sha256" in m for m in logs2))
    (lake_dir / _F_PATH).write_bytes(b"PAR1-fake-pathways" * 10)  # restore

    # ══ THE RED EDGE · the lake list never reaches the Requirements prompt ════════════
    print("\n== RED EDGE · the lake file list is NEVER rendered to Requirements ==")
    from . import requirements as RQ
    captured = {}

    def _spy(prompt):
        captured["p"] = prompt
        return '{"triage":"wet_lab_only","testable_claim":"","genes":[],"resource_ids":[],"rationale":"x"}'

    RQ.triage_llm({"id": "h", "statement": "Is LDHC linked to survival?"}, _spy)
    prompt = captured["p"]
    check("the Requirements prompt contains NONE of the lake filenames (stems)",
          all(LK._normalise(f) not in LK._normalise(prompt)
              for f in (_F_GENE, _F_PATH, _F_EXPR, _F_DRUG)))
    check("  …nor the raw filenames", all(f not in prompt
          for f in (_F_GENE, _F_PATH, _F_EXPR, _F_DRUG)))
    check("  …nor the manifest name", "SHA256SUMS" not in prompt)

    # The structural guarantee: requirements.py never imports the lake, and the provider does.
    req_src = Path(RQ.__file__).read_text()
    prov_src = Path(RQ.__file__).parent.joinpath("provider.py").read_text()
    check("requirements.py does not import LakeCache (it never sees the lake)",
          "LakeCache" not in req_src and "from .lake" not in req_src)
    check("the lake is imported ONLY by the provider (a cache, not a catalog)",
          "LakeCache" in prov_src)

    print(f"\n{total - failures}/{total} passed"
          + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())

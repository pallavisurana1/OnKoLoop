"""Contract for `provider.py`'s acquisition-loop wiring — the PROVIDER-side half of the Task
#25 schema-note fix (the EXECUTOR-side half — demo_pipeline.py's STAGE 3 brief construction —
is tested separately in `test_demo_pipeline.py`'s `build_executor_brief` section).

No live model: `ACQ.acquire` is monkeypatched to capture its `brief` kwarg instead of actually
running a codegen loop. This isolates exactly what changed — does `_maybe_acquire` compute a
real schema note from the REAL staged files and thread it through — from everything acquisition
itself already covers in `test_acquisition.py`.

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.coscientist.test_provider
"""
from __future__ import annotations

import gzip
import os
import sys
import tempfile
from pathlib import Path

from . import acquisition as ACQ
from . import db_resolver as DBR
from .provider import Provider
from .provisioner import Provisioner
from .resources import ProvisionedItem, ProvisionManifest, ResourceRequest


def _run() -> int:
    failures = 0
    total = 0

    def check(name, cond):
        nonlocal failures, total
        total += 1
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    tmp = Path(tempfile.mkdtemp(prefix="bioexec_provtest_"))

    # Two small staged tabular files -- triggers ACQ.shaping_needed's "join" path (>=2 files)
    # without needing a genuinely large matrix.
    gct_path = tmp / "gtex_median_tpm.gct.gz"
    with gzip.open(gct_path, "wt") as fh:
        fh.write("#1.2\n56200\t54\n")
        fh.write("Name\tDescription\tBrain - Cortex\tBrain - Cerebellum\n")
        fh.write("ENSG00000141510.16\tTP53\t12.3\t8.1\n")
    clinical_path = tmp / "clinical.tsv"
    clinical_path.write_text("patient_id\tvital_status\nTCGA-01\tAlive\n")

    man = ProvisionManifest(hypothesis_id="h1", items=[
        ProvisionedItem(id="gtex", kind="dataset", status="staged", path=str(gct_path),
                        bytes=gct_path.stat().st_size),
        ProvisionedItem(id="clinical", kind="dataset", status="staged", path=str(clinical_path),
                        bytes=clinical_path.stat().st_size),
    ])
    req = ResourceRequest(hypothesis_id="h1", statement="S",
                          testable_claim="TP53 expression varies across brain regions",
                          genes=["TP53"])

    captured = {}

    def _fake_acquire(req_, raw_files, targets, out_dir, *, model=None, timeout=900.0, log=None,
                      brief=""):
        captured["brief"] = brief
        captured["raw_files"] = list(raw_files)
        return ACQ.AcquisitionResult(False, "test stub -- never actually shapes anything")

    prev_backend = os.environ.get("EXECUTOR_LLM_BACKEND")
    orig_acquire = ACQ.acquire
    os.environ["EXECUTOR_LLM_BACKEND"] = "ollama"   # _maybe_acquire no-ops under "stub"
    ACQ.acquire = _fake_acquire
    try:
        prov = Provider(str(tmp / "stage"), offline=False, llm_fn=lambda p: "irrelevant",
                        acq_model="test-model")
        prov._maybe_acquire(man, req)
        check("_maybe_acquire actually calls ACQ.acquire (not skipped)", "brief" in captured)
        check("the REAL staged GCT columns reach acquire()'s brief (Task #25 fix, provider side)",
              "Brain - Cortex" in captured.get("brief", "")
              and "Brain - Cerebellum" in captured.get("brief", ""))
        check("both staged raw files are passed through", len(captured.get("raw_files", [])) == 2)
    finally:
        ACQ.acquire = orig_acquire
        if prev_backend is None:
            os.environ.pop("EXECUTOR_LLM_BACKEND", None)
        else:
            os.environ["EXECUTOR_LLM_BACKEND"] = prev_backend

    # ── guard rails: _maybe_acquire must no-op (never call ACQ.acquire) in these cases ──
    captured.clear()
    ACQ.acquire = _fake_acquire
    try:
        prov_offline = Provider(str(tmp / "stage2"), offline=True, llm_fn=lambda p: "x")
        prov_offline._maybe_acquire(man, req)
        check("offline Provider never calls ACQ.acquire", "brief" not in captured)

        prov_nomodel = Provider(str(tmp / "stage3"), offline=False, llm_fn=None)
        prov_nomodel._maybe_acquire(man, req)
        check("no llm_fn -> never calls ACQ.acquire", "brief" not in captured)

        os.environ["EXECUTOR_LLM_BACKEND"] = "stub"
        prov_stub = Provider(str(tmp / "stage4"), offline=False, llm_fn=lambda p: "x")
        prov_stub._maybe_acquire(man, req)
        check("stub backend -> never calls ACQ.acquire (canned codegen carries no repair signal)",
              "brief" not in captured)
    finally:
        ACQ.acquire = orig_acquire
        if prev_backend is None:
            os.environ.pop("EXECUTOR_LLM_BACKEND", None)
        else:
            os.environ["EXECUTOR_LLM_BACKEND"] = prev_backend

    # ── regression: OUR OWN db_resolver accessors must run even when Biomni isn't installed ──
    # provider.py used to gate the entire db_resolver tier behind DBR.available() (whether
    # `biomni` is importable) -- but xena_resolve/g1k_resolve/fantom5_resolve/hocomoco_resolve
    # (and the PanCanAtlas manifest entries) need no Biomni at all; db_resolver.resolve() already
    # checks available() itself, only right before it would try Biomni's own query_* tools. The
    # outer gate silently disabled every one of OUR accessors on any machine without Biomni (e.g.
    # a laptop) -- found live when a comparative run on such a machine never even tried them.
    print("\n== regression: db_resolver tier runs without Biomni (provider.py gate removed) ==")
    real_file = tmp / "fake_mc3.tsv"
    real_file.write_text("gene\tDNA_VAF\nTP53\t0.4\n")

    def _fake_resolve(requirement, dest_dir, *, log=None, llm_fn=None, context=""):
        return DBR.DbResult("fake_tool", requirement, ok=True, path=str(real_file),
                            n_bytes=real_file.stat().st_size, detail="fake hit")

    fake_man = ProvisionManifest(hypothesis_id="h2", items=[
        ProvisionedItem(id="pan-cancer somatic mutation data", kind="dataset", status="unmet",
                        required=False),
    ])
    req2 = ResourceRequest(hypothesis_id="h2", statement="S", testable_claim="C")

    orig_available, orig_resolve = DBR.available, DBR.resolve
    orig_provisioner_provision = Provisioner.provision
    DBR.available = lambda: False           # simulate Biomni NOT installed
    DBR.resolve = _fake_resolve
    Provisioner.provision = lambda self, req: fake_man
    try:
        prov2 = Provider(str(tmp / "stage5"), offline=False, llm_fn=lambda p: "x")
        result_man = prov2._provision_impl(req2)
        item = result_man.items[0]
        check("the item got staged via OUR accessor despite DBR.available()==False",
              item.status == "staged" and item.path == str(real_file))
    finally:
        DBR.available, DBR.resolve = orig_available, orig_resolve
        Provisioner.provision = orig_provisioner_provision

    print(f"\n{total - failures}/{total} passed"
          + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())

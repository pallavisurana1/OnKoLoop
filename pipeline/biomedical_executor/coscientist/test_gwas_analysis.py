"""Offline contract for the validated GWAS association audit."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from .analysis import judge
from .gwas_analysis import run_if_compatible
from .resources import ProvisionedItem, ProvisionManifest, ResourceRequest


class GwasAuditTests(unittest.TestCase):
    def test_absent_external_row_is_not_nonreplication(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            table = root / "paper_public_data.tsv"
            table.write_text(
                "relation\tpaper_lead\tpubmed_id\trsid\tpvalue\tor_beta\n"
                "source_publication\ttrue\t1\trs1\t1e-9\t1.2\n"
                "source_publication\ttrue\t1\trs2\t2e-8\t1.1\n"
                "comparable_publication\tfalse\t2\trs9\t1e-10\t1.3\n"
            )
            manifest = ProvisionManifest("h", items=[
                ProvisionedItem("paper_public_data", "dataset", "staged",
                                path=str(table), tier="user")])
            metrics = run_if_compatible(
                manifest, out_dir=root,
                analysis_spec={"kind": "gwas_catalog_recurrence"},
                claim_text="Test recurrence of rs1 and rs2")
            self.assertEqual(metrics["n_source_genomewide_significant"], 2)
            self.assertEqual(metrics["n_external_catalog_recurrence"], 0)
            self.assertFalse(metrics["replication_assessable"])
            self.assertIn("not assessable", metrics["per_variant"]["rs1"]
                          ["replication_interpretation"])

            request = ResourceRequest("h", statement="two loci replicate")
            request.testable_claim = "two loci replicate independently"
            verdict = judge(request, metrics, llm_fn=lambda _prompt:
                            '{"status":"refuted","rationale":"zero recurrence",'
                            '"limits":"catalog only"}')
            self.assertEqual(verdict["status"], "uncertain")
            self.assertEqual(verdict["judge"], "llm+scope_guard")

    def test_external_catalog_recurrence_does_not_establish_replication(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            table = root / "data.tsv"
            table.write_text(
                "relation\tpaper_lead\tpubmed_id\trsid\tpvalue\tor_beta\n"
                "source_publication\ttrue\t1\trs1\t1e-9\t1.2\n"
                "comparable_publication\tfalse\t2\trs1\t1e-10\t1.3\n")
            manifest = ProvisionManifest("h", items=[ProvisionedItem(
                "data", "dataset", "staged", path=str(table), tier="user")])
            metrics = run_if_compatible(manifest, out_dir=root,
                analysis_spec={"kind": "gwas_catalog_recurrence"})
            self.assertEqual(metrics["n_external_catalog_recurrence"], 1)
            self.assertFalse(metrics["replication_assessable"])
            self.assertFalse(metrics["directional_verdict_allowed"])
            request = ResourceRequest("h", statement="rs1 replicates independently")
            verdict = judge(request, metrics, llm_fn=lambda _: '{"status":"supported"}')
            self.assertEqual(verdict["status"], "uncertain")

    def test_mechanistic_contract_declines_gwas_audit(self):
        manifest = ProvisionManifest("h", items=[])
        metrics = run_if_compatible(
            manifest, out_dir=Path("outputs"),
            analysis_spec={"kind": "enhancer_activity"},
            claim_text="rs1 changes enhancer activity")
        self.assertIsNone(metrics)

if __name__ == "__main__":
    unittest.main()

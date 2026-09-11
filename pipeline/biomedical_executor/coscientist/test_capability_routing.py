"""Regression checks for specialised analysis routing."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from .demo_pipeline import (_dataset_contract_mismatch, _local_de_inputs,
                            _run_local_de_adapter)
from .resources import ProvisionedItem, ProvisionManifest, ResourceRequest


class CapabilityRoutingTests(unittest.TestCase):
    def test_gwas_tsv_is_not_expression(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            gwas = root / "paper_public_data.tsv"
            gwas.write_text("relation\tpubmed_id\trsid\tpvalue\nsource\t1\trs1\t1e-8\n")
            clinical = root / "clinical.tsv"
            clinical.write_text("sample_barcode\tsample_type\nA\tcase\n")
            manifest = ProvisionManifest("h1", items=[
                ProvisionedItem("gwas", "dataset", "staged", path=str(gwas), tier="user"),
                ProvisionedItem("clinical", "dataset", "staged", path=str(clinical), tier="user"),
            ])
            matrix, metadata = _local_de_inputs(manifest)
            self.assertIsNone(matrix)
            self.assertEqual(metadata, clinical)

    def test_incompatible_de_label_falls_back_to_generic(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            gwas = root / "paper_public_data.tsv"
            gwas.write_text("relation\tpubmed_id\trsid\tpvalue\nsource\t1\trs1\t1e-8\n")
            manifest = ProvisionManifest("h1", items=[
                ProvisionedItem("gwas", "dataset", "staged", path=str(gwas), tier="user"),
            ])
            request = ResourceRequest(hypothesis_id="h1", statement="variant association")
            request.analysis_spec = {"kind": "differential_expression"}
            old = os.environ.get("BIOEXEC_ANALYSIS_BACKEND")
            os.environ["BIOEXEC_ANALYSIS_BACKEND"] = "local"
            try:
                selected = _run_local_de_adapter(request, manifest, out_dir=root,
                                                 trace=lambda _message: None)
            finally:
                if old is None:
                    os.environ.pop("BIOEXEC_ANALYSIS_BACKEND", None)
                else:
                    os.environ["BIOEXEC_ANALYSIS_BACKEND"] = old
            self.assertIsNone(selected)

    def test_contract_gate_is_modality_driven(self):
        with tempfile.TemporaryDirectory() as temp:
            table = Path(temp) / "paper_public_data.tsv"
            table.write_text(
                "relation\tpaper_lead\tpubmed_id\trsid\tpvalue\tor_beta\tgenotype\n"
                "source_publication\ttrue\t1\trs1\t1e-9\t1.2\tAA\n")
            manifest = ProvisionManifest("h1", items=[
                ProvisionedItem("catalog", "dataset", "staged",
                                path=str(table), tier="user"),
                ProvisionedItem("methylation", "dataset", "unmet", required=False),
            ])
            hypothesis = {"analysis_contract": {
                "kind": "methylation_association",
                "required_modalities": ["methylation_matrix", "sample_metadata"],
                "required_metadata": ["sample identifier", "group factor"],
            }}
            reason, check = _dataset_contract_mismatch(hypothesis, manifest)
            self.assertIn("typed analysis contract", reason)
            self.assertIn("methylation_matrix", check["missing_modalities"])

            # No dataset name or disease is special: the same artifact passes a contract that
            # only requires a modality its schema actually exposes.
            compatible = {"analysis_contract": {
                "kind": "custom", "required_modalities": ["variant_calls"],
                "required_metadata": [],
            }}
            reason2, _ = _dataset_contract_mismatch(compatible, manifest)
            self.assertEqual(reason2, "")


if __name__ == "__main__":
    unittest.main()

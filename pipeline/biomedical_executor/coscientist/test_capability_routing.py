"""Regression checks for specialised analysis routing."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from .demo_pipeline import _local_de_inputs, _run_local_de_adapter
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


if __name__ == "__main__":
    unittest.main()

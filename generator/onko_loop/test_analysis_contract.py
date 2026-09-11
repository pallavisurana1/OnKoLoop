from types import SimpleNamespace
import unittest

from .analysis_contract import build_contract


class AnalysisContractTests(unittest.TestCase):
    def test_explicit_contract_is_not_overridden_by_prose(self):
        hypothesis = SimpleNamespace(
            statement="rs757210 changes HNF1B promoter methylation",
            discriminating_prediction="Risk carriers differ in promoter methylation",
            analysis_contract={
                "kind": "methylation_association",
                "required_modalities": ["methylation_matrix", "sample_metadata"],
                "required_metadata": ["sample identifier", "genotype"],
                "primary_outcome": "CpG beta value by genotype",
                "controls": ["ancestry covariates"],
                "minimum_requirements": ["probe-level measurements"],
                "admissible_methods": ["linear model"],
                "resolution_limit": "association is not causation",
                "status": "needs_data",
                "rationale": "The proposed readout is a methylation measurement.",
            },
        )
        self.assertEqual(build_contract(hypothesis).kind, "methylation_association")

    def test_missing_contract_is_not_inferred_from_keywords(self):
        hypothesis = SimpleNamespace(
            statement="promoter methylation changes gene expression through splice isoforms",
            discriminating_prediction="Measure the difference",
            analysis_contract={},
        )
        contract = build_contract(hypothesis)
        self.assertEqual(contract.kind, "custom_or_bench")
        self.assertEqual(contract.status, "not_ready")


if __name__ == "__main__":
    unittest.main()

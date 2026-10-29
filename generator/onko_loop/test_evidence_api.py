from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .claim_ledger import SourceClaim, fact_check_claims, ledger_context
from .evidence_api import EvidenceAPIError, api_host, configured_network_hosts, search_claim
from .pubmed import verify_identifiers
from .report import to_manuscript_opportunities, write_outputs


class EvidenceAPITests(unittest.TestCase):
    def test_api_host_requires_secure_remote_url(self):
        self.assertEqual(api_host({"base_url": "https://paperclip.gxl.ai/api/v1"}), "paperclip.gxl.ai")
        self.assertEqual(api_host({"base_url": "http://localhost:9000/api/v1"}), "localhost")
        with self.assertRaisesRegex(EvidenceAPIError, "HTTPS"):
            api_host({"base_url": "http://example.org/api/v1"})
        with self.assertRaisesRegex(EvidenceAPIError, "/api/v1"):
            api_host({"base_url": "https://example.org/v1"})
        with self.assertRaisesRegex(EvidenceAPIError, "credentials"):
            api_host({"base_url": "https://user:pass@example.org/api/v1"})

    def test_only_enabled_literature_sources_are_added_to_network_allowlist(self):
        self.assertEqual(configured_network_hosts({}), set())
        self.assertEqual(configured_network_hosts({"pubmed": {"enabled": True}}),
                         {"www.ebi.ac.uk"})
        self.assertEqual(configured_network_hosts({
            "evidence_api": {"enabled": True, "base_url": "https://paperclip.gxl.ai/api/v1"},
        }), {"paperclip.gxl.ai", "www.ebi.ac.uk"})

    def test_claim_request_sends_only_claim_and_verifies_both_identifiers(self):
        payload = {
            "id": "request-1",
            "claim": "A concise scientific claim",
            "model_version": "test-model",
            "counts": {"retrieved": 2, "supports": 1, "refutes": 1, "neutral": 0},
            "supports": [{
                "evidence": "A supporting passage.",
                "confidence": 0.9,
                "weight": 1.0,
                "section": "Results",
                "paper": {"title": "Supporting study", "pmid": "123", "doi": "10.1/test"},
            }],
            "refutes": [{
                "evidence": "A conflicting passage.",
                "confidence": 0.8,
                "weight": 0.8,
                "section": "Discussion",
                "paper": {"title": "Different study", "pmid": "456", "doi": "10.1/wrong"},
            }],
            "neutral": [],
        }
        response = SimpleNamespace(status_code=200, json=lambda: payload)
        config = {"base_url": "https://paperclip.gxl.ai/api/v1", "limit": 4}
        verifier = lambda identifiers: {
            "pmid:123": {"title": "Supporting study", "year": "2022", "retracted": False},
            "doi:10.1/test": {"title": "Supporting study", "year": "2022", "retracted": False},
            # A matching PMID must not conceal a DOI mismatch.
            "pmid:456": {"title": "Different study", "year": "2020", "retracted": False},
        }
        with patch.dict(os.environ, {"PAPERCLIP_API_KEY": "test-key"}):
            with patch("onko_loop.evidence_api.requests.post", return_value=response) as post:
                result = search_claim("A concise scientific claim", config, verify=verifier)

        self.assertEqual(post.call_args.args[0], "https://paperclip.gxl.ai/api/v1/claims/support")
        self.assertEqual(post.call_args.kwargs["headers"]["X-API-Key"], "test-key")
        request = post.call_args.kwargs["json"]
        self.assertEqual(request["claim"], "A concise scientific claim")
        self.assertEqual(request["limit"], 4)
        self.assertFalse(request["include_context"])
        self.assertEqual(set(request), {"claim", "limit", "min_conf", "include_neutral", "include_context"})
        self.assertFalse(post.call_args.kwargs["allow_redirects"])
        self.assertEqual(result["supports"][0]["europe_pmc_status"], "verified")
        self.assertEqual(result["refutes"][0]["europe_pmc_status"], "not_found")

    def test_missing_key_and_invalid_claim_are_explicit_errors(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(EvidenceAPIError, "PAPERCLIP_API_KEY"):
                search_claim("A valid scientific claim", {}, verify=lambda _: {})
        with patch.dict(os.environ, {"PAPERCLIP_API_KEY": "test"}):
            with self.assertRaisesRegex(EvidenceAPIError, "3 to 590"):
                search_claim("x" * 591, {}, verify=lambda _: {})

    def test_europe_pmc_verification_requires_exact_returned_identifiers(self):
        response = {
            "resultList": {"result": [
                {"pmid": "123", "doi": "10.1/test", "title": "Exact paper",
                 "pubYear": "2022", "isRetracted": False},
                {"pmid": "456", "doi": "10.1/other", "title": "Other paper",
                 "pubYear": "2020", "isRetracted": True},
            ]}
        }
        with patch("onko_loop.pubmed._get", return_value=response) as get:
            verified = verify_identifiers([
                {"pmid": "123", "doi": "10.1/test"},
                {"pmid": "456", "doi": "10.1/wrong"},
            ])
        self.assertIn("EXT_ID:123", get.call_args.args[0]["query"])
        self.assertEqual(verified["pmid:123"]["title"], "Exact paper")
        self.assertEqual(verified["doi:10.1/test"]["retracted"], False)
        self.assertNotIn("doi:10.1/wrong", verified)

    def test_fact_check_is_disabled_by_default_and_records_api_errors_when_enabled(self):
        claim = SourceClaim(id="C1", claim="A claim with enough characters for review.")
        with patch("onko_loop.evidence_api.search_claim") as search:
            fact_check_claims([claim], {"evidence_api": {"enabled": False}})
        search.assert_not_called()

        with patch("onko_loop.evidence_api.search_claim",
                   side_effect=EvidenceAPIError("missing key")):
            fact_check_claims([claim], {
                "claim_ledger": {"literature_claim_limit": 1},
                "evidence_api": {"enabled": True, "max_claims": 1},
            })
        self.assertEqual(claim.evidence_api, {"status": "unavailable", "error": "missing key"})

    def test_external_passages_do_not_change_hypothesis_prompt_context(self):
        claim = SourceClaim(id="C1", claim="A source claim.")
        claim.evidence_api = {"status": "available", "supports": [{"evidence": "external passage"}]}
        self.assertNotIn("external passage", ledger_context([claim]))

    def test_manuscript_opportunities_are_cautious_and_show_verification(self):
        report = to_manuscript_opportunities([{
            "id": "C1",
            "claim": "A source claim.",
            "evidence_api": {
                "status": "available",
                "counts": {"supports": 1, "refutes": 0, "neutral": 0},
                "model_version": "test-model",
                "supports": [{
                    "evidence": "A supporting passage.",
                    "europe_pmc_status": "verified",
                    "europe_pmc_retracted": False,
                    "citation_url": "https://pubmed.ncbi.nlm.nih.gov/123/",
                    "paper": {"title": "A study", "pmid": "123", "year": 2022, "retracted": True},
                }],
                "refutes": [],
                "neutral": [],
            },
        }])
        self.assertIn("does not validate claims", report)
        self.assertIn("Europe PMC identifier check: **verified**", report)
        self.assertIn("Retraction warning", report)
        self.assertIn("before adding it as supporting context", report)

    def test_write_outputs_emits_manuscript_opportunities_artifact(self):
        run_meta = {"source_claim_ledger": [{
            "id": "C1",
            "claim": "A source claim.",
            "evidence_api": {"status": "unavailable", "error": "missing key"},
        }], "input_diagnostics": {"supplement_tables": [{
            "source": "tables.xlsx",
            "sheet": "S15",
            "title": "Gene nominations",
            "data_rows": 4,
            "columns": 4,
            "chunk_count": 1,
            "column_names": ["Gene", "PIP"],
            "numeric_ranges": {"PIP": [0.64, 0.91]},
            "sample_records": [{"row": 3, "values": {"Gene": "GENE1", "PIP": "0.91"}}],
        }]}}
        with tempfile.TemporaryDirectory() as output_dir:
            outputs = write_outputs(output_dir, [], run_meta)
            path = Path(outputs["manuscript_opportunities"])
            self.assertTrue(path.is_file())
            self.assertIn("missing key", path.read_text())
            table_summary = Path(outputs["supplement_table_summary"])
            self.assertTrue(table_summary.is_file())
            self.assertIn("Gene nominations", table_summary.read_text())


if __name__ == "__main__":
    unittest.main()

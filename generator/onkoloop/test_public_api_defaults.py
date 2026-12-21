"""API defaults must reach every entry point; offline runs must never retrieve remotely."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from .config import load_config, public_api_enabled
from . import pubmed, semantic_scholar
from .claim_ledger import SourceClaim, fact_check_claims
from .agents import EvidenceAgent
from . import test_agents as fixtures
from .test_agents import Retriever, Scripted


class PublicAPIDefaultTests(unittest.TestCase):
    def test_real_defaults_enable_both_literature_axes(self):
        cfg = load_config()
        self.assertTrue(cfg['internet'])
        self.assertTrue(pubmed.enabled(cfg))
        self.assertTrue(semantic_scholar.enabled(cfg))

    def test_shipped_profiles_are_online_except_mock(self):
        for path in (Path(__file__).parents[1] / 'configs').glob('*.json'):
            with self.subTest(profile=path.name):
                cfg = load_config(str(path))
                expected = bool(cfg["internet"]) and cfg["provider"] != "mock"
                self.assertEqual(public_api_enabled(cfg), expected)

    def test_explicit_offline_and_mock_disable_all_public_services(self):
        for cfg in ({'internet': False}, {'provider': 'mock'}, {'_internet_enabled': False}):
            self.assertFalse(pubmed.enabled(cfg))
            self.assertFalse(semantic_scholar.enabled(cfg))
        with patch.dict(os.environ, {'ONKO_LOOP_INTERNET': '0'}):
            self.assertFalse(public_api_enabled(load_config()))

    def test_per_service_disable_does_not_disable_other_axis(self):
        cfg = {'pubmed': {'enabled': False}}
        self.assertFalse(pubmed.enabled(cfg))
        self.assertTrue(semantic_scholar.enabled(cfg))

    def test_default_claim_and_hypothesis_searches_are_attempted(self):
        cfg = load_config()
        claim = SourceClaim(id='C1', claim='EGFR drives T-cell exclusion', entities=['EGFR'])
        with patch('onkoloop.pubmed.search_best', return_value=([], 'EGFR')) as search:
            fact_check_claims([claim], cfg)
            h = fixtures.EvidenceTests().hyp()
            EvidenceAgent(Scripted(['{}']), cfg).attach(h, Retriever(1))
        self.assertEqual(search.call_count, 2)
        self.assertEqual(claim.literature_status, 'no_records_found')

    def test_failure_is_recorded_separately_from_no_matches(self):
        claim = SourceClaim(id='C1', claim='EGFR drives T-cell exclusion')
        with patch('onkoloop.pubmed.search_best', side_effect=pubmed.PubMedError('HTTP 503')):
            fact_check_claims([claim], load_config())
        self.assertIn('unavailable', claim.literature_status)
        self.assertIn('HTTP 503', claim.literature_status)

    def test_external_evidence_does_not_require_a_local_retriever(self):
        with patch('onkoloop.pubmed.search_best', return_value=([], 'EGFR')) as search:
            EvidenceAgent(Scripted(['{}']), load_config()).attach(fixtures.EvidenceTests().hyp(), None)
        search.assert_called_once()

    def test_europe_pmc_retries_transient_failures(self):
        import requests
        response = requests.Response()
        response.status_code = 503
        unavailable = requests.HTTPError(response=response)
        from unittest.mock import Mock
        success = Mock()
        success.raise_for_status.return_value = None
        success.json.return_value = {'hitCount': 3}
        with patch('onkoloop.pubmed.requests.get', side_effect=[unavailable, success]) as get, \
             patch('onkoloop.pubmed.time.sleep'):
            self.assertEqual(pubmed.count('EGFR'), 3)
        self.assertEqual(get.call_count, 2)

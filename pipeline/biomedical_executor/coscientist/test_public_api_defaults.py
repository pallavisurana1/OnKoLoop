"""Public API routing follows resolved defaults, not the presence of raw JSON keys."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .generator import public_api_hosts
from .harmonizome import online_fallback_enabled


class PublicAPIHostTests(unittest.TestCase):
    def test_default_services_are_allowlisted(self):
        hosts, status = public_api_hosts()
        self.assertTrue(all(status.values()))
        self.assertEqual(hosts, {'www.ebi.ac.uk', 'api.semanticscholar.org', 'api.openalex.org', 'maayanlab.cloud'})

    def test_partial_config_inherits_public_api_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'config.json'
            path.write_text(json.dumps({'pubmed': {'max_results': 2}}))
            hosts, status = public_api_hosts(str(path))
        self.assertIn('www.ebi.ac.uk', hosts)
        self.assertTrue(status['europe_pmc'])

    def test_no_service_hosts_in_mock_or_explicit_offline_runs(self):
        self.assertEqual(public_api_hosts(model_profile='dry_run')[0], set())
        with patch.dict(os.environ, {'ONKO_LOOP_INTERNET': '0'}):
            self.assertEqual(public_api_hosts()[0], set())

    def test_harmonizome_explicit_opt_out(self):
        with patch.dict(os.environ, {'BIOEXEC_HARMONIZOME_ONLINE': '0'}):
            self.assertFalse(online_fallback_enabled())
            self.assertNotIn('maayanlab.cloud', public_api_hosts()[0])

    def test_custom_model_endpoints_are_reachable_without_public_retrieval(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'config.json'
            path.write_text(json.dumps({'internet': False,
                'litellm': {'api_base': 'https://generator.example/v1'},
                'judge': {'provider': 'litellm', 'model': 'openai/judge',
                          'litellm': {'api_base': 'https://judge.example/v1'}}}))
            hosts, status = public_api_hosts(str(path))
        self.assertFalse(any(status.values()))
        self.assertEqual(hosts, {'generator.example', 'judge.example'})

    def test_harmonizome_requests_associations_not_just_gene_metadata(self):
        from .harmonizome import HarmonizomeStore
        payload = {"associations": [{"geneSet": {"name": "IDO1-related function", "href": "/api/1.0/gene_set/term/dataset"},
                                     "standardizedValue": 0.0, "thresholdValue": 1}]}
        with patch('biomedical_executor.coscientist.harmonizome._http_get_json', return_value=payload) as fetch:
            rows = HarmonizomeStore().query_genes_online(['IDO1'])
        self.assertIn('showAssociations=true', fetch.call_args.args[0])
        self.assertEqual(rows[0]['weight'], 0.0)
        self.assertEqual(rows[0]['origin'], 'harmonizome_api')

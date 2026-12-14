import json
import unittest

from .claim_ledger import extract_claims, _grounded_literature_assessment
from .pubmed import exclude_source_papers
from .test_agents import Scripted


class ClaimGroundingTests(unittest.TestCase):
    def test_paraphrases_cannot_masquerade_as_source_quotes(self):
        text = 'IDO1 blockade increased a measured metabolite in the treated tumors.'
        llm = Scripted([json.dumps({'claims': [
            {'claim': text, 'excerpt': text},
            {'claim': 'IDO1 blockade improved survival.', 'excerpt': 'IDO1 blockade improved survival.'},
        ]})])
        cfg = {}
        claims = extract_claims(json.dumps({'abstract': text}), llm=llm, cfg=cfg)
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0].excerpt, text)
        self.assertEqual(cfg['_raw_llm_events'][0]['stage'], 'claim_quote_gate')

    def test_whitespace_escapes_are_normalized_without_rewriting_words(self):
        text = 'Treatment changes\nthe measured biological outcome.'
        quote = 'Treatment changes the measured biological outcome.'
        llm = Scripted([json.dumps({'claims': [{'claim': quote, 'excerpt': quote}]})])
        self.assertEqual(extract_claims(json.dumps({'results': text}), llm=llm, cfg={})[0].status, 'interpretation')

    def test_support_requires_a_quote_in_a_supplied_abstract(self):
        records = [{'text': 'The drug reduced metabolite levels.'}]
        for value in ({'assessment': 'supports'}, {'assessment': 'supports', 'quote': 'The drug improved survival.'}):
            self.assertEqual(_grounded_literature_assessment(value, records)[0], 'insufficient')
        self.assertEqual(_grounded_literature_assessment({'assessment': 'supports', 'quote': 'reduced metabolite levels'}, records)[0], 'supports')

    def test_source_paper_is_excluded_by_doi_or_near_exact_title(self):
        cfg = {'_source_papers': [{'title': 'Metabolic adaptations of ovarian tumors after IDO1 inhibition', 'doi': '10.1/source'}]}
        rows = [{'title': 'Different title', 'doi': '10.1/source'},
                {'title': 'Metabolic adaptations of ovarian tumors after IDO1 inhibition'},
                {'title': 'Independent experimental test of tryptophan metabolism', 'doi': '10.2/other'}]
        keep, excluded = exclude_source_papers(rows, cfg)
        self.assertEqual(excluded, 2)
        self.assertEqual(keep, [rows[2]])

    def test_invalid_model_output_fails_real_runs_after_one_retry(self):
        from .llm import LLMError
        llm = Scripted(['{"claims":[', '{"claims":[]}'])
        with self.assertRaises(LLMError):
            extract_claims('The treatment changed the measured readout.', llm=llm, cfg={'provider': 'ollama'})
        self.assertEqual(len(llm.prompts), 2)
        self.assertIn('AT MOST 2', llm.prompts[1])

    def test_page_numbers_come_from_source_headers(self):
        text = 'The treatment changed the measured biological readout.'
        llm = Scripted([json.dumps({'claims': [{'claim': text, 'excerpt': text, 'source_pages': [99]}]})])
        claim = extract_claims('## ABSTRACT [pages 2,3]\n' + text, llm=llm, cfg={})[0]
        self.assertEqual(claim.source_pages, [2, 3])
        self.assertEqual(claim.source_section, 'abstract')

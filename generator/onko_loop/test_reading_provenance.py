from __future__ import annotations

import unittest

from .claim_ledger import SourceClaim, locate_claim_evidence
from .loaders import _section_ranges, chunk_text


class ReadingProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.text = (
            "Introduction\n"
            + "Background context describes the disease and prior work. " * 12
            + "\n\nResults\n"
            + "The measured treatment effect increased in the experimental group. " * 14
        )
        self.pages = [
            {"page": 1, "text": self.text[:self.text.index("\n\nResults")]},
            {"page": 2, "text": self.text[self.text.index("\n\nResults") + 2:]},
        ]

    def test_section_chunks_preserve_document_section_and_page_metadata(self):
        chunks = chunk_text(
            self.text, chunk_words=30, overlap_words=0, source="study.pdf",
            strategy="section", pages=self.pages, document_type="supplement",
        )
        self.assertTrue(chunks)
        self.assertTrue(all(chunk["document_type"] == "supplement" for chunk in chunks))
        self.assertTrue(all(not chunk["crosses_sections"] for chunk in chunks))
        self.assertTrue(all(chunk["page_start"] is not None for chunk in chunks))
        self.assertEqual({chunk["section"] for chunk in chunks}, {"introduction", "results"})

    def test_fixed_chunks_report_cross_section_spans(self):
        chunks = chunk_text(self.text, chunk_words=60, overlap_words=0, source="study.pdf",
                            strategy="fixed", pages=self.pages)
        self.assertTrue(any(chunk["crosses_sections"] for chunk in chunks))
        self.assertTrue(all(chunk["sections"] for chunk in chunks))

    def test_claim_excerpt_links_to_exact_supplement_location(self):
        excerpt = "The measured treatment effect increased in the experimental group."
        claim = SourceClaim(id="C1", claim="Treatment increased the measured effect.", excerpt=excerpt)
        chunks = chunk_text(
            self.text, chunk_words=100, overlap_words=10, source="supplement.pdf",
            strategy="section", pages=self.pages, document_type="supplement",
        )
        locate_claim_evidence([claim], chunks)
        self.assertTrue(claim.source_evidence)
        location = claim.source_evidence[0]
        self.assertEqual(location["status"], "located")
        self.assertEqual(location["document_type"], "supplement")
        self.assertEqual(location["section"], "results")
        self.assertEqual(location["page_start"], 2)

    def test_long_claim_excerpt_can_link_when_it_spans_chunks(self):
        excerpt = (
            "The measured treatment effect increased in the experimental group "
            "after adjustment for baseline differences and remained consistent "
            "across the prespecified sensitivity analyses."
        )
        text = "Results\n" + (excerpt + " Additional descriptive context follows. ") * 3
        chunks = chunk_text(text, chunk_words=18, overlap_words=0, source="study.pdf",
                            strategy="section", document_type="paper")
        claim = SourceClaim(id="C1", claim="Treatment effect increased.", excerpt=excerpt)
        locate_claim_evidence([claim], chunks)
        self.assertEqual(claim.source_evidence[0]["status"], "located")

    def test_roman_numbered_sections_and_inline_abstract_are_detected(self):
        text = (
            "Abstract— Context and key study finding.\n"
            "I. INTRODUCTION\n"
            + "Background context describes the study. " * 5
            + "\nII. RELATED WORK\n"
            + "Prior methods are compared here. " * 5
            + "\nIII. METHODS\n"
            + "The study used a prespecified assay. " * 5
            + "\nB. Limitations\n"
            + "The sample size limits generalization. " * 5
        )
        self.assertEqual(
            [section for _, _, section in _section_ranges(text)],
            ["abstract", "introduction", "related work", "methods", "limitations"],
        )


if __name__ == "__main__":
    unittest.main()

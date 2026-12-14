import unittest

from .loaders import split_sections


class SectionTests(unittest.TestCase):
    def test_page_labelled_markdown_sections_are_preserved(self):
        text = '## ABSTRACT [pages 2,3]\nObservation.\n## RESULTS [pages 4,5]\nResult.\n## DISCUSSION [pages 10]\nLimitations.\n'
        parts = split_sections(text)
        self.assertEqual(set(parts), {'abstract', 'results', 'discussion'})
        self.assertIn('[pages 10]', parts['discussion'])
        self.assertNotIn('DISCUSSION', parts['results'])

    def test_plain_heading_at_start_is_recognized(self):
        self.assertEqual(set(split_sections('Abstract\nFinding.\nResults\nTest.')), {'abstract', 'results'})

    def test_repeated_sections_do_not_overwrite_each_other(self):
        parts = split_sections('## ABSTRACT [pages 1]\nFirst paper.\n## ABSTRACT [pages 2]\nSecond paper.')
        self.assertIn('First paper.', parts['abstract'])
        self.assertIn('Second paper.', parts['abstract'])

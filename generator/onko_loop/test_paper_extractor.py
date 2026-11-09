from pathlib import Path
import tempfile
import unittest

from .paper_extractor import clean_extracted_text, extract_paper, _layout_title


class PaperExtractorTests(unittest.TestCase):
    def test_normalizes_hyphenation_and_preserves_sections(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper.txt"
            path.write_text(
                "A Study of Cell State\nAbstract\nWe found a cell-\nstate change.\n"
                "Results\nThe treatment increased growth.\nDiscussion\n"
                "This association requires validation.\n"
            )
            document = extract_paper(str(path))
            self.assertEqual(document.extraction_method, "text")
            self.assertIn("cellstate", clean_extracted_text("cell-\nstate"))
            names = [section.name for section in document.sections]
            self.assertIn("abstract", names)
            self.assertIn("results", names)
            self.assertIn("discussion", names)
            self.assertIn("[pages 1]", document.model_context())
            self.assertIn("treatment increased growth", document.model_context())

    def test_wrapped_title_is_joined_without_author_line(self):
        class Page:
            def get_text(self, kind):
                return {"blocks": [{"lines": [
                    {"spans": [{"text": "Metabolic adaptations of ovarian tumors", "size": 16}]},
                    {"spans": [{"text": "after an IDO1 inhibitor", "size": 16}]},
                    {"spans": [{"text": "A. Author1, B. Author2", "size": 12}]},
                ]}]}
        self.assertEqual(_layout_title(Page(), "Metabolic adaptations of ovarian tumors"),
                         "Metabolic adaptations of ovarian tumors after an IDO1 inhibitor")

    def test_empty_input_is_explicitly_flagged(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scan.txt"
            path.write_text("")
            document = extract_paper(str(path))
            self.assertTrue(any("No selectable text" in warning for warning in document.warnings))


if __name__ == "__main__":
    unittest.main()

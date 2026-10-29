from __future__ import annotations

import tempfile
import unittest
import json
from pathlib import Path

from openpyxl import Workbook

from .claim_ledger import SourceClaim, locate_claim_evidence
from .loaders import read_data, read_papers, read_supplement_table_chunks
from .llm import MockLLM
from .retrieval import HybridRetriever
from .report import to_supplement_table_summary


class SupplementTableTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.workbook_path = self.root / "tables.xlsx"
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "S15"
        sheet.append(["Table S15. Gene nominations"])
        sheet.append(["Trait", "Gene", "Variant", "PIP"])
        sheet.append(["Height", "GENE1", "rs100001", 0.91])
        sheet.append(["Height", "GENE2", "rs100002", 0.82])
        sheet.append(["Diabetes", "GENE3", "rs100003", 0.73])
        sheet.append(["Diabetes", "GENE4", "rs987654", 0.64])
        workbook.save(self.workbook_path)
        self.table_path = self.root / "table_s11.txt"
        self.table_path.write_text(
            "trait\tgene\tvariant\tpip\n"
            "Height\tGENE1\trs100001\t0.91\n"
            "Diabetes\tGENE4\trs987655\t0.64\n"
        )

    def tearDown(self):
        self.tempdir.cleanup()

    def test_workbook_rows_are_chunked_with_sheet_and_row_provenance(self):
        self.assertEqual(read_papers([str(self.workbook_path)]), {})
        chunks, tables = read_supplement_table_chunks([str(self.workbook_path)])
        self.assertEqual(len(tables), 1)
        self.assertEqual(tables[0]["sheet"], "S15")
        self.assertEqual(tables[0]["data_rows"], 4)
        self.assertEqual(tables[0]["numeric_ranges"]["PIP"], [0.64, 0.91])
        self.assertEqual(tables[0]["nonempty_counts"]["Gene"], 4)
        self.assertEqual(tables[0]["sample_records"][0]["values"]["Gene"], "GENE1")
        summary = next(chunk for chunk in chunks if chunk["row_start"] is None)
        rows = next(chunk for chunk in chunks if chunk["row_start"] is not None)
        self.assertIn("PIP", summary["text"])
        self.assertIn("Numeric ranges:", summary["text"])
        self.assertEqual(rows["document_type"], "supplement_table")
        self.assertEqual((rows["sheet"], rows["row_start"], rows["row_end"]), ("S15", 3, 6))
        self.assertIn("rs987654", rows["text"])
        self.assertFalse(rows["dense_retrieval"])
        claim = SourceClaim(id="C1", claim="Variant is listed.", excerpt="rs987654")
        locate_claim_evidence([claim], chunks)
        location = claim.source_evidence[0]
        self.assertEqual(location["sheet"], "S15")
        self.assertEqual((location["row_start"], location["row_end"]), (3, 6))

    def test_supplement_summary_report_exposes_table_interpretation(self):
        _, tables = read_supplement_table_chunks([str(self.workbook_path)])
        report = to_supplement_table_summary({
            "input_diagnostics": {"supplement_tables": tables},
        })
        self.assertIn("Gene nominations", report)
        self.assertIn("PIP: 0.64–0.91", report)
        self.assertIn("Gene=GENE1", report)
        self.assertIn("Rows: 4; columns: 4", report)

    def test_delimited_supplement_is_not_loaded_as_narrative(self):
        self.assertEqual(read_papers([str(self.table_path)]), {})
        chunks, tables = read_supplement_table_chunks([str(self.table_path)])
        self.assertEqual(tables[0]["data_rows"], 2)
        self.assertIn("rs987655", "\n".join(chunk["text"] for chunk in chunks))

    def test_table_rows_are_searchable_without_embedding_every_row_chunk(self):
        chunks, _ = read_supplement_table_chunks([str(self.workbook_path)])
        retriever = HybridRetriever(chunks, MockLLM())
        self.assertEqual(len(retriever.emb_indices), 1)
        result = retriever.search("rs987654", k=1)
        self.assertEqual(result[0]["sheet"], "S15")
        self.assertEqual((result[0]["row_start"], result[0]["row_end"]), (3, 6))

    def test_excel_can_be_supplied_as_a_dataset(self):
        summary = read_data(str(self.workbook_path))
        worksheet = json.loads(summary)["worksheets"][0]
        self.assertEqual(worksheet["sheet"], "S15")
        self.assertEqual(worksheet["rows"], 4)
        self.assertEqual(worksheet["numeric_ranges"]["PIP"], [0.64, 0.91])
        self.assertEqual(worksheet["sample_records"][-1]["Gene"], "GENE4")


if __name__ == "__main__":
    unittest.main()

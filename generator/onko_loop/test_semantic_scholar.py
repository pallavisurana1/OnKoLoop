"""Offline tests for the Semantic Scholar recommendations client (no network)."""
import unittest

from onko_loop import semantic_scholar as ss
from onko_loop.evidence_graph import build
from onko_loop.claim_ledger import SourceClaim


def _row(pid, title, abstract="", doi="", pmid=""):
    ext = {}
    if doi:
        ext["DOI"] = doi
    if pmid:
        ext["PubMed"] = pmid
    return {"paperId": pid, "title": title, "abstract": abstract, "year": 2024, "venue": "J",
            "externalIds": ext, "authors": [{"name": "A B"}]}


class FakeGet:
    def __init__(self, match_title="Neoantigen burden in ovarian cancer", recs=None, fail=False):
        self.calls, self.match_title, self.fail = [], match_title, fail
        self.recs = recs if recs is not None else [
            _row("p1", "T cell infiltration and neoantigen load in ovarian tumours",
                 "Neoantigen load correlates with CD8 infiltration in ovarian carcinoma.", pmid="111"),
            _row("p2", "No abstract paper"),
            _row("p1", "duplicate"),
            _row("seed", "Neoantigen burden in ovarian cancer", "same"),
        ]

    def __call__(self, url, params=None):
        self.calls.append((url, params))
        if self.fail:
            raise ss.SemanticScholarError("boom")
        if url.endswith("/search/match"):
            return {"data": [{"paperId": "seed", "title": self.match_title}]}
        return {"recommendedPapers": self.recs}


class SemanticScholarTests(unittest.TestCase):
    def test_resolve_rejects_weak_title(self):
        with self.assertRaises(ss.SemanticScholarError):
            ss.resolve_seed("Neoantigen burden in ovarian cancer",
                            get=FakeGet(match_title="Journal of Something Else Entirely"))

    def test_doi_is_trusted_without_call(self):
        g = FakeGet()
        self.assertEqual(ss.resolve_seed("x", doi="10.1/abc", get=g)["paper_id"], "DOI:10.1/abc")
        self.assertEqual(g.calls, [])

    def test_recommend_dedupes_removes_seed_and_tags(self):
        recs = ss.recommend("seed", seed_title="Neoantigen burden in ovarian cancer", get=FakeGet())
        self.assertEqual([r["paper_id"] for r in recs], ["p1", "p2"])
        self.assertTrue(all(r["origin"] == ss.ORIGIN for r in recs))
        self.assertFalse(recs[1]["has_abstract"])

    def test_bad_pool_rejected(self):
        with self.assertRaises(ss.SemanticScholarError):
            ss.recommend("seed", pool="everything", get=FakeGet())

    def test_related_for_titles_never_raises(self):
        cfg = {"semantic_scholar": {"enabled": True}}
        recs, info = ss.related_for_titles(cfg, ["Neoantigen burden in ovarian cancer"], get=FakeGet(fail=True))
        self.assertEqual(recs, [])
        self.assertTrue(info["status"].startswith("unavailable"))
        recs, info = ss.related_for_titles(cfg, ["Neoantigen burden in ovarian cancer"], get=FakeGet())
        self.assertEqual(info["status"], "ok")
        self.assertEqual(info["n_records"], 2)
        self.assertEqual(info["n_with_abstract"], 1)

    def test_rank_skips_records_without_abstract(self):
        recs = ss.recommend("seed", seed_title="Neoantigen burden in ovarian cancer", get=FakeGet())
        top = ss.rank_for_text("neoantigen load predicts CD8 infiltration in ovarian carcinoma", recs, k=3)
        self.assertEqual([r["paper_id"] for r in top], ["p1"])

    def test_graph_has_related_nodes(self):
        c = SourceClaim(id="C1", claim="x", related_records=[{"source": "s", "url": "u"}]) \
            if "related_records" in SourceClaim.__dataclass_fields__ else None
        self.assertIsNotNone(c)
        g = build([c], [])
        self.assertTrue(any(n["type"] == "related_literature" for n in g["nodes"]))


if __name__ == "__main__":
    unittest.main()


class DOISeedTests(unittest.TestCase):
    def test_known_doi_bypasses_title_matching_endpoint(self):
        get = FakeGet()
        records, info = ss.related_for_titles({'semantic_scholar': {}},
            ['Neoantigen burden in ovarian cancer'], dois=['10.1/verified'], get=get)
        self.assertEqual(info['seeds'][0]['method'], 'doi')
        self.assertFalse(any('/search/match' in url for url, _ in get.calls))
        self.assertTrue(any('/forpaper/DOI:10.1%2Fverified' in url for url, _ in get.calls))

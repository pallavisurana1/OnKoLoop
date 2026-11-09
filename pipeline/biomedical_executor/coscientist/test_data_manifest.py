"""data_manifest: derived from the Provider's registries, offline, and tolerant of absent parts."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from . import data_manifest as DM
from . import generator as GEN


class ManifestTests(unittest.TestCase):
    def test_builds_offline_and_returns_short_strings(self):
        lines = DM.build_manifest()
        self.assertTrue(lines, "at least the staged catalog or resolver tables should be discovered")
        self.assertLessEqual(len(lines), 48)
        self.assertTrue(all(isinstance(x, str) and len(x) <= 262 for x in lines))

    def test_follows_the_resolver_tables_not_a_fixed_list(self):
        from . import db_resolver as DBR
        old = DBR._GDC_PROJECTS
        try:
            DBR._GDC_PROJECTS = ("zzz",)
            self.assertTrue(any("ZZZ" in x for x in DM.build_manifest()))
        finally:
            DBR._GDC_PROJECTS = old

    def test_a_broken_source_shrinks_the_list_instead_of_failing(self):
        old = DM._staged_catalog
        try:
            def boom():
                raise RuntimeError("source offline")
            DM._staged_catalog = boom
            self.assertIsInstance(DM.build_manifest(), list)
        finally:
            DM._staged_catalog = old

    def test_user_data_is_listed_first(self):
        self.assertTrue(DM.build_manifest(["matrix.tsv: 20000 genes x 50 samples"])[0].startswith("user-provided data"))


class InjectionTests(unittest.TestCase):
    def test_copy_is_written_and_user_config_untouched(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "cfg.json"
            cfg.write_text(json.dumps({"limits": {"max_hypotheses_per_agent": 1}}))
            before = cfg.read_text()
            out = GEN._with_manifest(str(cfg), Path(d) / "run", lambda m: None)
            self.assertNotEqual(out, str(cfg))
            data = json.loads(Path(out).read_text())
            self.assertTrue(data["open_data_resources"])
            self.assertEqual(data["limits"]["max_hypotheses_per_agent"], 1)
            self.assertEqual(cfg.read_text(), before)

    def test_user_override_wins(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "cfg.json"
            cfg.write_text(json.dumps({"open_data_resources": ["mine"]}))
            self.assertEqual(GEN._with_manifest(str(cfg), Path(d) / "run", lambda m: None), str(cfg))


if __name__ == "__main__":
    unittest.main()

"""The documented onkoloop import and run_paper interface stay stable."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import onkoloop
from onkoloop import (
    create_human_review_template,
    evaluate_pbench,
    export_resources,
    fit_bradley_terry,
    get_agent_catalog,
    list_pbench_tasks,
    list_resources,
    load_pbench_task,
    run_paper,
    summarize_human_ratings,
)


class PublicPackageAPITests(unittest.TestCase):
    def test_bundled_documentation_matches_repository_sources(self):
        repository_root = Path(__file__).resolve().parents[2]
        source_directories = {
            "engine": repository_root / "docs" / "engine",
            "human-review": repository_root / "docs" / "human-review",
            "notebooks": repository_root / "notebooks",
        }
        for kind, source_directory in source_directories.items():
            if not source_directory.is_dir():
                self.skipTest("Repository documentation sources are not installed with the wheel.")
            bundled_directory = Path(__file__).parent / "resources" / kind
            source_files = {
                path.name: path.read_bytes()
                for path in source_directory.iterdir()
                if path.is_file()
                and (
                    (kind == "human-review" and path.suffix == ".csv")
                    or (kind == "notebooks" and path.suffix == ".ipynb")
                    or kind == "engine"
                )
            }
            bundled_files = {
                path.name: path.read_bytes()
                for path in bundled_directory.iterdir()
                if path.is_file()
            }
            self.assertEqual(source_files, bundled_files, f"{kind} package resources are out of sync")

    def test_distribution_name_import_exports_supported_api(self):
        self.assertIs(onkoloop.run_paper, run_paper)
        self.assertIs(onkoloop.get_agent_catalog, get_agent_catalog)
        self.assertTrue(onkoloop.__version__)
        self.assertTrue(hasattr(onkoloop, "OnKoLoopRunner"))
        self.assertIs(onkoloop.evaluate_pbench, evaluate_pbench)
        self.assertIs(onkoloop.load_pbench_task, load_pbench_task)
        self.assertIs(onkoloop.list_pbench_tasks, list_pbench_tasks)
        self.assertIs(onkoloop.create_human_review_template, create_human_review_template)
        self.assertIs(onkoloop.fit_bradley_terry, fit_bradley_terry)
        self.assertIs(onkoloop.summarize_human_ratings, summarize_human_ratings)
        self.assertIs(onkoloop.list_resources, list_resources)
        self.assertIs(onkoloop.export_resources, export_resources)

    def test_bundled_resources_can_be_listed_and_exported(self):
        resources = list_resources()
        self.assertIn("notebooks/02_pbench_validation.ipynb", resources)
        self.assertIn("engine/00-start-here.md", resources)
        self.assertIn("human-review/hypothesis_ratings_template.csv", resources)
        self.assertIn("human-review/pairwise_comparisons_template.csv", resources)
        self.assertIn("cluster/onkoloop_polaris.pbs", resources)
        self.assertIn("cluster/onkoloop_uchicago_rcc_api.slurm", resources)
        self.assertIn("cluster/onkoloop_uchicago_rcc_gpu.slurm", resources)

        with tempfile.TemporaryDirectory() as output:
            written = export_resources(output, kind="engine")
            self.assertTrue(written)
            self.assertTrue((Path(output) / "engine" / "00-start-here.md").is_file())
            written = export_resources(output, kind="human-review")
            self.assertEqual(len(written), 2)
            self.assertTrue(
                (Path(output) / "human-review" / "hypothesis_ratings_template.csv").is_file()
            )

    def test_agent_catalog_is_a_fresh_copy(self):
        first = get_agent_catalog()
        names = {agent["name"] for agent in first}
        self.assertIn("Cancer Biologist", names)
        self.assertIn("Critical Reviewer", names)
        first.clear()
        self.assertTrue(get_agent_catalog())

    def test_run_paper_normalizes_paths_and_returns_runner_artifacts(self):
        expected = {"report": "out/report.md"}
        paper = Path("paper.md")
        with patch("onkoloop.api.OnKoLoopRunner") as runner_class:
            runner_class.return_value.run.return_value = expected
            result = run_paper(
                paper,
                out_dir=Path("out"),
                model_profile="dry_run",
                internet=False,
                config={"agent_selection": {"mode": "fixed"}},
            )

        runner_class.assert_called_once_with(
            config_path=None,
            model_profile="dry_run",
            config={"agent_selection": {"mode": "fixed"}},
        )
        runner_class.return_value.run.assert_called_once_with(
            paper="paper.md",
            data=None,
            out_dir="out",
            mode="paper_only",
            workflow="hypothesis",
            internet=False,
        )
        self.assertIs(result, expected)


if __name__ == "__main__":
    unittest.main()

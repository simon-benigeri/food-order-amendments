"""Small offline regression checks for the archived paper replay."""

import csv
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from evaluation.replay_paper import REFERENCE, compare_outcomes, compare_tables, replay


class ReplayChecks(unittest.TestCase):
    def setUp(self):
        self.raw = {"correct_ids": ["one"], "incorrect_ids": ["two"], "error_ids": ["three"]}
        self.ids = {"one", "two", "three"}

    def test_filter_archived_extras_and_keep_errors_out_of_scores(self):
        saved = dict(self.raw, correct_ids=["one", "excluded"])
        judgments = compare_outcomes(self.raw, saved, self.ids, "fixture")
        self.assertEqual(judgments, {"one": True, "two": False})

    def test_same_total_with_different_judgments_fails(self):
        saved = dict(self.raw, correct_ids=["two"], incorrect_ids=["one"])
        with self.assertRaisesRegex(ValueError, "correct_ids mismatch"):
            compare_outcomes(self.raw, saved, self.ids, "fixture")

    def test_error_ids_and_incomplete_runs_fail(self):
        with self.assertRaisesRegex(ValueError, "error_ids mismatch"):
            compare_outcomes(self.raw, dict(self.raw, error_ids=[]), self.ids, "fixture")
        with self.assertRaisesRegex(ValueError, "incomplete coverage"):
            compare_outcomes(self.raw, self.raw, self.ids | {"missing"}, "fixture")

    def test_reference_inventory(self):
        with REFERENCE.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(Counter(r["table"] for r in rows), {"2": 25, "4": 32, "5": 80})
        self.assertEqual(len({(r["table"], r["row"], r["metric"]) for r in rows}), 137)

    @patch("evaluation.replay_paper.load_csv", return_value={})
    @patch("evaluation.replay_paper.aggregate_method", return_value={})
    @patch("evaluation.replay_paper.compare_methods")
    def test_published_difference_stops_replay(self, methods, buckets, summary):
        methods.return_value = {("2", "broad", "accuracy"): (97.6, "fixture", 97.6)}
        manifest = {"conditions": {k: {"analysis": "fixture"} for k in ("E6", "E7")}}
        with self.assertRaisesRegex(ValueError, "got 97.6, expected 97.7"):
            compare_tables(Path("."), manifest, [])

    def test_protect_archive_and_existing_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, "already exists"):
                replay(root, root)
            with self.assertRaisesRegex(ValueError, "outside the archive"):
                replay(root, root / "output")
            self.assertFalse(list(root.iterdir()))

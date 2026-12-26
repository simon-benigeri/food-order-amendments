"""Check input provenance without downloading the results archive."""

import json
import tempfile
import unittest
from pathlib import Path

from evaluation.verify_conditions import (
    MANIFEST, archived_outcomes, check_archive, check_selection, indexed, load_inputs,
)
from paper_scripts.build_combined_methods import DEFAULT_FLAGSHIP, E5_EXCLUDE


class ConditionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(MANIFEST.read_bytes())
        cls.data, cls.selections = load_inputs(cls.manifest)

    def test_condition_roles(self):
        conditions = self.manifest["conditions"]
        self.assertEqual(
            {k for k, c in conditions.items() if c["dataset"] == "Targeted"},
            {"E1", "E2", "E3", "E5"},
        )
        self.assertEqual(conditions["E4"]["selection"], "archive_intersection")
        self.assertEqual(conditions["Temp0"]["selection"], "archived_outcomes")
        self.assertEqual(conditions["Broad"]["dataset"], "Broad")
        groups = self.manifest["model_groups"]
        self.assertEqual(set(groups["flagships"]), DEFAULT_FLAGSHIP)
        self.assertEqual(set(groups["native"]), DEFAULT_FLAGSHIP - E5_EXCLUDE)
        self.assertEqual(sum(len(groups[c["models"]]) * c["runs"] for c in conditions.values()), 573)

    def test_targeted_overlap(self):
        target = set(self.selections["Targeted"])
        ambiguity = set(self.selections["Underspecified"])
        self.assertEqual(len(target), 720)
        self.assertEqual(len(ambiguity), 50)
        self.assertTrue(ambiguity.isdisjoint(target))
        self.assertEqual(target | ambiguity, self.data["Targeted"].keys())
        self.assertEqual(len(set(self.data["Clarification"]) & ambiguity), 6)
        self.assertTrue(set(self.selections["Clarification"]) <= target)

    def test_broad_versions_are_not_interchangeable(self):
        self.assertTrue(all(row is None for row in self.data["Broad"].values()))
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            load_inputs(self.manifest, Path(self.manifest["datasets"]["BroadV3"]["path"]))

    def test_invalid_membership(self):
        with self.assertRaisesRegex(ValueError, "duplicate ID"):
            indexed([{"id": "a"}, {"id": "a"}], "id", "fixture")
        ids = self.selections["Targeted"]
        spec = self.manifest["datasets"]["Targeted"]
        with self.assertRaisesRegex(ValueError, "source order"):
            check_selection(reversed(ids), set(ids), 720, spec["eligible_ids_sha256"], "fixture")

    def test_missing_prediction(self):
        with tempfile.TemporaryDirectory() as temp:
            spec = self.manifest["conditions"]["E1"]
            model = self.manifest["model_groups"][spec["models"]][0]
            path = Path(temp) / spec["predictions"].format(
                model=model, prompt=spec["prompt"], suffix="__run_0"
            )
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"id": self.selections["Targeted"][0]}) + "\n")
            with self.assertRaisesRegex(ValueError, "missing eligible predictions"):
                check_archive(Path(temp), self.manifest, self.data, self.selections.copy(), None)

    def test_temperature_uses_archived_ids(self):
        rows = dict.fromkeys(["a", "b", "c"])
        outcomes = dict(correct_ids=["a"], incorrect_ids=["b"], error_ids=["c"])
        # An archived error may have no raw prediction. A scored example must have one.
        self.assertEqual(archived_outcomes(outcomes, rows, {"a", "b"}, {"a"}, "default"),
                         ({"a"}, {"a"}, set()))
        self.assertEqual(archived_outcomes(outcomes, rows, {"a", "b"}, None, "temperature"),
                         ({"a", "b", "c"}, {"a", "b"}, {"c"}))
        with self.assertRaisesRegex(ValueError, "without predictions"):
            archived_outcomes(outcomes, rows, {"a"}, None, "temperature")

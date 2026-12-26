"""Offline checks using the targeted dataset and the original executor and scorer."""

import json
import tempfile
import unittest
from pathlib import Path

from edit_function.edit_executor import apply_edit, category_order_to_items
from evaluation.eval_orders import eval_order
from evaluation.evaluate_predictions import evaluate_predictions, load_ignore_ids
from evaluation.verify_e1 import DATASET, verify


class TargetedChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with DATASET.open(encoding="utf-8") as handle:
            cls.rows = {row["sample_id"]: row for row in map(json.loads, handle)}
        cls.ignored = load_ignore_ids("exclusion_lists/hard_inference_blacklist_recency_only.csv")

    def test_orders(self):
        self.assertEqual(len(self.rows), 770)
        for sample_id, row in self.rows.items():
            with self.subTest(sample_id=sample_id):
                order = row["original_order"]
                if row["edit_params"] is not None:
                    order = apply_edit(order, row["edit_params"])
                self.assertTrue(eval_order(row["groundtruth"], category_order_to_items(order)))

    def test_scoring_and_exclusion(self):
        self.assertEqual(len(self.ignored), 50)
        self.assertTrue(self.ignored <= self.rows.keys())
        correct = "hard_add_existing_different_size_0001"
        wrong = "hard_add_existing_different_size_0002"
        excluded = "hard_add_existing_same_size_0091"
        self.assertIn(excluded, self.ignored)
        # Leaving out the added item must count as an incorrect prediction.
        records = [
            {"id": correct, "prediction": self.rows[correct]["groundtruth"]},
            {"id": wrong, "prediction": category_order_to_items(self.rows[wrong]["original_order"])},
            {"id": excluded, "prediction": self.rows[excluded]["groundtruth"]},
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
            scores = evaluate_predictions(path, dataset_path=DATASET, ignore_ids=self.ignored)["aggregate"]
        self.assertEqual(scores["correct_ids"], [correct])
        self.assertEqual(scores["incorrect_ids"], [wrong])
        self.assertEqual(scores["ignored_count"], 1)
        self.assertEqual(scores["error_count"], 0)

    def test_reject_shuffled_exclusions(self):
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            verify(Path("results"), Path("exclusion_lists/hard_inference_blacklist_e4_shuffled.csv"))

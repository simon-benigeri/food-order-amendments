"""End-to-end offline tests with generated predictions, never provider calls."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from amendmentbench.protocol import Selection, read_run, write_rows
from amendmentbench.score import score


class InterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sel = Selection()
        cls.perfect = [
            dict(id=cls.sel.alias[sid], prediction=r["groundtruth"])
            for sid, r in cls.sel.rows.items()
        ]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def file(self, rows, name="a"):
        p = self.path / name
        write_rows(p, rows)
        return p

    def test_exports_do_not_expose_references(self):
        for dataset, n in [("targeted", 720), ("clarification", 324), ("underspecified", 50)]:
            selection = Selection(dataset)
            inputs = list(selection.inputs())
            self.assertEqual(len({r["id"] for r in inputs}), n)
            for r in inputs:
                self.assertEqual(set(r), {"id", "original_order_utterance", "amendment_utterance"})
                self.assertNotIn(r["id"], selection.rows)
        for r in Selection(condition="structured").inputs():
            self.assertEqual("original_order" in r, bool(r["amendment_utterance"]))
            self.assertNotIn("updated_order", r)

    def test_cli(self):
        preds = self.file(reversed(self.perfect))
        out = self.path / "out"
        cmd = [
            sys.executable,
            "-B",
            "-m",
            "amendmentbench",
            "score",
            "--predictions",
            str(preds),
            "--output",
            str(out),
            "--method",
            "fixture",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        self.assertIn("100.00%", result.stdout)
        report = json.loads((out / "summary.json").read_text())
        self.assertEqual(report["method"], "fixture")
        self.assertEqual(report["overall"]["correct"], 720)
        self.assertEqual((out / "errors.jsonl").read_bytes(), b"")
        self.assertIn("Size inheritance", (out / "report.md").read_text())
        with (out / "diagnostics.csv").open() as f:
            slices = list(csv.DictReader(f))
        self.assertEqual(len(slices), len(report["diagnostics"]))
        self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)

    def test_overlap_and_pooling(self):
        report, _ = score(self.sel, [self.file(self.perfect)])
        groups = {
            (x["group"], x["operation"], x["component"], x["inference"]): x["examples"]
            for x in report["diagnostics"]
        }
        self.assertEqual(groups["inference", "", "", "Directional size inference"], 200)
        for dim in ("new_item_size", "target_field_value"):
            self.assertEqual(
                groups["component_inference", "", dim, "Directional size inference"], 100
            )
        self.assertEqual(
            groups["combination", "substitute", "new_item_size", "Size inheritance"], 110
        )
        self.assertEqual(
            groups["combination", "substitute", "target_item", "Deictic reference"], 50
        )
        self.assertEqual(sum(v for k, v in groups.items() if k[0] == "amendment_type"), 720)

    def test_id_validation(self):
        wrong = [{"id": next(iter(self.sel.rows)), "prediction": {}}]
        for i, (rows, msg) in enumerate(
            [
                (self.perfect[1:], "missing 1"),
                (self.perfect + wrong, "Duplicate ID"),
                ([{"id": "unknown"}], "Unknown ID"),
                ([{"id": self.perfect[0]["id"]}], "Missing prediction"),
            ]
        ):
            with self.subTest(msg=msg), self.assertRaisesRegex(ValueError, msg):
                read_run(self.file(rows, str(i)), self.sel)
        bad = self.path / "bad"
        for s in ["{", '{"id":"x","id":"y"}', '{"prediction":NaN}']:
            bad.write_text(s)
            with self.assertRaisesRegex(ValueError, "bad:1"):
                read_run(bad, self.sel)

    def test_references_and_exclusions(self):
        fake = {"order": {"items": []}}
        rows = [
            dict(self.perfect[0], prediction=fake, groundtruth=fake, dimensions={}),
            *self.perfect[1:],
            dict(id=next(iter(self.sel.excluded)), prediction=fake),
        ]
        report, failures = score(self.sel, [self.file(rows)])
        self.assertEqual(report["overall"]["correct"], 719)
        self.assertNotEqual(failures[0]["reference"], fake)
        self.assertEqual(report["runs"][0]["excluded_rows_skipped"], 1)

    def test_attempt_denominators_and_pass_metrics(self):
        rows = [
            dict(self.perfect[0], prediction={"error": "timeout"}),
            dict(self.perfect[1], prediction="invalid"),
            *self.perfect[2:],
        ]
        a, b = self.file(rows), self.file(self.perfect, "b")
        result, failures = score(self.sel, [a, b])
        self.assertEqual({r["status"] for r in failures}, {"invalid_order", "error"})
        self.assertAlmostEqual(result["overall"]["accuracy"], (718 / 719 + 1) / 2)
        self.assertEqual(result["overall"]["fully_scored_ids"], 719)
        self.assertEqual(result["overall"]["pass_at_k"], 1)
        self.assertEqual(result["overall"]["pass_pow_k"], 719 / 720)
        with self.assertRaisesRegex(ValueError, "distinct"):
            score(self.sel, [a, a])
        with self.assertRaisesRegex(ValueError, "no scored"):
            score(
                self.sel,
                [self.file([dict(r, prediction={"error": "timeout"}) for r in self.perfect], "c")],
            )

    def test_clarification(self):
        sel = Selection("underspecified", "clarification")
        rows = [
            dict(id=sid, prediction=r["groundtruth"], asked_clarification=False)
            for sid, r in sel.rows.items()
        ]
        report, _ = score(sel, [self.file(rows)])
        self.assertIsNone(report["overall"]["slot_recall_when_asked"])
        rows[0].update(
            asked_clarification=True, clarification_call={"missing_slots": ["target_item"]}
        )
        b = self.file(rows, "b")
        report, _ = score(sel, [b])
        self.assertEqual(report["overall"]["clarification_rate"], 1 / 50)
        self.assertEqual(report["overall"]["slot_precision"], 1)
        self.assertTrue(sel.answer(sel.alias[rows[0]["id"]], ["target_item"]))
        with self.assertRaisesRegex(ValueError, "Undeclared"):
            read_run(b, Selection("underspecified"))
        with self.assertRaises(ValueError):
            sel.answer(rows[0]["id"], ["unsupported"])

    def test_no_silent_broad_substitution(self):
        with self.assertRaisesRegex(ValueError, "broad-file"):
            Selection("broad")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            Selection("broad", broad=Path("datasets/dataset_simple_constrained_v3.jsonl"))

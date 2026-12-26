import json
import tempfile
import unittest
from pathlib import Path

from amendmentbench.protocol import Selection
from amendmentbench.reference import METHODS, final_order, messages, request, resources
from prompts.prompt_config import get_prompt
from prompts.prompt_menu import MENU


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sel = Selection(condition="structured")
        cls.input = list(cls.sel.inputs())
        cls.amended = next(r for r in cls.input if r["amendment_utterance"])
        cls.control = next(r for r in cls.input if not r["amendment_utterance"])

    def test_standalone_prompts_match_and_include_menu(self):
        assets = resources()
        self.assertEqual(json.loads(assets["menu.json"]), MENU)
        for method, (key, _) in METHODS.items():
            text = assets[method + ".txt"].decode()
            self.assertEqual(text, get_prompt(key))
            self.assertIn(json.dumps(MENU, indent=4), text)
        for provider in ("openai", "google", "anthropic"):
            self.assertEqual(len(json.loads(assets["tools_" + provider + ".json"])), 4)

    def test_turns(self):
        for method, roles in [
            ("standard", ["system", "user", "user"]),
            ("two_step", ["system", "user"]),
            ("simulated_fc", ["system", "user", "assistant", "user"]),
            ("native_fc", ["system", "user", "assistant", "user"]),
            ("clarification", ["system", "user"]),
        ]:
            packet = request(self.amended, method)
            self.assertEqual([r["role"] for r in packet["messages"]], roles)
            self.assertEqual("next_user_message" in packet, method == "two_step")
            self.assertNotIn(self.amended["id"], json.dumps(packet["messages"]))
            control = messages(self.control, method)
            self.assertEqual([r["role"] for r in control], ["system", "user"])
            self.assertEqual(control[1]["content"], self.control["original_order_utterance"])
        self.assertEqual(messages(self.amended, system="custom")[0]["content"], "custom")
        with self.assertRaises(ValueError):
            messages(next(Selection().inputs()), "simulated_fc")

    def test_fc(self):
        for example in self.input:
            if example["amendment_utterance"]:
                row = self.sel.rows[self.sel.source[example["id"]]]
                actual = final_order(example, {"operations": [row["edit_params"]]})
                self.assertEqual(actual, row["groundtruth"])
        item = dict(name="Sprite", category="drink", size="large", modifications=[])
        expected = {"order": {"items": [item]}}
        self.assertEqual(final_order(self.control, [("add_item", item)], native=True), expected)
        self.assertEqual(final_order(self.control, expected), expected)

    def test_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "bundle"
            selection = Selection("underspecified", "clarification")
            selection.export(out)
            rows = list(map(json.loads, (out / "messages.jsonl").read_text().splitlines()))
            self.assertEqual(len(rows), 50)
            self.assertEqual(
                rows[0]["messages"][0]["content"], (out / "prompts/clarification.txt").read_text()
            )
            self.assertEqual(rows[0]["id"], next(selection.inputs())["id"])
            self.assertFalse(any("groundtruth" in json.dumps(r) for r in rows))
            with self.assertRaises(ValueError):
                selection.export(Path(tmp) / "invalid", "simulated_fc")

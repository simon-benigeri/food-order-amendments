"""Provider-independent access to the paper prompts, menu and edit executor."""
import json
from copy import deepcopy
from pathlib import Path

from edit_function.edit_executor import apply_edit, category_order_to_items
from prompts.prompt_config import get_prompt
from prompts.prompt_menu import MENU
from prompts.tool_definitions import (
    FC_NATIVE_TOOLS_ANTHROPIC,
    FC_NATIVE_TOOLS_GOOGLE,
    FC_NATIVE_TOOLS_OPENAI,
    tool_calls_to_edit_params,
)

# A method selects the prompt and the information that is allowed in its input.
METHODS = {
    "standard": ("menu_simple", "standard"),
    "two_step": ("menu_simple_two_steps", "standard"),
    "simulated_fc": ("menu_simple_fc", "structured"),
    "native_fc": ("menu_simple_fc_native", "structured"),
    "clarification": ("menu_simple_clarification", "clarification"),
}
DEFAULTS = {"standard": "standard", "structured": "simulated_fc", "clarification": "clarification"}
TOOLS = {
    "openai": FC_NATIVE_TOOLS_OPENAI,
    "anthropic": FC_NATIVE_TOOLS_ANTHROPIC,
    "google": FC_NATIVE_TOOLS_GOOGLE,
}


def resources():
    """Standalone text and JSON assets. No prompt is retyped or reformatted."""

    def encode(obj):
        return (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode()

    root = Path(__file__).resolve().parents[1]
    files = {
        "menu.json": encode(MENU),
        "LICENSE-MIT": (root / "LICENSE").read_bytes(),
        "README.md": (root / "docs/PROMPTS.md").read_bytes(),
    }
    for method, (prompt, _) in METHODS.items():
        files[method + ".txt"] = get_prompt(prompt).encode()
    for provider, schema in TOOLS.items():
        files["tools_" + provider + ".json"] = encode(schema)
    return files


def write_resources(folder):
    folder.mkdir(parents=True, exist_ok=False)
    for name, content in resources().items():
        (folder / name).write_bytes(content)


def messages(example, method="standard", *, system=None):
    """Build the first request from an exported row, without including IDs or answers."""
    if method not in METHODS:
        raise ValueError(f"Unknown prompt {method}")
    prompt, condition = METHODS[method]
    text = get_prompt(prompt) if system is None else system
    order = example["original_order_utterance"]
    amendment = example["amendment_utterance"]
    turns = [{"role": "system", "content": text}]
    if condition == "clarification":
        turns.append({"role": "user", "content": f"{order} {amendment or ''}".strip()})
        return turns
    turns.append({"role": "user", "content": order.strip()})
    if condition == "structured" and amendment:
        if not example.get("original_order"):
            raise ValueError("Export structured inputs for function calling")
        items = category_order_to_items(example["original_order"])["order"]["items"]
        sparse = [
            {
                k: item[k]
                for k in ("name", "category", "size", "modifications")
                if k in ("name", "category") or item.get(k)
            }
            for item in items
        ]
        turns.append({"role": "assistant", "content": json.dumps({"order": {"items": sparse}})})
    if amendment and method != "two_step":
        turns.append({"role": "user", "content": amendment.strip()})
    return turns


def request(example, method):
    row = {"id": example["id"], "messages": messages(example, method)}
    if method == "two_step" and example["amendment_utterance"]:
        row["next_user_message"] = {
            "role": "user",
            "content": example["amendment_utterance"].strip(),
        }
    return row


def final_order(example, response, *, native=False):
    """Execute simulated JSON edits or decoded (tool name, arguments) pairs."""
    if example["amendment_utterance"] and not example.get("original_order"):
        raise ValueError("Missing initial order. Use a structured export.")
    original = example.get("original_order") if example["amendment_utterance"] else {}
    if native:
        ops = tool_calls_to_edit_params(response)
    else:
        result = json.loads(response) if isinstance(response, str) else deepcopy(response)
        if isinstance(result, dict) and "order" in result:
            # Preserve the historical full-order fallback.
            for item in result["order"]["items"]:
                item.setdefault("size", "")
                item.setdefault("modifications", [])
            return result
        ops = result.get("operations", result) if isinstance(result, dict) else result
        for op in ops if isinstance(ops, list) else [ops]:
            for field in ("item", "new_item"):
                if field in op:
                    op[field].setdefault("size", "")
                    op[field].setdefault("modifications", [])
    return category_order_to_items(apply_edit(original, ops))

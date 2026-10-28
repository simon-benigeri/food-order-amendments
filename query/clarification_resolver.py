"""
Clarification Resolver for E6: Structured Clarification Experiment.

Given a model's ask_clarification call (listing missing slots), resolves the
answer by looking up values in the example's edit_params. Only fills the
slots that were explicitly requested.

The answer is a FUNCTION of what the model asks — if the model asks about
the wrong slot, it gets a truthful but unhelpful answer.
"""

import json
from typing import List, Dict, Optional


# Canonical slot order for consistent answer generation.
# Follows logical flow: what action? → on what item? → which attribute? → what value?
SLOT_ORDER = ["operation", "target_item", "target_field", "size", "new_item_size"]

VALID_SLOTS = SLOT_ORDER  # same set, just aliased for clarity elsewhere
# Note: new_item (name) is always explicit in the utterance — the customer always states
# what they want. Only the target, sizes, operation type, and field can be implicit.


def resolve_slot(slot: str, edit_params: Dict) -> Optional[str]:
    """Resolve a single slot value from edit_params.
    
    Returns the ground-truth value for the requested slot, or None if
    the slot cannot be resolved from the given edit_params.
    """
    if slot == "operation":
        return edit_params.get("operation")

    elif slot == "target_item":
        # For modify/delete/substitute: target.name
        # For add: item.name
        target = edit_params.get("target", {})
        if target and "name" in target:
            return target["name"]
        item = edit_params.get("item", {})
        if item and "name" in item:
            return item["name"]
        return None

    elif slot == "size":
        # For modify: changes.size (the resolved absolute value)
        changes = edit_params.get("changes", {})
        if "size" in changes:
            return changes["size"]
        return None

    elif slot == "new_item_size":
        # For substitute: new_item.size
        # For add: item.size
        new_item = edit_params.get("new_item", {})
        if new_item and "size" in new_item:
            return new_item["size"]
        item = edit_params.get("item", {})
        if item and "size" in item:
            return item["size"]
        return None

    elif slot == "target_field":
        # For modify: which field is being changed (size or modifications)
        changes = edit_params.get("changes", {})
        if changes:
            fields = list(changes.keys())
            return ", ".join(fields)
        return None

    return None


def resolve_clarification(missing_slots: List[str], example: Dict, full_answer: bool = False) -> str:
    """Resolve a clarification request into a natural-language customer answer.
    
    Args:
        missing_slots: List of slot names the model identified as missing.
                       Must be from VALID_SLOTS.
        example: Full example dict from the dataset JSONL (must have 'edit_params').
        full_answer: If True, ignore missing_slots and provide ALL slot values
                     from edit_params (upper-bound mode for ablation).
    
    Returns:
        Natural-language answer string to inject as the customer's response.
        Only includes info for the requested slots (unless full_answer=True).
    """
    edit_params = example.get("edit_params", {})
    if not edit_params:
        return "I'm not sure what you mean. Just give me the order as-is."

    slots_to_fill = VALID_SLOTS if full_answer else missing_slots

    # Always iterate in canonical order for consistent answer phrasing
    parts = []
    for slot in SLOT_ORDER:
        if slot not in slots_to_fill:
            continue
        value = resolve_slot(slot, edit_params)
        if value is None:
            continue

        if slot == "operation":
            op_descriptions = {
                "add": "I want to add something to my order",
                "delete": "I want to remove something from my order",
                "modify": "I want to change an item's size or ingredients",
                "substitute": "I want to swap an item for a different one",
            }
            parts.append(op_descriptions.get(value, f"The operation is: {value}"))
        elif slot == "target_item":
            parts.append(f"I'm talking about the {value}")
        elif slot == "size":
            parts.append(f"Make it {value}")
        elif slot == "new_item_size":
            parts.append(f"The size of the new item should be {value}")
        elif slot == "target_field":
            parts.append(f"I want to change the {value}")

    if not parts:
        return "I'm not sure what you're asking. Just do your best."

    return ". ".join(parts) + "."


def parse_clarification_call(response_text: str) -> Optional[Dict]:
    """Try to parse a model response as an ask_clarification function call.
    
    Returns the parsed dict if it's a clarification call, None if it's a
    regular order JSON or unparseable.
    
    Expected format:
    {"ask_clarification": {"missing_slots": ["target_item", "size"]}}
    """
    try:
        data = json.loads(response_text)
    except (json.JSONDecodeError, TypeError):
        # Try extracting JSON from markdown code blocks
        if "```json" in str(response_text):
            try:
                start = response_text.index("```json") + len("```json")
                end = response_text[start:].index("```") + start
                data = json.loads(response_text[start:end].strip())
            except (ValueError, json.JSONDecodeError):
                return None
        elif "```" in str(response_text):
            try:
                start = response_text.index("```") + len("```")
                end = response_text[start:].index("```") + start
                data = json.loads(response_text[start:end].strip())
            except (ValueError, json.JSONDecodeError):
                return None
        else:
            return None

    if not isinstance(data, dict):
        return None

    # Check for ask_clarification wrapper
    if "ask_clarification" in data:
        call_data = data["ask_clarification"]
        if isinstance(call_data, dict) and "missing_slots" in call_data:
            slots = call_data["missing_slots"]
            if isinstance(slots, list):
                valid = [s for s in slots if s in VALID_SLOTS]
                if valid:
                    return {"missing_slots": valid}
        return None

    # Check for direct missing_slots (model might skip the wrapper)
    if "missing_slots" in data:
        slots = data["missing_slots"]
        if isinstance(slots, list):
            valid = [s for s in slots if s in VALID_SLOTS]
            if valid:
                return {"missing_slots": valid}
        return None

    # Not a clarification call — likely a final order JSON
    return None


def is_order_json(response_text: str) -> bool:
    """Check if a response looks like a final order JSON (not a clarification)."""
    try:
        data = json.loads(response_text)
        if isinstance(data, dict) and "order" in data:
            return True
    except (json.JSONDecodeError, TypeError):
        pass
    return False

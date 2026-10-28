"""
Base prompt components for McDonald's Drive-Through Assistant.

This module provides composable building blocks for system prompts.
See PROMPT_STRUCTURE.md for documentation on the design.
"""

import json
import os
import sys
from pathlib import Path

# Add parent directory to path to ensure imports work
current_dir = Path(os.path.dirname(os.path.abspath(__file__)))
parent_dir = current_dir.parent
sys.path.append(str(parent_dir))

# Try imports with different approaches for the MENU
try:
    from prompts.prompt_menu import MENU
except ImportError:
    try:
        from .prompt_menu import MENU
    except ImportError:
        # Direct import from same directory as fallback
        from prompt_menu import MENU


# =============================================================================
# CORE COMPONENTS (Shared)
# =============================================================================

BASE_ROLE = """You are a McDonald's Drive-Through Assistant. Your job is to accurately record customer orders as structured JSON."""

JSON_ONLY_INSTRUCTION = """Respond ONLY with the JSON object. Do not include any other text."""

ORDER_CHANGES_INSTRUCTION = """Customers may change their order during the conversation. The final JSON should reflect only what they want after all changes."""

MENU_REFERENCE = """Use the following McDonald's MENU to identify valid items, sizes, and modifications:
```json
{menu_json}
```"""


# =============================================================================
# VERSION 1: SEMANTIC (null = concept doesn't apply)
# =============================================================================
# - size: null if item has no available sizes, otherwise the size string
# - modifications: null if item cannot be modified, [] if none requested, or list of strings

OUTPUT_FORMAT_SEMANTIC = """Output a JSON object with the following structure:
{
  "order": {
    "items": [...]
  }
}

Each item in the "items" array should have:
- "name": the item name (string)
- "category": one of "main", "side", "drink", "dessert" (string)
- "size": the size if the item has available sizes in the menu, otherwise null (string or null)
- "modifications": list of modifications (e.g., ["no pickles", "no onions"]) if the item has available modifications in the menu. Use [] if no modifications were requested, or null if the item cannot be modified.

If a customer orders multiple of the same item, include that item multiple times in the array.

Example:
User: "I want a Big Mac, large fries, a medium Coca-Cola, and a small Vanilla Shake."
Assistant:
{
  "order": {
    "items": [
      {"name": "Big Mac", "category": "main", "size": null, "modifications": []},
      {"name": "fries", "category": "side", "size": "large", "modifications": null},
      {"name": "Coca-Cola", "category": "drink", "size": "medium", "modifications": null},
      {"name": "Vanilla Shake", "category": "dessert", "size": "small", "modifications": null}
    ]
  }
}"""

VALUE_CONSTRAINTS_SEMANTIC = """Valid values:
- category: "main", "side", "drink", "dessert"
- size: "small", "medium", "large", "6", "10", "20", or null if item has no available sizes
- modifications: removals only (e.g., "no pickles"), or null if item has no available modifications"""


# =============================================================================
# VERSION 2: SIMPLE (empty values when nothing specified)
# =============================================================================
# - size: "" if no size specified (regardless of whether item has sizes)
# - modifications: [] if no modifications (regardless of whether item can be modified)

OUTPUT_FORMAT_SIMPLE = """Output a JSON object with the following structure:
{
  "order": {
    "items": [...]
  }
}

Each item in the "items" array should have:
- "name": the item name (string)
- "category": one of "main", "side", "drink", "dessert" (string)
- "size": the size if specified, otherwise "" (string, empty string if no size)
- "modifications": list of modifications (e.g., ["no pickles", "no onions"]), or [] if none (array, empty array if no modifications)

If a customer orders multiple of the same item, include that item multiple times in the array.

Example:
User: "I want a Big Mac, large fries, a medium Coca-Cola, and a small Vanilla Shake."
Assistant:
{
  "order": {
    "items": [
      {"name": "Big Mac", "category": "main", "size": "", "modifications": []},
      {"name": "fries", "category": "side", "size": "large", "modifications": []},
      {"name": "Coca-Cola", "category": "drink", "size": "medium", "modifications": []},
      {"name": "Vanilla Shake", "category": "dessert", "size": "small", "modifications": []}
    ]
  }
}"""

VALUE_CONSTRAINTS_SIMPLE = """Valid values:
- category: "main", "side", "drink", "dessert"
- size: "small", "medium", "large", "6", "10", "20", or "" if no size
- modifications: removals only (e.g., "no pickles"), or [] if none"""


# =============================================================================
# LEGACY: Keep OUTPUT_FORMAT as alias to SEMANTIC for backward compatibility
# =============================================================================

OUTPUT_FORMAT = OUTPUT_FORMAT_SEMANTIC
VALUE_CONSTRAINTS = VALUE_CONSTRAINTS_SEMANTIC


# =============================================================================
# COMPOSED PROMPTS
# =============================================================================

def _format_menu_reference(menu: dict = MENU) -> str:
    """Format menu reference with actual menu JSON."""
    return MENU_REFERENCE.format(menu_json=json.dumps(menu, indent=4))


# -----------------------------------------------------------------------------
# SEMANTIC PROMPTS (null = concept doesn't apply)
# -----------------------------------------------------------------------------

# --- menu_prompt_semantic ---
# Full menu + order changes + semantic null handling
menu_prompt_semantic = f"""{BASE_ROLE}

{OUTPUT_FORMAT_SEMANTIC}

{_format_menu_reference()}

{ORDER_CHANGES_INSTRUCTION}

{JSON_ONLY_INSTRUCTION}"""

# --- menu_nochanges_prompt_semantic ---
# Full menu + semantic null handling (no order changes instruction)
menu_nochanges_prompt_semantic = f"""{BASE_ROLE}

{OUTPUT_FORMAT_SEMANTIC}

{_format_menu_reference()}

{JSON_ONLY_INSTRUCTION}"""


# -----------------------------------------------------------------------------
# SIMPLE PROMPTS (empty values when nothing specified)
# -----------------------------------------------------------------------------

# --- menu_prompt_simple ---
# Full menu + order changes + simple empty values
menu_prompt_simple = f"""{BASE_ROLE}

{OUTPUT_FORMAT_SIMPLE}

{_format_menu_reference()}

{ORDER_CHANGES_INSTRUCTION}

{JSON_ONLY_INSTRUCTION}"""

# --- menu_nochanges_prompt_simple ---
# Full menu + simple empty values (no order changes instruction)
menu_nochanges_prompt_simple = f"""{BASE_ROLE}

{OUTPUT_FORMAT_SIMPLE}

{_format_menu_reference()}

{JSON_ONLY_INSTRUCTION}"""


# -----------------------------------------------------------------------------
# CLARIFICATION PROMPT (E6: structured slot-filling clarification)
# -----------------------------------------------------------------------------

CLARIFICATION_INSTRUCTION = """IMPORTANT: If the customer's request is ambiguous or you cannot determine all the information needed to update the order, you may ask ONE clarification question. You will receive a response with the values for the slots you asked about, and then you can produce the final order.

To ask for clarification, respond with ONLY a JSON object in this format:
{"ask_clarification": {"missing_slots": [<list of slots>]}}

The available slots you can ask about are:
- "operation": whether the customer wants to add, delete, modify, or substitute.
- "target_item": which item the customer wants to act on.
- "target_field": which attribute (size vs modifications) to change (modify only).
- "size": the resulting size of the item being modified (modify only).
- "new_item_size": what size a new or replacement item should be (add/substitute only).

Rules:
- You may list MULTIPLE missing slots in a single call if more than one piece of information is ambiguous.
- You may call ask_clarification AT MOST ONCE.
- If the amendment is clear and you can determine all needed information, skip clarification and respond directly with the final order JSON.
- After receiving the customer's clarification response, respond with the final order JSON.

Example:
Order: "I want a cheeseburger, medium fries, and a small Sprite. Actually, make that bigger."
The target item and resulting size are unclear, so you respond:
{"ask_clarification": {"missing_slots": ["target_item", "size"]}}

The customer then clarifies: "I'm talking about the fries. Make it large."
You then respond with the complete updated order JSON."""

menu_prompt_simple_clarification = f"""{BASE_ROLE}

{OUTPUT_FORMAT_SIMPLE}

{_format_menu_reference()}

{ORDER_CHANGES_INSTRUCTION}

{CLARIFICATION_INSTRUCTION}"""


# -----------------------------------------------------------------------------
# FUNCTION CALLING PROMPTS (edit operation output)
# -----------------------------------------------------------------------------

OUTPUT_FORMAT_FC = """You will receive a customer order conversation. Always respond with a JSON object containing an "operations" list.

Case 1 — No recorded order yet: output an "add" operation for each item the customer orders.
Case 2 — A recorded order (assistant message) is present and the customer requests a change: output only the operation(s) that describe the change.

These are the available operations:

1. **add** — Add a new item to the order.
{"operation": "add", "item": {"name": "...", "category": "...", "size": "...", "modifications": [...]}}

2. **delete** — Remove an existing item from the order.
{"operation": "delete", "target": {"category": "...", "name": "..."}}

3. **modify** — Change the size and/or modifications of an existing item.
{"operation": "modify", "target": {"category": "...", "name": "..."}, "changes": {"size": "...", "modifications": [...]}}

4. **substitute** — Replace an existing item with a different item in the same category.
{"operation": "substitute", "target": {"category": "...", "name": "..."}, "new_item": {"name": "...", "category": "...", "size": "...", "modifications": [...]}}

Field values:
- "category": one of "main", "side", "drink", "dessert"
- "size": one of "small", "medium", "large", "6", "10", "20", or ""
- "modifications": subset of ["no bacon", "no cheese", "no ketchup", "no lettuce", "no mayonnaise", "no mustard", "no onions", "no pickles", "no special sauce", "no tartar sauce"], or []

Examples:

User: "I'd like a cheeseburger and a medium Coca-Cola."
Output: {"operations": [{"operation": "add", "item": {"name": "cheeseburger", "category": "main", "size": "", "modifications": []}}, {"operation": "add", "item": {"name": "Coca-Cola", "category": "drink", "size": "medium", "modifications": []}}]}

User: "I'll have a Big Mac, large fries, and a medium Coca-Cola."
Assistant: {"order":{"items":[{"name":"Big Mac","category":"main","size":"","modifications":[]},{"name":"fries","category":"side","size":"large","modifications":[]},{"name":"Coca-Cola","category":"drink","size":"medium","modifications":[]}]}}
User: "I want my Big Mac with no pickles."
Output: {"operations": [{"operation": "modify", "target": {"category": "main", "name": "Big Mac"}, "changes": {"modifications": ["no pickles"]}}]}

User: "I want a cheeseburger, medium fries, and a small Sprite."
Assistant: {"order":{"items":[{"name":"cheeseburger","category":"main","size":"","modifications":[]},{"name":"fries","category":"side","size":"medium","modifications":[]},{"name":"Sprite","category":"drink","size":"small","modifications":[]}]}}
User: "Substitute my cheeseburger with 6-piece chicken nuggets."
Output: {"operations": [{"operation": "substitute", "target": {"category": "main", "name": "cheeseburger"}, "new_item": {"name": "chicken nuggets", "category": "main", "size": "6", "modifications": []}}]}

User: "Can I get a McChicken, a small salad, and a medium water."
Assistant: {"order":{"items":[{"name":"McChicken","category":"main","size":"","modifications":[]},{"name":"salad","category":"side","size":"small","modifications":[]},{"name":"water","category":"drink","size":"medium","modifications":[]}]}}
User: "Add a medium Chocolate Shake as well."
Output: {"operations": [{"operation": "add", "item": {"name": "Chocolate Shake", "category": "dessert", "size": "medium", "modifications": []}}]}"""

OUTPUT_FORMAT_FC_MINIMAL = """You will receive a customer order conversation. Always respond with a JSON object containing an "operations" list.

These are the available operations:

1. **add** — Add a new item to the order.
{"operation": "add", "item": {"name": "...", "category": "...", "size": "...", "modifications": [...]}}

2. **delete** — Remove an existing item from the order.
{"operation": "delete", "target": {"category": "...", "name": "..."}}

3. **modify** — Change the size and/or modifications of an existing item.
{"operation": "modify", "target": {"category": "...", "name": "..."}, "changes": {"size": "...", "modifications": [...]}}

4. **substitute** — Replace an existing item with a different item in the same category.
{"operation": "substitute", "target": {"category": "...", "name": "..."}, "new_item": {"name": "...", "category": "...", "size": "...", "modifications": [...]}}

Field values:
- "category": one of "main", "side", "drink", "dessert"
- "size": one of "small", "medium", "large", "6", "10", "20", or ""
- "modifications": subset of ["no bacon", "no cheese", "no ketchup", "no lettuce", "no mayonnaise", "no mustard", "no onions", "no pickles", "no special sauce", "no tartar sauce"], or []

Examples:

User: "I'll have a Big Mac, large fries, and a medium Coca-Cola."
Assistant: {"order":{"items":[{"name":"Big Mac","category":"main","size":"","modifications":[]},{"name":"fries","category":"side","size":"large","modifications":[]},{"name":"Coca-Cola","category":"drink","size":"medium","modifications":[]}]}}
User: "I want my Big Mac with no pickles."
Output: {"operations": [{"operation": "modify", "target": {"category": "main", "name": "Big Mac"}, "changes": {"modifications": ["no pickles"]}}]}

User: "I want a cheeseburger, medium fries, and a small Sprite."
Assistant: {"order":{"items":[{"name":"cheeseburger","category":"main","size":"","modifications":[]},{"name":"fries","category":"side","size":"medium","modifications":[]},{"name":"Sprite","category":"drink","size":"small","modifications":[]}]}}
User: "Substitute my cheeseburger with 6-piece chicken nuggets."
Output: {"operations": [{"operation": "substitute", "target": {"category": "main", "name": "cheeseburger"}, "new_item": {"name": "chicken nuggets", "category": "main", "size": "6", "modifications": []}}]}

User: "Can I get a McChicken, a small salad, and a medium water."
Assistant: {"order":{"items":[{"name":"McChicken","category":"main","size":"","modifications":[]},{"name":"salad","category":"side","size":"small","modifications":[]},{"name":"water","category":"drink","size":"medium","modifications":[]}]}}
User: "Add a medium Chocolate Shake as well."
Output: {"operations": [{"operation": "add", "item": {"name": "Chocolate Shake", "category": "dessert", "size": "medium", "modifications": []}}]}"""

FC_JSON_INSTRUCTION = """Respond ONLY with the JSON operation(s). Do not include any other text."""

menu_prompt_simple_fc = f"""{BASE_ROLE}

{OUTPUT_FORMAT_FC}

{_format_menu_reference()}

{FC_JSON_INSTRUCTION}"""

menu_prompt_simple_fc_minimal = f"""{BASE_ROLE}

{OUTPUT_FORMAT_FC_MINIMAL}

{_format_menu_reference()}

{FC_JSON_INSTRUCTION}"""


# -----------------------------------------------------------------------------
# NATIVE FUNCTION-CALLING PROMPT (E5)
# -----------------------------------------------------------------------------
# Tool schemas are passed via the API's tools parameter — the system prompt only
# needs the role, menu, and a brief instruction to use the provided tools.

FC_NATIVE_INSTRUCTION = """Use the provided tools to process the customer's request.
- For a new order (no prior assistant message), call add_item once per item.
- For an amendment to an existing order (assistant message present), call the appropriate tool(s): add_item, delete_item, modify_item, or substitute_item.
Use only items, sizes, and modifications that appear in the menu."""

menu_prompt_simple_fc_native = f"""{BASE_ROLE}

{_format_menu_reference()}

{FC_NATIVE_INSTRUCTION}"""


# -----------------------------------------------------------------------------
# LEGACY ALIASES (for backward compatibility)
# -----------------------------------------------------------------------------

base_prompt = f"""{BASE_ROLE}

{OUTPUT_FORMAT_SEMANTIC}

{ORDER_CHANGES_INSTRUCTION}

{JSON_ONLY_INSTRUCTION}"""

value_constraints_prompt = f"""{BASE_ROLE}

{OUTPUT_FORMAT_SEMANTIC}

{VALUE_CONSTRAINTS_SEMANTIC}

{ORDER_CHANGES_INSTRUCTION}

{JSON_ONLY_INSTRUCTION}"""

menu_prompt = menu_prompt_semantic
menu_nochanges_prompt = menu_nochanges_prompt_semantic


# =============================================================================
# EXPORTS
# =============================================================================

__all__ = [
    # Core components (shared)
    "BASE_ROLE",
    "JSON_ONLY_INSTRUCTION",
    "ORDER_CHANGES_INSTRUCTION",
    "MENU_REFERENCE",
    # Semantic version components
    "OUTPUT_FORMAT_SEMANTIC",
    "VALUE_CONSTRAINTS_SEMANTIC",
    # Simple version components
    "OUTPUT_FORMAT_SIMPLE",
    "VALUE_CONSTRAINTS_SIMPLE",
    # Semantic prompts
    "menu_prompt_semantic",
    "menu_nochanges_prompt_semantic",
    # Simple prompts
    "menu_prompt_simple",
    "menu_nochanges_prompt_simple",
    # Function calling prompts (E3: JSON output)
    "menu_prompt_simple_fc",
    "menu_prompt_simple_fc_minimal",
    "OUTPUT_FORMAT_FC",
    "OUTPUT_FORMAT_FC_MINIMAL",
    "FC_JSON_INSTRUCTION",
    # Native function calling prompt (E5: API tool-use)
    "menu_prompt_simple_fc_native",
    "FC_NATIVE_INSTRUCTION",
    # Legacy aliases
    "OUTPUT_FORMAT",
    "VALUE_CONSTRAINTS",
    "base_prompt",
    "value_constraints_prompt",
    "menu_prompt",
    "menu_nochanges_prompt",
    # Helper functions
    "_format_menu_reference",
    "save_prompts_to_files",
]


# =============================================================================
# DEBUG: Save prompts to .txt files
# =============================================================================

def save_prompts_to_files(output_dir: Path = None):
    """Save all composed prompts to .txt files for debugging."""
    if output_dir is None:
        output_dir = current_dir / "prompt_debug"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    prompts = {
        # Semantic versions
        "menu_prompt_semantic": menu_prompt_semantic,
        "menu_nochanges_prompt_semantic": menu_nochanges_prompt_semantic,
        # Simple versions
        "menu_prompt_simple": menu_prompt_simple,
        "menu_nochanges_prompt_simple": menu_nochanges_prompt_simple,
        # Function calling
        "menu_prompt_simple_fc": menu_prompt_simple_fc,
        "menu_prompt_simple_fc_minimal": menu_prompt_simple_fc_minimal,
        # Legacy
        "base_prompt": base_prompt,
        "value_constraints_prompt": value_constraints_prompt,
    }
    
    for name, content in prompts.items():
        filepath = output_dir / f"{name}.txt"
        with open(filepath, "w") as f:
            f.write(content)
        print(f"✓ Saved {filepath}")
    
    print(f"\nAll prompts saved to: {output_dir}")


# Run when executed directly
if __name__ == "__main__":
    save_prompts_to_files()


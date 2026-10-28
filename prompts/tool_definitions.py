"""
Native tool/function definitions for E5: API-spec function calling.

Provides tool schemas for each provider (OpenAI, Google, Anthropic, DeepInfra)
and a shared converter that turns provider-agnostic (name, args) tuples into
the edit_params format consumed by edit_executor.apply_edit().
"""

_CATEGORIES = ["main", "side", "drink", "dessert"]
_SIZE_ENUM = ["", "small", "medium", "large", "4", "6", "10", "20"]
_SIZE_ENUM_GOOGLE = ["small", "medium", "large", "4", "6", "10", "20"]
_MODS_ENUM = [
    "no bacon", "no cheese", "no ketchup", "no lettuce", "no mayonnaise",
    "no mustard", "no onions", "no pickles", "no special sauce", "no tartar sauce",
]

# =============================================================================
# OpenAI / DeepInfra  (Chat Completions format, strict mode)
# =============================================================================

FC_NATIVE_TOOLS_OPENAI = [
    {
        "type": "function",
        "function": {
            "name": "add_item",
            "description": "Add a new item to the customer's order.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name":          {"type": "string", "description": "Menu item name."},
                    "category":      {"type": "string", "enum": _CATEGORIES, "description": "Menu category."},
                    "size":          {"type": "string", "enum": _SIZE_ENUM, "description": "Item size."},
                    "modifications": {"type": "array", "items": {"type": "string", "enum": _MODS_ENUM}, "description": "Item modifications."},
                },
                "required": ["name", "category", "size", "modifications"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_item",
            "description": "Remove an existing item from the customer's order.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "enum": _CATEGORIES, "description": "Category of the item to remove."},
                    "name":     {"type": "string", "description": "Name of the item to remove."},
                },
                "required": ["category", "name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "modify_item",
            "description": "Change the size and/or modifications of an existing item.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "category":      {"type": "string", "enum": _CATEGORIES, "description": "Category of the item to modify."},
                    "name":          {"type": "string", "description": "Name of the item to modify."},
                    "size":          {"type": "string", "enum": _SIZE_ENUM, "description": "Item size."},
                    "modifications": {"type": "array", "items": {"type": "string", "enum": _MODS_ENUM}, "description": "Item modifications."},
                },
                "required": ["category", "name", "size", "modifications"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "substitute_item",
            "description": "Replace an existing item with a different item from the same category.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "category":          {"type": "string", "enum": _CATEGORIES, "description": "Category of both the old and new item."},
                    "name":              {"type": "string", "description": "Name of the item being replaced."},
                    "new_name":          {"type": "string", "description": "Name of the replacement item."},
                    "new_size":          {"type": "string", "enum": _SIZE_ENUM, "description": "Replacement item size."},
                    "new_modifications": {"type": "array", "items": {"type": "string", "enum": _MODS_ENUM}, "description": "Replacement item modifications."},
                },
                "required": ["category", "name", "new_name", "new_size", "new_modifications"],
                "additionalProperties": False,
            },
        },
    },
]

# =============================================================================
# Google  (Gemini functionDeclarations format)
# Google rejects "" in enums, so size is optional instead.
# =============================================================================

FC_NATIVE_TOOLS_GOOGLE = [
    {
        "name": "add_item",
        "description": "Add a new item to the customer's order.",
        "parameters": {
            "type": "object",
            "properties": {
                "name":          {"type": "string", "description": "Menu item name."},
                "category":      {"type": "string", "enum": _CATEGORIES, "description": "Menu category."},
                "size":          {"type": "string", "enum": _SIZE_ENUM_GOOGLE, "description": "Item size."},
                "modifications": {"type": "array", "items": {"type": "string", "enum": _MODS_ENUM}, "description": "Item modifications."},
            },
            "required": ["name", "category"],
        },
    },
    {
        "name": "delete_item",
        "description": "Remove an existing item from the customer's order.",
        "parameters": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "enum": _CATEGORIES, "description": "Category of the item to remove."},
                "name":     {"type": "string", "description": "Name of the item to remove."},
            },
            "required": ["category", "name"],
        },
    },
    {
        "name": "modify_item",
        "description": "Change the size and/or modifications of an existing item.",
        "parameters": {
            "type": "object",
            "properties": {
                "category":      {"type": "string", "enum": _CATEGORIES, "description": "Category of the item to modify."},
                "name":          {"type": "string", "description": "Name of the item to modify."},
                "size":          {"type": "string", "enum": _SIZE_ENUM_GOOGLE, "description": "Item size."},
                "modifications": {"type": "array", "items": {"type": "string", "enum": _MODS_ENUM}, "description": "Item modifications."},
            },
            "required": ["category", "name"],
        },
    },
    {
        "name": "substitute_item",
        "description": "Replace an existing item with a different item from the same category.",
        "parameters": {
            "type": "object",
            "properties": {
                "category":          {"type": "string", "enum": _CATEGORIES, "description": "Category of both the old and new item."},
                "name":              {"type": "string", "description": "Name of the item being replaced."},
                "new_name":          {"type": "string", "description": "Name of the replacement item."},
                "new_size":          {"type": "string", "enum": _SIZE_ENUM_GOOGLE, "description": "Replacement item size."},
                "new_modifications": {"type": "array", "items": {"type": "string", "enum": _MODS_ENUM}, "description": "Replacement item modifications."},
            },
            "required": ["category", "name", "new_name"],
        },
    },
]

# =============================================================================
# Anthropic  (input_schema format)
# Anthropic accepts "" in enums; no strict mode, so size/mods are optional.
# =============================================================================

FC_NATIVE_TOOLS_ANTHROPIC = [
    {
        "name": "add_item",
        "description": "Add a new item to the customer's order.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name":          {"type": "string", "description": "Menu item name."},
                "category":      {"type": "string", "enum": _CATEGORIES, "description": "Menu category."},
                "size":          {"type": "string", "enum": _SIZE_ENUM, "description": "Item size."},
                "modifications": {"type": "array", "items": {"type": "string", "enum": _MODS_ENUM}, "description": "Item modifications."},
            },
            "required": ["name", "category"],
        },
    },
    {
        "name": "delete_item",
        "description": "Remove an existing item from the customer's order.",
        "input_schema": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "enum": _CATEGORIES, "description": "Category of the item to remove."},
                "name":     {"type": "string", "description": "Name of the item to remove."},
            },
            "required": ["category", "name"],
        },
    },
    {
        "name": "modify_item",
        "description": "Change the size and/or modifications of an existing item.",
        "input_schema": {
            "type": "object",
            "properties": {
                "category":      {"type": "string", "enum": _CATEGORIES, "description": "Category of the item to modify."},
                "name":          {"type": "string", "description": "Name of the item to modify."},
                "size":          {"type": "string", "enum": _SIZE_ENUM, "description": "Item size."},
                "modifications": {"type": "array", "items": {"type": "string", "enum": _MODS_ENUM}, "description": "Item modifications."},
            },
            "required": ["category", "name"],
        },
    },
    {
        "name": "substitute_item",
        "description": "Replace an existing item with a different item from the same category.",
        "input_schema": {
            "type": "object",
            "properties": {
                "category":          {"type": "string", "enum": _CATEGORIES, "description": "Category of both the old and new item."},
                "name":              {"type": "string", "description": "Name of the item being replaced."},
                "new_name":          {"type": "string", "description": "Name of the replacement item."},
                "new_size":          {"type": "string", "enum": _SIZE_ENUM, "description": "Replacement item size."},
                "new_modifications": {"type": "array", "items": {"type": "string", "enum": _MODS_ENUM}, "description": "Replacement item modifications."},
            },
            "required": ["category", "name", "new_name"],
        },
    },
]

# =============================================================================
# Converter: tool_calls → edit_params for apply_edit()
# =============================================================================

def _coerce_size(val):
    """None / null → empty string."""
    if val is None:
        return ""
    return val


def _coerce_mods(val):
    """None / null → empty list."""
    if val is None:
        return []
    return val


def tool_calls_to_edit_params(tool_calls):
    """Convert a list of (function_name, args_dict) tuples to edit_params.

    Args:
        tool_calls: list of (name: str, args: dict) — provider-agnostic.

    Returns:
        list of operation dicts ready for apply_edit().
    """
    edit_params = []
    for name, args in tool_calls:
        if name == "add_item":
            item = {
                "name": args["name"],
                "category": args["category"],
                "size": _coerce_size(args.get("size")),
                "modifications": _coerce_mods(args.get("modifications")),
            }
            edit_params.append({"operation": "add", "item": item})

        elif name == "delete_item":
            target = {"category": args["category"], "name": args["name"]}
            edit_params.append({"operation": "delete", "target": target})

        elif name == "modify_item":
            target = {"category": args["category"], "name": args["name"]}
            changes = {}
            size = _coerce_size(args.get("size"))
            mods = _coerce_mods(args.get("modifications"))
            if size:
                changes["size"] = size
            if mods:
                changes["modifications"] = mods
            if not changes:
                changes = {"size": size, "modifications": mods}
            edit_params.append({"operation": "modify", "target": target, "changes": changes})

        elif name == "substitute_item":
            target = {"category": args["category"], "name": args["name"]}
            new_item = {
                "name": args["new_name"],
                "category": args["category"],
                "size": _coerce_size(args.get("new_size")),
                "modifications": _coerce_mods(args.get("new_modifications")),
            }
            edit_params.append({"operation": "substitute", "target": target, "new_item": new_item})

        else:
            raise ValueError(f"Unknown tool call: {name}")

    return edit_params

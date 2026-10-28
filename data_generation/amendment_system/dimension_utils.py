"""
Dimension utilities for computing difficulty metrics and resolving actual dimensions.

See DIMENSION_RULES_NEW.md for the 7-column schema documentation.
See DIMENSION_RULES_LEGACY.md for generation flow and edit_executor details.
See CHAIN_DEPTH_DESIGN.md for chain-aware metrics (on hold).
"""
from typing import Dict, Any, Optional

from order_system.menu_lookups import get_available_sizes


# =============================================================================
# Depth Level Definitions
# =============================================================================
#
# Depth levels:
#   0 = N/A (not applicable)
#   1 = Explicit (stated directly)
#   2 = Implicit (requires inference)
#
# Qualifiers (e.g., __that, __up) are for later analysis but don't change depth.

DEPTH_MAPS = {
    # amendment_offer: How the order change is communicated
    # - explicitly_mentioned → depth 1 (stated directly)
    # - not_mentioned, requires_inference → depth 2 (must be inferred)
    'amendment_offer': {
        'explicitly_mentioned': 1,
        'not_mentioned': 2,
        'requires_inference': 2,
    },
    # amendment_type: Command vs preference/goal
    'amendment_type': {
        'explicit': 1,
        'implicit': 2,
    },

    # target_item: How the target item is referenced
    # All implicit variants have depth 2, qualifiers are for analysis
    'target_item': {
        'N/A': 0,
        'explicit': 1,
        'implicit': 2,
        'implicit__that': 2,
        'implicit__indirect': 2,
        'implicit__not_mentioned': 2,
    },

    'target_field': {
        'N/A': 0,
        'explicit': 1,
        'implicit': 2,
    },

    'target_field_value': {
        'N/A': 0,
        'explicit': 1,
        'implicit': 2,
        'implicit__up': 2,
        'implicit__down': 2,
        'implicit__not_mentioned': 2,
    },

    'new_item': {
        'N/A': 0,
        'explicit': 1,
        'implicit': 2,
    },

    'new_item_size': {
        'N/A': 0,
        'explicit': 1,
        'implicit': 2,
        'implicit__up': 2,
        'implicit__down': 2,
    },

    # For compound substitutes only
    'delete_action': {
        'explicit': 1,
        'implicit': 2,
    },
    'add_action': {
        'explicit': 1,
        'implicit': 2,
    },
}

CORE_DIMS = [
    'amendment_offer', 'amendment_type', 'target_item',
    'target_field', 'target_field_value', 'new_item', 'new_item_size',
]


# =============================================================================
# Inference Labels — canonical mapping from dimension values to NLU labels
# =============================================================================
# Single source of truth for labelling what inferences each example tests.
# Only implicit values map to labels; explicit/N/A values have no inference.
# All downstream scripts (layer3, compute_hardness_profile, enumerate_profiles)
# import from here.
#
# TAXONOMY OVERVIEW
# =================
#
# Structural inferences (non-driver, optional in combo keys):
#   These are nearly universal in implicit examples and rarely the sole cause
#   of failure.  Included for completeness but excluded from difficulty driver
#   counts and combo keys by default.
#
#   amendment_offer  not_mentioned/requires_inference → Implicit amendment offer
#     What it tests: recognise a change is being requested without explicit
#     announcement ("Actually, no fries." vs "I want to change my order.")
#
#   amendment_type   implicit → Implicit operation type
#     What it tests: infer the operation (add/delete/modify/substitute) from
#     an indirect expression ("I don't want the fries" → delete)
#
# Content inferences — Anchor identification (target_item):
#   How the model identifies which order item is the target/anchor.
#
#   implicit__that          → Deictic reference resolution
#     What it tests: resolve "that"/"those" via discourse salience / recency
#
#   implicit__not_mentioned → Zero anaphora / Ellipsis
#     What it tests: infer target when it is never mentioned, from replacement
#     item or discourse context
#
#   implicit__indirect      → Lexical paraphrase / Indirect reference
#     What it tests: resolve a non-canonical name ("the chicken sandwich") to
#     the correct menu item
#
# Content inferences — Anchor property inheritance (new_item_size):
#   Once the anchor is identified, whether properties must be inherited
#   or adjusted directionally.
#
#   implicit → Anchor property inheritance (size)
#     What it tests: inherit size from the anchor item (replaced item in
#     substitute, existing item in add_existing_same_size)
#
#   implicit__up   → Directional size inference (up)
#   implicit__down → Directional size inference (down)
#     What it tests: add another of the anchor item but at a different size
#     specified directionally ("one size bigger/smaller"). Anchor must be
#     medium so direction is unambiguous. Used in add_existing_different_size.
#
# Content inferences — Field inference (target_field):
#   Whether the model must infer which property is being changed.
#
#   implicit → Implicit field identification
#     What it tests: infer the field from the value given ("large" → size)
#
# Content inferences — Value inference (target_field_value):
#   Whether the new value must be inferred rather than read directly.
#
#   implicit__up   → Directional size inference (up)
#     What it tests: infer next larger size from "bigger"/"larger" + current
#
#   implicit__down → Directional size inference (down)
#     What it tests: infer next smaller size from "smaller" + current
#
# Previously defined labels that have been REMOVED:
#   - "Implicit target reference"  (target_item=implicit)  — unused superset
#   - "Implicit field value"       (target_field_value=implicit/not_mentioned)
#                                                          — no templates exist
#   - "Implicit replacement item"  (new_item=implicit)     — no templates exist
#   - "Duplicate instance reasoning (same/different size)" — decomposed into
#     anchor identification (target_item) + anchor property inheritance (size)
#

INFERENCE_LABELS = {
    # -- Structural (non-driver, optional in combo keys) --
    'amendment_offer': {
        'not_mentioned': 'Implicit amendment offer',
        'requires_inference': 'Implicit amendment offer',
    },
    'amendment_type': {
        'implicit': 'Implicit operation type',
    },
    # -- Anchor identification --
    'target_item': {
        'implicit__that': 'Deictic reference resolution',
        'implicit__not_mentioned': 'Zero anaphora / Ellipsis',
        'implicit__indirect': 'Lexical paraphrase / Indirect reference',
    },
    # -- Anchor property inheritance --
    'new_item_size': {
        'implicit': 'Anchor property inheritance (size)',
        'implicit__up': 'Directional size inference (up)',
        'implicit__down': 'Directional size inference (down)',
    },
    # -- Field inference --
    'target_field': {
        'implicit': 'Implicit field identification',
    },
    # -- Value inference --
    'target_field_value': {
        'implicit__up': 'Directional size inference (up)',
        'implicit__down': 'Directional size inference (down)',
    },
}

# Structural labels that are excluded from combo keys and difficulty drivers
# by default.  Downstream scripts can optionally include them.
STRUCTURAL_INFERENCE_LABELS = {
    'Implicit amendment offer',
    'Implicit operation type',
}

# amendment_type-level inferences (empty — duplicate instance reasoning has
# been decomposed into anchor identification + property inheritance)
AMENDMENT_TYPE_INFERENCES = {}


def get_inference_types(dims: dict, amendment_type: str = "") -> list:
    """
    Derive human-readable inference type labels from resolved dimensions.

    Args:
        dims: actual dimensions dict (keys = CORE_DIMS names, values = resolved values)
        amendment_type: the amendment type string (e.g. "substitute")

    Returns:
        List of inference label strings, or ["None (all explicit)"]
    """
    inferences = []
    if amendment_type in AMENDMENT_TYPE_INFERENCES:
        inferences.append(AMENDMENT_TYPE_INFERENCES[amendment_type])
    for dim in CORE_DIMS:
        val = dims.get(dim, 'N/A')
        if val in INFERENCE_LABELS.get(dim, {}):
            inferences.append(INFERENCE_LABELS[dim][val])
    return inferences if inferences else ["None (all explicit)"]


# =============================================================================
# Scoring Functions
# =============================================================================

def get_dimension_depth(dimension: str, value: str) -> int:
    """Get depth level for a dimension value (0=N/A, 1=explicit, 2=implicit)."""
    return DEPTH_MAPS.get(dimension, {}).get(value, 0)


def requires_inference(dimension: str, value: str) -> bool:
    """Check if a dimension value requires inference (depth >= 2)."""
    return get_dimension_depth(dimension, value) >= 2


def compute_difficulty_metrics(dims: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compute breadth, depth, and total difficulty metrics.

    Args:
        dims: Actual dimensions dict with core dim keys + optional compound keys.

    Returns:
        {
            'component_count': int,           # How many core dims have score > 0
            'implicit_component_count': int,  # How many core dims require harderinference (score >= 2)
            'max_implicitness': int,          # Max score across all core dims
            'total': int,                     # Sum of all core dim scores
            'scores': {...}                   # Per-dimension depth scores
        }
    """
    scores = {}

    for dim in CORE_DIMS:
        value = dims.get(dim, 'N/A')
        if value:
            scores[dim] = get_dimension_depth(dim, value)

    component_count = sum(1 for s in scores.values() if s > 0)
    implicit_component_count = sum(1 for s in scores.values() if s >= 2)
    max_implicitness = max(scores.values(), default=0)
    total = sum(scores.values())

    return {
        'component_count': component_count,
        'implicit_component_count': implicit_component_count,
        'max_implicitness': max_implicitness,
        'total': total,
        'scores': scores,
    }


# =============================================================================
# Dimension Resolution
# =============================================================================

def _resolve_target_field_value(template_value: str, item: Optional[Dict[str, Any]]) -> str:
    """
    Resolve target_field_value at runtime.

    For implicit variants (implicit__up/down), the target item must have a size
    for the inference to be valid. Otherwise falls back to N/A.
    """
    if template_value in ('implicit', 'implicit__up', 'implicit__down'):
        if item is None or not item.get('size'):
            return 'N/A'
    return template_value


def _item_has_sizes(item: Optional[Dict[str, Any]]) -> bool:
    """Check whether an item supports size variants."""
    if item is None:
        return False
    avail = get_available_sizes(item)
    return avail is not None and len(avail) > 0


def _resolve_new_item_size(
    template_value: str,
    replacement_item: Optional[Dict[str, Any]],
    generation_choices: Dict[str, Any],
) -> str:
    """
    Resolve new_item_size at runtime.

    - 'depends': resolved based on whether the replacement item has sizes
      and whether the generation chose to state size explicitly.
    - 'implicit': only valid if the replacement item actually has sizes.
    - 'explicit' / 'N/A': passed through unchanged.
    """
    if template_value == 'depends':
        if not _item_has_sizes(replacement_item):
            return 'N/A'
        if generation_choices.get('size_explicit', False):
            return 'explicit'
        return 'implicit'

    if template_value == 'implicit':
        if not _item_has_sizes(replacement_item):
            return 'N/A'
        return 'implicit'

    if template_value in ('implicit__up', 'implicit__down'):
        if not _item_has_sizes(replacement_item):
            return 'N/A'
        return template_value

    if template_value == 'explicit':
        if not _item_has_sizes(replacement_item):
            return 'N/A'
        return 'explicit'

    return template_value


_PASSTHROUGH_KEYS = [
    'amendment_offer', 'amendment_type', 'target_item',
    'target_field', 'new_item',
    'is_compound', 'delete_action', 'add_action', 'size_pattern',
]


def resolve_actual_dimensions(
    template_dims: Dict[str, Any],
    item: Optional[Dict[str, Any]],
    generation_choices: Dict[str, Any],
    replacement_item: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Resolve template dimensions to actual dimensions based on runtime context.

    Args:
        template_dims: Dimensions from template CSV (via get_template_dimensions)
        item: The target item being acted on (may be None for add_new)
        generation_choices: Choices made during generation (e.g., size_explicit)
        replacement_item: The new/replacement item (for substitute, add_existing)

    Returns:
        Actual dimensions dict with resolved values + difficulty metrics
    """
    actual = {k: template_dims[k] for k in _PASSTHROUGH_KEYS if k in template_dims}

    actual['target_field_value'] = _resolve_target_field_value(
        template_dims.get('target_field_value', 'N/A'), item
    )

    actual['new_item_size'] = _resolve_new_item_size(
        template_dims.get('new_item_size', 'N/A'),
        replacement_item,
        generation_choices,
    )

    actual['difficulty'] = compute_difficulty_metrics(actual)
    return actual


# =============================================================================
# Convenience Functions
# =============================================================================

def get_difficulty_summary(dims: Dict[str, Any]) -> str:
    """Get a human-readable difficulty summary."""
    diff = dims.get('difficulty', compute_difficulty_metrics(dims))
    return (
        f"components={diff['component_count']}, "
        f"implicit={diff['implicit_component_count']}, "
        f"max_implicitness={diff['max_implicitness']}, "
        f"total={diff['total']}"
    )


def is_easy(dims: Dict[str, Any], max_implicit: int = 0, max_implicitness: int = 1) -> bool:
    """Check if dimensions represent an easy sample."""
    diff = dims.get('difficulty', compute_difficulty_metrics(dims))
    return diff['implicit_component_count'] <= max_implicit and diff['max_implicitness'] <= max_implicitness


def is_hard(dims: Dict[str, Any], min_implicit: int = 2, min_implicitness: int = 2) -> bool:
    """Check if dimensions represent a hard sample."""
    diff = dims.get('difficulty', compute_difficulty_metrics(dims))
    return diff['implicit_component_count'] >= min_implicit or diff['max_implicitness'] >= min_implicitness

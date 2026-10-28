#!/usr/bin/env python3
"""
Classify prediction errors by diffing predicted vs expected orders.

Uses edit_params (the amendment "function call") from the dataset to perform
amendment-type-specific analysis.  A generic diff runs as a safety net.

Each of the 7 amendment types has a dedicated classifier that checks exactly
the inferences required for that type.

Public API
----------
    classify_error(sample, pred_items) -> str
        Human-readable error description.

    compact_order(items) -> str
        Format an item list as a readable string.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

SIZE_WORDS = {"small", "medium", "large"}


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _lower(s: str) -> str:
    return (s or "").strip().lower()


def _find_item(items: list, name: str) -> Optional[dict]:
    """Find the first item whose name matches (case-insensitive)."""
    target = _lower(name)
    for item in items:
        if _lower(item.get("name", "")) == target:
            return item
    return None


def _find_items(items: list, name: str) -> list:
    """Find all items whose name matches (case-insensitive)."""
    target = _lower(name)
    return [i for i in items if _lower(i.get("name", "")) == target]


def _compact_item(item: dict) -> str:
    """Format a single item: 'Sprite (large)' or 'cheeseburger'."""
    name = item.get("name", "?")
    size = (item.get("size") or "").strip()
    mods = item.get("modifications") or []
    flat_mods = []
    for m in mods:
        if isinstance(m, list):
            flat_mods.extend(str(x) for x in m)
        else:
            flat_mods.append(str(m))
    parts = [name]
    if size:
        parts.append(f"({size})")
    if flat_mods:
        parts.append(f"[{', '.join(flat_mods)}]")
    return " ".join(parts)


def compact_order(items: list) -> str:
    """Format an item list as a comma-separated string."""
    return ", ".join(_compact_item(i) for i in items)


def _check_name_has_size(item: dict) -> Optional[str]:
    """If the item name starts with a size word, return that word."""
    name = _lower(item.get("name", ""))
    for sw in SIZE_WORDS:
        if name.startswith(sw + " "):
            return sw
    return None


def _diff_mods(gt_mods: list, pred_mods: list) -> Tuple[list, list]:
    """Return (missing_mods, extra_mods) comparing two mod lists."""
    gt_set = Counter(_lower(m) for m in (gt_mods or []))
    pred_set = Counter(_lower(m) for m in (pred_mods or []))
    missing = list((gt_set - pred_set).elements())
    extra = list((pred_set - gt_set).elements())
    return missing, extra


def _items_to_counter(items: list) -> Counter:
    """Build a multiset of (name_lower, size_lower) tuples."""
    return Counter(
        (_lower(i.get("name", "")), _lower(i.get("size", "")))
        for i in items
    )


def _name_counter(items: list) -> Counter:
    """Build a multiset of name_lower only."""
    return Counter(_lower(i.get("name", "")) for i in items)


def _orig_items_list(sample: dict) -> list[dict]:
    """Extract original order items as a flat list."""
    original = sample.get("original_order") or {}
    if isinstance(original, dict):
        return [v for v in original.values() if isinstance(v, dict)]
    return []


def _orig_items_dict(sample: dict) -> dict:
    """Extract original order as slot->item dict."""
    original = sample.get("original_order") or {}
    if isinstance(original, dict):
        return {k: v for k, v in original.items() if isinstance(v, dict)}
    return {}


# ---------------------------------------------------------------------------
# Shared: check that non-target original items are preserved (name + size)
# ---------------------------------------------------------------------------

def _check_originals_preserved(
    pred_items: list,
    original_items: list[dict],
    exclude_names: set[str] | None = None,
) -> list[str]:
    """Check that original items (minus excluded names) are in predictions.

    Uses (name, size) multiset comparison so size corruption is caught.
    """
    descs: list[str] = []
    exclude = {_lower(n) for n in (exclude_names or set())}

    orig_counter = _items_to_counter(
        [i for i in original_items if _lower(i.get("name", "")) not in exclude]
    )
    pred_counter = _items_to_counter(pred_items)

    for (oname, osize), ocount in orig_counter.items():
        if oname in exclude:
            continue
        pcount = pred_counter.get((oname, osize), 0)
        if pcount < ocount:
            display_name = oname
            for i in original_items:
                if _lower(i.get("name", "")) == oname:
                    display_name = i.get("name", oname)
                    break
            size_str = f" ({osize})" if osize else ""
            pred_by_name = sum(
                v for (n, s), v in pred_counter.items() if n == oname
            )
            if pred_by_name == 0:
                descs.append(f"original item lost: {display_name}{size_str}")
            elif pcount == 0:
                pred_sizes = [
                    s or "<none>"
                    for (n, s), v in pred_counter.items()
                    if n == oname
                    for _ in range(v)
                ]
                orig_display = osize or "<none>"
                got_display = pred_sizes[0]
                descs.append(
                    f'original item size changed: {display_name} '
                    f'expected="{orig_display}" got="{got_display}"'
                )
            else:
                descs.append(
                    f'original item partially lost: {display_name}{size_str} '
                    f'expected {ocount}x, got {pcount}x'
                )
    return descs


# ---------------------------------------------------------------------------
# Generic diff (safety net)
# ---------------------------------------------------------------------------

def _classify_generic_diff(gt_items: list, pred_items: list) -> list[str]:
    """Pure structural diff: size errors, missing, extra, mod diffs, name-has-size."""
    descriptions: list[str] = []

    for pi in pred_items:
        sw = _check_name_has_size(pi)
        if sw:
            bare_name = _lower(pi["name"])[len(sw) + 1:]
            descriptions.append(
                f'name_has_size: "{pi["name"]}" should be '
                f'name="{bare_name}" size="{sw}"'
            )

    gt_counter = _items_to_counter(gt_items)
    pred_counter = _items_to_counter(pred_items)
    missing = dict(gt_counter - pred_counter)
    extra = dict(pred_counter - gt_counter)

    matched_m, matched_e = set(), set()
    for (name, gt_size) in list(missing.keys()):
        for (en, es) in list(extra.keys()):
            if en == name and (en, es) not in matched_e:
                gt_display = gt_size or "<none>"
                pred_display = es or "<none>"
                descriptions.append(
                    f'wrong_size: {name} expected="{gt_display}" got="{pred_display}"'
                )
                matched_m.add((name, gt_size))
                matched_e.add((en, es))
                break
    for k in matched_m:
        del missing[k]
    for k in matched_e:
        del extra[k]

    for (name, size), count in missing.items():
        size_str = f" ({size})" if size else ""
        suffix = f" x{count}" if count > 1 else ""
        descriptions.append(f"missing: {name}{size_str}{suffix}")

    for (name, size), count in extra.items():
        size_str = f" ({size})" if size else ""
        suffix = f" x{count}" if count > 1 else ""
        descriptions.append(f"extra: {name}{size_str}{suffix}")

    gt_by_key: dict[tuple, dict] = {}
    for i in gt_items:
        key = (_lower(i.get("name", "")), _lower(i.get("size", "")))
        gt_by_key.setdefault(key, i)
    for pi in pred_items:
        key = (_lower(pi.get("name", "")), _lower(pi.get("size", "")))
        gi = gt_by_key.get(key)
        if gi is None:
            continue
        miss_m, extra_m = _diff_mods(
            gi.get("modifications"), pi.get("modifications")
        )
        name = gi.get("name", key[0])
        for m in miss_m:
            descriptions.append(f'missing_mod: {name} should have "{m}"')
        for m in extra_m:
            descriptions.append(f'extra_mod: {name} has unexpected "{m}"')

    return descriptions


# ---------------------------------------------------------------------------
# Dedup helper for generic safety net
# ---------------------------------------------------------------------------

def _extract_mentioned_names(descs: list[str]) -> set[str]:
    """Extract item names already discussed in existing descriptions."""
    names: set[str] = set()
    for d in descs:
        dl = d.lower()
        after_colon = dl.split(":", 1)[1] if ":" in dl else dl
        for token in after_colon.replace('"', " ").replace("'", " ").split():
            if len(token) > 2 and token not in {
                "expected", "got", "should", "have", "still",
                "order", "predicted", "just", "lost", "all",
                "other", "items", "not", "also", "removed",
                "present", "added", "missing", "name", "size",
                "the", "and", "with", "from", "item", "count",
                "<none>", "none", "replacement", "original",
                "changed", "partially",
            }:
                names.add(token)
    return names


def _generic_deduped(
    existing_descs: list[str], gt_items: list, pred_items: list,
) -> list[str]:
    """Run generic diff and return only entries not already covered."""
    generic = _classify_generic_diff(gt_items, pred_items)
    if not existing_descs:
        return generic

    mentioned = _extract_mentioned_names(existing_descs)

    kept: list[str] = []
    for g in generic:
        gl = g.lower()
        after_colon = gl.split(":", 1)[1] if ":" in gl else gl
        item_tokens = {
            t for t in after_colon.replace('"', " ").replace("'", " ").split()
            if len(t) > 2 and t not in {
                "expected", "got", "should", "have", "name", "size",
                "<none>", "none",
            }
        }
        if item_tokens and item_tokens & mentioned:
            continue
        kept.append(g)
    return kept


def _finalize(descs: list[str], gt_items: list, pred_items: list) -> str:
    """Append generic safety-net and join into final string."""
    descs.extend(_generic_deduped(descs, gt_items, pred_items))
    return "; ".join(descs) if descs else "unknown error"


# ---------------------------------------------------------------------------
# Amendment-type-specific classifiers
# ---------------------------------------------------------------------------

def _classify_add_new(sample: dict, gt_items: list, pred_items: list) -> str:
    """A brand-new item (not in original order) is added."""
    edit = sample["edit_params"]
    added = edit["item"]
    added_name = _lower(added["name"])
    added_size = _lower(added.get("size") or "")
    orig_items = _orig_items_list(sample)

    descs: list[str] = []

    pred_match = _find_item(pred_items, added["name"])

    # 1. Is the new item present?
    if pred_match is None:
        descs.append(f"added item missing: {_compact_item(added)}")
    else:
        # 2. Correct size?
        if added_size:
            got_size = _lower(pred_match.get("size") or "")
            if got_size != added_size:
                descs.append(
                    f'wrong size on added item: {added["name"]} '
                    f'expected="{added_size}" got="{got_size or "<none>"}"'
                )

        # 3. Correct modifications?
        added_mods = added.get("modifications") or []
        if added_mods:
            pred_mods = pred_match.get("modifications") or []
            miss_m, extra_m = _diff_mods(added_mods, pred_mods)
            for m in miss_m:
                descs.append(f'missing_mod on added: {added["name"]} should have "{m}"')
            for m in extra_m:
                descs.append(f'extra_mod on added: {added["name"]} has unexpected "{m}"')

    # 4. Original items preserved (name + size)?
    descs.extend(_check_originals_preserved(pred_items, orig_items))

    return _finalize(descs, gt_items, pred_items)


def _classify_add_existing_same_size(
    sample: dict, gt_items: list, pred_items: list,
) -> str:
    """A duplicate of an existing item is added at the same size."""
    edit = sample["edit_params"]
    added = edit["item"]
    added_name = _lower(added["name"])
    added_size = _lower(added.get("size") or "")
    orig_items = _orig_items_list(sample)

    descs: list[str] = []

    matches = _find_items(pred_items, added["name"])
    orig_count = sum(
        1 for i in orig_items if _lower(i.get("name", "")) == added_name
    )
    expected_count = orig_count + 1
    pred_count = len(matches)

    # 1. Was a duplicate added?
    if pred_count < expected_count:
        descs.append(
            f'added item missing: {_compact_item(added)} '
            f'(expected {expected_count}x, got {pred_count}x)'
        )

    # 2. Size correct on the added instance?
    if pred_count > orig_count and added_size:
        size_matches = [
            m for m in matches if _lower(m.get("size", "")) == added_size
        ]
        if len(size_matches) < expected_count:
            wrong_sizes = [
                _lower(m.get("size") or "") or "<none>"
                for m in matches
                if _lower(m.get("size", "")) != added_size
            ]
            if wrong_sizes:
                descs.append(
                    f'wrong_size: {added["name"]} instance has '
                    f'size="{wrong_sizes[0]}" instead of "{added_size}"'
                )

    # 3. Original items preserved?
    descs.extend(_check_originals_preserved(pred_items, orig_items))

    return _finalize(descs, gt_items, pred_items)


def _classify_add_existing_different_size(
    sample: dict, gt_items: list, pred_items: list,
) -> str:
    """A duplicate of an existing item is added at a different size."""
    edit = sample["edit_params"]
    added = edit["item"]
    added_name = _lower(added["name"])
    added_size = _lower(added.get("size") or "")
    orig_items = _orig_items_list(sample)

    descs: list[str] = []

    matches = _find_items(pred_items, added["name"])
    orig_matches = [
        i for i in orig_items if _lower(i.get("name", "")) == added_name
    ]
    orig_count = len(orig_matches)
    expected_count = orig_count + 1
    pred_count = len(matches)

    # 1. Was a duplicate added?
    if pred_count < expected_count:
        if pred_count <= orig_count:
            descs.append(f'added item missing: {_compact_item(added)}')
        else:
            descs.append(
                f'wrong count: expected {expected_count}x {added["name"]}, '
                f'got {pred_count}'
            )

    # 2. Size on the added instance (only check when something was added)
    if pred_count > orig_count and added_size:
        has_correct = any(
            _lower(m.get("size", "")) == added_size for m in matches
        )
        if not has_correct:
            orig_sizes = Counter(
                _lower(i.get("size") or "") for i in orig_matches
            )
            pred_sizes = Counter(
                _lower(m.get("size") or "") for m in matches
            )
            extra_sizes = pred_sizes - orig_sizes
            if extra_sizes:
                got = list(extra_sizes.elements())[0] or "<none>"
            else:
                got = _lower(matches[-1].get("size") or "") or "<none>"
            descs.append(
                f'wrong size on added item: {added["name"]} '
                f'expected="{added_size}" got="{got}"'
            )

    # 3. Original items preserved (including original instance's size)?
    descs.extend(_check_originals_preserved(pred_items, orig_items))

    return _finalize(descs, gt_items, pred_items)


def _classify_delete(sample: dict, gt_items: list, pred_items: list) -> str:
    """One item is removed from the order."""
    edit = sample["edit_params"]
    target = edit["target"]
    target_name = target["name"]
    orig_items = _orig_items_list(sample)

    descs: list[str] = []

    # 1. Is the target still present?
    if _find_item(pred_items, target_name):
        descs.append(f"target not deleted: {target_name} still in order")

    # 2. Non-target items preserved (name + size)?
    non_target_descs = _check_originals_preserved(
        pred_items, orig_items, exclude_names={target_name},
    )
    for d in non_target_descs:
        descs.append(d.replace("original item lost:", "collateral deletion:")
                      .replace("original item size changed:", "collateral size change:"))

    return _finalize(descs, gt_items, pred_items)


def _classify_modify_size(
    sample: dict, gt_items: list, pred_items: list,
) -> str:
    """An item's size is changed."""
    edit = sample["edit_params"]
    target = edit["target"]
    changes = edit.get("changes") or {}
    target_name = target["name"]
    expected_size = _lower(changes.get("size", ""))
    orig_items = _orig_items_list(sample)

    descs: list[str] = []

    pred_target = _find_item(pred_items, target_name)

    # 1. Is the target present?
    if pred_target is None:
        descs.append(f"target item missing: {target_name}")
    else:
        # 2. Size changed correctly?
        got_size = _lower(pred_target.get("size") or "")
        if got_size != expected_size:
            descs.append(
                f'wrong size: {target_name} '
                f'expected="{expected_size}" got="{got_size or "<none>"}"'
            )

        # 3. Target's modifications should be unchanged
        orig_target = _find_item(orig_items, target_name)
        if orig_target:
            orig_mods = orig_target.get("modifications") or []
            pred_mods = pred_target.get("modifications") or []
            miss_m, extra_m = _diff_mods(orig_mods, pred_mods)
            for m in miss_m:
                descs.append(f'target mod lost: {target_name} lost "{m}"')
            for m in extra_m:
                descs.append(f'target mod added: {target_name} gained unexpected "{m}"')

    # 4. Non-target items preserved (name + size)?
    descs.extend(_check_originals_preserved(
        pred_items, orig_items, exclude_names={target_name},
    ))

    return _finalize(descs, gt_items, pred_items)


def _classify_modify_ingredients(
    sample: dict, gt_items: list, pred_items: list,
) -> str:
    """Modifications (e.g., 'no ketchup') are added to a target item."""
    edit = sample["edit_params"]
    target = edit["target"]
    changes = edit.get("changes") or {}
    target_name = target["name"]
    expected_mods = changes.get("modifications", [])
    orig_items = _orig_items_list(sample)

    descs: list[str] = []

    pred_target = _find_item(pred_items, target_name)

    # 1. Is the target present?
    if pred_target is None:
        descs.append(f"target item missing: {target_name}")
    else:
        # 2. Modifications applied?
        pred_mods = pred_target.get("modifications") or []
        miss_m, extra_m = _diff_mods(expected_mods, pred_mods)
        for m in miss_m:
            descs.append(f'missing_mod: {target_name} should have "{m}"')
        for m in extra_m:
            descs.append(f'extra_mod: {target_name} has unexpected "{m}"')

        # 3. Target's size should be unchanged
        orig_target = _find_item(orig_items, target_name)
        if orig_target:
            orig_size = _lower(orig_target.get("size") or "")
            pred_size = _lower(pred_target.get("size") or "")
            if orig_size != pred_size:
                descs.append(
                    f'target size changed: {target_name} was "{orig_size or "<none>"}" '
                    f'now "{pred_size or "<none>"}" (should be unchanged)'
                )

    # 4. Mods on wrong item?
    if expected_mods and pred_target is not None:
        expected_lower = {_lower(m) for m in expected_mods}
        on_target = {_lower(m) for m in (pred_target.get("modifications") or [])}
        missing_on_target = expected_lower - on_target
        if missing_on_target:
            for pi in pred_items:
                if _lower(pi.get("name", "")) == _lower(target_name):
                    continue
                pi_mods = {_lower(m) for m in (pi.get("modifications") or [])}
                found_on_wrong = missing_on_target & pi_mods
                if found_on_wrong:
                    descs.append(
                        f'mods_wrong_item: "{", ".join(sorted(found_on_wrong))}" '
                        f'on {pi["name"]}, expected on {target_name}'
                    )

    # 5. Non-target items preserved (name + size)?
    descs.extend(_check_originals_preserved(
        pred_items, orig_items, exclude_names={target_name},
    ))

    return _finalize(descs, gt_items, pred_items)


def _classify_substitute(
    sample: dict, gt_items: list, pred_items: list,
) -> str:
    """One item is replaced by a different item."""
    edit = sample["edit_params"]
    target = edit["target"]
    new_item = edit["new_item"]
    target_name = target["name"]
    new_name = new_item["name"]
    new_size = _lower(new_item.get("size") or "")
    new_mods = new_item.get("modifications") or []
    orig_items = _orig_items_list(sample)

    descs: list[str] = []

    old_present = _find_item(pred_items, target_name)
    new_present = _find_item(pred_items, new_name)

    # 1. Substitution status
    if old_present and new_present:
        descs.append(
            f"both old and new present: {target_name} + {new_name}"
        )
    elif old_present and not new_present:
        descs.append(
            f"old item kept, replacement missing: "
            f"{target_name} still present, {new_name} not added"
        )
    elif not old_present and not new_present:
        descs.append(f"replacement missing: {new_name} not in order")

    # 2. New item size?
    if new_present and new_size:
        got_size = _lower(new_present.get("size") or "")
        if got_size != new_size:
            descs.append(
                f'wrong size on replacement: {new_name} '
                f'expected="{new_size}" got="{got_size or "<none>"}"'
            )

    # 3. New item modifications?
    if new_present and new_mods:
        pred_new_mods = new_present.get("modifications") or []
        miss_m, extra_m = _diff_mods(new_mods, pred_new_mods)
        for m in miss_m:
            descs.append(f'missing_mod on replacement: {new_name} should have "{m}"')
        for m in extra_m:
            descs.append(f'extra_mod on replacement: {new_name} has unexpected "{m}"')

    # 4. Non-target original items preserved (name + size)?
    n_pred = len(pred_items)
    n_expected = len(gt_items)
    preserve_descs = _check_originals_preserved(
        pred_items, orig_items, exclude_names={target_name},
    )

    if preserve_descs:
        lost_count = sum(1 for d in preserve_descs if "lost" in d)
        if n_pred <= 1 and n_expected > 1 and lost_count > 0:
            descs.append(
                f"only replacement in order: predicted just "
                f"[{compact_order(pred_items)}], lost all other items"
            )
        else:
            descs.extend(preserve_descs)

    return _finalize(descs, gt_items, pred_items)


def _classify_vanilla(gt_items: list, pred_items: list) -> str:
    """No amendment — pure order comparison."""
    descs = _classify_generic_diff(gt_items, pred_items)
    return "; ".join(descs) if descs else "unknown error"


# ---------------------------------------------------------------------------
# Public dispatcher
# ---------------------------------------------------------------------------

_TYPE_DISPATCHERS: dict[str, Any] = {
    "add_new": _classify_add_new,
    "add_existing_same_size": _classify_add_existing_same_size,
    "add_existing_different_size": _classify_add_existing_different_size,
    "delete": _classify_delete,
    "modify_size": _classify_modify_size,
    "modify_ingredients": _classify_modify_ingredients,
    "substitute": _classify_substitute,
    "vanilla": lambda sample, gt, pred: _classify_vanilla(gt, pred),
}

def _fallback_modify(sample: dict, gt_items: list, pred_items: list) -> str:
    """Route modify operations based on changes keys when amendment_type is missing."""
    changes = (sample.get("edit_params") or {}).get("changes") or {}
    if "size" in changes and "modifications" not in changes:
        return _classify_modify_size(sample, gt_items, pred_items)
    return _classify_modify_ingredients(sample, gt_items, pred_items)


_OP_FALLBACKS: dict[str, Any] = {
    "add": _classify_add_new,
    "delete": _classify_delete,
    "modify": _fallback_modify,
    "substitute": _classify_substitute,
}


def classify_error(sample: dict, pred_items: list) -> str:
    """
    Classify a prediction error by comparing predicted items to expected.

    Dispatches on ``sample["metadata"]["amendment_type"]`` for precise
    per-type classification. Falls back to ``edit_params.operation`` if
    the metadata field is absent.

    Parameters
    ----------
    sample : dict
        A dataset record with keys: groundtruth, edit_params, original_order,
        metadata, dimensions, difficulty.
    pred_items : list[dict]
        The predicted order items (each with name, size, category, modifications).

    Returns
    -------
    str
        Human-readable error description, semicolon-separated if multiple issues.
    """
    gt_items = sample.get("groundtruth", {}).get("order", {}).get("items", [])
    edit_params = sample.get("edit_params")

    if not isinstance(pred_items, list):
        return "format_error: prediction items is not a list"
    if not gt_items:
        return "format_error: no groundtruth items"

    if edit_params is None:
        return _classify_vanilla(gt_items, pred_items)

    amendment_type = (sample.get("metadata") or {}).get("amendment_type", "")

    fn = _TYPE_DISPATCHERS.get(amendment_type)
    if fn is not None:
        return fn(sample, gt_items, pred_items)

    op = (edit_params.get("operation") or "").lower()
    fn = _OP_FALLBACKS.get(op)
    if fn is not None:
        return fn(sample, gt_items, pred_items)

    descs = _classify_generic_diff(gt_items, pred_items)
    return "; ".join(descs) if descs else "unknown error"


def format_edit_action(sample: dict) -> str:
    """Compact human-readable summary of the edit_params action."""
    edit = sample.get("edit_params")
    if not edit:
        return "none (vanilla)"
    op = edit.get("operation", "?")
    if op == "add":
        item = edit.get("item", {})
        return f"add {_compact_item(item)}"
    if op == "delete":
        target = edit.get("target", {})
        return f"delete {target.get('name', '?')}"
    if op == "modify":
        target = edit.get("target", {})
        changes = edit.get("changes", {})
        parts = []
        if "size" in changes:
            parts.append(f'size->"{changes["size"]}"')
        if "modifications" in changes:
            parts.append(f'mods={changes["modifications"]}')
        return f"modify {target.get('name', '?')}: {', '.join(parts)}"
    if op == "substitute":
        target = edit.get("target", {})
        new = edit.get("new_item", {})
        return f"substitute {target.get('name', '?')} -> {_compact_item(new)}"
    return f"{op} (unknown)"

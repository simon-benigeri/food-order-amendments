#!/usr/bin/env python3
"""
Enumerate Difficulty Profiles from Template CSVs.

Scans all template CSVs to discover every possible difficulty profile the
template system can produce.  A "difficulty profile" is a unique combination
of amendment_type + the dimensions that actually drive inference difficulty
(the "difficulty drivers"), ignoring structural dimensions that don't
meaningfully affect model performance.

Difficulty drivers (from hardness analysis):
  - target_item       : explicit | implicit__that | implicit__indirect |
                         implicit__not_mentioned | implicit
                         (anchor identification — deictic, ellipsis, paraphrase)
  - new_item_size     : explicit | implicit | implicit__up | implicit__down | N/A
                         (anchor property inheritance — size; directional size inference)
  - target_field_value: explicit | implicit__up | implicit__down | implicit | N/A
                         (directional size inference)

Non-driver dimensions (structural variation, don't control difficulty):
  - amendment_offer_breakdown, amendment_type_value, is_compound,
    delete, add, size_pattern, target_field, new_item, etc.
  These vary naturally across the template pool for a given profile.

Target weighting:
  When --combos-csv (Layer 3 inference_combos.csv) is provided, observed
  accuracy is used as the primary signal for assigning generation weights:
    - acc < 80%  → Hard    → weight 6
    - acc 80-95% → Moderate → weight 3
    - acc >= 95% → Control  → weight 1
  Falls back to driver count when no combo match exists.

Outputs:
  1. Console summary table: all profiles with template counts and proposed
     target counts, sorted by estimated difficulty.
  2. hard_inference_targets.json: machine-readable config for the constrained
     sampler (4C), mapping each profile to a target count, the template
     filter, and any generation_choices overrides needed.

Cross-referencing (optional):
  --hardness-csv: hardness_by_bucket.csv from 4B (bucket-level cross-ref)
  --combos-csv:   inference_combos.csv from Layer 3 (observed accuracy, used
                  for target weighting)

Usage:
    cd data_generation
    python enumerate_difficulty_profiles.py [OPTIONS]

    --templates-dir PATH   Templates CSV directory (default: templates_csv/)
    --hardness-csv  PATH   Optional hardness_by_bucket.csv for cross-ref
    --combos-csv    PATH   Layer 3 inference_combos.csv (default: auto-detected)
    --output        PATH   Output JSON config (default: hard_inference_targets.json)
    --total-target  INT    Approximate total dataset size (default: 500)
    --dry-run              Print summary only, don't write JSON
"""

import csv
import json
import sys
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Any, Optional

sys.path.insert(0, str(Path(__file__).parent))
from amendment_system.dimension_utils import (
    INFERENCE_LABELS, AMENDMENT_TYPE_INFERENCES, DEPTH_MAPS,
    STRUCTURAL_INFERENCE_LABELS,
)


# ============================================================================
# Difficulty driver definitions
# ============================================================================

DRIVER_DIMS = ["target_item", "new_item_size", "target_field_value"]

# Values that indicate an implicit inference is required (difficulty > 0)
# Derived from DEPTH_MAPS: any value with depth >= 2 is implicit
IMPLICIT_VALUES = {
    dim: {v for v, d in DEPTH_MAPS[dim].items() if d >= 2}
    for dim in DRIVER_DIMS
}

# amendment_type values that are themselves implicit drivers
AMENDMENT_TYPE_DRIVERS = set(AMENDMENT_TYPE_INFERENCES.keys())

# new_item_size values that can produce BOTH explicit and implicit at runtime
RUNTIME_EXPANDABLE = {"depends", "flexible"}


# ============================================================================
# Profile extraction
# ============================================================================

def extract_profiles(
    templates_dir: Path,
    include_constrained: bool = False,
) -> Dict[tuple, Dict[str, Any]]:
    """
    Scan all template CSVs and enumerate every difficulty profile.

    Returns dict keyed by (amendment_type, target_item, new_item_size,
    target_field_value) with value containing template indices, metadata,
    and per-template flags (recency_heuristic, index_map).

    Args:
        templates_dir: Path to template CSVs.
        include_constrained: If False (default), skip templates with
            is_constrained=1 (brain-teaser-style modify_size where only
            one item can satisfy the directional size change).  These
            were already excluded at eval time in examples_to_ignore_v2
            (reason: ambiguous_target).  Pass True to re-enable them.
    """
    profiles: Dict[tuple, Dict[str, Any]] = defaultdict(lambda: {
        "templates": [],
        "amendment_type": "",
    })

    csv_files = sorted(templates_dir.glob("*_breakdown3_export.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No template CSVs found in {templates_dir}")

    n_constrained_skipped = 0

    for csv_file in csv_files:
        amendment_type = csv_file.stem.replace("_breakdown3_export", "")

        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("unique", "1") == "0":
                    continue
                if not include_constrained and row.get("is_constrained") == "1":
                    n_constrained_skipped += 1
                    continue

                ti = row.get("target_item", "N/A") or "N/A"
                nis = row.get("new_item_size", "N/A") or "N/A"
                tfv = row.get("target_field_value", "N/A") or "N/A"
                tpl_idx = row.get("index", "?")
                tpl_str = row.get("template", "")
                index_map = row.get("index_map", tpl_idx) or tpl_idx
                recency = row.get("recency_heuristic", "") in ("1", "TRUE", "True", "true")

                nis_variants = _expand_runtime_dim(nis)

                for nis_val in nis_variants:
                    key = (amendment_type, ti, nis_val, tfv)
                    profiles[key]["amendment_type"] = amendment_type
                    profiles[key]["templates"].append({
                        "index": tpl_idx,
                        "index_map": index_map,
                        "template": tpl_str,
                        "original_nis": nis,
                        "recency_heuristic": recency,
                    })

    return dict(profiles)


def _expand_runtime_dim(nis_value: str) -> List[str]:
    """Expand new_item_size values that can produce both explicit/implicit."""
    if nis_value in RUNTIME_EXPANDABLE:
        return ["explicit", "implicit"]
    return [nis_value]


# ============================================================================
# Difficulty scoring and target assignment
# ============================================================================

def count_implicit_drivers(key: tuple) -> int:
    """Count how many difficulty drivers are implicit for a profile key.

    Drivers: target_item, new_item_size, target_field_value.
    amendment_type is no longer a driver (duplicate instance reasoning has
    been decomposed into anchor identification + property inheritance).
    """
    at, ti, nis, tfv = key
    count = 0
    if at in AMENDMENT_TYPE_DRIVERS:
        count += 1
    if ti in IMPLICIT_VALUES["target_item"]:
        count += 1
    if nis in IMPLICIT_VALUES["new_item_size"]:
        count += 1
    if tfv in IMPLICIT_VALUES["target_field_value"]:
        count += 1
    return count


def get_inference_types(key: tuple) -> List[str]:
    """Derive human-readable inference types from a profile key (driver dims only)."""
    amendment_type, ti, nis, tfv = key
    inferences = []

    if amendment_type in AMENDMENT_TYPE_INFERENCES:
        inferences.append(AMENDMENT_TYPE_INFERENCES[amendment_type])

    for dim, val in [("target_item", ti), ("new_item_size", nis),
                     ("target_field_value", tfv)]:
        label = INFERENCE_LABELS.get(dim, {}).get(val)
        if label:
            inferences.append(label)

    return inferences if inferences else ["None (all explicit)"]


def get_generation_choices(key: tuple) -> Dict[str, Any]:
    """
    Derive generation_choices overrides needed to produce this profile.

    Only includes overrides for runtime dimensions; template-level dimensions
    are handled by template_filter.
    """
    _, ti, nis, tfv = key
    choices = {}

    if nis == "implicit":
        choices["same_size"] = True
        choices["include_new_size"] = False
    elif nis == "explicit":
        choices["include_new_size"] = True

    return choices


def get_constraints(key: tuple, profile_info: Dict[str, Any]) -> Dict[str, Any]:
    """
    Derive additional generation constraints from profile key and template data.

    recency_heuristic is read from the CSV (manually specified per template),
    never inferred from dimensions.  At the profile level we note whether
    the profile contains recency templates so the sampler knows to check.
    """
    _, ti, nis, tfv = key
    constraints = {}

    recency_templates = [t for t in profile_info["templates"]
                         if t.get("recency_heuristic")]
    if recency_templates:
        n_total = len(set(t["index"] for t in profile_info["templates"]))
        n_recency = len(set(t["index"] for t in recency_templates))
        constraints["recency_heuristic"] = True
        constraints["n_recency_templates"] = n_recency
        constraints["n_total_templates"] = n_total

    if ti == "implicit__not_mentioned":
        constraints["use_item_similarity_map"] = True

    return constraints


def _weight_from_accuracy(acc: float) -> int:
    """Map observed accuracy to a weight (lower acc = higher weight)."""
    if acc < 80:
        return 6  # Hard
    if acc < 95:
        return 3  # Moderate
    return 1      # Control


def assign_targets(
    profiles: Dict[tuple, Dict[str, Any]],
    total_target: int,
    combo_data: Optional[Dict[str, Dict[str, Any]]] = None,
    flat_allocation: Optional[Dict[str, int]] = None,
) -> Dict[tuple, int]:
    """
    Assign target example counts to each profile based on difficulty.

    If *flat_allocation* is provided, every profile in a band gets the
    same fixed count (e.g. ``{"Hard": 25, "Moderate": 25, "Control": 10}``).
    The *total_target* parameter is ignored in this mode.

    Otherwise, falls back to proportional weighting:

    When combo_data is available (Layer 3 inference_combos.csv), uses
    observed accuracy as the primary weighting signal.  Falls back to
    driver count when no combo match exists.

    Weight mapping (observed accuracy):
      - acc < 80% → Hard   → weight 6
      - acc 80-95% → Moderate → weight 3
      - acc >= 95% → Control  → weight 1

    Fallback (driver count):
      - n_implicit >= 2 → weight 6
      - n_implicit == 1 → weight 3
      - n_implicit == 0 → weight 1

    Targets are normalised to total_target, with a floor of 2 and a cap
    of 8 per unique template.
    """
    difficulty_bands = {0: "Control", 1: "Moderate", 2: "Hard", 3: "Very Hard"}

    if flat_allocation:
        targets = {}
        for key in profiles:
            n_impl = count_implicit_drivers(key)
            band = difficulty_bands.get(n_impl, "Hard")
            targets[key] = flat_allocation.get(band, flat_allocation.get("Hard", 10))
        return targets

    weights = {}
    for key, info in profiles.items():
        combo_key = _profile_combo_key(key) if combo_data else None
        observed = combo_data.get(combo_key) if combo_data and combo_key else None

        if observed and observed["n"] >= 3:
            weights[key] = _weight_from_accuracy(observed["acc_all"])
        else:
            n_impl = count_implicit_drivers(key)
            if n_impl >= 2:
                weights[key] = 6
            elif n_impl == 1:
                weights[key] = 3
            else:
                weights[key] = 1

    total_weight = sum(weights.values())
    targets = {}

    for key, w in weights.items():
        raw = int(round(total_target * w / total_weight))
        n_templates = len(set(t["index"] for t in profiles[key]["templates"]))
        cap = max(n_templates * 8, 4)
        targets[key] = max(2, min(raw, cap))

    return targets


# ============================================================================
# Cross-reference with observed hardness data
# ============================================================================

BASE_INFERENCES = STRUCTURAL_INFERENCE_LABELS  # imported from dimension_utils


def load_hardness_data(csv_path: Path) -> Dict[tuple, Dict[str, str]]:
    """Load hardness_by_bucket.csv keyed by (amendment_type, ti, nis, tfv)."""
    buckets = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (
                row.get("amendment_type", ""),
                row.get("dim_target_item", "N/A") or "N/A",
                row.get("dim_new_item_size", "N/A") or "N/A",
                row.get("dim_target_field_value", "N/A") or "N/A",
            )
            buckets[key] = row
    return buckets


def load_combo_data(csv_path: Path) -> Dict[str, Dict[str, Any]]:
    """Load inference_combos.csv from Layer 3, keyed by combo label."""
    combos = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row.get("combo", "").strip()
            if label:
                combos[label] = {
                    "acc_all": float(row.get("acc_all", 0)),
                    "acc_flag": float(row.get("acc_flag", 0)),
                    "pak_all": float(row.get("pak_all", 0)),
                    "ppk_all": float(row.get("ppk_all", 0)),
                    "n": int(row.get("n", 0)),
                    "n_templates": int(row.get("n_templates", 0)),
                    "n_recency": int(row.get("n_recency", 0)),
                }
    return combos


def _profile_combo_key(key: tuple) -> str:
    """Derive the Layer 3 combo key for a profile by stripping base inferences."""
    inferences = get_inference_types(key)
    distinguishing = [i for i in inferences if i not in BASE_INFERENCES]
    if not distinguishing:
        if any(i in BASE_INFERENCES for i in inferences):
            return "Base only"
        return "None (all explicit)"
    return " + ".join(distinguishing)


# ============================================================================
# Output formatting
# ============================================================================

def profile_label(key: tuple) -> str:
    """Human-readable label for a profile."""
    at, ti, nis, tfv = key
    parts = []
    if ti not in ("N/A", "explicit", ""):
        parts.append(f"target_item={ti}")
    elif ti == "explicit":
        parts.append("target_item=explicit")
    if nis not in ("N/A", ""):
        parts.append(f"new_item_size={nis}")
    if tfv not in ("N/A", ""):
        parts.append(f"target_field_value={tfv}")
    suffix = " + ".join(parts) if parts else "(all explicit/N/A)"
    return f"{at} / {suffix}"


def print_summary(
    profiles: Dict[tuple, Dict[str, Any]],
    targets: Dict[tuple, int],
    hardness: Optional[Dict[tuple, Dict[str, str]]] = None,
    combo_data: Optional[Dict[str, Dict[str, Any]]] = None,
):
    """Print a readable summary table to console."""

    sorted_keys = sorted(
        profiles.keys(),
        key=lambda k: (-count_implicit_drivers(k), k[0], k[1]),
    )

    difficulty_bands = {0: "Control", 1: "Moderate", 2: "Hard", 3: "Very Hard"}

    print(f"\n{'='*120}")
    print(f"DIFFICULTY PROFILES — {len(profiles)} profiles, "
          f"{sum(targets.values())} total target examples")
    print(f"{'='*120}\n")

    current_band = None
    for key in sorted_keys:
        info = profiles[key]
        n_impl = count_implicit_drivers(key)
        band = difficulty_bands.get(n_impl, f"{n_impl} drivers")

        if band != current_band:
            current_band = band
            print(f"\n--- {band} ({n_impl} implicit driver{'s' if n_impl != 1 else ''}) ---\n")

        n_unique_tpl = len(set(t["index"] for t in info["templates"]))
        target = targets[key]
        inferences = get_inference_types(key)
        label = profile_label(key)

        observed_parts = []
        if hardness and key in hardness:
            h = hardness[key]
            observed_parts.append(
                f"v2 bucket: {h.get('avg_accuracy_all', '?')} all, "
                f"{h.get('avg_accuracy_flagship', '?')} flagship (n={h.get('n_examples', '?')})"
            )

        combo_key = _profile_combo_key(key)
        if combo_data and combo_key in combo_data:
            c = combo_data[combo_key]
            observed_parts.append(
                f"L3 combo: {c['acc_all']:.1f}% all, {c['acc_flag']:.1f}% flag "
                f"(n={c['n']}, tpl={c['n_templates']})"
            )

        observed = ""
        if observed_parts:
            observed = " | " + " | ".join(observed_parts)

        print(f"  {label}")
        print(f"    Templates: {n_unique_tpl} unique | Target: {target} examples{observed}")
        print(f"    Inferences: {' + '.join(inferences)}  [combo key: {combo_key}]")

        gen_choices = get_generation_choices(key)
        constraints = get_constraints(key, info)
        extras = []
        if gen_choices:
            extras.append(f"generation_choices: {gen_choices}")
        if constraints:
            extras.append(f"constraints: {constraints}")
        if extras:
            print(f"    {' | '.join(extras)}")
        print()

    print(f"{'='*120}")
    print(f"Total profiles: {len(profiles)}")
    print(f"Total target examples: {sum(targets.values())}")

    band_totals = defaultdict(lambda: {"profiles": 0, "examples": 0})
    for key in profiles:
        n_impl = count_implicit_drivers(key)
        band = difficulty_bands.get(n_impl, f"{n_impl}")
        band_totals[band]["profiles"] += 1
        band_totals[band]["examples"] += targets[key]

    print(f"\nBy difficulty band:")
    for band in ["Very Hard", "Hard", "Moderate", "Control"]:
        if band in band_totals:
            bt = band_totals[band]
            print(f"  {band:12s}: {bt['profiles']:3d} profiles, {bt['examples']:4d} examples")
    print()


def build_config(
    profiles: Dict[tuple, Dict[str, Any]],
    targets: Dict[tuple, int],
    combo_data: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Build the JSON config for the constrained sampler."""

    sorted_keys = sorted(
        profiles.keys(),
        key=lambda k: (-count_implicit_drivers(k), k[0], k[1]),
    )

    band_prefixes = {"Hard": "H", "Very Hard": "VH", "Moderate": "M", "Control": "C"}
    band_counters = defaultdict(int)

    config = []
    for key in sorted_keys:
        at, ti, nis, tfv = key
        info = profiles[key]
        n_impl = count_implicit_drivers(key)

        template_filter = {"amendment_type": at}
        if ti not in ("N/A", ""):
            template_filter["target_item"] = ti
        if nis not in ("N/A", ""):
            template_filter["new_item_size"] = nis
        if tfv not in ("N/A", ""):
            template_filter["target_field_value"] = tfv

        combo_key = _profile_combo_key(key)
        observed = combo_data.get(combo_key) if combo_data else None

        difficulty_bands = {0: "Control", 1: "Moderate", 2: "Hard", 3: "Very Hard"}
        band = difficulty_bands.get(n_impl, f"{n_impl} drivers")

        prefix = band_prefixes.get(band, "X")
        band_counters[band] += 1
        profile_id = f"{prefix}{band_counters[band]}"

        seen_indices = set()
        template_list = []
        for t in info["templates"]:
            if t["index"] in seen_indices:
                continue
            seen_indices.add(t["index"])
            tpl_entry = {
                "index": t["index"],
                "template": t["template"],
            }
            if t.get("index_map") and t["index_map"] != t["index"]:
                tpl_entry["index_map"] = t["index_map"]
            if t.get("recency_heuristic"):
                tpl_entry["recency_heuristic"] = True
            template_list.append(tpl_entry)

        entry = {
            "profile": profile_label(key),
            "profile_id": profile_id,
            "difficulty_band": band,
            "combo_key": combo_key,
            "n_implicit_drivers": n_impl,
            "target_count": targets[key],
            "n_unique_templates": len(template_list),
            "template_filter": template_filter,
            "inferences": get_inference_types(key),
        }

        if observed and observed["n"] >= 3:
            entry["observed_acc_all"] = round(observed["acc_all"], 2)
            entry["observed_acc_flag"] = round(observed["acc_flag"], 2)
            entry["observed_n"] = observed["n"]

        gen_choices = get_generation_choices(key)
        if gen_choices:
            entry["generation_choices"] = gen_choices

        constraints = get_constraints(key, info)
        if constraints:
            entry["constraints"] = constraints

        entry["templates"] = template_list

        config.append(entry)

    return config


# ============================================================================
# Main
# ============================================================================

def main():
    script_dir = Path(__file__).parent
    default_templates = script_dir.parent / "templates"
    default_hardness = (script_dir.parent / "results" / "broad" / "analysis" /
                        "layer2" / "hardness_by_bucket.csv")
    default_combos = (script_dir.parent / "results" / "broad" / "analysis" /
                      "layer3" / "inference_combos.csv")
    default_output = script_dir / "hard_inference_targets.json"

    parser = argparse.ArgumentParser(
        description="Enumerate difficulty profiles from template CSVs and "
                    "produce generation targets for the hard-inference dataset."
    )
    parser.add_argument("--templates-dir", default=str(default_templates),
                        help="Templates CSV directory")
    parser.add_argument("--hardness-csv", default=str(default_hardness),
                        help="hardness_by_bucket.csv for cross-reference")
    parser.add_argument("--combos-csv", default=str(default_combos),
                        help="Layer 3 inference_combos.csv (observed accuracy)")
    parser.add_argument("--output", "-o", default=str(default_output),
                        help="Output JSON config path")
    parser.add_argument("--total-target", type=int, default=500,
                        help="Approximate total dataset size (default: 500)")
    parser.add_argument("--include-constrained", action="store_true",
                        help="Include is_constrained=1 templates (brain-teaser "
                             "modify_size). Off by default.")
    parser.add_argument("--flat", nargs='+', type=str, default=None, metavar="BAND=N",
                        help="Flat per-profile allocation by band. "
                             "E.g. --flat Hard=25 Moderate=25 Control=10. "
                             "Overrides --total-target.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print summary only, don't write JSON")
    args = parser.parse_args()

    flat_allocation = None
    if args.flat:
        flat_allocation = {}
        for spec in args.flat:
            band, count = spec.split("=")
            flat_allocation[band] = int(count)
        print(f"Flat allocation: {flat_allocation}")

    templates_dir = Path(args.templates_dir)
    print(f"Scanning templates in: {templates_dir}")
    if not args.include_constrained:
        print("  (skipping is_constrained=1 templates; use --include-constrained to re-enable)")
    profiles = extract_profiles(templates_dir, include_constrained=args.include_constrained)
    print(f"Found {len(profiles)} difficulty profiles")

    combo_data = None
    combos_path = Path(args.combos_csv)
    if combos_path.exists():
        combo_data = load_combo_data(combos_path)
        print(f"Loaded {len(combo_data)} inference combos from {combos_path.name}")

    targets = assign_targets(profiles, args.total_target, combo_data,
                             flat_allocation=flat_allocation)

    hardness = None
    hardness_path = Path(args.hardness_csv)
    if hardness_path.exists():
        hardness = load_hardness_data(hardness_path)
        print(f"Loaded {len(hardness)} observed buckets from {hardness_path.name}")

    print_summary(profiles, targets, hardness, combo_data)

    if not args.dry_run:
        config = build_config(profiles, targets, combo_data)
        output_path = Path(args.output)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        print(f"Wrote {len(config)} profiles to {output_path}")


if __name__ == "__main__":
    main()

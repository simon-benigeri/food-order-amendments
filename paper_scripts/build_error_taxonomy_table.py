#!/usr/bin/env python3
"""
Aggregate error categories from E1 Standard (targeted dataset, flagship models).

Produces:
  - tables_paper/e1_error_taxonomy.tex  (appendix table: full taxonomy)
  - stdout: key counts and illustrative examples for body prose

Source: images/e1_standard/layer2/error_details_k5_summary_summary.csv
"""
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "images" / "e1_standard" / "layer2" / "error_details_k5_summary_summary.csv"
OUTPUT = ROOT / "tables_paper" / "e1_error_taxonomy.tex"

FLAGSHIP_MODELS = {
    "gemini-2.5-pro",
    "gpt-5",
    "gpt-4o",
    "claude-opus-4-6",
    "claude-sonnet-4-5",
    "hermes-3-llama-3.1-405b",
    "deepseek-v3.2",
}

CATEGORY_NORMALIZE = {
    "wrong size on replacement": "Wrong/missing size on replacement",
    "wrong_size": "Wrong/missing size on new item",
    "wrong size": "Wrong/missing size on new item",
    "wrong size on added item": "Wrong/missing size on new item",
    "both old and new present": "Both old and new present",
    "added item missing": "Added item missing",
    "extra_mod": "Extra modification",
    "extra modification": "Extra modification",
    "missing_mod": "Missing modification",
    "missing": "Missing modification",
    "original item size changed": "Original item size changed",
    "original item lost": "Original item lost",
    "target not deleted": "Target not deleted",
    "target item missing": "Target item missing",
    "only replacement in order": "Only replacement in order",
    "replacement missing": "Replacement missing",
    "old item kept, replacement missing": "Old item kept, replacement missing",
    "mods_wrong_item": "Modification on wrong item",
}

INFERENCE_LINK = {
    "Wrong/missing size on replacement": "inheritance (size) + substitution",
    "Wrong/missing size on new item": "inheritance (size) + addition",
    "Both old and new present": "implicit amendment type + substitution",
    "Added item missing": "indirect/deictic reference (target) + addition",
    "Target not deleted": "indirect reference (target) + deletion",
    "Target item missing": "indirect reference (target) + modification",
    "Extra modification": "scope misinterpretation",
    "Original item size changed": "scope misinterpretation",
    "Original item lost": "scope misinterpretation",
    "Only replacement in order": "scope misinterpretation",
    "Missing modification": "indirect reference (target) + modification",
    "Replacement missing": "implicit amendment type + substitution",
    "Old item kept, replacement missing": "implicit amendment type + substitution",
    "Modification on wrong item": "indirect reference (target) + modification",
}


def extract_category(dominant_error: str) -> str:
    """Extract the category prefix from dominant_error string."""
    cat = dominant_error.split(":")[0].strip()
    return CATEGORY_NORMALIZE.get(cat.lower(), cat)


def load_data():
    rows = []
    with open(CSV_PATH) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    assert len(rows) == 720, f"Expected 720 rows, got {len(rows)}"
    return rows


def main():
    rows = load_data()

    # Filter to examples where at least one flagship failed
    flagship_failed = [r for r in rows if int(r["n_flagship_failed"]) > 0]
    n_flagship_failed = len(flagship_failed)

    print(f"Total examples: {len(rows)}")
    print(f"Examples where ≥1 flagship failed: {n_flagship_failed}")
    print()

    # Count error categories
    cat_counts = Counter()
    cat_examples = defaultdict(list)
    # Cross-tab: implicit component → error category
    component_to_errors = defaultdict(Counter)

    for r in flagship_failed:
        cat = extract_category(r["dominant_error"])
        cat_counts[cat] += 1
        cat_examples[cat].append(r)

        # Track which components were implicit
        for dim_col, comp_name in [
            ("dim_new_item_size", "new_item_size"),
            ("dim_target_item", "target_item"),
            ("dim_amendment_type", "operation_type"),
            ("dim_target_field_value", "target_field_value"),
            ("dim_target_field", "target_field"),
        ]:
            val = r.get(dim_col, "")
            if val and val.startswith("implicit"):
                component_to_errors[comp_name][cat] += 1

    # Sort by frequency
    sorted_cats = cat_counts.most_common()

    print("=" * 70)
    print("ERROR CATEGORY COUNTS (flagship-failed examples)")
    print("=" * 70)
    for cat, count in sorted_cats:
        pct = 100.0 * count / n_flagship_failed
        link = INFERENCE_LINK.get(cat, "—")
        print(f"  {cat:40s}  {count:4d}  ({pct:5.1f}%)  → {link}")
    print(f"  {'TOTAL':40s}  {n_flagship_failed:4d}")
    print()

    # Cross-tab: implicit component → top errors
    print("=" * 70)
    print("IMPLICIT COMPONENT → ERROR CATEGORY MAPPING")
    print("=" * 70)
    for comp in ["new_item_size", "target_item", "operation_type",
                 "target_field_value", "target_field"]:
        errs = component_to_errors[comp]
        if not errs:
            continue
        total = sum(errs.values())
        print(f"\n  {comp} (implicit in {total} flagship-failed examples):")
        for cat, cnt in errs.most_common(5):
            pct = 100.0 * cnt / total
            print(f"    {cat:40s}  {cnt:4d}  ({pct:5.1f}%)")

    # Illustrative examples (hardest, diverse categories)
    print()
    print("=" * 70)
    print("ILLUSTRATIVE EXAMPLES (for body prose)")
    print("=" * 70)
    shown_cats = set()
    for r in sorted(flagship_failed, key=lambda x: float(x["avg_accuracy_flagship"].rstrip("%"))):
        cat = extract_category(r["dominant_error"])
        if cat in shown_cats:
            continue
        if cat in ("Wrong size on replacement", "Both old and new present",
                   "Added item missing", "Wrong size", "Target not deleted"):
            shown_cats.add(cat)
            acc = r["avg_accuracy_flagship"]
            print(f"\n  [{cat}] (flagship acc: {acc})")
            print(f"    Original: {r['utterance_original']}")
            print(f"    Amendment: {r['utterance_amendment']}")
            print(f"    Expected: {r['expected_order']}")
            print(f"    Error: {r['dominant_error']}")
            # Show implicit dims
            implicits = []
            for dim_col in ["dim_new_item_size", "dim_target_item",
                            "dim_amendment_type", "dim_target_field_value"]:
                val = r.get(dim_col, "")
                if val and val.startswith("implicit"):
                    implicits.append(f"{dim_col}={val}")
            if implicits:
                print(f"    Implicit: {', '.join(implicits)}")
        if len(shown_cats) >= 5:
            break

    # Generate LaTeX appendix table
    print()
    print("=" * 70)
    print(f"Writing LaTeX table to: {OUTPUT}")
    print("=" * 70)

    lines = []
    lines.append("% Auto-generated by scripts/build_error_taxonomy_table.py")
    lines.append("\\begin{table}[t]")
    lines.append("\\small")
    lines.append("\\centering")
    lines.append("\\setlength{\\tabcolsep}{4pt}")
    lines.append("\\begin{tabular}{@{}l r r l@{}}")
    lines.append("\\toprule")
    lines.append("\\textbf{Error category} & \\textbf{$n$} & \\textbf{\\%}"
                 " & \\textbf{Inference link} \\\\")
    lines.append("\\midrule")

    for cat, count in sorted_cats:
        pct = 100.0 * count / n_flagship_failed
        link = INFERENCE_LINK.get(cat, "---")
        cat_esc = cat.replace("_", "\\_")
        link_esc = link.replace("_", "\\_")
        lines.append(f"{cat_esc} & {count} & {pct:.1f} & {link_esc} \\\\")

    lines.append("\\midrule")
    lines.append(f"\\textit{{Total}} & {n_flagship_failed} & 100.0 & \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\caption{Error taxonomy for flagship-failed examples under"
                 " Standard on the targeted dataset (720 examples,"
                 " $k{=}5$ runs, 7 flagship models). Categories are determined"
                 " by the dominant error across all models that failed each"
                 " example. Inference link shows the inference type and"
                 " amendment type that produce the error.}")
    lines.append("\\label{tab:error-taxonomy}")
    lines.append("\\end{table}")

    tex = "\n".join(lines) + "\n"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(tex)
    print("Done.")


if __name__ == "__main__":
    main()

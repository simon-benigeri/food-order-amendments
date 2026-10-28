#!/usr/bin/env python3
"""Generate the component-value distribution table (counts only, all datasets).

Shows how component values are distributed across all five datasets,
without accuracy columns. Complements the accuracy table which only
covers Broad and Targeted.

Dataset → file mappings:
  Broad           : datasets/amendment_dataset/dataset_simple_constrained_v3.jsonl
  Targeted        : datasets/amendment_dataset/hard_inference_dataset.jsonl
  Shuffled        : datasets/amendment_dataset/hard_inference_dataset_shuffled.jsonl
  Clarification   : datasets/amendment_dataset/e6_clarification_subset.jsonl
  Underspecified  : datasets/amendment_dataset/e6_recency_ambiguous.jsonl

Blacklist mappings:
  Broad           : datasets/amendment_dataset/examples_to_ignore_v2.csv
                    (151 excluded → 711 effective)
  Targeted        : datasets/amendment_dataset/hard_inference_blacklist_recency_only.csv
                    (50 recency-only deictic additions excluded → 720 effective)
  Shuffled        : datasets/amendment_dataset/hard_inference_blacklist_e4_shuffled.csv
                    (31 blacklisted + 11 ambiguous subs excluded → 278 effective)
  Clarification   : metadata field "blacklisted" in e6_metadata/metadata
                    (6 blacklisted → 324 effective)
  Underspecified  : no exclusions (all 50 are genuinely ambiguous)

Dimension value mappings (raw → display):
  amendment_offer:
    explicitly_mentioned  → explicit
    requires_inference    → implicit  (grouped)
    not_mentioned         → implicit  (grouped)
    N/A                   → N/A
  amendment_type:
    explicit              → explicit
    implicit              → implicit
    N/A                   → N/A
  target_item:
    explicit              → explicit
    implicit__indirect    → indirect ref
    implicit__that        → deictic
    implicit__not_mentioned → zero anaphora
    N/A                   → N/A
  target_field:
    explicit              → explicit
    implicit              → implicit
    N/A                   → N/A
  target_field_value:
    explicit              → explicit
    implicit__up          → dir. up
    implicit__down        → dir. down
    N/A                   → N/A
  new_item:
    explicit              → explicit
    N/A                   → N/A
  new_item_size:
    explicit              → explicit
    implicit              → inheritance
    implicit__up          → dir. up
    implicit__down        → dir. down
    N/A                   → N/A

Output: paper/emnlp2026/tables_paper/a3_component_counts.tex
"""

import csv
import json
from collections import Counter, OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = Path(__file__).resolve().parents[1] / "tables_paper" / "a3_component_counts.tex"

# --- Dataset paths ---
DATASETS = OrderedDict([
    ("Broad", ROOT / "datasets" / "amendment_dataset" / "dataset_simple_constrained_v3.jsonl"),
    ("Targeted", ROOT / "datasets" / "amendment_dataset" / "hard_inference_dataset.jsonl"),
    ("Shuffled", ROOT / "datasets" / "amendment_dataset" / "hard_inference_dataset_shuffled.jsonl"),
    ("Clarification", ROOT / "datasets" / "amendment_dataset" / "e6_clarification_subset.jsonl"),
    ("Underspecified", ROOT / "datasets" / "amendment_dataset" / "e6_recency_ambiguous.jsonl"),
])

# --- Blacklist paths ---
BLACKLISTS = {
    "Broad": ROOT / "datasets" / "amendment_dataset" / "examples_to_ignore_v2.csv",
    "Targeted": ROOT / "datasets" / "amendment_dataset" / "hard_inference_blacklist_recency_only.csv",
    "Shuffled": ROOT / "datasets" / "amendment_dataset" / "hard_inference_blacklist_e4_shuffled.csv",
}
METADATA_BLACKLISTED = {"Clarification"}

# --- Component display structure ---
# Each entry: (component_key, display_name, [(display_value, [raw_values_to_merge])])
COMPONENTS = [
    ("amendment_offer", "amendment\\_offer", [
        ("explicit", ["explicitly_mentioned"]),
        ("implicit", ["requires_inference", "not_mentioned"]),
        ("N/A", ["N/A"]),
    ]),
    ("amendment_type", "amendment\\_type", [
        ("explicit", ["explicit"]),
        ("implicit", ["implicit"]),
        ("N/A", ["N/A"]),
    ]),
    ("target_item", "target\\_item", [
        ("explicit", ["explicit"]),
        ("indirect ref", ["implicit__indirect"]),
        ("deictic", ["implicit__that"]),
        ("zero anaphora", ["implicit__not_mentioned"]),
        ("N/A", ["N/A"]),
    ]),
    ("target_field", "target\\_field", [
        ("explicit", ["explicit"]),
        ("implicit", ["implicit"]),
        ("N/A", ["N/A"]),
    ]),
    ("target_field_value", "target\\_field\\_value", [
        ("explicit", ["explicit"]),
        ("dir.\\ up", ["implicit__up"]),
        ("dir.\\ down", ["implicit__down"]),
        ("N/A", ["N/A"]),
    ]),
    ("new_item", "new\\_item", [
        ("explicit", ["explicit"]),
        ("N/A", ["N/A"]),
    ]),
    ("new_item_size", "new\\_item\\_size", [
        ("explicit", ["explicit"]),
        ("inheritance", ["implicit"]),
        ("dir.\\ up", ["implicit__up"]),
        ("dir.\\ down", ["implicit__down"]),
        ("N/A", ["N/A"]),
    ]),
]


def load_blacklist(path: Path) -> set:
    ids = set()
    with open(path) as f:
        for row in csv.DictReader(f):
            ids.add(row["example_id"])
    return ids


def count_components(path: Path, blacklist_ids: set = None, use_metadata_bl: bool = False):
    """Count dimension values from a dataset JSONL, applying exclusions."""
    # {component_key: {raw_value: count}}
    counts = {comp[0]: Counter() for comp in COMPONENTS}
    total = 0
    with open(path) as f:
        for line in f:
            ex = json.loads(line)
            sid = ex.get("sample_id", "")
            if blacklist_ids and sid in blacklist_ids:
                continue
            if use_metadata_bl:
                meta = ex.get("e6_metadata", ex.get("metadata", {}))
                if meta.get("blacklisted", False):
                    continue
            dims = ex.get("dimensions", {})
            for comp_key, _, _ in COMPONENTS:
                val = dims.get(comp_key, "N/A")
                counts[comp_key][val] += 1
            total += 1
    return counts, total


def generate_table():
    # Load blacklists
    blacklists = {name: load_blacklist(path) for name, path in BLACKLISTS.items()}

    # Count per dataset
    results = {}
    totals = {}
    for name, path in DATASETS.items():
        bl = blacklists.get(name)
        use_meta = name in METADATA_BLACKLISTED
        counts, total = count_components(path, bl, use_meta)
        results[name] = counts
        totals[name] = total

    ds_names = list(DATASETS.keys())

    # Build LaTeX
    lines = []
    lines.append("% Auto-generated by scripts/generate_component_distribution_table.py")
    lines.append("\\begin{table*}[!ht]")
    lines.append("\\small")
    lines.append("\\centering")
    lines.append("\\setlength{\\tabcolsep}{4pt}")

    col_spec = "@{}l l" + " r" * len(ds_names) + "@{}"
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append("\\toprule")

    # Header
    header_cells = ["\\textbf{Component}", "\\textbf{Value}"]
    for name in ds_names:
        header_cells.append(f"\\textbf{{{name}}}")
    lines.append(" & ".join(header_cells) + " \\\\")

    totals_cells = ["", ""]
    for name in ds_names:
        totals_cells.append(f"({totals[name]})")
    lines.append(" & ".join(totals_cells) + " \\\\")
    lines.append("\\midrule")

    # Data rows
    for i, (comp_key, comp_display, value_defs) in enumerate(COMPONENTS):
        if i > 0:
            lines.append("\\addlinespace")
        first_val = True
        for display_val, raw_vals in value_defs:
            comp_cell = f"\\texttt{{{comp_display}}}" if first_val else ""
            # Sum counts for merged raw values
            count_cells = []
            for name in ds_names:
                n = sum(results[name][comp_key].get(rv, 0) for rv in raw_vals)
                count_cells.append(str(n) if n > 0 else "---")
            cells = [comp_cell, display_val] + count_cells
            lines.append(" & ".join(cells) + " \\\\")
            first_val = False

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append(
        "\\caption{Component value distributions across all five datasets "
        "(post-exclusion counts). N/A = component does not apply to this operation type "
        "(e.g., \\texttt{new\\_item\\_size} is N/A for deletions). "
        "For \\texttt{new\\_item\\_size}, ``inheritance'' = anchor property inheritance; "
        "``dir.\\ up/down'' = directional size inference (up = larger, down = smaller). "
        "See Table~\\ref{tab:component-accuracy-gap} for per-value flagship accuracy.}"
    )
    lines.append("\\label{tab:component-counts-all}")
    lines.append("\\end{table*}")
    lines.append("")

    tex = "\n".join(lines)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(tex)
    print(f"Written to {OUTPUT}")
    print(f"\nTotals: {', '.join(f'{n}={totals[n]}' for n in ds_names)}")


if __name__ == "__main__":
    generate_table()

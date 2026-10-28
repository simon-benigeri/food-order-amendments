#!/usr/bin/env python3
"""Generate the operation-subtype distribution table (Table 7 replacement).

Reads each dataset JSONL and applies its respective blacklist to produce
post-exclusion counts per operation subtype across all five datasets.

Dataset → file mappings:
  Broad        : datasets/amendment_dataset/dataset_simple_constrained_v3.jsonl
  Targeted     : datasets/amendment_dataset/hard_inference_dataset.jsonl
  Shuffled     : datasets/amendment_dataset/hard_inference_dataset_shuffled.jsonl
  E6 Clarif.   : datasets/amendment_dataset/e6_clarification_subset.jsonl
  Underspec.   : datasets/amendment_dataset/e6_recency_ambiguous.jsonl

Blacklist mappings:
  Broad        : datasets/amendment_dataset/examples_to_ignore_v2.csv
                 (151 excluded → 711 effective)
  Targeted     : datasets/amendment_dataset/hard_inference_blacklist_recency_only.csv
                 (50 recency-only deictic additions excluded → 720 effective)
  Shuffled     : datasets/amendment_dataset/hard_inference_blacklist_e4_shuffled.csv
                 (31 blacklisted + 11 unusual subs excluded → 278 effective)
  E6 Clarif.   : metadata field "blacklisted" in e6_metadata/metadata
                 (6 blacklisted → 324 effective)
  Underspec.   : no exclusions (all 50 are genuinely ambiguous)

Operation subtype key (metadata.amendment_type in JSONL):
  add_existing_same_size       → Addition / exist. same size
  add_existing_different_size  → Addition / exist. diff. size
  add_new                      → Addition / new
  delete                       → Deletion / ---
  modify_size                  → Modification / size
  modify_ingredients           → Modification / ingredients
  substitute                   → Substitution / ---
  vanilla                      → Vanilla / (no amendment)

Output: paper/emnlp2026/tables_paper/a3_amendment_types.tex
"""

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = Path(__file__).resolve().parents[1] / "tables_paper" / "a3_amendment_types.tex"

# --- Dataset paths ---
DATASETS = {
    "Broad": ROOT / "datasets" / "amendment_dataset" / "dataset_simple_constrained_v3.jsonl",
    "Targeted": ROOT / "datasets" / "amendment_dataset" / "hard_inference_dataset.jsonl",
    "Shuffled": ROOT / "datasets" / "amendment_dataset" / "hard_inference_dataset_shuffled.jsonl",
    "Clarification": ROOT / "datasets" / "amendment_dataset" / "e6_clarification_subset.jsonl",
    "Underspecified": ROOT / "datasets" / "amendment_dataset" / "e6_recency_ambiguous.jsonl",
}

# --- Blacklist paths (CSV with 'example_id' column) ---
BLACKLISTS = {
    "Broad": ROOT / "datasets" / "amendment_dataset" / "examples_to_ignore_v2.csv",
    "Targeted": ROOT / "datasets" / "amendment_dataset" / "hard_inference_blacklist_recency_only.csv",
    "Shuffled": ROOT / "datasets" / "amendment_dataset" / "hard_inference_blacklist_e4_shuffled.csv",
}

# Clarification uses metadata.blacklisted field; Underspecified has no blacklist.
METADATA_BLACKLISTED = {"Clarification"}

# --- Operation subtype display order ---
# (operation, subtype, dataset_key)
# subtype="---" means the operation has no subtypes (single row)
OP_ORDER = [
    ("Addition", "exist.\\ same size", "add_existing_same_size"),
    ("Addition", "exist.\\ diff.\\ size", "add_existing_different_size"),
    ("Addition", "new", "add_new"),
    ("Deletion", "---", "delete"),
    ("Modification", "size", "modify_size"),
    ("Modification", "ingredients", "modify_ingredients"),
    ("Substitution", "---", "substitute"),
    ("Vanilla", "---", "vanilla"),
]

# Special formatting for specific operations
ITALIC_OPS = {"Vanilla"}  # rendered as \textit{Vanilla (no amend.)}


def load_blacklist(path: Path) -> set:
    """Load example IDs from a CSV blacklist file."""
    ids = set()
    with open(path) as f:
        for row in csv.DictReader(f):
            ids.add(row["example_id"])
    return ids


def count_subtypes(path: Path, blacklist_ids: set = None, use_metadata_bl: bool = False):
    """Count operation subtypes from a dataset JSONL, applying exclusions."""
    counts = Counter()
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
            meta = ex.get("metadata", {})
            atype = meta.get("amendment_type", "vanilla")
            counts[atype] += 1
            total += 1
    return counts, total


def generate_table():
    # Load blacklists
    blacklists = {name: load_blacklist(path) for name, path in BLACKLISTS.items()}

    # Count per dataset
    results = {}
    for name, path in DATASETS.items():
        bl = blacklists.get(name)
        use_meta = name in METADATA_BLACKLISTED
        counts, total = count_subtypes(path, bl, use_meta)
        results[name] = (counts, total)

    # Column order
    ds_names = list(DATASETS.keys())

    # Build LaTeX — single first column with indented subtypes
    lines = []
    lines.append("% Auto-generated by scripts/generate_amendment_type_table.py")
    lines.append("\\begin{table*}[ht]")
    lines.append("\\small")
    lines.append("\\centering")
    lines.append("\\setlength{\\tabcolsep}{4pt}")

    col_spec = "@{}l" + " r" * len(ds_names) + "@{}"
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append("\\toprule")

    # Two-row header: names on top, totals below
    header_cells = [""]
    for name in ds_names:
        header_cells.append(f"\\textbf{{{name}}}")
    lines.append(" & ".join(header_cells) + " \\\\")

    totals_cells = [""]
    for name in ds_names:
        totals_cells.append(f"({results[name][1]})")
    lines.append(" & ".join(totals_cells) + " \\\\")
    lines.append("\\midrule")

    # Data rows — group by operation, indent subtypes
    prev_op = None
    for op, subtype, key in OP_ORDER:
        if prev_op and prev_op != op:
            lines.append("\\addlinespace")

        # Operations with subtypes get a header row + indented subtype rows
        # Operations without subtypes (subtype == "---") get a single row
        if op != prev_op:
            # Check if this operation has subtypes
            subtypes_for_op = [s for (o, s, _) in OP_ORDER if o == op]
            has_subtypes = len(subtypes_for_op) > 1 or subtypes_for_op[0] != "---"

            if has_subtypes:
                # Bold operation header (no counts)
                lines.append(f"\\textbf{{{op}}} & " + " & ".join([""] * len(ds_names)) + " \\\\")
                prev_op = op

        if subtype == "---" and op == prev_op:
            # Already printed header, this shouldn't happen for multi-subtype ops
            # Single-subtype op: print on one line
            pass

        if subtype == "---":
            # Check if we already printed a header
            subtypes_for_op = [s for (o, s, _) in OP_ORDER if o == op]
            if len(subtypes_for_op) == 1:
                # Single operation, no subtypes
                if op in ITALIC_OPS:
                    label = f"\\textit{{{op} (no amendment)}}"
                else:
                    label = f"\\textbf{{{op}}}"
                cells = [label]
                for name in ds_names:
                    n = results[name][0].get(key, 0)
                    cells.append(str(n) if n > 0 else "---")
                lines.append(" & ".join(cells) + " \\\\")
        else:
            # Indented subtype row
            cells = [f"\\quad {subtype}"]
            for name in ds_names:
                n = results[name][0].get(key, 0)
                cells.append(str(n) if n > 0 else "---")
            lines.append(" & ".join(cells) + " \\\\")

        prev_op = op

    # Total row
    lines.append("\\midrule")
    total_cells = ["\\textbf{Total}"]
    for name in ds_names:
        total_cells.append(f"\\textbf{{{results[name][1]}}}")
    lines.append(" & ".join(total_cells) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append(
        "\\caption{Amendment type (operation) and subtype distribution across all five datasets "
        "(post-exclusion counts). "
        "Broad = baseline evaluation (23 models); "
        "Targeted = denser sampling of difficult profiles; "
        "Shuffled = randomised item order (same profiles, $\\approx$40\\% sample); "
        "Clarification = subset where models may ask for implicit information; "
        "Underspecified = genuinely ambiguous deictic examples.}"
    )
    lines.append("\\label{tab:amendment-types-combined}")
    lines.append("\\end{table*}")
    lines.append("")

    tex = "\n".join(lines)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(tex)
    print(f"Written to {OUTPUT}")
    print(f"\nTotals: {', '.join(f'{n}={results[n][1]}' for n in ds_names)}")


if __name__ == "__main__":
    generate_table()

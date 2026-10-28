#!/usr/bin/env python3
"""Generate a component accuracy gap table showing per-value flagship accuracy
and the delta (pp) relative to the explicit baseline for each component.

This table makes the driver/non-driver distinction immediately visible:
- Non-drivers (amendment_offer, amendment_type, target_field, new_item)
  show near-zero deltas
- Drivers (target_item values, new_item_size values, target_field_value)
  show significant negative deltas

Dataset → accuracy source mappings:
  Broad     : results/analysis/patched_v2/layer2_performance_analysis/hardness_profile.csv
              (23 models, 7 flagship; 711 effective examples post-blacklist)
  Targeted  : results/hard_inference/analysis/e1_standard/layer2/hardness_profile.csv
              (15 models, 7 flagship; 720 effective examples post-blacklist)

Blacklist mappings (applied before computing accuracy):
  Broad     : datasets/amendment_dataset/examples_to_ignore_v2.csv (151 excluded)
  Targeted  : datasets/amendment_dataset/hard_inference_blacklist_recency_only.csv (50 excluded)

Component value groupings:
  amendment_offer: "requires_inference" + "not_mentioned" -> "implicit"
                   "explicitly_mentioned" -> "explicit"
  amendment_type:  "implicit" -> "implicit", "explicit" -> "explicit"
  target_item:     "implicit__indirect" -> "indirect ref"
                   "implicit__that" -> "deictic"
                   "implicit__not_mentioned" -> "zero anaphora"
  target_field:    "implicit" -> "implicit", "explicit" -> "explicit"
  target_field_value: "implicit__up" -> "dir. up", "implicit__down" -> "dir. down"
  new_item:        "explicit" -> "explicit"
  new_item_size:   "implicit" -> "inheritance"
                   "implicit__up" -> "dir. up", "implicit__down" -> "dir. down"

Output: paper/emnlp2026/tables_paper/a3_component_accuracy_gap.tex
"""

import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = Path(__file__).resolve().parents[1] / "tables_paper" / "a3_component_accuracy_gap.tex"

# --- Accuracy data sources ---
ACCURACY_SOURCES = {
    "Broad": ROOT / "results" / "analysis" / "patched_v2" / "layer2_performance_analysis" / "hardness_profile.csv",
    "Targeted": ROOT / "results" / "hard_inference" / "analysis" / "e1_standard" / "layer2" / "hardness_profile.csv",
}

# --- Blacklists ---
BLACKLISTS = {
    "Broad": ROOT / "datasets" / "amendment_dataset" / "examples_to_ignore_v2.csv",
    "Targeted": ROOT / "datasets" / "amendment_dataset" / "hard_inference_blacklist_recency_only.csv",
}

# --- Component definitions ---
DIMS = [
    "dim_amendment_offer",
    "dim_amendment_type",
    "dim_target_item",
    "dim_target_field",
    "dim_target_field_value",
    "dim_new_item",
    "dim_new_item_size",
]

# How to group raw values into display values
# {dim: {display_value: [raw_values]}}
VALUE_GROUPS = {
    "dim_amendment_offer": {
        "explicit": ["explicitly_mentioned"],
        "implicit": ["requires_inference", "not_mentioned"],
    },
    "dim_amendment_type": {
        "explicit": ["explicit"],
        "implicit": ["implicit"],
    },
    "dim_target_item": {
        "explicit": ["explicit"],
        "indirect ref": ["implicit__indirect"],
        "deictic": ["implicit__that"],
        "zero anaphora": ["implicit__not_mentioned"],
    },
    "dim_target_field": {
        "explicit": ["explicit"],
        "implicit": ["implicit"],
    },
    "dim_target_field_value": {
        "explicit": ["explicit"],
        "dir.\\ up": ["implicit__up"],
        "dir.\\ down": ["implicit__down"],
    },
    "dim_new_item": {
        "explicit": ["explicit"],
    },
    "dim_new_item_size": {
        "explicit": ["explicit"],
        "inheritance": ["implicit"],
        "dir.\\ up": ["implicit__up"],
        "dir.\\ down": ["implicit__down"],
    },
}

# Display order per component (N/A excluded)
VALUE_ORDER = {
    "dim_amendment_offer": ["explicit", "implicit"],
    "dim_amendment_type": ["explicit", "implicit"],
    "dim_target_item": ["explicit", "indirect ref", "deictic", "zero anaphora"],
    "dim_target_field": ["explicit", "implicit"],
    "dim_target_field_value": ["explicit", "dir.\\ up", "dir.\\ down"],
    "dim_new_item": ["explicit"],
    "dim_new_item_size": ["explicit", "inheritance", "dir.\\ up", "dir.\\ down"],
}

DIM_DISPLAY = {
    "dim_amendment_offer": "\\texttt{amendment\\_offer}",
    "dim_amendment_type": "\\texttt{amendment\\_type}",
    "dim_target_item": "\\texttt{target\\_item}",
    "dim_target_field": "\\texttt{target\\_field}",
    "dim_target_field_value": "\\texttt{target\\_field\\_value}",
    "dim_new_item": "\\texttt{new\\_item}",
    "dim_new_item_size": "\\texttt{new\\_item\\_size}",
}


def load_blacklist(path: Path) -> set:
    ids = set()
    with open(path) as f:
        for row in csv.DictReader(f):
            ids.add(row["example_id"])
    return ids


def parse_pct(s: str) -> float:
    """Parse '95.5%' -> 95.5"""
    return float(s.strip().rstrip("%"))


def compute_accuracy_by_component(csv_path: Path, blacklist: set):
    """Compute mean flagship accuracy per (dim, display_value) group.

    Returns: {dim: {display_value: (mean_acc, n)}}
    """
    # Accumulate per group: {dim: {display_value: [accuracies]}}
    acc_lists = {dim: defaultdict(list) for dim in DIMS}

    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            eid = row["example_id"]
            if eid in blacklist:
                continue

            flg_acc_str = row.get("avg_accuracy_flagship", "")
            if not flg_acc_str or flg_acc_str == "---":
                continue
            flg_acc = parse_pct(flg_acc_str)

            for dim in DIMS:
                raw_val = row.get(dim, "")
                if raw_val == "N/A" or not raw_val:
                    continue

                # Find which display group this raw value belongs to
                groups = VALUE_GROUPS.get(dim, {})
                matched = False
                for display_val, raw_list in groups.items():
                    if raw_val in raw_list:
                        acc_lists[dim][display_val].append(flg_acc)
                        matched = True
                        break

                if not matched and raw_val != "N/A":
                    # Fallback: use raw value as display
                    acc_lists[dim][raw_val].append(flg_acc)

    # Compute means
    results = {}
    for dim in DIMS:
        results[dim] = {}
        for display_val, accs in acc_lists[dim].items():
            if accs:
                results[dim][display_val] = (sum(accs) / len(accs), len(accs))
    return results


def red_shade(acc: float) -> str:
    """Generate cellcolor command based on error rate."""
    error = 100.0 - acc
    intensity = int(min(error * 1.2, 30))
    if intensity <= 2:
        return f"{acc:.1f}"
    return f"\\cellcolor{{red!{intensity}}}{acc:.1f}"


def fmt_delta(delta: float) -> str:
    """Format delta with sign."""
    if delta > 0:
        return f"+{delta:.1f}"
    return f"{delta:.1f}"


def generate_table():
    # Load data
    all_acc = {}
    for ds_name, csv_path in ACCURACY_SOURCES.items():
        bl = load_blacklist(BLACKLISTS[ds_name])
        all_acc[ds_name] = compute_accuracy_by_component(csv_path, bl)

    ds_names = list(ACCURACY_SOURCES.keys())

    # Build LaTeX
    lines = []
    lines.append("% Auto-generated by scripts/generate_component_accuracy_gap_table.py")
    lines.append("\\begin{table*}[ht]")
    lines.append("\\small")
    lines.append("\\centering")
    lines.append("\\setlength{\\tabcolsep}{4pt}")

    # Columns: Component | Value | n(B) | Acc(B) | Delta(B) | n(T) | Acc(T) | Delta(T)
    lines.append("\\begin{tabular}{@{}l l r r r r r r@{}}")
    lines.append("\\toprule")
    lines.append(
        " & & \\multicolumn{3}{c}{\\textbf{Broad (711)}} "
        "& \\multicolumn{3}{c}{\\textbf{Targeted (720)}} \\\\"
    )
    lines.append("\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}")
    lines.append(
        "\\textbf{Component} & \\textbf{Inference} "
        "& $n$ & Flg (\\%) & $\\Delta$ "
        "& $n$ & Flg (\\%) & $\\Delta$ \\\\"
    )
    lines.append("\\midrule")

    for i, dim in enumerate(DIMS):
        if i > 0:
            lines.append("\\addlinespace")

        values = VALUE_ORDER.get(dim, [])

        # Get explicit accuracy as baseline for deltas
        explicit_acc = {}
        for ds_name in ds_names:
            data = all_acc[ds_name].get(dim, {})
            if "explicit" in data:
                explicit_acc[ds_name] = data["explicit"][0]

        first_val = True
        for display_val in values:
            comp_cell = DIM_DISPLAY[dim] if first_val else ""

            shown_val = "---" if display_val == "explicit" else display_val
            cells = [comp_cell, shown_val]

            for ds_name in ds_names:
                data = all_acc[ds_name].get(dim, {})
                if display_val in data:
                    acc, n = data[display_val]
                    cells.append(str(n))
                    cells.append(red_shade(acc))
                    # Delta
                    if display_val == "explicit":
                        cells.append("---")
                    elif ds_name in explicit_acc:
                        delta = acc - explicit_acc[ds_name]
                        cells.append(fmt_delta(delta))
                    else:
                        cells.append("---")
                else:
                    cells.extend(["---", "---", "---"])

            lines.append(" & ".join(cells) + " \\\\")
            first_val = False

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append(
        "\\caption{Per-component flagship accuracy (\\%) and gap vs.\\ explicit baseline "
        "($\\Delta$, in pp). --- = component is explicit (no inference required); "
        "named rows = inference type when implicit. "
        "N/A values omitted. "
        "Components with small $|\\Delta|$ across all inference types do not drive difficulty; "
        "those with at least one large negative $\\Delta$ motivate the targeted profiles. "
        "``dir.\\ up/down'' = directional size inference (up = larger, down = smaller); "
        "``inheritance'' = anchor property inheritance. "
        "Flg = mean accuracy across 7 flagship models ($k{=}5$ runs each).}"
    )
    lines.append("\\label{tab:component-accuracy-gap}")
    lines.append("\\end{table*}")
    lines.append("")

    tex = "\n".join(lines)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(tex)
    print(f"Written to {OUTPUT}")

    # Print summary
    print("\nSummary of deltas (Broad Flg):")
    for dim in DIMS:
        data = all_acc["Broad"].get(dim, {})
        if "explicit" in data:
            exp_acc = data["explicit"][0]
            for val in VALUE_ORDER[dim]:
                if val != "explicit" and val in data:
                    delta = data[val][0] - exp_acc
                    print(f"  {dim:30s} {val:15s}: {delta:+.1f} pp")


if __name__ == "__main__":
    generate_table()

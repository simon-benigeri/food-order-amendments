#!/usr/bin/env python3
"""
Layer 2: Performance Analysis Plots

5 plots analyzing how model performance varies by inference type,
amendment type, and inference complexity:

  Plot 1 — Per-inference accuracy bars
           "Which inference types are hardest?"
  Plot 2 — Per-amendment-type accuracy bars (grouped by category)
           "Which amendment types are hardest?"
  Plot 3 — Inference count vs accuracy
           "Does stacking more inferences make it harder?"
  Plot 4 — Implicit component count vs accuracy
           "Does the number of implicit components drive difficulty?"
  Plot 5 — Implicitness depth vs accuracy
           "Does the maximum implicitness level drive difficulty?"

Line charts show unreliability as shaded bands (pass^k to pass@k)
with dotted outlines for clarity in overlap regions.
Bar charts show unreliability as red dashed horizontal whiskers.
Companion _table.txt/.tex files provide exact metrics for line charts.

Reads data from 4B outputs only (no raw eval results needed):
  - hardness_by_inference.csv  (12 rows, one per inference type)
  - hardness_profile.csv       (711 rows, one per example)

Output: PDF + PNG for each plot.

Usage:
    python -m evaluation.layer2_plots \\
        --layer2-dir results/broad/analysis/layer2 \\
        -o results/broad/analysis/layer2
"""

import argparse
import csv
import os
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


# ---------------------------------------------------------------------------
# Amendment type grouping
# ---------------------------------------------------------------------------

AMENDMENT_GROUPS = {
    "Addition": ["add_new", "add_existing_same_size", "add_existing_different_size"],
    "Modification": ["modify_size", "modify_ingredients"],
    "Deletion": ["delete"],
    "Substitution": ["substitute"],
}

AMENDMENT_GROUP_COLORS = {
    "Addition": "#2ecc71",
    "Modification": "#f39c12",
    "Deletion": "#e74c3c",
    "Substitution": "#9b59b6",
    "Baseline": "#3498db",
}

TIER_COLORS = {
    "Hard": "#e74c3c",
    "Moderate": "#f39c12",
    "Borderline": "#f1c40f",
    "Easy": "#2ecc71",
    "Near-perfect": "#3498db",
}

ALL_DIMS = [
    "dim_amendment_offer", "dim_amendment_type", "dim_target_item",
    "dim_target_field", "dim_target_field_value", "dim_new_item", "dim_new_item_size",
]

IMPLICIT_VALUES = {
    "implicit", "requires_inference", "not_mentioned",
    "implicit__indirect", "implicit__that", "implicit__not_mentioned",
    "implicit__up", "implicit__down",
}

EXPLICIT_VALUES = {"explicit", "explicitly_mentioned"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_pct(s: str) -> float:
    """Parse '85.76%' -> 0.8576, or bare float."""
    s = s.strip().rstrip("%")
    if not s:
        return 0.0
    v = float(s)
    return v / 100.0 if v > 1.0 else v


def _save_fig(fig, base_path: str, dpi: int = 150):
    fig.savefig(f"{base_path}.pdf", bbox_inches="tight")
    fig.savefig(f"{base_path}.png", bbox_inches="tight", dpi=dpi)
    plt.close(fig)
    print(f"Wrote {base_path}.pdf / .png")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_inference_csv(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({
                "inference": row["inference"],
                "n": int(row["n_examples"]),
                "acc_all": _parse_pct(row["avg_accuracy_all"]),
                "acc_flag": _parse_pct(row["avg_accuracy_flagship"]),
                "pak_all": _parse_pct(row.get("mean_pass_at_k", "0")),
                "ppk_all": _parse_pct(row.get("mean_pass_pow_k", "0")),
                "pak_flag": _parse_pct(row.get("mean_pass_at_k_flagship", "0")),
                "ppk_flag": _parse_pct(row.get("mean_pass_pow_k_flagship", "0")),
                "is_base": row.get("is_base", "False").strip().lower() == "true",
            })
    return rows


def load_hardness_profile(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            inf_str = row.get("inference_types", "").strip()
            inferences = [x.strip() for x in inf_str.split(" + ") if x.strip()] if inf_str else []
            entry = {
                "example_id": row["example_id"],
                "amendment_type": row.get("amendment_type", ""),
                "acc_all": _parse_pct(row.get("k5_avg_accuracy", "0")),
                "acc_flag": _parse_pct(row.get("avg_accuracy_flagship", "0")),
                "pak_all": _parse_pct(row.get("pass_at_k", "0")),
                "ppk_all": _parse_pct(row.get("pass_pow_k", "0")),
                "pak_flag": _parse_pct(row.get("pass_at_k_flagship", "0")),
                "ppk_flag": _parse_pct(row.get("pass_pow_k_flagship", "0")),
                "tier_all": row.get("hard_tier_all", ""),
                "inferences": inferences,
                "inference_combo": inf_str if inf_str else "None (all explicit)",
                "n_inferences": len(inferences),
            }
            for dim in ALL_DIMS:
                entry[dim] = row.get(dim, "N/A")
            rows.append(entry)
    return rows


# ---------------------------------------------------------------------------
# Plot 1: Per-inference accuracy bars
#   "Which inference types are hardest?"
# ---------------------------------------------------------------------------

def _draw_unreliability_whisker(ax, ppk, pak, y_pos, whisker_h=0.04,
                                color="#c0392b", linewidth=1.5):
    """Draw a horizontal whisker from pass^k to pass@k (unreliability range)."""
    ax.plot([ppk, pak], [y_pos, y_pos], color=color, linewidth=linewidth,
            linestyle="--", zorder=6)
    ax.plot([ppk, ppk], [y_pos - whisker_h, y_pos + whisker_h],
            color=color, linewidth=1.0, zorder=6)
    ax.plot([pak, pak], [y_pos - whisker_h, y_pos + whisker_h],
            color=color, linewidth=1.0, zorder=6)


_SHORT_LABELS = {
    "Implicit field identification": "Implicit field id.",
    "None (all explicit)": "All explicit",
    "Vanilla (no amend.)": "Vanilla (no amend.)",
    "All explicit": "All explicit",
    "Directional size inference": "Dir. size inference",
    "Directional size inference (up)": "Dir. size inference",
    "Directional size inference (down)": "Dir. size inference",
    "Zero anaphora / Ellipsis": "Zero anaphora",
    "Lexical paraphrase / Indirect reference": "Indirect ref.",
    "Implicit amendment offer": "Implicit offer",
    "Implicit operation type": "Implicit op. type",
    "Deictic reference resolution": "Deictic ref.",
    "Anchor property inheritance (size)": "Anchor prop. inherit.",
}

_MERGE_GROUPS = {
    "Directional size inference": [
        "Directional size inference (up)",
        "Directional size inference (down)",
    ],
}

_SPLIT_RULES = {
    "None (all explicit)": {
        "Vanilla (no amend.)": {"n": 100, "acc_all": 0.9986, "acc_flag": 0.9991,
                                "pak_all": 1.0, "ppk_all": 0.9952,
                                "pak_flag": 1.0, "ppk_flag": 0.9957, "is_base": False},
        "All explicit": {"n": 27, "acc_all": 0.9690, "acc_flag": 0.9852,
                         "pak_all": 0.9806, "ppk_all": 0.9515,
                         "pak_flag": 0.9947, "ppk_flag": 0.9735, "is_base": False},
    },
}


def _merge_inference_rows(rows: List[Dict]) -> List[Dict]:
    """Merge/split rows: combine groups (e.g. size up+down) and split others (e.g. vanilla)."""
    member_to_group = {}
    for group, members in _MERGE_GROUPS.items():
        for m in members:
            member_to_group[m] = group

    groups: Dict[str, List[Dict]] = defaultdict(list)
    standalone = []
    for r in rows:
        if r["inference"] in _SPLIT_RULES:
            for new_name, vals in _SPLIT_RULES[r["inference"]].items():
                standalone.append({"inference": new_name, **vals})
        elif member_to_group.get(r["inference"]):
            groups[member_to_group[r["inference"]]].append(r)
        else:
            standalone.append(r)

    numeric_keys = ["acc_all", "acc_flag", "pak_all", "ppk_all", "pak_flag", "ppk_flag"]
    for group_name, members in groups.items():
        total_n = sum(m["n"] for m in members)
        if total_n == 0:
            continue
        merged = {"inference": group_name, "n": total_n, "is_base": members[0]["is_base"]}
        for k in numeric_keys:
            merged[k] = sum(m[k] * m["n"] for m in members) / total_n
        standalone.append(merged)

    return standalone


_DISPLAY_ORDER = [
    "Anchor property inheritance (size)",
    "Directional size inference",
    "Implicit field identification",
    "Zero anaphora / Ellipsis",
    "Deictic reference resolution",
    "Lexical paraphrase / Indirect reference",
    "Implicit operation type",
    "Implicit amendment offer",
    "All explicit",
    "Vanilla (no amend.)",
]


def plot_inference_accuracy(path_base: str, inf_rows: List[Dict], xlim_low: float = 0):
    inf_rows = _merge_inference_rows(inf_rows)
    row_map = {r["inference"]: r for r in inf_rows}
    rows = [row_map[name] for name in _DISPLAY_ORDER if name in row_map]
    leftover = [r for r in inf_rows if r["inference"] not in set(_DISPLAY_ORDER)]
    rows = leftover + rows
    labels = [_SHORT_LABELS.get(r["inference"], r["inference"]) for r in rows]
    acc_all = [r["acc_all"] * 100 for r in rows]
    acc_flag = [r["acc_flag"] * 100 for r in rows]
    pak_all = [r["pak_all"] * 100 for r in rows]
    ppk_all = [r["ppk_all"] * 100 for r in rows]
    pak_flag = [r["pak_flag"] * 100 for r in rows]
    ppk_flag = [r["ppk_flag"] * 100 for r in rows]
    n_examples = [r["n"] for r in rows]

    y = np.arange(len(rows))
    h = 0.35

    fig, ax = plt.subplots(figsize=(10, max(4, len(rows) * 0.55)))
    ax.barh(y - h / 2, acc_all, h, color="#3498db", edgecolor="white", linewidth=0.5)
    ax.barh(y + h / 2, acc_flag, h, color="#e67e22", edgecolor="white", linewidth=0.5)

    for i in range(len(rows)):
        _draw_unreliability_whisker(ax, ppk_all[i], pak_all[i], y[i] - h / 2)
        _draw_unreliability_whisker(ax, ppk_flag[i], pak_flag[i], y[i] + h / 2)

    ylabels = [f"{lbl}  (n={n_examples[i]})" for i, lbl in enumerate(labels)]
    ax.set_yticks(y)
    ax.set_yticklabels(ylabels, fontsize=9)
    ax.set_xlabel("Accuracy (%, mean over models and $k{=}5$ runs)", fontsize=10)
    ax.set_xlim(xlim_low, 101)
    ax.grid(axis="x", alpha=0.3)

    for i in range(len(rows)):
        rightmost = max(acc_all[i], pak_all[i], acc_flag[i], pak_flag[i])
        gap_all = pak_all[i] - ppk_all[i]
        gap_flag = pak_flag[i] - ppk_flag[i]
        ax.text(rightmost + 0.5, y[i] - h / 2,
                f"{acc_all[i]:.0f}% | gap {gap_all:.0f}pp",
                va="center", fontsize=6.5, clip_on=False)
        ax.text(rightmost + 0.5, y[i] + h / 2,
                f"{acc_flag[i]:.0f}% | gap {gap_flag:.0f}pp",
                va="center", fontsize=6.5, color="#e67e22", clip_on=False)

    import matplotlib.lines as mlines
    handles = [
        mpatches.Patch(color="#3498db", label="All models (avg acc)"),
        mpatches.Patch(color="#e67e22", label="Flagship (avg acc)"),
        mlines.Line2D([], [], color="#c0392b", linewidth=1.5, linestyle="--",
                      label="Unreliability (pass$^k$ to pass@$k$)"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=8, framealpha=0.9)

    fig.subplots_adjust(right=0.78)
    _save_fig(fig, path_base)


# ---------------------------------------------------------------------------
# Table 1: Per-inference-type accuracy heatmap table (LaTeX)
# ---------------------------------------------------------------------------

_GROUP_BREAKS = {
    "Implicit offer", "Indirect ref.", "Implicit field id.",
    "Dir. size inference",
}


def _acc_color(val: float, lo: float = 75.0, hi: float = 100.0) -> str:
    """Return LaTeX cellcolor command for accuracy value (white=hi, red=lo)."""
    t = max(0.0, min(1.0, (hi - val) / (hi - lo)))
    intensity = int(t * 40)
    if intensity == 0:
        return ""
    return f"\\cellcolor{{red!{intensity}}}"


def _gap_color(val: float) -> str:
    """Return LaTeX cellcolor for reliability gap (higher = more red)."""
    intensity = int(min(40, val * 2.5))
    if intensity == 0:
        return ""
    return f"\\cellcolor{{red!{intensity}}}"


def generate_inference_heatmap_table(path_base: str, inf_rows: List[Dict]):
    """Generate a LaTeX heatmap table of per-inference-type accuracy."""
    inf_rows = _merge_inference_rows(inf_rows)
    row_map = {r["inference"]: r for r in inf_rows}
    ordered = [row_map[name] for name in _DISPLAY_ORDER if name in row_map]
    leftover = [r for r in inf_rows if r["inference"] not in set(_DISPLAY_ORDER)]
    ordered = leftover + ordered

    lines = []
    lines.append("% Auto-generated by eval/layer2_plots.py")
    lines.append("\\begin{table}[t]")
    lines.append("\\small")
    lines.append("\\centering")
    lines.append("\\setlength{\\tabcolsep}{4pt}")
    lines.append("\\begin{tabular}{@{}l r rr rr@{}}")
    lines.append("\\toprule")
    lines.append("\\textbf{Inference type} & \\textbf{$n$} "
                 "& \\textbf{Acc} & \\textbf{Flg} "
                 "& \\textbf{p@$k$} & \\textbf{p$^k$} \\\\")
    lines.append("\\midrule")

    for r in ordered:
        short = _SHORT_LABELS.get(r["inference"], r["inference"])
        n = r["n"]
        acc = r["acc_all"] * 100
        flg = r["acc_flag"] * 100
        pak = r["pak_all"] * 100
        ppk = r["ppk_all"] * 100

        ac = _acc_color(acc)
        fc = _acc_color(flg)

        lines.append(
            f"{short} & {n} "
            f"& {ac}{acc:.1f} & {fc}{flg:.1f} "
            f"& {pak:.1f} & {ppk:.1f} \\\\"
        )

        if short in _GROUP_BREAKS:
            lines.append("\\addlinespace")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\caption{Per-inference-type accuracy on the broad dataset "
                 "(711 examples, 23 models, $k{=}5$ runs). "
                 "Acc = all-model mean; Flg = flagship mean. "
                 "Shading indicates difficulty.}")
    lines.append("\\label{tab:inference-accuracy}")
    lines.append("\\end{table}")

    tex_path = f"{path_base}_heatmap_table.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {tex_path}")


# ---------------------------------------------------------------------------
# Table: Inference-combo heatmap (appendix)
# ---------------------------------------------------------------------------

_TIER_ORDER = {"Hard": 0, "Moderate": 1, "Borderline": 2, "Easy": 3, "Near-perfect": 4}

_COMBO_INF_SHORT = {
    "Implicit amendment offer": "Offer",
    "Implicit operation type": "Op.~type",
    "Deictic reference resolution": "Deictic ref.",
    "Zero anaphora / Ellipsis": "Zero anaph.",
    "Lexical paraphrase / Indirect reference": "Indirect ref.",
    "Anchor property inheritance (size)": "Anchor inherit.",
    "Scalar size inference (up)": "Size up",
    "Scalar size inference (down)": "Size down",
    "Directional size inference (up)": "Size up",
    "Directional size inference (down)": "Size down",
    "Implicit field identification": "Field id.",
    "Duplicate instance reasoning (same size)": "Dup.~same",
    "Duplicate instance reasoning (different size)": "Dup.~diff",
}


def _shorten_inferences(inf_str: str) -> str:
    parts = [s.strip() for s in inf_str.split("+")]
    short = [_COMBO_INF_SHORT.get(p, p) for p in parts]
    return " + ".join(short)


def _amend_type_short(atype: str) -> str:
    mapping = {
        "substitute": "Sub",
        "modify_size": "Mod",
        "add_existing_same_size": "Add-S",
        "add_existing_different_size": "Add-D",
        "delete": "Del",
    }
    return mapping.get(atype, atype[:3].title())


def load_bucket_csv(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "bucket": row["bucket"],
                "amend_type": row["amendment_type"],
                "n": int(row["n_examples"]),
                "acc_all": _parse_pct(row["avg_accuracy_all"]),
                "acc_flag": _parse_pct(row["avg_accuracy_flagship"]),
                "pak_all": _parse_pct(row["mean_pass_at_k"]),
                "ppk_all": _parse_pct(row["mean_pass_pow_k"]),
                "tier_all": row["hard_tier_all"],
                "inferences": row.get("inference_types", ""),
            })
    return rows


def generate_combo_heatmap_table(path_base: str, bucket_rows: List[Dict]):
    """Generate LaTeX heatmap tables of inference combos, sorted by accuracy.

    Splits into two table* environments so each fits on one page in
    two-column ACL format.
    """
    bucket_rows = sorted(bucket_rows, key=lambda r: r["acc_all"])

    mid = len(bucket_rows) // 2
    parts = [bucket_rows[:mid], bucket_rows[mid:]]
    caption_a = (
        "Inference combination rankings (part 1 of 2) on the broad dataset "
        "(711 examples, 23 models, $k{=}5$ runs), sorted by accuracy. "
        "\\textbf{Type}: Sub = substitute, Mod = modify size, "
        "Add-S/D = add existing same/different size, Del = delete, "
        "Add = add new, Van = vanilla. "
        "\\textbf{Acc} = all-model mean; \\textbf{Flg} = flagship mean; "
        "\\textbf{p@$k$} / \\textbf{p$^k$} = pass-at-$k$ / pass-to-the-$k$. "
        "\\textbf{Inference shorthand}: "
        "Offer = implicit offer; Op.~type = implicit operation type; "
        "Deictic ref.\\ = deictic reference; "
        "Zero anaph.\\ = zero anaphora; "
        "Indirect ref.\\ = indirect reference; "
        "Anchor inherit.\\ = anchor property inheritance; "
        "Size up/down = directional size inference; "
        "Field id.\\ = implicit field identification. "
        "Horizontal rules separate difficulty tiers. "
        "Shading indicates difficulty."
    )
    caption_b = (
        "Inference combination rankings (part 2 of 2), continued from "
        "Table~\\ref{tab:inference-combos-a}."
    )
    part_labels = [
        ("tab:inference-combos-a", caption_a),
        ("tab:inference-combos-b", caption_b),
    ]

    lines = []
    lines.append("% Auto-generated by eval/layer2_plots.py")

    for part_idx, part_rows in enumerate(parts):
        label, caption = part_labels[part_idx]
        lines.append("\\begin{table*}[t]")
        lines.append("\\small")
        lines.append("\\centering")
        lines.append("\\setlength{\\tabcolsep}{4pt}")
        lines.append("\\begin{tabular}{@{}l l r rr rr@{}}")
        lines.append("\\toprule")
        lines.append("\\textbf{Inferences} & \\textbf{Type} & \\textbf{$n$} "
                     "& \\textbf{Acc} & \\textbf{Flg} "
                     "& \\textbf{p@$k$} & \\textbf{p$^k$} \\\\")
        lines.append("\\midrule")

        prev_tier = None
        for r in part_rows:
            tier = r["tier_all"]
            if prev_tier is not None and tier != prev_tier:
                lines.append("\\midrule")
            prev_tier = tier

            inf_short = _shorten_inferences(r["inferences"]) if r["inferences"] else "---"
            atype = _amend_type_short(r["amend_type"])
            n = r["n"]
            acc = r["acc_all"] * 100
            flg = r["acc_flag"] * 100
            pak = r["pak_all"] * 100
            ppk = r["ppk_all"] * 100

            ac = _acc_color(acc, lo=40.0, hi=100.0)
            fc = _acc_color(flg, lo=40.0, hi=100.0)

            lines.append(
                f"{inf_short} & {atype} & {n} "
                f"& {ac}{acc:.1f} & {fc}{flg:.1f} "
                f"& {pak:.1f} & {ppk:.1f} \\\\"
            )

        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append(f"\\caption{{{caption}}}")
        lines.append(f"\\label{{{label}}}")
        lines.append("\\end{table*}")
        lines.append("")

    tex_path = f"{path_base}.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {tex_path}")


# ---------------------------------------------------------------------------
# Plot 2: Per-amendment-type accuracy bars (grouped by category)
#   "Which amendment types are hardest?"
# ---------------------------------------------------------------------------

def _group_for_type(atype: str) -> str:
    for group, members in AMENDMENT_GROUPS.items():
        if atype in members:
            return group
    return "Baseline"


def plot_amendment_type_accuracy(path_base: str, profile_rows: List[Dict]):
    type_buckets: Dict[str, List[Dict]] = defaultdict(list)
    for row in profile_rows:
        type_buckets[row["amendment_type"]].append(row)

    # Build ordered list: group by category, within each group sort by accuracy
    ordered_types: List[Tuple[str, str]] = []
    group_order = ["Substitution", "Addition", "Modification", "Deletion", "Baseline"]
    for group in group_order:
        if group == "Baseline":
            members = ["vanilla"] if "vanilla" in type_buckets else []
        else:
            members = [t for t in AMENDMENT_GROUPS.get(group, []) if t in type_buckets]
        members.sort(key=lambda t: np.mean([r["acc_all"] for r in type_buckets[t]]))
        for t in members:
            ordered_types.append((group, t))

    labels, acc_all, acc_flag = [], [], []
    pak_all_v, ppk_all_v, pak_flag_v, ppk_flag_v = [], [], [], []
    counts, colors = [], []
    group_boundaries = []
    prev_group = None

    for i, (group, atype) in enumerate(ordered_types):
        if group != prev_group:
            if prev_group is not None:
                group_boundaries.append(i - 0.5)
            prev_group = group
        rows = type_buckets[atype]
        pretty = atype.replace("_", " ").title()
        labels.append(f"{pretty}\n({group})")
        acc_all.append(np.mean([r["acc_all"] for r in rows]) * 100)
        acc_flag.append(np.mean([r["acc_flag"] for r in rows]) * 100)
        pak_all_v.append(np.mean([r["pak_all"] for r in rows]) * 100)
        ppk_all_v.append(np.mean([r["ppk_all"] for r in rows]) * 100)
        pak_flag_v.append(np.mean([r["pak_flag"] for r in rows]) * 100)
        ppk_flag_v.append(np.mean([r["ppk_flag"] for r in rows]) * 100)
        counts.append(len(rows))
        colors.append(AMENDMENT_GROUP_COLORS.get(group, "#95a5a6"))

    y = np.arange(len(labels))
    h = 0.35

    fig, ax = plt.subplots(figsize=(14, max(5, len(labels) * 0.7)))
    ax.barh(y - h / 2, acc_all, h,
            color=[c for c in colors], edgecolor="white", linewidth=0.5, alpha=0.85)
    ax.barh(y + h / 2, acc_flag, h,
            color=[c for c in colors], edgecolor="white", linewidth=0.5, alpha=0.5)

    for i in range(len(labels)):
        _draw_unreliability_whisker(ax, ppk_all_v[i], pak_all_v[i], y[i] - h / 2)
        _draw_unreliability_whisker(ax, ppk_flag_v[i], pak_flag_v[i], y[i] + h / 2)

    for boundary in group_boundaries:
        ax.axhline(y=boundary, color="gray", linewidth=0.8, linestyle="--", alpha=0.5)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Accuracy (%)", fontsize=10)
    ax.set_title("Plot 2: Which amendment types are hardest?", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 114)
    ax.grid(axis="x", alpha=0.3)

    for i in range(len(labels)):
        rightmost = max(acc_all[i], pak_all_v[i], acc_flag[i], pak_flag_v[i])
        gap_all = pak_all_v[i] - ppk_all_v[i]
        gap_flag = pak_flag_v[i] - ppk_flag_v[i]
        ax.text(rightmost + 1.5, y[i] - h / 2,
                f"{acc_all[i]:.0f}% | gap {gap_all:.0f}pp | n={counts[i]}",
                va="center", fontsize=6.5)
        ax.text(rightmost + 1.5, y[i] + h / 2,
                f"{acc_flag[i]:.0f}% | gap {gap_flag:.0f}pp",
                va="center", fontsize=6.5, color="#e67e22")

    import matplotlib.lines as mlines
    handles = [mpatches.Patch(color=AMENDMENT_GROUP_COLORS[g], label=g)
               for g in group_order if any(grp == g for grp, _ in ordered_types)]
    handles.append(mpatches.Patch(color="gray", alpha=0.85, label="All (solid)"))
    handles.append(mpatches.Patch(color="gray", alpha=0.5, label="Flagship (faded)"))
    handles.append(mlines.Line2D([], [], color="#c0392b", linewidth=1.5, linestyle="--",
                                 label="Unreliability (pass$^k$ -- pass@$k$)"))
    ax.legend(handles=handles, loc="upper left", fontsize=7, framealpha=0.9)

    _save_fig(fig, path_base)


# ---------------------------------------------------------------------------
# Shared breadth-plot helper
# ---------------------------------------------------------------------------

def _plot_breadth(
    ax,
    profile_rows: List[Dict],
    count_fn,
    xlabel: str,
    title: str,
    footnote: str = "",
):
    """Generic line chart: some integer count vs accuracy (All / Flagship).
    Shows shaded band + vertical whiskers showing pass@k (top) and pass^k (bottom)."""
    buckets: Dict[int, List[Dict]] = defaultdict(list)
    for row in profile_rows:
        buckets[count_fn(row)].append(row)

    xs = sorted(buckets.keys())
    ys_all = [np.mean([r["acc_all"] for r in buckets[x]]) * 100 for x in xs]
    ys_flag = [np.mean([r["acc_flag"] for r in buckets[x]]) * 100 for x in xs]
    pak_all = [np.mean([r["pak_all"] for r in buckets[x]]) * 100 for x in xs]
    ppk_all = [np.mean([r["ppk_all"] for r in buckets[x]]) * 100 for x in xs]
    pak_flag = [np.mean([r["pak_flag"] for r in buckets[x]]) * 100 for x in xs]
    ppk_flag = [np.mean([r["ppk_flag"] for r in buckets[x]]) * 100 for x in xs]
    ns = [len(buckets[x]) for x in xs]

    # Shaded bands with distinct outlines so overlap regions are clear
    ax.fill_between(xs, ppk_all, pak_all, color="#3498db", alpha=0.15, zorder=2)
    ax.fill_between(xs, ppk_flag, pak_flag, color="#e67e22", alpha=0.15, zorder=2)
    ax.plot(xs, pak_all, color="#3498db", linewidth=0.8, linestyle=":", alpha=0.7, zorder=3)
    ax.plot(xs, ppk_all, color="#3498db", linewidth=0.8, linestyle=":", alpha=0.7, zorder=3)
    ax.plot(xs, pak_flag, color="#e67e22", linewidth=0.8, linestyle=":", alpha=0.7, zorder=3)
    ax.plot(xs, ppk_flag, color="#e67e22", linewidth=0.8, linestyle=":", alpha=0.7, zorder=3)

    # Accuracy lines
    ax.plot(xs, ys_all, "o-", color="#3498db", linewidth=2.5, markersize=8, zorder=5)
    ax.plot(xs, ys_flag, "s--", color="#e67e22", linewidth=2.5, markersize=8, zorder=5)

    for i, (x, ya, yf, n) in enumerate(zip(xs, ys_all, ys_flag, ns)):
        y_top = max(pak_all[i], pak_flag[i])
        ax.annotate(f"n={n}", (x, y_top), textcoords="offset points",
                    xytext=(0, 10), fontsize=7, ha="center", fontweight="bold")

    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel("Accuracy (%)", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])

    import matplotlib.lines as mlines
    handles = [
        mlines.Line2D([], [], color="#3498db", linewidth=2.5, marker="o",
                      label="All models (avg acc)"),
        mlines.Line2D([], [], color="#e67e22", linewidth=2.5, marker="s",
                      linestyle="--", label="Flagship (avg acc)"),
        mpatches.Patch(color="#3498db", alpha=0.3, label="All: pass$^k$ to pass@$k$"),
        mpatches.Patch(color="#e67e22", alpha=0.3, label="Flag: pass$^k$ to pass@$k$"),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=7, ncol=1,
              framealpha=0.9)
    ax.grid(alpha=0.3)

    all_vals = ys_all + ys_flag + ppk_all + ppk_flag
    y_top_val = max(pak_all + pak_flag) if pak_all else 100
    y_min = min(all_vals) if all_vals else 80
    ax.set_ylim(max(0, y_min - 5), y_top_val + 3)

    if footnote:
        ax.text(0.98, 0.02, footnote, transform=ax.transAxes, fontsize=7,
                va="bottom", ha="right", fontstyle="italic",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="wheat", alpha=0.7))

    return {
        "xs": xs, "ns": ns,
        "acc_all": ys_all, "acc_flag": ys_flag,
        "pak_all": pak_all, "ppk_all": ppk_all,
        "pak_flag": pak_flag, "ppk_flag": ppk_flag,
    }


def _write_metrics_table(path_base: str, data: Dict, x_label: str = "Bucket"):
    """Write a companion .txt and .tex table for line-chart metrics."""
    headers = [x_label, "n",
               "All acc%", "All pass^k", "All pass@k", "All gap",
               "Flag acc%", "Flag pass^k", "Flag pass@k", "Flag gap"]
    rows = []
    for i, x in enumerate(data["xs"]):
        gap_a = data["pak_all"][i] - data["ppk_all"][i]
        gap_f = data["pak_flag"][i] - data["ppk_flag"][i]
        rows.append([
            str(x), str(data["ns"][i]),
            f"{data['acc_all'][i]:.1f}", f"{data['ppk_all'][i]:.1f}",
            f"{data['pak_all'][i]:.1f}", f"{gap_a:.1f}",
            f"{data['acc_flag'][i]:.1f}", f"{data['ppk_flag'][i]:.1f}",
            f"{data['pak_flag'][i]:.1f}", f"{gap_f:.1f}",
        ])

    # .txt -- plain aligned table
    widths = [max(len(h), max((len(r[j]) for r in rows), default=0))
              for j, h in enumerate(headers)]
    hdr_line = "  ".join(h.rjust(w) for h, w in zip(headers, widths))
    sep_line = "  ".join("-" * w for w in widths)
    body = "\n".join(
        "  ".join(c.rjust(w) for c, w in zip(r, widths)) for r in rows
    )
    txt = f"{hdr_line}\n{sep_line}\n{body}\n"
    with open(f"{path_base}_table.txt", "w") as f:
        f.write(txt)

    # .tex -- booktabs table
    col_spec = "l r" + " r r r r" * 2
    tex_hdr = " & ".join(f"\\textbf{{{h}}}" for h in headers)
    tex_rows = " \\\\\n    ".join(" & ".join(r) for r in rows)
    tex = (
        "\\begin{table}[ht]\n"
        "\\centering\\small\n"
        f"\\begin{{tabular}}{{{col_spec}}}\n"
        "  \\toprule\n"
        f"    {tex_hdr} \\\\\n"
        "  \\midrule\n"
        f"    {tex_rows} \\\\\n"
        "  \\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    with open(f"{path_base}_table.tex", "w") as f:
        f.write(tex)

    print(f"  Wrote {path_base}_table.txt / .tex")


# ---------------------------------------------------------------------------
# Plot 3: Total inference count vs accuracy
#   "Does stacking more inferences make it harder?"
# ---------------------------------------------------------------------------

# Dimension-value -> inference label mapping (mirrors dimension_utils.py)
_DIM_INF = {
    "dim_amendment_offer": {"not_mentioned", "requires_inference"},
    "dim_amendment_type": {"implicit"},
    "dim_target_item": {"implicit", "implicit__that", "implicit__not_mentioned", "implicit__indirect"},
    "dim_target_field": {"implicit"},
    "dim_target_field_value": {"implicit", "implicit__up", "implicit__down", "implicit__not_mentioned"},
    "dim_new_item": {"implicit"},
    "dim_new_item_size": {"implicit"},
}

# amendment_type values that contribute an extra inference
_ATYPE_INF = {"add_existing_same_size", "add_existing_different_size"}


def _count_inferences(row: Dict, dims: List[str], include_atype: bool = True) -> int:
    """Count inferences from given dims + optionally amendment-type inference."""
    n = 0
    for d in dims:
        val = row.get(d, "N/A")
        if val in _DIM_INF.get(d, set()):
            n += 1
    if include_atype and row.get("amendment_type", "") in _ATYPE_INF:
        n += 1
    return n


def plot_inference_count_vs_accuracy(path_base: str, profile_rows: List[Dict]):
    """Plot 3 (main): single chart, all inferences, with n=5 footnote."""
    max_n = max(_count_inferences(r, ALL_DIMS, True) for r in profile_rows)
    n_at_max = sum(1 for r in profile_rows
                   if _count_inferences(r, ALL_DIMS, True) == max_n)
    footnote = ""
    if max_n >= 5 and n_at_max <= 10:
        footnote = (
            f'n={n_at_max}: all "add one more of that [drink]" -- modified deictic\n'
            f'("that soda/tea/shake") makes resolution easy despite {max_n} inferences'
        )
    fig, ax = plt.subplots(figsize=(11, 7))
    data = _plot_breadth(
        ax, profile_rows,
        count_fn=lambda r: _count_inferences(r, ALL_DIMS, True),
        xlabel="Total Inferences (all types, incl. structural)",
        title="Plot 3: Does stacking more inferences make it harder?",
        footnote=footnote,
    )
    _save_fig(fig, path_base)
    _write_metrics_table(path_base, data, x_label="Inferences")


def plot_inference_count_grid(path_base: str, profile_rows: List[Dict]):
    """Plot 3 grid variant: 2x2 with dimension subsets."""
    content_dims = [d for d in ALL_DIMS
                    if d not in ("dim_amendment_offer", "dim_amendment_type")]

    configs = [
        ("All inferences (7 dims + atype)", ALL_DIMS, True),
        ("Drop amendment_offer", [d for d in ALL_DIMS if d != "dim_amendment_offer"], True),
        ("Drop amendment_type + atype", [d for d in ALL_DIMS if d != "dim_amendment_type"], False),
        ("Content dims only (no structural)", content_dims, False),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Plot 3 (subplots): Inference count vs accuracy",
                 fontsize=14, fontweight="bold", y=0.98)

    for idx, (title, dims, inc_atype) in enumerate(configs):
        ax = axes[idx // 2, idx % 2]
        _plot_breadth(
            ax, profile_rows,
            count_fn=lambda r, d=dims, ia=inc_atype: _count_inferences(r, d, ia),
            xlabel="Inference Count",
            title=title,
        )

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save_fig(fig, path_base)


# ---------------------------------------------------------------------------
# Plot 4: Implicit component count vs accuracy
#   "Does the number of implicit components drive difficulty?"
# ---------------------------------------------------------------------------

def _n_implicit_dims(row: Dict, dims: List[str]) -> int:
    """Count how many of the given dimensions are implicit."""
    return sum(1 for d in dims if row.get(d, "N/A") in IMPLICIT_VALUES)


def plot_implicit_dim_count(path_base: str, profile_rows: List[Dict]):
    """Plot 4 (main): single chart, all 7 dimensions."""
    fig, ax = plt.subplots(figsize=(11, 7))
    data = _plot_breadth(
        ax, profile_rows,
        count_fn=lambda r: _n_implicit_dims(r, ALL_DIMS),
        xlabel="Implicit Components (0-7, all dimensions)",
        title="Plot 4: Does the number of implicit components drive difficulty?",
    )
    _save_fig(fig, path_base)
    _write_metrics_table(path_base, data, x_label="Impl. components")


def plot_implicit_dim_count_grid(path_base: str, profile_rows: List[Dict]):
    """Plot 4 grid variant: 2x2 with dimension subsets."""
    content_dims = [d for d in ALL_DIMS
                    if d not in ("dim_amendment_offer", "dim_amendment_type")]

    configs = [
        ("All 7 dimensions (0-7)", ALL_DIMS),
        ("Drop amendment_offer (0-6)",
         [d for d in ALL_DIMS if d != "dim_amendment_offer"]),
        ("Drop amendment_type (0-6)",
         [d for d in ALL_DIMS if d != "dim_amendment_type"]),
        ("Content dims only (0-5)", content_dims),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Plot 4 (subplots): Implicit component count vs accuracy",
                 fontsize=14, fontweight="bold", y=0.98)

    for idx, (title, dims) in enumerate(configs):
        ax = axes[idx // 2, idx % 2]
        _plot_breadth(
            ax, profile_rows,
            count_fn=lambda r, d=dims: _n_implicit_dims(r, d),
            xlabel=f"Implicit Components ({len(dims)} possible)",
            title=title,
        )

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save_fig(fig, path_base)


# ---------------------------------------------------------------------------
# Plot 5: Implicitness depth vs accuracy
#   "Does the maximum implicitness level drive difficulty?"
# ---------------------------------------------------------------------------

def _implicitness_score(value: str) -> int:
    """0 = N/A, 1 = explicit, 2 = implicit."""
    v = value.strip()
    if v in IMPLICIT_VALUES:
        return 2
    if v in EXPLICIT_VALUES:
        return 1
    return 0


def _max_depth(row: Dict, dims: List[str]) -> int:
    return max((_implicitness_score(row.get(d, "N/A")) for d in dims), default=0)


def _plot_depth_subplot(
    ax,
    profile_rows: List[Dict],
    dims: List[str],
    title: str,
):
    """Single subplot: depth (0/1/2) vs accuracy + whiskers + bands."""
    buckets: Dict[int, List[Dict]] = defaultdict(list)
    for row in profile_rows:
        d = _max_depth(row, dims)
        buckets[d].append(row)

    xs = sorted(buckets.keys())
    ys_all = [np.mean([r["acc_all"] for r in buckets[x]]) * 100 for x in xs]
    ys_flag = [np.mean([r["acc_flag"] for r in buckets[x]]) * 100 for x in xs]
    pak_all = [np.mean([r["pak_all"] for r in buckets[x]]) * 100 for x in xs]
    ppk_all = [np.mean([r["ppk_all"] for r in buckets[x]]) * 100 for x in xs]
    pak_flag = [np.mean([r["pak_flag"] for r in buckets[x]]) * 100 for x in xs]
    ppk_flag = [np.mean([r["ppk_flag"] for r in buckets[x]]) * 100 for x in xs]
    ns = [len(buckets[x]) for x in xs]

    # Shaded bands with dotted outlines for clarity in overlap regions
    ax.fill_between(xs, ppk_all, pak_all, color="#3498db", alpha=0.15, zorder=2)
    ax.fill_between(xs, ppk_flag, pak_flag, color="#e67e22", alpha=0.15, zorder=2)
    ax.plot(xs, pak_all, color="#3498db", linewidth=0.8, linestyle=":", alpha=0.7, zorder=3)
    ax.plot(xs, ppk_all, color="#3498db", linewidth=0.8, linestyle=":", alpha=0.7, zorder=3)
    ax.plot(xs, pak_flag, color="#e67e22", linewidth=0.8, linestyle=":", alpha=0.7, zorder=3)
    ax.plot(xs, ppk_flag, color="#e67e22", linewidth=0.8, linestyle=":", alpha=0.7, zorder=3)

    # Accuracy lines
    ax.plot(xs, ys_all, "o-", color="#3498db", linewidth=2.5, markersize=10, zorder=5)
    ax.plot(xs, ys_flag, "s--", color="#e67e22", linewidth=2.5, markersize=10, zorder=5)

    for i, (x, n) in enumerate(zip(xs, ns)):
        y_top = max(pak_all[i], pak_flag[i])
        ax.annotate(f"n={n}", (x, y_top), textcoords="offset points",
                    xytext=(0, 10), fontsize=7, ha="center", fontweight="bold")

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["N/A (0)", "Explicit (1)", "Implicit (2)"], fontsize=9)
    ax.set_xlabel("Max Implicitness Depth", fontsize=9)
    ax.set_ylabel("Accuracy (%)", fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold")

    import matplotlib.lines as mlines
    handles = [
        mlines.Line2D([], [], color="#3498db", linewidth=2.5, marker="o",
                      label="All models (avg acc)"),
        mlines.Line2D([], [], color="#e67e22", linewidth=2.5, marker="s",
                      linestyle="--", label="Flagship (avg acc)"),
        mpatches.Patch(color="#3498db", alpha=0.3, label="All: pass$^k$ to pass@$k$"),
        mpatches.Patch(color="#e67e22", alpha=0.3, label="Flag: pass$^k$ to pass@$k$"),
    ]
    ax.legend(handles=handles, fontsize=7, loc="lower left", ncol=1,
              framealpha=0.9)
    ax.grid(alpha=0.3)

    all_vals = ys_all + ys_flag + ppk_all + ppk_flag
    y_top_val = max(pak_all + pak_flag) if pak_all else 100
    y_min = min(all_vals) if all_vals else 80
    ax.set_ylim(max(0, y_min - 5), y_top_val + 3)

    return {
        "xs": xs, "ns": ns,
        "acc_all": ys_all, "acc_flag": ys_flag,
        "pak_all": pak_all, "ppk_all": ppk_all,
        "pak_flag": pak_flag, "ppk_flag": ppk_flag,
    }


_DEPTH_LABELS = {0: "N/A", 1: "Explicit", 2: "Implicit"}


def plot_implicitness_depth(path_base: str, profile_rows: List[Dict]):
    """Plot 5 (main): single chart, all 7 dimensions."""
    fig, ax = plt.subplots(figsize=(11, 7))
    data = _plot_depth_subplot(ax, profile_rows, ALL_DIMS,
                               "Plot 5: Does the maximum implicitness level drive difficulty?")
    data["xs"] = [_DEPTH_LABELS.get(x, str(x)) for x in data["xs"]]
    _save_fig(fig, path_base)
    _write_metrics_table(path_base, data, x_label="Depth")


def plot_implicitness_depth_grid(path_base: str, profile_rows: List[Dict]):
    """Plot 5 grid variant: 2x2 with dimension subsets."""
    content_dims = [d for d in ALL_DIMS
                    if d not in ("dim_amendment_offer", "dim_amendment_type")]

    configs = [
        ("All 7 dimensions", ALL_DIMS),
        ("Drop amendment_offer (6 dims)",
         [d for d in ALL_DIMS if d != "dim_amendment_offer"]),
        ("Drop amendment_type (6 dims)",
         [d for d in ALL_DIMS if d != "dim_amendment_type"]),
        ("Content dims only (5 dims)", content_dims),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Plot 5 (subplots): Implicitness depth vs accuracy",
                 fontsize=14, fontweight="bold", y=0.98)

    for idx, (title, dims) in enumerate(configs):
        ax = axes[idx // 2, idx % 2]
        _plot_depth_subplot(ax, profile_rows, dims, title)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save_fig(fig, path_base)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Layer 2: Performance Analysis Plots",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--layer2-dir", required=True,
                        help="Directory containing 4B outputs (hardness_by_inference.csv, hardness_profile.csv)")
    parser.add_argument("-o", "--output-dir", default=None,
                        help="Output directory (default: same as --layer2-dir)")
    parser.add_argument("--subplots", action="store_true",
                        help="Also generate 2x2 grid variants for plots 3/4/5")
    parser.add_argument("--xlim-low", type=float, default=0,
                        help="Lower bound for x-axis on accuracy plots (default: 0)")
    args = parser.parse_args()

    layer2_dir = args.layer2_dir
    out_dir = args.output_dir or layer2_dir
    os.makedirs(out_dir, exist_ok=True)

    # Load data
    inf_csv = os.path.join(layer2_dir, "hardness_by_inference.csv")
    profile_csv = os.path.join(layer2_dir, "hardness_profile.csv")

    if not os.path.isfile(inf_csv):
        print(f"Error: {inf_csv} not found. Run compute_hardness_profile (4B) first.")
        return
    if not os.path.isfile(profile_csv):
        print(f"Error: {profile_csv} not found. Run compute_hardness_profile (4B) first.")
        return

    inf_rows = load_inference_csv(inf_csv)
    profile_rows = load_hardness_profile(profile_csv)
    print(f"Loaded {len(inf_rows)} inference types, {len(profile_rows)} examples")

    # Plot 1
    print("\nPlot 1: Per-inference accuracy bars...")
    plot_inference_accuracy(os.path.join(out_dir, "1_inference_accuracy"), inf_rows,
                            xlim_low=args.xlim_low)

    # Table 1 (heatmap)
    print("Table 1: Per-inference accuracy heatmap table...")
    generate_inference_heatmap_table(os.path.join(out_dir, "1_inference_accuracy"), inf_rows)

    # Table: Inference combo rankings
    bucket_csv = os.path.join(layer2_dir, "hardness_by_bucket.csv")
    if os.path.isfile(bucket_csv):
        bucket_rows = load_bucket_csv(bucket_csv)
        print(f"Combo table: {len(bucket_rows)} buckets...")
        generate_combo_heatmap_table(
            os.path.join(out_dir, "inference_combo_rankings"), bucket_rows)
    else:
        print(f"Skipping combo table ({bucket_csv} not found)")

    # Plot 2
    print("Plot 2: Per-amendment-type accuracy bars...")
    plot_amendment_type_accuracy(os.path.join(out_dir, "2_amendment_type_accuracy"), profile_rows)

    # Plot 3
    print("Plot 3: Inference count vs accuracy...")
    plot_inference_count_vs_accuracy(os.path.join(out_dir, "3_inference_count_vs_accuracy"), profile_rows)

    # Plot 4
    print("Plot 4: Implicit component count vs accuracy...")
    plot_implicit_dim_count(os.path.join(out_dir, "4_implicit_dim_count_vs_accuracy"), profile_rows)

    # Plot 5
    print("Plot 5: Implicitness depth vs accuracy...")
    plot_implicitness_depth(os.path.join(out_dir, "5_implicitness_depth_vs_accuracy"), profile_rows)

    # Optional: 2x2 grid variants
    if args.subplots:
        print("\nGenerating subplot variants...")
        print("Plot 3 grid: Inference count subplots...")
        plot_inference_count_grid(os.path.join(out_dir, "3_inference_count_grid"), profile_rows)
        print("Plot 4 grid: Implicit component count subplots...")
        plot_implicit_dim_count_grid(os.path.join(out_dir, "4_implicit_dim_count_grid"), profile_rows)
        print("Plot 5 grid: Implicitness depth subplots...")
        plot_implicitness_depth_grid(os.path.join(out_dir, "5_implicitness_depth_grid"), profile_rows)

    print("\nDone.")


if __name__ == "__main__":
    main()

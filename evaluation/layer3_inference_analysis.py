#!/usr/bin/env python3
"""
Layer 3: Hard Example Identification

Analyzes inference patterns to identify which combinations of inferences
are hardest for models, producing tables that directly inform dataset
generation (4C/4D).

Outputs:
  - inference_guide.txt/.tex     (readable guide for advisor: inferences + combos)
  - inference_map.txt/.tex       (Table A: dimension -> inference mapping)
  - inference_combos.txt/.tex    (Table B: stacked combos, hardest first)
  - inference_combos.csv         (CSV for 4C cross-reference)

Reads from Layer 2 (4B) outputs:
  - hardness_profile.csv  (711 rows, one per example)
  - error_details_k5_summary_summary.csv (optional, for utterance examples)

Inference labels are imported from dimension_utils.py (single source of truth).
See 6_inference_combo_methodology.md for full documentation of the tables.

Usage:
    python -m evaluation.layer3_inference_analysis \\
        --profile results/broad/analysis/layer2/hardness_profile.csv \\
        --summary-csv results/broad/analysis/layer2/error_details_k5_summary_summary.csv \\
        -o results/broad/analysis/layer3
"""

import argparse
import csv
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_generation"))
from amendment_system.dimension_utils import (
    INFERENCE_LABELS, AMENDMENT_TYPE_INFERENCES, CORE_DIMS,
    STRUCTURAL_INFERENCE_LABELS,
)

# ---------------------------------------------------------------------------
# Constants — derived from dimension_utils (single source of truth)
# ---------------------------------------------------------------------------

ALL_DIMS = [f"dim_{d}" for d in CORE_DIMS]

STRUCTURAL_DIMS = {"amendment_offer", "amendment_type"}

BASE_INFERENCES = STRUCTURAL_INFERENCE_LABELS  # imported from dimension_utils


def _build_dim_val_to_inference() -> List[Tuple[str, set, str, str]]:
    """Build the mapping from dimension_utils constants.

    Skips catch-all entries (e.g. target_item='implicit') when more
    specific variants exist (e.g. 'implicit__that', 'implicit__indirect')
    AND those variants map to the same label.  If the bare value maps to
    a different label (e.g. new_item_size='implicit' -> 'Anchor property
    inheritance (size)' vs 'implicit__up' -> 'Directional size inference'),
    the bare value is kept.
    """
    mapping = []

    for dim in CORE_DIMS:
        dim_labels = INFERENCE_LABELS.get(dim, {})
        if not dim_labels:
            continue

        specific_prefixes = {v.split("__")[0] for v in dim_labels if "__" in v}

        for val, label in dim_labels.items():
            if val in specific_prefixes and "__" not in val:
                qualified_labels = {dim_labels[v] for v in dim_labels
                                    if v.startswith(val + "__")}
                if label in qualified_labels:
                    continue
            cat = "Structural" if dim in STRUCTURAL_DIMS else "Content"
            mapping.append((dim, {val}, label, cat))

    # Group amendment_offer values that map to the same label
    merged = []
    seen = {}
    for dim, vals, label, cat in mapping:
        key = (dim, label)
        if key in seen:
            seen[key][1].update(vals)
        else:
            entry = [dim, set(vals), label, cat]
            seen[key] = entry
            merged.append(entry)

    # Add amendment_type inferences (add_existing_*)
    for atype_val, label in AMENDMENT_TYPE_INFERENCES.items():
        merged.append(["amendment_type", {atype_val}, label, "Content"])

    return [(d, v, l, c) for d, v, l, c in merged]


DIM_VAL_TO_INFERENCE = _build_dim_val_to_inference()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _parse_pct(s: str) -> float:
    s = s.strip().replace("%", "")
    try:
        return float(s) / 100.0
    except ValueError:
        return 0.0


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
                "template_id": row.get("template_id", ""),
                "recency_heuristic": row.get("recency_heuristic", "") in ("1", "True", "true"),
            }
            for dim in ALL_DIMS:
                entry[dim] = row.get(dim, "N/A")
            rows.append(entry)
    return rows


def load_utterance_data(path: str) -> Dict[str, Dict[str, str]]:
    """Load utterance_original and utterance_amendment from the summary CSV."""
    data = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            eid = row.get("example_id", "")
            if eid:
                data[eid] = {
                    "utterance_original": row.get("utterance_original", ""),
                    "utterance_amendment": row.get("utterance_amendment", ""),
                }
    return data


# ---------------------------------------------------------------------------
# Example picking
# ---------------------------------------------------------------------------

def _format_utterance(original: str, amendment: str) -> str:
    """Join order + amendment into a readable string."""
    amendment = amendment.strip().strip('"')
    original = original.strip().strip('"')
    return f'"{original}" -> "{amendment}"'


def _pick_examples(
    matching_rows: List[Dict],
    utterance_data: Optional[Dict[str, Dict[str, str]]],
    used_ids: Set[str],
    n: int = 2,
) -> List[Dict]:
    """Pick up to n diverse examples: hardest first, then random.

    Avoids reusing example IDs already claimed by other sections.
    Returns list of dicts with keys: example_id, acc, utterance.
    """
    if not utterance_data or not matching_rows:
        return []

    viable = []
    for r in matching_rows:
        utt = utterance_data.get(r["example_id"])
        if utt and utt["utterance_original"] and utt["utterance_amendment"]:
            viable.append(r)

    if not viable:
        return []

    # 1. Hardest example (prefer unused, but fall back to used if needed)
    viable_sorted = sorted(viable, key=lambda r: r["acc_all"])
    picked = []
    hardest = None
    for r in viable_sorted:
        if r["example_id"] not in used_ids:
            hardest = r
            break
    if hardest is None:
        hardest = viable_sorted[0]

    utt = utterance_data[hardest["example_id"]]
    picked.append({
        "example_id": hardest["example_id"],
        "acc": hardest["acc_all"] * 100,
        "utterance": _format_utterance(utt["utterance_original"], utt["utterance_amendment"]),
    })
    used_ids.add(hardest["example_id"])

    if n < 2 or len(viable) < 2:
        return picked

    # 2. Random example (different from hardest, prefer unused)
    remaining = [r for r in viable
                 if r["example_id"] != hardest["example_id"]
                 and r["example_id"] not in used_ids]
    if not remaining:
        remaining = [r for r in viable if r["example_id"] != hardest["example_id"]]
    if remaining:
        chosen = random.choice(remaining)
        utt2 = utterance_data[chosen["example_id"]]
        picked.append({
            "example_id": chosen["example_id"],
            "acc": chosen["acc_all"] * 100,
            "utterance": _format_utterance(utt2["utterance_original"], utt2["utterance_amendment"]),
        })
        used_ids.add(chosen["example_id"])

    return picked


# ---------------------------------------------------------------------------
# Analysis: individual inference mapping
# ---------------------------------------------------------------------------

def compute_inference_map(
    profile_rows: List[Dict],
    utterance_data: Optional[Dict] = None,
    used_ids: Optional[Set[str]] = None,
) -> List[Dict]:
    """Table A: per-mapping row with full metrics (acc, pass@k, pass^k)."""
    if used_ids is None:
        used_ids = set()
    rows = []
    for dim, vals, inf, cat in DIM_VAL_TO_INFERENCE:
        col_dim = f"dim_{dim}"
        col_raw = dim
        matching = [r for r in profile_rows
                    if r.get(col_dim, "N/A") in vals or r.get(col_raw, "") in vals]
        n = len(matching)
        if matching:
            acc_a = np.mean([r["acc_all"] for r in matching]) * 100
            acc_f = np.mean([r["acc_flag"] for r in matching]) * 100
            pak_a = np.mean([r["pak_all"] for r in matching]) * 100
            ppk_a = np.mean([r["ppk_all"] for r in matching]) * 100
            pak_f = np.mean([r.get("pak_flag", 0) for r in matching]) * 100
            ppk_f = np.mean([r.get("ppk_flag", 0) for r in matching]) * 100
        else:
            acc_a = acc_f = pak_a = ppk_a = pak_f = ppk_f = 0

        examples = _pick_examples(matching, utterance_data, used_ids) if matching else []

        rows.append({
            "dimension": dim, "value": " / ".join(sorted(vals)),
            "inference": inf, "category": cat, "n": n,
            "acc_all": acc_a, "pak_all": pak_a, "ppk_all": ppk_a,
            "acc_flag": acc_f, "pak_flag": pak_f, "ppk_flag": ppk_f,
            "examples": examples,
        })
    return rows


# ---------------------------------------------------------------------------
# Analysis: stacked inference combos
# ---------------------------------------------------------------------------

def compute_inference_combos(
    profile_rows: List[Dict],
    min_n: int = 3,
    utterance_data: Optional[Dict] = None,
    used_ids: Optional[Set[str]] = None,
) -> List[Dict]:
    """Table B: group by distinguishing inferences, compute metrics.

    Base inferences are stripped from labels and examples merged under the
    shortened key. Returns rows sorted by all-model accuracy ascending.
    """
    if used_ids is None:
        used_ids = set()
    short_buckets: Dict[str, List[Dict]] = defaultdict(list)
    for r in profile_rows:
        combo = r.get("inference_combo", "") or "None (all explicit)"
        if combo == "None (all explicit)":
            short_buckets[combo].append(r)
            continue
        parts = [p.strip() for p in combo.split(" + ")]
        distinguishing = [p for p in parts if p not in BASE_INFERENCES]
        short_label = " + ".join(distinguishing) if distinguishing else "Base only"
        short_buckets[short_label].append(r)

    rows = []
    for short_label, members in short_buckets.items():
        if len(members) < min_n:
            continue
        is_explicit = short_label == "None (all explicit)"
        is_base_only = short_label == "Base only"
        n_dist = 0 if (is_explicit or is_base_only) else short_label.count(" + ") + 1

        acc_a = np.mean([r["acc_all"] for r in members]) * 100
        acc_f = np.mean([r["acc_flag"] for r in members]) * 100
        pak_a = np.mean([r["pak_all"] for r in members]) * 100
        ppk_a = np.mean([r["ppk_all"] for r in members]) * 100
        pak_f = np.mean([r.get("pak_flag", 0) for r in members]) * 100
        ppk_f = np.mean([r.get("ppk_flag", 0) for r in members]) * 100

        n_tpl = len(set(r["template_id"] for r in members if r.get("template_id")))
        n_recency = sum(1 for r in members if r.get("recency_heuristic"))

        examples = _pick_examples(members, utterance_data, used_ids)

        rows.append({
            "combo_short": short_label,
            "n_distinguishing": n_dist, "n": len(members),
            "acc_all": acc_a, "pak_all": pak_a, "ppk_all": ppk_a,
            "acc_flag": acc_f, "pak_flag": pak_f, "ppk_flag": ppk_f,
            "n_templates": n_tpl, "n_recency": n_recency,
            "examples": examples,
        })

    rows.sort(key=lambda r: r["acc_all"])
    return rows


# ---------------------------------------------------------------------------
# Table writers
# ---------------------------------------------------------------------------

def _fmt(v: float, n: int) -> str:
    return f"{v:.1f}" if n else "—"


def _examples_to_single_line(examples: List[Dict]) -> str:
    """Collapse examples list into a single line for the tabular files."""
    if not examples:
        return ""
    parts = []
    for ex in examples:
        parts.append(f"e.g. ({ex['acc']:.0f}% acc) {ex['utterance']}")
    return " | ".join(parts)


def _fmt_example_block(ex: Dict, label: str = "") -> str:
    """Format a single example for the readable guide."""
    prefix = f"  {label}: " if label else "  "
    return f"{prefix}({ex['acc']:.0f}% acc) {ex['utterance']}"


# ---------------------------------------------------------------------------
# Readable guide writer (non-table output for advisor)
# ---------------------------------------------------------------------------

def write_inference_guide(
    path: str,
    map_data: List[Dict],
    combo_data: List[Dict],
):
    """Write a readable (non-table) text guide for individual inferences
    and their combinations, with examples.
    """
    lines = []
    lines.append("=" * 72)
    lines.append("INFERENCE GUIDE")
    lines.append("=" * 72)
    lines.append("")
    lines.append("This document describes the inferences models must make")
    lines.append("to correctly interpret customer order amendments.")
    lines.append("")
    lines.append("For each inference (Part 1) and combination (Part 2),")
    lines.append("we show performance metrics and real examples.")
    lines.append("")
    lines.append("Metrics:")
    lines.append("  avg acc  = average accuracy across all 5 runs")
    lines.append("  pass@k   = at least one run correct (upper bound)")
    lines.append("  pass^k   = all runs correct (lower bound)")
    lines.append("  gap      = pass@k - pass^k (unreliability)")
    lines.append("  Flg      = flagship models only")
    lines.append("")
    lines.append("Structural inferences (Implicit amendment offer, Implicit")
    lines.append("operation type) are nearly universal in implicit")
    lines.append("examples and are stripped from combination labels.")
    lines.append("")

    # ---- Part 1: Individual Inferences ----
    lines.append("=" * 72)
    lines.append("PART 1: INDIVIDUAL INFERENCES")
    lines.append("=" * 72)
    lines.append("")

    current_cat = None
    for r in map_data:
        n = r["n"]
        if n == 0:
            continue

        if r["category"] != current_cat:
            current_cat = r["category"]
            lines.append(f"--- {current_cat} inferences ---")
            lines.append("")

        lines.append(f"  {r['inference']}")
        lines.append(f"    Dimension: {r['dimension']}  =  {r['value']}")
        lines.append(f"    n = {n}")
        gap_a = r["pak_all"] - r["ppk_all"]
        gap_f = r["pak_flag"] - r["ppk_flag"]
        lines.append(f"    All models:     acc {r['acc_all']:.1f}%   "
                     f"pass@k {r['pak_all']:.1f}%   "
                     f"pass^k {r['ppk_all']:.1f}%   "
                     f"gap {gap_a:.1f}%")
        lines.append(f"    Flagship:       acc {r['acc_flag']:.1f}%   "
                     f"pass@k {r['pak_flag']:.1f}%   "
                     f"pass^k {r['ppk_flag']:.1f}%   "
                     f"gap {gap_f:.1f}%")
        exs = r.get("examples", [])
        if exs:
            lines.append(f"    Examples:")
            if len(exs) >= 1:
                lines.append(f"      Hardest: ({exs[0]['acc']:.0f}% acc)")
                lines.append(f"        {exs[0]['utterance']}")
            if len(exs) >= 2:
                lines.append(f"      Another: ({exs[1]['acc']:.0f}% acc)")
                lines.append(f"        {exs[1]['utterance']}")
        lines.append("")

    # ---- Part 2: Inference Combinations ----
    lines.append("")
    lines.append("=" * 72)
    lines.append("PART 2: INFERENCE COMBINATIONS (hardest first)")
    lines.append("=" * 72)
    lines.append("")
    lines.append("Combinations are ranked by all-model accuracy (lowest = hardest).")
    lines.append("'#dist' = number of distinguishing inferences.")
    lines.append("'tpl' = unique templates   'rec' = recency-heuristic examples.")
    lines.append("")

    for i, r in enumerate(combo_data, 1):
        gap_a = r["pak_all"] - r["ppk_all"]
        gap_f = r["pak_flag"] - r["ppk_flag"]

        lines.append(f"  {i}. {r['combo_short']}")
        lines.append(f"     #dist = {r['n_distinguishing']}   "
                     f"n = {r['n']}   "
                     f"tpl = {r['n_templates']}   "
                     f"rec = {r['n_recency']}")
        lines.append(f"     All models:     acc {r['acc_all']:.1f}%   "
                     f"pass@k {r['pak_all']:.1f}%   "
                     f"pass^k {r['ppk_all']:.1f}%   "
                     f"gap {gap_a:.1f}%")
        lines.append(f"     Flagship:       acc {r['acc_flag']:.1f}%   "
                     f"pass@k {r['pak_flag']:.1f}%   "
                     f"pass^k {r['ppk_flag']:.1f}%   "
                     f"gap {gap_f:.1f}%")
        exs = r.get("examples", [])
        if exs:
            lines.append(f"     Examples:")
            if len(exs) >= 1:
                lines.append(f"       Hardest: ({exs[0]['acc']:.0f}% acc)")
                lines.append(f"         {exs[0]['utterance']}")
            if len(exs) >= 2:
                lines.append(f"       Another: ({exs[1]['acc']:.0f}% acc)")
                lines.append(f"         {exs[1]['utterance']}")
        lines.append("")

    lines.append("=" * 72)
    lines.append("END OF GUIDE")
    lines.append("=" * 72)

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  Wrote {path}")


# ---------------------------------------------------------------------------
# LaTeX guide writer
# ---------------------------------------------------------------------------

_TEX_SPECIAL = str.maketrans({
    "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_",
    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
})


def _tx(text: str) -> str:
    """Escape text for LaTeX body (not math mode)."""
    return text.translate(_TEX_SPECIAL)


def _metrics_line_tex(acc: float, pak: float, ppk: float, gap: float) -> str:
    return (f"acc~{acc:.1f}\\%\\quad "
            f"pass@k~{pak:.1f}\\%\\quad "
            f"pass\\textsuperscript{{k}}~{ppk:.1f}\\%\\quad "
            f"gap~{gap:.1f}\\%")


def _tex_example(ex: Dict) -> str:
    """Format one example for LaTeX."""
    utt = ex["utterance"]
    parts = utt.split("\" -> \"", 1)
    if len(parts) == 2:
        order = _tx(parts[0].lstrip('"'))
        amend = _tx(parts[1].rstrip('"'))
        text = f"``{order}'' $\\rightarrow$ ``{amend}''"
    else:
        text = f"``{_tx(utt.strip(chr(34)))}''"
    return f"({ex['acc']:.0f}\\% acc)~{text}"


def write_inference_guide_tex(
    path: str,
    map_data: List[Dict],
    combo_data: List[Dict],
):
    """Write a clean, space-efficient LaTeX document for the inference guide.

    Only uses packages available in TeX Live 2025 basic: geometry, fontenc,
    lmodern, microtype, booktabs, xcolor, hyperref.
    """
    L = []  # noqa: E741
    L.append(r"\documentclass[10pt,a4paper]{article}")
    L.append(r"\usepackage[margin=2.2cm]{geometry}")
    L.append(r"\usepackage[T1]{fontenc}")
    L.append(r"\usepackage{lmodern}")
    L.append(r"\usepackage{microtype}")
    L.append(r"\usepackage{booktabs}")
    L.append(r"\usepackage{xcolor}")
    L.append(r"\usepackage{hyperref}")
    L.append(r"")
    L.append(r"\definecolor{metricgray}{HTML}{555555}")
    L.append(r"")
    L.append(r"% Unnumbered sections via \section*")
    L.append(r"\pagestyle{plain}")
    L.append(r"\setlength{\parindent}{0pt}")
    L.append(r"\setlength{\parskip}{0.4ex plus 0.1ex}")
    L.append(r"")
    L.append(r"\newcommand{\infname}[1]{\medskip\noindent\textbf{#1}\par}")
    L.append(r"\newcommand{\mline}[2]{%")
    L.append(r"  \par\begingroup\small\textcolor{metricgray}{%")
    L.append(r"    \textit{#1}:~#2}\endgroup\par}")
    L.append(r"\newcommand{\exline}[2]{%")
    L.append(r"  \par\begingroup\footnotesize\textcolor{metricgray}{%")
    L.append(r"    \textit{#1}:~#2}\endgroup\par}")
    L.append(r"")
    L.append(r"\begin{document}")
    L.append(r"")
    L.append(r"\begin{center}")
    L.append(r"  {\LARGE\bfseries Inference Guide}\\[0.5em]")
    L.append(r"  {\small Mapping between dataset dimensions, linguistic inferences,")
    L.append(r"   and model performance}")
    L.append(r"\end{center}")
    L.append(r"\medskip")
    L.append(r"")
    L.append(r"{\small\noindent\textbf{Metrics.}~"
             r"\emph{acc}\,=\,average accuracy (5 runs);~"
             r"\emph{pass@k}\,=\,$\geq$1 run correct;~"
             r"\emph{pass\textsuperscript{k}}\,=\,all runs correct;~"
             r"\emph{gap}\,=\,pass@k\,$-$\,pass\textsuperscript{k} (unreliability).\\[0.3em]")
    L.append(r"\textbf{Structural inferences} (Implicit amendment offer, "
             r"Implicit operation type) are nearly universal in implicit "
             r"examples and are stripped from combination labels.}")
    L.append(r"\bigskip")
    L.append(r"")

    # ---- Part 1 ----
    L.append(r"\section*{Part 1: Individual Inferences}")
    L.append(r"")

    current_cat = None
    for r in map_data:
        n = r["n"]
        if n == 0:
            continue
        if r["category"] != current_cat:
            current_cat = r["category"]
            L.append(f"\\subsection*{{\\textit{{{current_cat} Inferences}}}}")
            L.append(r"")

        gap_a = r["pak_all"] - r["ppk_all"]
        gap_f = r["pak_flag"] - r["ppk_flag"]
        dim_str = _tx(r["dimension"])
        val_str = _tx(r["value"])

        L.append(f"\\infname{{{_tx(r['inference'])}}}")
        L.append(f"\\texttt{{{dim_str}}}\\,=\\,\\texttt{{{val_str}}}"
                 f"\\hfill $n={n}$")
        L.append(f"\\mline{{All}}{{{_metrics_line_tex(r['acc_all'], r['pak_all'], r['ppk_all'], gap_a)}}}")
        L.append(f"\\mline{{Flagship}}{{{_metrics_line_tex(r['acc_flag'], r['pak_flag'], r['ppk_flag'], gap_f)}}}")

        exs = r.get("examples", [])
        if len(exs) >= 1:
            L.append(f"\\exline{{Hardest}}{{{_tex_example(exs[0])}}}")
        if len(exs) >= 2:
            L.append(f"\\exline{{Another}}{{{_tex_example(exs[1])}}}")
        L.append(r"")

    # ---- Part 2 ----
    L.append(r"\section*{Part 2: Inference Combinations (hardest first)}")
    L.append(r"")
    L.append(r"{\small Ranked by all-model accuracy (lowest\,=\,hardest).~"
             r"\emph{tpl}\,=\,unique templates;~"
             r"\emph{rec}\,=\,recency-heuristic examples.}")
    L.append(r"\medskip")
    L.append(r"")
    L.append(r"\begin{enumerate}")

    for r in combo_data:
        gap_a = r["pak_all"] - r["ppk_all"]
        gap_f = r["pak_flag"] - r["ppk_flag"]
        label = _tx(r["combo_short"])

        L.append(f"\\item \\textbf{{{label}}}"
                 f"\\hfill {{\\small $n={r['n']}$,~"
                 f"tpl\\,=\\,{r['n_templates']},~"
                 f"rec\\,=\\,{r['n_recency']},~"
                 f"\\#{r['n_distinguishing']}~dist.}}")
        L.append(f"\\mline{{All}}{{{_metrics_line_tex(r['acc_all'], r['pak_all'], r['ppk_all'], gap_a)}}}")
        L.append(f"\\mline{{Flagship}}{{{_metrics_line_tex(r['acc_flag'], r['pak_flag'], r['ppk_flag'], gap_f)}}}")

        exs = r.get("examples", [])
        if len(exs) >= 1:
            L.append(f"\\exline{{Hardest}}{{{_tex_example(exs[0])}}}")
        if len(exs) >= 2:
            L.append(f"\\exline{{Another}}{{{_tex_example(exs[1])}}}")
        L.append(r"")

    L.append(r"\end{enumerate}")
    L.append(r"")
    L.append(r"\end{document}")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"  Wrote {path}")


def _write_aligned_txt(path: str, headers: List[str], rows: List[List[str]],
                       example_lines: Optional[List[str]] = None,
                       footer: str = ""):
    """Write an aligned text table, optionally with example lines after each row."""
    widths = [max(len(h), max((len(r[j]) for r in rows), default=0))
              for j, h in enumerate(headers)]
    hdr = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    sep = "  ".join("-" * w for w in widths)

    body_lines = []
    for i, r in enumerate(rows):
        body_lines.append("  ".join(c.ljust(w) for c, w in zip(r, widths)))
        if example_lines and i < len(example_lines) and example_lines[i]:
            body_lines.append(f"    {example_lines[i]}")

    txt = f"{hdr}\n{sep}\n" + "\n".join(body_lines) + "\n"
    if footer:
        txt += f"\n{footer}\n"
    with open(path, "w") as f:
        f.write(txt)


def _write_booktabs_tex(path: str, headers: List[str], rows: List[List[str]],
                        col_spec: str = "", caption: str = "",
                        midrule_on_col: int = -1,
                        example_lines: Optional[List[str]] = None):
    ncols = len(headers)
    if not col_spec:
        col_spec = " ".join("l" if i == 0 else "r" for i in range(ncols))
    tex_hdr = " & ".join(f"\\textbf{{{h}}}" for h in headers)
    tex_rows = []
    prev_val = None
    for i, r in enumerate(rows):
        if midrule_on_col >= 0 and r[midrule_on_col] != prev_val and prev_val is not None:
            tex_rows.append("\\midrule")
        prev_val = r[midrule_on_col] if midrule_on_col >= 0 else None
        tex_rows.append(" & ".join(r) + " \\\\")
        if example_lines and i < len(example_lines) and example_lines[i]:
            escaped = example_lines[i].replace("&", "\\&").replace("%", "\\%").replace("#", "\\#")
            tex_rows.append(
                f"    \\multicolumn{{{ncols}}}{{l}}{{\\scriptsize\\textit{{{escaped}}}}} \\\\"
            )

    tex_body = "\n    ".join(tex_rows)
    tex = (
        "\\begin{table}[ht]\n"
        "\\centering\\small\n"
        f"\\begin{{tabular}}{{{col_spec}}}\n"
        "  \\toprule\n"
        f"    {tex_hdr} \\\\\n"
        "  \\midrule\n"
        f"    {tex_body}\n"
        "  \\bottomrule\n"
        "\\end{tabular}\n"
    )
    if caption:
        tex += f"\\caption{{{caption}}}\n"
    tex += "\\end{table}\n"
    with open(path, "w") as f:
        f.write(tex)


def write_inference_map_table(path_base: str, map_data: List[Dict]):
    """Table A: individual dimension->inference mapping with full metrics."""
    headers = ["Cat.", "Dimension", "Trigger value(s)", "Inference",
               "n", "All acc%", "All p@k", "All p^k",
               "Flg acc%", "Flg p@k", "Flg p^k"]
    rows = []
    example_lines = []
    for r in map_data:
        n = r["n"]
        rows.append([
            r["category"], r["dimension"], r["value"], r["inference"],
            str(n), _fmt(r["acc_all"], n), _fmt(r["pak_all"], n),
            _fmt(r["ppk_all"], n), _fmt(r["acc_flag"], n),
            _fmt(r["pak_flag"], n), _fmt(r["ppk_flag"], n),
        ])
        exs = r.get("examples", [])
        example_lines.append(_examples_to_single_line(exs))

    _write_aligned_txt(f"{path_base}.txt", headers, rows,
                       example_lines=example_lines)
    _write_booktabs_tex(f"{path_base}.tex", headers, rows,
                        col_spec="l l l l r r r r r r r",
                        caption="Dimension values and the inferences they trigger.",
                        midrule_on_col=0,
                        example_lines=example_lines)
    print(f"  Wrote {path_base}.txt / .tex")


def write_inference_combo_table(path_base: str, combo_data: List[Dict]):
    """Table B: stacked inference combinations, hardest first."""
    headers = ["Inference combination (distinguishing only)", "#dist", "n", "tpl",
               "All acc%", "All p@k", "All p^k", "All gap",
               "Flg acc%", "Flg p@k", "Flg p^k", "Flg gap", "rec"]
    rows = []
    example_lines = []
    for r in combo_data:
        gap_a = r["pak_all"] - r["ppk_all"]
        gap_f = r["pak_flag"] - r["ppk_flag"]
        rows.append([
            r["combo_short"], str(r["n_distinguishing"]), str(r["n"]),
            str(r["n_templates"]),
            f"{r['acc_all']:.1f}", f"{r['pak_all']:.1f}",
            f"{r['ppk_all']:.1f}", f"{gap_a:.1f}",
            f"{r['acc_flag']:.1f}", f"{r['pak_flag']:.1f}",
            f"{r['ppk_flag']:.1f}", f"{gap_f:.1f}",
            str(r["n_recency"]),
        ])
        exs = r.get("examples", [])
        example_lines.append(_examples_to_single_line(exs))

    _write_aligned_txt(f"{path_base}.txt", headers, rows,
                       example_lines=example_lines,
                       footer="Structural inferences (Implicit amendment offer, "
                              "Implicit operation type) stripped from labels.\n"
                              "'Base only' = examples with only structural inferences, "
                              "no distinguishing ones.\n"
                              "'None (all explicit)' = fully explicit examples, "
                              "no inference required (baseline).\n"
                              "tpl = unique templates | rec = examples with recency_heuristic")
    _write_booktabs_tex(f"{path_base}.tex", headers, rows,
                        col_spec="l r r r r r r r r r r r r",
                        caption="Inference combinations ranked by difficulty "
                                "(base inferences stripped from labels).",
                        example_lines=example_lines)
    print(f"  Wrote {path_base}.txt / .tex")


def write_inference_combo_csv(path: str, combo_data: List[Dict]):
    """Write combo data as CSV for programmatic consumption by 4C."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "combo", "n_distinguishing", "n", "n_templates",
            "acc_all", "pak_all", "ppk_all", "gap_all",
            "acc_flag", "pak_flag", "ppk_flag", "gap_flag",
            "n_recency",
        ])
        for r in combo_data:
            gap_a = r["pak_all"] - r["ppk_all"]
            gap_f = r["pak_flag"] - r["ppk_flag"]
            writer.writerow([
                r["combo_short"], r["n_distinguishing"], r["n"],
                r["n_templates"],
                f"{r['acc_all']:.2f}", f"{r['pak_all']:.2f}",
                f"{r['ppk_all']:.2f}", f"{gap_a:.2f}",
                f"{r['acc_flag']:.2f}", f"{r['pak_flag']:.2f}",
                f"{r['ppk_flag']:.2f}", f"{gap_f:.2f}",
                r["n_recency"],
            ])
    print(f"  Wrote {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Layer 3: Hard Example Identification — "
                    "Inference mapping and combination analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--profile", required=True,
                        help="Path to hardness_profile.csv (from 4B)")
    parser.add_argument("-o", "--output-dir", required=True,
                        help="Output directory for tables")
    parser.add_argument("--summary-csv", default=None,
                        help="Path to error_details summary CSV (for utterance examples)")
    parser.add_argument("--min-n", type=int, default=3,
                        help="Minimum examples per combo to include (default: 3)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading hardness profile...")
    profile_rows = load_hardness_profile(args.profile)
    print(f"  {len(profile_rows)} examples loaded")

    utterance_data = None
    if args.summary_csv:
        print(f"Loading utterances from {args.summary_csv}...")
        utterance_data = load_utterance_data(args.summary_csv)
        print(f"  {len(utterance_data)} utterances loaded")

    used_ids: Set[str] = set()

    print("\nTable A: Dimension -> Inference mapping...")
    map_data = compute_inference_map(profile_rows, utterance_data, used_ids)
    write_inference_map_table(
        os.path.join(args.output_dir, "inference_map"), map_data)

    print("Table B: Inference combinations (hardest first)...")
    combo_data = compute_inference_combos(profile_rows, min_n=args.min_n,
                                          utterance_data=utterance_data,
                                          used_ids=used_ids)
    write_inference_combo_table(
        os.path.join(args.output_dir, "inference_combos"), combo_data)
    write_inference_combo_csv(
        os.path.join(args.output_dir, "inference_combos.csv"), combo_data)

    print("\nInference guide (readable format)...")
    write_inference_guide(
        os.path.join(args.output_dir, "inference_guide.txt"),
        map_data, combo_data)
    write_inference_guide_tex(
        os.path.join(args.output_dir, "inference_guide.tex"),
        map_data, combo_data)

    print(f"\n{len(combo_data)} combos with n >= {args.min_n}")
    print("Done.")


if __name__ == "__main__":
    main()

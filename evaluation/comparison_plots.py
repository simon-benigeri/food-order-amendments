#!/usr/bin/env python3
"""
Generate 2-panel comparison plots: Baseline (broad) vs E1 (hard-inference).

Creates three figures, each with baseline on the left and E1 on the right,
using a shared y-axis so the contrast in difficulty is visually immediate.

  Comparison A: Inference count vs accuracy (Plot 3)
  Comparison B: Implicit component count vs accuracy (Plot 4)
  Comparison C: Implicitness depth vs accuracy (Plot 5)

Usage:
    python -m evaluation.comparison_plots \
        --baseline-dir results/broad/analysis/layer2 \
        --e1-dir results/hard_inference/analysis/e1_standard/layer2 \
        -o paper_scripts/output
"""

import argparse
import os
from collections import defaultdict
from typing import Dict, List, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import numpy as np

from evaluation.layer2_plots import (
    load_hardness_profile,
    ALL_DIMS,
    _count_inferences,
    _DIM_INF,
    _ATYPE_INF,
)

IMPLICIT_VALUES = {
    "implicit", "requires_inference", "not_mentioned",
    "implicit__indirect", "implicit__that", "implicit__not_mentioned",
    "implicit__up", "implicit__down",
}

_DEPTH_MAP = {
    "N/A": 0, "explicit": 1, "explicitly_mentioned": 1,
    "implicit": 2, "requires_inference": 2, "not_mentioned": 2,
    "implicit__that": 2, "implicit__indirect": 2, "implicit__not_mentioned": 2,
    "implicit__up": 2, "implicit__down": 2,
}

_DEPTH_LABELS = {0: "N/A", 1: "Explicit", 2: "Implicit"}


def _n_implicit_dims(row: Dict, dims: List[str]) -> int:
    return sum(1 for d in dims if row.get(d, "N/A") in IMPLICIT_VALUES)


def _max_depth(row: Dict, dims: List[str]) -> int:
    return max((_DEPTH_MAP.get(row.get(d, "N/A"), 0) for d in dims), default=0)


def _plot_panel(ax, profile_rows, count_fn, xlabel, title, subtitle):
    """Plot a single line-chart panel (All models + Flagship with reliability band)."""
    buckets: Dict[int, list] = defaultdict(list)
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

    ax.fill_between(xs, ppk_all, pak_all, color="#3498db", alpha=0.15, zorder=2)
    ax.fill_between(xs, ppk_flag, pak_flag, color="#e67e22", alpha=0.15, zorder=2)
    ax.plot(xs, pak_all, color="#3498db", linewidth=0.8, linestyle=":", alpha=0.7, zorder=3)
    ax.plot(xs, ppk_all, color="#3498db", linewidth=0.8, linestyle=":", alpha=0.7, zorder=3)
    ax.plot(xs, pak_flag, color="#e67e22", linewidth=0.8, linestyle=":", alpha=0.7, zorder=3)
    ax.plot(xs, ppk_flag, color="#e67e22", linewidth=0.8, linestyle=":", alpha=0.7, zorder=3)

    ax.plot(xs, ys_all, "o-", color="#3498db", linewidth=2.5, markersize=7, zorder=5)
    ax.plot(xs, ys_flag, "s--", color="#e67e22", linewidth=2.5, markersize=7, zorder=5)

    for i, (x, n) in enumerate(zip(xs, ns)):
        y_top = max(pak_all[i], pak_flag[i])
        ax.annotate(f"n={n}", (x, y_top), textcoords="offset points",
                    xytext=(0, 8), fontsize=6.5, ha="center", fontweight="bold")

    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    if subtitle:
        ax.text(0.5, 0.97, subtitle, transform=ax.transAxes, fontsize=7.5,
                ha="center", va="top", fontstyle="italic", color="gray")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])
    ax.grid(alpha=0.3)


def make_comparison(
    baseline_rows, e1_rows, count_fn, xlabel, suptitle, out_path,
    bl_title="Broad dataset", e1_title="Hard-inference dataset",
    x_labels=None,
):
    fig, (ax_bl, ax_e1) = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)

    _plot_panel(ax_bl, baseline_rows, count_fn, xlabel,
                bl_title, None)
    _plot_panel(ax_e1, e1_rows, count_fn, xlabel,
                e1_title, None)

    ax_bl.set_ylabel("Accuracy (%)", fontsize=10)

    if x_labels:
        for ax in (ax_bl, ax_e1):
            ticks = ax.get_xticks()
            ax.set_xticklabels([x_labels.get(int(t), str(int(t))) for t in ticks])

    all_ylims = list(ax_bl.get_ylim()) + list(ax_e1.get_ylim())
    y_min = min(all_ylims)
    y_max = max(all_ylims)
    margin = (y_max - y_min) * 0.05
    shared_min = max(0, y_min - margin)
    shared_max = min(105, y_max + margin + 3)
    ax_bl.set_ylim(shared_min, shared_max)

    handles = [
        mlines.Line2D([], [], color="#3498db", linewidth=2.5, marker="o",
                      label="All models (avg acc)"),
        mlines.Line2D([], [], color="#e67e22", linewidth=2.5, marker="s",
                      linestyle="--", label="Flagship (avg acc)"),
        mpatches.Patch(color="#3498db", alpha=0.3,
                       label="All: pass$^k$ — pass@$k$"),
        mpatches.Patch(color="#e67e22", alpha=0.3,
                       label="Flag: pass$^k$ — pass@$k$"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8.5,
               framealpha=0.9, bbox_to_anchor=(0.5, -0.01))

    fig.tight_layout(rect=[0, 0.05, 1, 1.0])

    fig.savefig(f"{out_path}.png", bbox_inches="tight", dpi=300)
    fig.savefig(f"{out_path}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}.png / .pdf")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--e1-dir", required=True)
    parser.add_argument("-o", "--output-dir", required=True)
    parser.add_argument("--baseline-n-models", type=int, default=23)
    parser.add_argument("--e1-n-models", type=int, default=15)
    parser.add_argument("--baseline-n-examples", type=int, default=711)
    parser.add_argument("--e1-n-examples", type=int, default=720)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    bl_rows = load_hardness_profile(
        os.path.join(args.baseline_dir, "hardness_profile.csv"))
    e1_rows = load_hardness_profile(
        os.path.join(args.e1_dir, "hardness_profile.csv"))

    print(f"Loaded {len(bl_rows)} baseline, {len(e1_rows)} E1 rows")

    bl_title = f"Broad dataset ({args.baseline_n_examples} examples, {args.baseline_n_models} models)"
    e1_title = f"Hard-inference dataset ({args.e1_n_examples} examples, {args.e1_n_models} models)"

    make_comparison(
        bl_rows, e1_rows,
        count_fn=lambda r: _count_inferences(r, ALL_DIMS, True),
        xlabel="Total inferences (incl. structural)",
        suptitle="Accuracy by inference count",
        out_path=os.path.join(args.output_dir, "comparison_inference_count"),
        bl_title=bl_title, e1_title=e1_title,
    )

    make_comparison(
        bl_rows, e1_rows,
        count_fn=lambda r: _n_implicit_dims(r, ALL_DIMS),
        xlabel="Number of implicit components",
        suptitle="Accuracy by implicit component count",
        out_path=os.path.join(args.output_dir, "comparison_implicit_dim_count"),
        bl_title=bl_title, e1_title=e1_title,
    )

    make_comparison(
        bl_rows, e1_rows,
        count_fn=lambda r: _max_depth(r, ALL_DIMS),
        xlabel="Maximum implicitness depth",
        suptitle="Accuracy by implicitness depth",
        out_path=os.path.join(args.output_dir, "comparison_implicitness_depth"),
        bl_title=bl_title, e1_title=e1_title,
        x_labels=_DEPTH_LABELS,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Build a single overlaid plot comparing accuracy by implicit component count
for flagship models on Broad vs Targeted datasets.

Reads:
  - Broad:    results/analysis/patched_v2/layer2_performance_analysis/4_implicit_dim_count_vs_accuracy_table.txt
  - Targeted: results/hard_inference/analysis/e1_standard/layer2/4_implicit_dim_count_vs_accuracy_table.txt

Writes:
  - paper/emnlp2026/figures_paper/comparison_implicit_dim_count.pdf
  - paper/emnlp2026/figures_paper/comparison_implicit_dim_count.png

Usage:
    python paper/emnlp2026/scripts/build_comparison_figure.py
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np

ROOT = Path(__file__).resolve().parents[3]

BROAD_TXT = ROOT / "results/analysis/patched_v2/layer2_performance_analysis/4_implicit_dim_count_vs_accuracy_table.txt"
HARD_TXT = ROOT / "results/hard_inference/analysis/e1_standard/layer2/4_implicit_dim_count_vs_accuracy_table.txt"
OUTPUT_DIR = ROOT / "paper/emnlp2026/figures_paper"


def parse_table(path):
    """Parse the fixed-width table, return list of dicts."""
    rows = []
    with open(path) as f:
        lines = f.readlines()

    header_line = lines[0]
    headers = header_line.split()

    for line in lines[2:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        row = {}
        row["n_implicit"] = int(parts[0])
        row["n"] = int(parts[1])
        row["flag_acc"] = float(parts[6])
        row["flag_ppk"] = float(parts[7])
        row["flag_pak"] = float(parts[8])
        row["flag_gap"] = float(parts[9])
        rows.append(row)
    return rows


def main():
    broad = parse_table(BROAD_TXT)
    hard = parse_table(HARD_TXT)

    fig, ax = plt.subplots(1, 1, figsize=(4.5, 3.2))

    x_broad = [r["n_implicit"] for r in broad]
    x_hard = [r["n_implicit"] for r in hard]

    acc_broad = [r["flag_acc"] for r in broad]
    acc_hard = [r["flag_acc"] for r in hard]

    pak_broad = [r["flag_pak"] for r in broad]
    pak_hard = [r["flag_pak"] for r in hard]

    ppk_broad = [r["flag_ppk"] for r in broad]
    ppk_hard = [r["flag_ppk"] for r in hard]

    # Avg accuracy lines
    ax.plot(x_broad, acc_broad, "o-", color="#2171B5", linewidth=2,
            markersize=6, label="Broad (711 ex.)")
    ax.plot(x_hard, acc_hard, "s-", color="#CB181D", linewidth=2,
            markersize=6, label="Targeted (720 ex.)")

    # Reliability bands (pass^k to pass@k)
    ax.fill_between(x_broad, ppk_broad, pak_broad, alpha=0.12, color="#2171B5")
    ax.fill_between(x_hard, ppk_hard, pak_hard, alpha=0.12, color="#CB181D")

    # Annotate sample sizes
    for r in broad:
        ax.annotate(f"n={r['n']}", (r["n_implicit"], r["flag_acc"]),
                    textcoords="offset points", xytext=(0, 8),
                    fontsize=7, color="#2171B5", ha="center")
    for r in hard:
        ax.annotate(f"n={r['n']}", (r["n_implicit"], r["flag_acc"]),
                    textcoords="offset points", xytext=(0, -12),
                    fontsize=7, color="#CB181D", ha="center")

    ax.set_xlabel("Number of implicit components", fontsize=10)
    ax.set_ylabel("Flagship accuracy (%)", fontsize=10)
    ax.set_xticks(range(0, 5))
    ax.set_ylim(82, 101)
    ax.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.0f"))
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / "comparison_implicit_dim_count.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "comparison_implicit_dim_count.png", bbox_inches="tight", dpi=200)
    plt.close()

    print(f"Wrote {OUTPUT_DIR / 'comparison_implicit_dim_count.pdf'}")
    print(f"Wrote {OUTPUT_DIR / 'comparison_implicit_dim_count.png'}")


if __name__ == "__main__":
    main()

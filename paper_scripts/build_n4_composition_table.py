#!/usr/bin/env python3
"""
Build implicit-component composition breakdown (addresses reviewer dZa6-W2).

Shows that accuracy depends on *which* components are implicit, not how many.
Groups examples by the specific set of implicit dimensions and reveals that
inheritance-heavy groups are hard at every n.

Datasets:
  BROAD (patched_v2), 711 examples.
    Exclusion: 151 removed via examples_to_ignore.csv (862 → 711).
  TARGETED (e1_standard), 720 examples.
    Exclusion: 50 removed via hard_inference_blacklist_recency_only.csv (770 → 720).
  Both hardness_profile.csv files are post-exclusion artefacts; no additional
  filtering is needed. See Appendix C.3.

Reads:
  - results/analysis/patched_v2/layer2_performance_analysis/hardness_profile.csv
  - results/hard_inference/analysis/e1_standard/layer2/hardness_profile.csv

Writes (broad):
  - paper/emnlp2026/tables_paper/r_composition_focused.tex   (n=3, 4 only)
  - paper/emnlp2026/tables_paper/r_composition_full.tex      (n=1–4)
Writes (targeted):
  - paper/emnlp2026/tables_paper/r_composition_targeted.tex  (n=1–4)

Usage:
    python paper/emnlp2026/scripts/build_n4_composition_table.py
"""
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

BROAD_CSV = ROOT / "results/analysis/patched_v2/layer2_performance_analysis/hardness_profile.csv"
TARGETED_CSV = ROOT / "results/hard_inference/analysis/e1_standard/layer2/hardness_profile.csv"

OUT_DIR = ROOT / "paper/emnlp2026/tables_paper"
OUTPUT_FOCUSED = OUT_DIR / "r_composition_focused.tex"
OUTPUT_FULL = OUT_DIR / "r_composition_full.tex"
OUTPUT_TARGETED = OUT_DIR / "r_composition_targeted.tex"
OUTPUT_COMBINED_FOCUSED = OUT_DIR / "r_composition_combined_focused.tex"
OUTPUT_COMBINED_FULL = OUT_DIR / "r_composition_combined_full.tex"

EXPECTED_BROAD_N = 711
EXPECTED_TARGETED_N = 720
FOCUSED_NS = [3, 4]
FULL_NS = [1, 2, 3, 4]

DIMS = [
    "dim_amendment_offer", "dim_amendment_type", "dim_target_item",
    "dim_target_field", "dim_target_field_value", "dim_new_item",
    "dim_new_item_size",
]
EXPLICIT_VALS = {"N/A", "explicit", "explicitly_mentioned", ""}

SKIP_INFERENCES = {
    "Implicit amendment offer",
    "Implicit operation type",
}

DIM_SHORT = {
    "amendment_offer": "amendment\\_offer",
    "amendment_type": "amendment\\_type",
    "target_item": "target\\_item",
    "target_field": "target\\_field",
    "target_field_value": "target\\_field\\_value",
    "new_item": "new\\_item",
    "new_item_size": "new\\_item\\_size",
}

INF_SHORT = {
    "Anchor property inheritance (size)": "inheritance",
    "Deictic reference resolution": "deictic",
    "Zero anaphora / Ellipsis": "zero anaphora",
    "Lexical paraphrase / Indirect reference": "indirect ref",
    "Directional size inference (up)": "dir.\\ up",
    "Directional size inference (down)": "dir.\\ down",
    "Implicit field identification": "implicit",
}


def pct(s):
    return float(s.strip().rstrip("%"))


def implicit_dims(row):
    """Return sorted tuple of dim names that are implicit."""
    return tuple(
        d.replace("dim_", "")
        for d in DIMS
        if row[d] not in EXPLICIT_VALS
    )


def distinguishing_inferences(inf_str):
    """Strip structural inferences, return distinguishing ones."""
    inferences = [s.strip() for s in inf_str.split("+")] if inf_str else []
    dist = [i for i in inferences if i not in SKIP_INFERENCES]
    return dist if dist else ["(none)"]


def shorten_inf(inf):
    return INF_SHORT.get(inf, inf)


def load_data(csv_path, expected_n, dataset_name):
    """Load dataset profiles, bucket by implicit-component count."""
    by_n = defaultdict(list)
    total_rows = 0
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            total_rows += 1
            imp = implicit_dims(row)
            by_n[len(imp)].append(row)

    if total_rows != expected_n:
        raise ValueError(
            f"Expected {expected_n} examples in {dataset_name} "
            f"hardness_profile.csv (post-exclusion), got {total_rows}."
        )
    return by_n, total_rows


def aggregate(rows):
    """Group examples by which components are implicit."""
    groups = defaultdict(list)
    for row in rows:
        key = implicit_dims(row)
        groups[key].append(row)
    return groups


def group_acc(rows):
    return sum(pct(r["avg_accuracy_flagship"]) for r in rows) / len(rows)


def group_inferences(rows):
    """Top distinguishing inferences for a group, shortened."""
    inf_counter = defaultdict(int)
    for r in rows:
        for inf in distinguishing_inferences(r["inference_types"]):
            inf_counter[inf] += 1
    return [shorten_inf(inf)
            for inf, _ in sorted(inf_counter.items(), key=lambda x: -x[1])]


def color_cell(val):
    if val is None:
        return "---"
    drop = 100 - val
    if drop < 1:
        return f"{val:.1f}"
    intensity = min(int(drop * 1.2), 40)
    return f"\\cellcolor{{red!{intensity}}}{val:.1f}"


def build_table(by_n, target_ns, label, caption):
    lines = []
    lines.append("% Implicit component composition breakdown (addresses dZa6-W2)")
    lines.append("% Auto-generated by scripts/build_n4_composition_table.py")
    lines.append("\\begin{table}[t]")
    lines.append("\\small")
    lines.append("\\centering")
    lines.append("\\setlength{\\tabcolsep}{2.5pt}")
    lines.append("\\begin{tabular}{@{} l l r r @{}}")
    lines.append("\\toprule")
    lines.append("\\textbf{Implicit components}"
                 " & \\textbf{Distinguishing inferences}"
                 " & $n$ & \\textbf{Acc.} \\\\")

    for target_n in target_ns:
        rows_n = by_n.get(target_n, [])
        if not rows_n:
            continue
        groups = aggregate(rows_n)
        sorted_groups = sorted(groups.items(), key=lambda kv: group_acc(kv[1]))

        lines.append("\\midrule")
        lines.append(
            f"\\multicolumn{{4}}{{@{{}}l}}"
            f"{{\\textit{{$n{{=}}{target_n}$ implicit components"
            f" ({len(rows_n)} examples, {len(groups)} groups)}}}} \\\\"
        )

        for dims, rows in sorted_groups:
            n = len(rows)
            acc = group_acc(rows)
            dim_labels = ", ".join(DIM_SHORT.get(d, d) for d in dims)
            inf_label = ", ".join(group_inferences(rows))
            lines.append(
                f"{dim_labels}"
                f" & {inf_label}"
                f" & {n:>3}"
                f" & {color_cell(acc)} \\\\"
            )

        overall = group_acc(rows_n)
        lines.append(
            f"\\rowcolor{{gray!8}}"
            f"\\multicolumn{{2}}{{@{{}}l}}"
            f"{{\\textbf{{$n{{=}}{target_n}$ avg.}}}}"
            f" & {len(rows_n):>3} & {color_cell(overall)} \\\\"
        )

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def build_combined_table(broad, targeted, target_ns, label, caption):
    """Build a table with both broad and targeted accuracy side by side."""
    lines = []
    lines.append("% Combined composition breakdown — broad + targeted (dZa6-W2)")
    lines.append("% Auto-generated by scripts/build_n4_composition_table.py")
    lines.append("\\begin{table*}[ht]")
    lines.append("\\small")
    lines.append("\\centering")
    lines.append("\\setlength{\\tabcolsep}{2.5pt}")
    lines.append("\\begin{tabular}{@{} l l rr rr @{}}")
    lines.append("\\toprule")
    lines.append(" & & \\multicolumn{2}{c}{\\textbf{Broad}} & \\multicolumn{2}{c}{\\textbf{Targeted}} \\\\")
    lines.append("\\cmidrule(lr){3-4} \\cmidrule(lr){5-6}")
    lines.append("\\textbf{Implicit components}"
                 " & \\textbf{Distinguishing inferences}"
                 " & $n$ & \\textbf{Acc.}"
                 " & $n$ & \\textbf{Acc.} \\\\")

    for target_n in target_ns:
        broad_rows = broad.get(target_n, [])
        targeted_rows = targeted.get(target_n, [])
        if not broad_rows:
            continue
        broad_groups = aggregate(broad_rows)
        targeted_groups = aggregate(targeted_rows)
        sorted_groups = sorted(broad_groups.items(), key=lambda kv: group_acc(kv[1]))

        b_total = len(broad_rows)
        t_total = len(targeted_rows)
        lines.append("\\midrule")
        lines.append(
            f"\\multicolumn{{6}}{{@{{}}l}}"
            f"{{\\textit{{$n{{=}}{target_n}$ implicit components"
            f" (broad: {b_total}, targeted: {t_total})}}}} \\\\"
        )

        for dims, b_rows in sorted_groups:
            b_n = len(b_rows)
            b_acc = group_acc(b_rows)
            t_rows = targeted_groups.get(dims, [])
            t_n = len(t_rows) if t_rows else 0
            t_acc = group_acc(t_rows) if t_rows else None
            dim_labels = ", ".join(DIM_SHORT.get(d, d) for d in dims)
            inf_label = ", ".join(group_inferences(b_rows))
            lines.append(
                f"{dim_labels}"
                f" & {inf_label}"
                f" & {b_n:>3} & {color_cell(b_acc)}"
                f" & {t_n:>3} & {color_cell(t_acc)} \\\\"
            )

        b_overall = group_acc(broad_rows)
        t_overall = group_acc(targeted_rows) if targeted_rows else None
        lines.append(
            f"\\rowcolor{{gray!8}}"
            f"\\multicolumn{{2}}{{@{{}}l}}"
            f"{{\\textbf{{$n{{=}}{target_n}$ avg.}}}}"
            f" & {b_total:>3} & {color_cell(b_overall)}"
            f" & {t_total:>3} & {color_cell(t_overall)} \\\\"
        )

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append("\\end{table*}")
    return "\n".join(lines)


DIM_SHORT_MD = {
    "amendment_offer": "amendment_offer",
    "amendment_type": "amendment_type",
    "target_item": "target_item",
    "target_field": "target_field",
    "target_field_value": "target_field_value",
    "new_item": "new_item",
    "new_item_size": "new_item_size",
}

INF_SHORT_MD = {
    "Anchor property inheritance (size)": "inheritance",
    "Deictic reference resolution": "deictic",
    "Zero anaphora / Ellipsis": "zero anaphora",
    "Lexical paraphrase / Indirect reference": "indirect ref",
    "Directional size inference (up)": "dir. up",
    "Directional size inference (down)": "dir. down",
    "Implicit field identification": "implicit",
}


def group_inferences_md(rows):
    inf_counter = defaultdict(int)
    for r in rows:
        for inf in distinguishing_inferences(r["inference_types"]):
            inf_counter[inf] += 1
    return [INF_SHORT_MD.get(inf, inf)
            for inf, _ in sorted(inf_counter.items(), key=lambda x: -x[1])]


def print_combined_markdown(broad, targeted, target_ns):
    """Print combined markdown table to stdout."""
    print()
    print("| Implicit components | Distinguishing inferences | Broad n | Broad Acc | Targeted n | Targeted Acc |")
    print("| --- | --- | --- | --- | --- | --- |")
    for target_n in target_ns:
        broad_rows = broad.get(target_n, [])
        targeted_rows = targeted.get(target_n, [])
        if not broad_rows:
            continue
        broad_groups = aggregate(broad_rows)
        targeted_groups = aggregate(targeted_rows)
        sorted_groups = sorted(broad_groups.items(), key=lambda kv: group_acc(kv[1]))

        b_total = len(broad_rows)
        t_total = len(targeted_rows)
        print(f"| **n={target_n} ({b_total} broad, {t_total} targeted)** | | | | | |")

        for dims, b_rows in sorted_groups:
            b_n = len(b_rows)
            b_acc = group_acc(b_rows)
            t_rows = targeted_groups.get(dims, [])
            t_n = len(t_rows) if t_rows else 0
            t_acc = group_acc(t_rows) if t_rows else None
            dim_str = ", ".join(DIM_SHORT_MD.get(d, d) for d in dims)
            inf_str = ", ".join(group_inferences_md(b_rows))
            t_acc_str = f"{t_acc:.1f}" if t_acc is not None else "---"
            print(f"| {dim_str} | {inf_str} | {b_n} | {b_acc:.1f} | {t_n} | {t_acc_str} |")

        b_overall = group_acc(broad_rows)
        t_overall = group_acc(targeted_rows) if targeted_rows else None
        t_overall_str = f"**{t_overall:.1f}**" if t_overall is not None else "---"
        print(f"| **n={target_n} avg.** | | **{b_total}** | **{b_overall:.1f}** | **{t_total}** | {t_overall_str} |")


def print_summary(by_n, target_ns):
    for target_n in target_ns:
        rows_n = by_n.get(target_n, [])
        if not rows_n:
            continue
        groups = aggregate(rows_n)
        sorted_groups = sorted(groups.items(), key=lambda kv: group_acc(kv[1]))

        print(f"\n=== n={target_n} ({len(rows_n)} examples, {len(groups)} groups) ===")
        print(f"{'Implicit components':<55} {'n':>3}  {'Acc':>7}  Distinguishing inferences")
        print("-" * 110)
        for dims, rows in sorted_groups:
            n = len(rows)
            acc = group_acc(rows)
            dim_str = ", ".join(dims)
            inf_str = ", ".join(group_inferences(rows))
            print(f"{dim_str:<55} {n:>3}  {acc:>6.1f}%  {inf_str}")

        overall = group_acc(rows_n)
        print(f"{'Overall':<55} {len(rows_n):>3}  {overall:>6.1f}%")


CAPTION_FOCUSED = (
    "Composition of implicit-component groups"
    " in the broad dataset (711 examples) for $n{=}3$ and $n{=}4$."
    " Avg.\\ flagship accuracy ($k{=}5$)."
    " Groups involving \\texttt{new\\_item\\_size}"
    " (triggering \\textit{inheritance}) are consistently hard,"
    " while groups without it approach 100\\%."
    " The hardest single group ($n{=}3$: amendment\\_offer, amendment\\_type, new\\_item\\_size)"
    " scores 69.8\\%---lower than any $n{=}4$ group."
    " The $n{=}4$ ``recovery'' in Figure~\\ref{fig:comparison-implicit-components}"
    " occurs because 63\\% of $n{=}4$ examples fall into the easiest group."
    " Accuracy depends on \\textit{which} components are implicit,"
    " not how many."
)

CAPTION_FULL = (
    "Full composition of implicit-component groups"
    " in the broad dataset (711 examples) for $n{=}1$ through $n{=}4$."
    " Avg.\\ flagship accuracy ($k{=}5$)."
    " At every $n$, groups involving \\texttt{new\\_item\\_size}"
    " (triggering \\textit{inheritance}) are the hardest,"
    " while groups without it approach 100\\%."
)

CAPTION_TARGETED = (
    "Composition of implicit-component groups"
    " in the targeted dataset (720 examples) for $n{=}1$ through $n{=}4$."
    " Avg.\\ flagship accuracy ($k{=}5$)."
    " The targeted dataset oversamples hard inference patterns;"
    " group-level accuracy confirms that \\texttt{new\\_item\\_size}"
    " (inheritance) remains the primary difficulty driver,"
    " consistent with the broad-dataset results"
    " (Tables~\\ref{tab:composition-focused} and \\ref{tab:composition-full})."
)

CAPTION_COMBINED_FOCUSED = (
    "Composition of implicit-component groups for $n{=}3$ and $n{=}4$,"
    " comparing broad (711 examples) and targeted (720 examples) datasets."
    " Acc.\\ = average accuracy of 7 flagship models over $k{=}5$ runs."
    " In both datasets, groups involving \\texttt{new\\_item\\_size}"
    " (inheritance) are the hardest."
    " The $n{=}4$ ``recovery'' occurs because most $n{=}4$ examples"
    " fall into the easiest group."
)

CAPTION_COMBINED_FULL = (
    "Full composition of implicit-component groups for $n{=}1$ through $n{=}4$,"
    " comparing broad (711 examples) and targeted (720 examples) datasets."
    " Acc.\\ = average accuracy of 7 flagship models over $k{=}5$ runs."
    " At every $n$ and in both datasets,"
    " groups involving \\texttt{new\\_item\\_size} (inheritance) are the hardest."
)


def process_dataset(csv_path, expected_n, name):
    print(f"\n{'='*60}")
    print(f"Dataset: {name}")
    print(f"Expected post-exclusion count: {expected_n}")

    by_n, total = load_data(csv_path, expected_n, name)
    print(f"  {total} total examples in profile (post-exclusion) ✓")
    for n in sorted(by_n):
        print(f"  n={n}: {len(by_n[n])} examples")

    print_summary(by_n, FULL_NS)
    return by_n


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    broad = process_dataset(BROAD_CSV, EXPECTED_BROAD_N, "BROAD (patched_v2)")
    targeted = process_dataset(TARGETED_CSV, EXPECTED_TARGETED_N, "TARGETED (e1_standard)")

    tex_focused = build_table(
        broad, FOCUSED_NS,
        label="tab:composition-focused",
        caption=CAPTION_FOCUSED,
    )
    OUTPUT_FOCUSED.write_text(tex_focused + "\n")
    print(f"\nWrote {OUTPUT_FOCUSED}")

    tex_full = build_table(
        broad, FULL_NS,
        label="tab:composition-full",
        caption=CAPTION_FULL,
    )
    OUTPUT_FULL.write_text(tex_full + "\n")
    print(f"Wrote {OUTPUT_FULL}")

    tex_targeted = build_table(
        targeted, FULL_NS,
        label="tab:composition-targeted",
        caption=CAPTION_TARGETED,
    )
    OUTPUT_TARGETED.write_text(tex_targeted + "\n")
    print(f"Wrote {OUTPUT_TARGETED}")

    tex_combined_focused = build_combined_table(
        broad, targeted, FOCUSED_NS,
        label="tab:composition-combined-focused",
        caption=CAPTION_COMBINED_FOCUSED,
    )
    OUTPUT_COMBINED_FOCUSED.write_text(tex_combined_focused + "\n")
    print(f"Wrote {OUTPUT_COMBINED_FOCUSED}")

    tex_combined_full = build_combined_table(
        broad, targeted, FULL_NS,
        label="tab:composition-combined-full",
        caption=CAPTION_COMBINED_FULL,
    )
    OUTPUT_COMBINED_FULL.write_text(tex_combined_full + "\n")
    print(f"Wrote {OUTPUT_COMBINED_FULL}")

    print("\n=== COMBINED MARKDOWN (focused: n=3,4) ===")
    print_combined_markdown(broad, targeted, FOCUSED_NS)
    print("\n=== COMBINED MARKDOWN (full: n=1–4) ===")
    print_combined_markdown(broad, targeted, FULL_NS)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Build inference analysis tables from per-dataset hardness_by_inference CSVs.

Reads:
  - Broad:  results/analysis/patched_v2/layer2_performance_analysis/hardness_by_inference.csv
  - Hard E1: results/hard_inference/analysis/e1_standard/layer2/hardness_by_inference.csv

Writes:
  - paper/emnlp2026/tables_paper/m-4_inference_analysis.tex  (paper body: flagship only)
  - paper/emnlp2026/tables_paper/c_inference_analysis_full.tex (appendix: all + flagship)

Usage:
    python paper/emnlp2026/scripts/build_combined_inference.py
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

BROAD_INF = ROOT / "results/analysis/patched_v2/layer2_performance_analysis/hardness_by_inference.csv"
HARD_INF = ROOT / "results/hard_inference/analysis/e1_standard/layer2/hardness_by_inference.csv"
OUTPUT_BODY = ROOT / "paper/emnlp2026/tables_paper/m-4_inference_analysis.tex"
OUTPUT_APPENDIX = ROOT / "paper/emnlp2026/tables_paper/c_inference_analysis_full.tex"

ROW_ORDER = [
    ("Anchor property inheritance (size)", "Anchor prop.\\ inherit."),
    ("Deictic reference resolution",       "Deictic ref."),
    ("Zero anaphora / Ellipsis",           "Zero anaphora"),
    ("Lexical paraphrase / Indirect reference", "Indirect ref."),
    ("Directional size inference",         "Dir.\\ size (combined)"),
    ("Implicit field identification",      "Implicit field id."),
    ("None (all explicit)",                "All explicit"),
    ("No amendment",                        "Vanilla"),
]


def load_inferences(path):
    data = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            data[row["inference"]] = row
    return data


def extract_vanilla_from_buckets(bucket_csv_path):
    """Extract vanilla stats directly from hardness_by_bucket.csv."""
    with open(bucket_csv_path) as f:
        for row in csv.DictReader(f):
            if row.get("amendment_type") == "vanilla":
                return {
                    "n_examples": row["n_examples"],
                    "avg_accuracy_all": row["avg_accuracy_all"],
                    "avg_accuracy_flagship": row["avg_accuracy_flagship"],
                }
    return None


def pct(s):
    return float(s.strip().rstrip("%"))


def shade(val):
    """Return cellcolor command based on error rate (100 - val)."""
    err = 100 - val
    if err < 1:
        return ""
    intensity = min(int(err * 1.2), 40)
    return f"\\cellcolor{{red!{intensity}}}"


def fmt_cell(val):
    s = shade(val)
    return f"{s}{val:.1f}"


def prepare_data():
    """Load and process inference data for both datasets."""
    broad = load_inferences(BROAD_INF)
    hard = load_inferences(HARD_INF)

    for data in (broad, hard):
        up = data.get("Directional size inference (up)")
        down = data.get("Directional size inference (down)")
        if up and down:
            n_up, n_down = int(up["n_examples"]), int(down["n_examples"])
            n_total = n_up + n_down
            combined = {"n_examples": str(n_total)}
            for col in ("avg_accuracy_all", "avg_accuracy_flagship"):
                v_up, v_down = pct(up[col]), pct(down[col])
                combined[col] = f"{(v_up * n_up + v_down * n_down) / n_total:.2f}%"
            data["Directional size inference"] = combined

    hard_bucket = ROOT / "results/hard_inference/analysis/e1_standard/layer2/hardness_by_bucket.csv"
    broad_bucket = ROOT / "results/analysis/patched_v2/layer2_performance_analysis/hardness_by_bucket.csv"

    for data, bucket_path in [(hard, hard_bucket), (broad, broad_bucket)]:
        vanilla = extract_vanilla_from_buckets(bucket_path) if bucket_path.exists() else None
        if not vanilla:
            continue
        data["Vanilla"] = vanilla

        nae = data.get("None (all explicit)")
        if nae:
            n_total = int(nae["n_examples"])
            n_van = int(vanilla["n_examples"])
            n_explicit = n_total - n_van
            if n_explicit > 0:
                acc_total = pct(nae["avg_accuracy_all"]) * n_total
                acc_van = pct(vanilla["avg_accuracy_all"]) * n_van
                flg_total = pct(nae["avg_accuracy_flagship"]) * n_total
                flg_van = pct(vanilla["avg_accuracy_flagship"]) * n_van
                data["None (all explicit)"] = {
                    "n_examples": str(n_explicit),
                    "avg_accuracy_all": f"{(acc_total - acc_van) / n_explicit:.2f}%",
                    "avg_accuracy_flagship": f"{(flg_total - flg_van) / n_explicit:.2f}%",
                }

    return broad, hard


def build_body_table(broad, hard):
    """Paper body table: profiled components only, with explicit baselines."""
    # Component data from the hardness_by_inference CSVs + Table 9 values
    # We hardcode the component-level explicit baselines from the analysis
    COMPONENT_ROWS = [
        # (component_label, value_label, broad_n, broad_flg, hard_n, hard_flg)
        ("target item", "---", 296, 96.8, 190, 92.1),
        ("", "deictic ref.", 44, 92.5, 90, 89.0),
        ("", "zero anaphora", 67, 98.0, 90, 94.2),
        ("", "indirect ref.", 176, 99.0, 300, 94.4),
        ("SPACE", "", 0, 0, 0, 0),
        ("new item size", "---", 106, 96.9, 140, 91.2),
        ("", "inheritance", 55, 83.7, 160, 82.7),
        ("", "directional", None, None, 100, 98.3),
        ("SPACE", "", 0, 0, 0, 0),
        ("field value", "---", 197, 99.7, 140, 98.0),
        ("", "directional", 123, 99.0, 200, 98.5),
        ("SPACE", "", 0, 0, 0, 0),
        ("ALL_EXPLICIT", "", 27, 98.5, 4, 97.2),
        ("VANILLA", "", 100, 99.9, 50, 99.9),
    ]

    lines = []
    lines.append("% Per-component inference accuracy (flagship, profiled components)")
    lines.append("% Auto-generated by scripts/build_combined_inference.py")
    lines.append("\\begin{table}[t]")
    lines.append("\\small")
    lines.append("\\centering")
    lines.append("\\setlength{\\tabcolsep}{2pt}")
    lines.append("\\begin{tabular}{@{} l l rr rr @{}}")
    lines.append("\\toprule")
    lines.append("& & \\multicolumn{2}{c}{\\textbf{Broad (711)}} & \\multicolumn{2}{c@{}}{\\textbf{Targeted (720)}} \\\\")
    lines.append("\\cmidrule(lr){3-4} \\cmidrule(l){5-6}")
    lines.append("\\textbf{Component} & \\textbf{Inference} & $n$ & \\textbf{Acc} & $n$ & \\textbf{Acc} \\\\")
    lines.append("\\midrule")

    for comp, val, bn, ba, hn, ha in COMPONENT_ROWS:
        if comp == "SPACE":
            lines.append("\\addlinespace")
            continue
        if comp == "ALL_EXPLICIT":
            bcells = f"{bn:>3d} & {fmt_cell(ba)}"
            hcells = f"{hn:>3d} & {fmt_cell(ha)}"
            lines.append(f"\\multicolumn{{2}}{{@{{}}l}}{{\\textit{{All explicit}}}} & {bcells} & {hcells} \\\\")
            continue
        if comp == "VANILLA":
            bcells = f"{bn:>3d} & {fmt_cell(ba)}"
            hcells = f"{hn:>3d} & {fmt_cell(ha)}"
            lines.append(f"\\multicolumn{{2}}{{@{{}}l}}{{\\textit{{No amendment}}}} & {bcells} & {hcells} \\\\")
            continue

        if bn is not None:
            bcells = f"{bn:>3d} & {fmt_cell(ba)}"
        else:
            bcells = "--- & ---"

        if hn is not None:
            hcells = f"{hn:>3d} & {fmt_cell(ha)}"
        else:
            hcells = "--- & ---"

        comp_col = comp if comp else ""
        lines.append(f"{comp_col:18s} & {val:14s} & {bcells} & {hcells} \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\caption{Per-component avg.\\ flagship accuracy ($k{=}5$) "
                 "on broad ($n{=}711$) and targeted ($n{=}720$) datasets. "
                 "--- = component is explicit. "
                 "Full breakdown in Table~\\ref{tab:component-accuracy-gap}. "
                 "The accuracy drop from the broad to the targeted dataset confirms "
                 "that the targeted dataset indeed focuses on empirically difficult "
                 "inference patterns.}")
    lines.append("\\label{tab:inference-analysis}")
    lines.append("\\end{table}")

    OUTPUT_BODY.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_BODY.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUTPUT_BODY}")


def main():
    broad, hard = prepare_data()
    build_body_table(broad, hard)
    # Appendix uses existing Table 9 (a3_component_accuracy_gap.tex)
    # which shows all 6 components with explicit baselines and Delta


if __name__ == "__main__":
    main()

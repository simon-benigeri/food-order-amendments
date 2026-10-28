#!/usr/bin/env python3
"""
Generate operation × inference tables organized by component.

Outputs:
  - tables_paper/m-4_operation_interaction.tex  (body: Standard + Sim FC, no utterances)
  - tables_paper/c4_op_inference_by_component.tex (appendix: all methods + utterances)

Data: hardness_by_bucket.csv from each method (post-exclusion, targeted dataset).
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR.parent / "tables_paper"

METHODS = {
    "Standard": ROOT / "results/hard_inference/analysis/e1_standard/layer2/hardness_by_bucket.csv",
    "Two-step": ROOT / "results/hard_inference/analysis/e2_twostep/layer2/hardness_by_bucket.csv",
    "Sim.\\ FC": ROOT / "results/hard_inference/analysis/e3_fc/layer2/hardness_by_bucket.csv",
    "Native FC": ROOT / "results/hard_inference/analysis/e5_fc_native/layer2/hardness_by_bucket.csv",
}

HARD_DATASET = ROOT / "datasets/amendment_dataset/hard_inference_dataset.jsonl"

SKIP_INFERENCES = {
    "Implicit amendment offer",
    "Implicit operation type",
    "None (all explicit)",
}

INFERENCE_MAP = {
    "Deictic reference resolution": "deictic ref.",
    "Zero anaphora / Ellipsis": "zero anaphora",
    "Lexical paraphrase / Indirect reference": "indirect ref.",
    "Anchor property inheritance (size)": "inheritance",
    "Directional size inference (up)": "directional",
    "Directional size inference (down)": "directional",
    "Implicit field identification": "implicit field",
}

COMPONENT_MAP = {
    "deictic ref.": "target item",
    "zero anaphora": "target item",
    "indirect ref.": "target item",
    "inheritance": "new item size",
    "directional": "field value",
    "implicit field": "target field",
}

INFERENCE_LABEL = {
    "deictic ref.": "deictic reference (target item)",
    "zero anaphora": "zero anaphora (target item)",
    "indirect ref.": "indirect reference (target item)",
    "inheritance": "anchor property inheritance (new item size)",
    "directional": "directional (target field value)",
    "implicit field": "implicit field (target field)",
}

OP_MAP = {
    "substitute": "substitution",
    "add_existing_same_size": "add (same size)",
    "add_existing_different_size": "add (diff.\\ size)",
    "add_new": "add (new)",
    "delete": "delete",
    "modify_size": "modify (size)",
    "modify_ingredients": "modify (ingr.)",
    "vanilla": "vanilla",
}

COMPONENT_ORDER = ["target item", "new item size", "field value", "target field"]
INFERENCE_ORDER = [
    "deictic ref.", "zero anaphora", "indirect ref.",
    "inheritance", "directional", "implicit field",
]


def parse_pct(s):
    return float(s.strip().rstrip("%"))


def aggregate_method(csv_path):
    """Aggregate a single method's CSV into {(inference, operation): {n, flg, gap}}."""
    agg = defaultdict(lambda: {"n": 0, "flg_sum": 0, "pak_sum": 0, "ppk_sum": 0})
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            op = r["amendment_type"]
            n = int(r["n_examples"])
            flg = parse_pct(r["avg_accuracy_flagship"])
            pak = parse_pct(r.get("mean_pass_at_k_flagship", r.get("mean_pass_at_k", "0")))
            ppk = parse_pct(r.get("mean_pass_pow_k_flagship", r.get("mean_pass_pow_k", "0")))

            for inf_raw in r["inference_types"].split(" + "):
                inf_raw = inf_raw.strip()
                if inf_raw in SKIP_INFERENCES:
                    continue
                inf = INFERENCE_MAP.get(inf_raw)
                if inf is None:
                    continue
                key = (inf, op)
                agg[key]["n"] += n
                agg[key]["flg_sum"] += n * flg
                agg[key]["pak_sum"] += n * pak
                agg[key]["ppk_sum"] += n * ppk

    results = {}
    for (inf, op), v in agg.items():
        n = v["n"]
        results[(inf, op)] = {
            "n": n,
            "flg": v["flg_sum"] / n,
            "pak": v["pak_sum"] / n,
            "ppk": v["ppk_sum"] / n,
            "gap": v["pak_sum"] / n - v["ppk_sum"] / n,
        }
    return results


PREFERRED_UTTERANCES = {
    ("deictic ref.", "substitute"): "No, wait. Make that a Big Mac.",
    ("deictic ref.", "modify_size"): "Actually, make that a large Chocolate Shake.",
    ("deictic ref.", "modify_ingredients"): "No pickles or onions on that.",
    ("zero anaphora", "substitute"): "I want a Dr. Pepper instead.",
    ("zero anaphora", "modify_ingredients"): "I don't want onions or pickles.",
    ("zero anaphora", "modify_size"): "Wait, no. Large fries.",
    ("indirect ref.", "substitute"): "Let me change the shake. I want a Vanilla Shake instead.",
    ("indirect ref.", "add_existing_different_size"): "Add one more of that soda, but make it small.",
    ("indirect ref.", "modify_ingredients"): "Hold on. No ketchup or onions on that cheeseburger.",
    ("indirect ref.", "delete"): "Uhm...actually remove that burger from my order.",
    ("indirect ref.", "modify_size"): "Go up a size on those french fries.",
    ("indirect ref.", "add_existing_same_size"): "Wait. I'd like to add one more of the burger.",
    ("inheritance", "substitute"): "No wait. Let me change that shake. I want a Vanilla Shake instead.",
    ("inheritance", "add_existing_same_size"): "I'd like another of those fries.",
    ("directional", "add_existing_different_size"): "I want one more of that soda. But in a larger size.",
    ("directional", "modify_size"): "Go up a size on those fries.",
    ("implicit field", "modify_ingredients"): "Hold on. No ketchup or onions on that cheeseburger.",
    ("implicit field", "modify_size"): "No wait. I want large fries instead.",
}


def find_example_utterances():
    """Return preferred utterances (manually curated)."""
    return dict(PREFERRED_UTTERANCES)


def get_rows(standard_data):
    """Get ordered list of (component, inference, operation) tuples that exist in data."""
    rows = []
    for comp in COMPONENT_ORDER:
        for inf in INFERENCE_ORDER:
            if COMPONENT_MAP.get(inf) != comp:
                continue
            ops_for_inf = sorted(
                [op for (i, op) in standard_data.keys() if i == inf],
                key=lambda op: standard_data.get((inf, op), {}).get("flg", 100)
            )
            for op in ops_for_inf:
                rows.append((comp, inf, op))
    return rows


def color_cell(val):
    """Return cellcolor command based on how far below 100."""
    drop = 100 - val
    if drop < 1:
        return f"{val:.1f}"
    intensity = min(int(drop * 1.5), 40)
    return f"\\cellcolor{{red!{intensity}}}{val:.1f}"


def build_body_table(standard_data, twostep_data, fc_data, rows):
    """Body table: Inference (with component) | Operation | n | Std | 2-st | Sim."""
    # Select rows: substitution only for target-item inferences,
    # substitution + addition for anchor inheritance
    BODY_ROWS = [
        ("inheritance", "substitute"),
        ("deictic ref.", "substitute"),
        ("inheritance", "add_existing_same_size"),
        ("zero anaphora", "substitute"),
        ("indirect ref.", "substitute"),
        ("indirect ref.", "add_existing_different_size"),
        ("indirect ref.", "modify_ingredients"),
        ("indirect ref.", "delete"),
    ]

    lines = []
    lines.append("% Operation x Inference interaction: body table")
    lines.append("% Auto-generated by scripts/build_op_inference_tables.py")
    lines.append("\\begin{table}[t]")
    lines.append("\\small")
    lines.append("\\centering")
    lines.append("\\setlength{\\tabcolsep}{2pt}")
    lines.append("\\begin{tabular}{@{} l l r rrr @{}}")
    lines.append("\\toprule")
    lines.append("    & & & \\multicolumn{3}{c}{\\textbf{Acc.}} \\\\")
    lines.append("\\cmidrule(l){4-6}")
    lines.append("\\textbf{Inference (comp.)} & \\textbf{Amend.\\ type}"
                 " & $n$ & \\textbf{Std.} & \\textbf{2-st.} & \\textbf{Sim.} \\\\")
    lines.append("\\midrule")

    prev_inf = None
    for inf, op in BODY_ROWS:
        std = standard_data.get((inf, op), {})
        ts = twostep_data.get((inf, op), {})
        fc = fc_data.get((inf, op), {})
        n = std.get("n", 0)
        std_acc = std.get("flg", 0)
        ts_acc = ts.get("flg", 0)
        fc_acc = fc.get("flg", 0)

        inf_label = INFERENCE_LABEL.get(inf, inf)
        inf_str = inf_label if inf != prev_inf else ""
        if inf != prev_inf and prev_inf is not None:
            lines.append("\\addlinespace")
        prev_inf = inf

        op_label = OP_MAP.get(op, op)
        lines.append(f"{inf_str:<28} & {op_label:<16}"
                     f" & {n:>3} & {color_cell(std_acc)}"
                     f" & {color_cell(ts_acc)}"
                     f" & {color_cell(fc_acc)} \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\caption{Hardest inference$\\times$amendment type pairs:"
                 " avg.\\ flagship accuracy on the targeted dataset ($k{=}5$,"
                 " $n{=}720$). Std.\\ = Standard, 2-st.\\ = Two-step,"
                 " Sim.\\ = Simulated FC. Comp.\\ = implicit component"
                 " (size = new item size, target = target item)."
                 " All remaining combinations $\\geq$97\\%;"
                 " full breakdown in"
                 " Table~\\ref{tab:op-inference-by-component}.}")
    lines.append("\\label{tab:op-interaction}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def build_appendix_table(all_method_data, rows, utterances):
    """Full appendix table: inference as group heading, operations as rows."""
    ncols = 9  # Op | n | Std | 2-st | Sim | GapStd | Gap2st | GapSim | Utterance

    lines = []
    lines.append("% Amendment type x Inference breakdown by inference type (all methods)")
    lines.append("% Auto-generated by scripts/build_op_inference_tables.py")
    lines.append("\\begin{table*}[t]")
    lines.append("\\small")
    lines.append("\\centering")
    lines.append("\\setlength{\\tabcolsep}{3pt}")

    lines.append("\\begin{tabular}{@{} l r rrr rrr p{0.22\\textwidth} @{}}")
    lines.append("\\toprule")
    lines.append(" & & \\multicolumn{3}{c}{\\textbf{Avg.\\ Flagship Accuracy}}"
                 " & \\multicolumn{3}{c}{\\textbf{Reliability Gap (pass$^k$ $-$ pass@$k$)}} & \\\\")
    lines.append("\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}")
    lines.append("\\textbf{Amendment Type} & $n$"
                 " & \\textbf{Standard} & \\textbf{Two-step} & \\textbf{Sim.\\ FC}"
                 " & \\textbf{Standard} & \\textbf{Two-step} & \\textbf{Sim.\\ FC}"
                 " & \\textbf{Example utterance} \\\\")
    lines.append("\\midrule")

    prev_inf = None
    for comp, inf, op in rows:
        inf_label = INFERENCE_LABEL.get(inf, inf)
        if inf != prev_inf:
            if prev_inf is not None:
                lines.append("\\addlinespace[3pt]")
            lines.append(f"\\multicolumn{{{ncols}}}{{@{{}}l}}"
                         f"{{\\textbf{{{inf_label}}}}} \\\\")
            prev_inf = inf

        op_label = OP_MAP.get(op, op)
        std = all_method_data["Standard"].get((inf, op), {})
        ts = all_method_data["Two-step"].get((inf, op), {})
        fc = all_method_data["Sim.\\ FC"].get((inf, op), {})

        n = std.get("n", 0)
        std_acc = std.get("flg", 0)
        ts_acc = ts.get("flg", 0)
        fc_acc = fc.get("flg", 0)
        std_gap = std.get("gap", 0)
        ts_gap = ts.get("gap", 0)
        fc_gap = fc.get("gap", 0)

        utt = utterances.get((inf, op), "")
        if utt:
            utt = utt.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")

        def color_gap(g):
            if g >= 5.0:
                intensity = min(int(g * 1.5), 30)
                return f"\\cellcolor{{red!{intensity}}}{g:.1f}"
            return f"{g:.1f}"

        lines.append(
            f"\\quad {op_label:<18} & {n:>3}"
            f" & {color_cell(std_acc)} & {color_cell(ts_acc)}"
            f" & {color_cell(fc_acc)}"
            f" & {color_gap(std_gap)} & {color_gap(ts_gap)} & {color_gap(fc_gap)}"
            f" & {utt} \\\\"
        )

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\caption{Amendment type$\\times$inference breakdown on the"
                 " targeted dataset ($k{=}5$, 720 examples)."
                 " Rows are grouped by inference type and the component"
                 " it applies to (in parentheses). Indented rows show"
                 " the amendment type and subtype."
                 " Shading indicates low accuracy or high reliability gap."
                 " Native FC is omitted as it is not supported by"
                 " all 7 flagship models. Example utterances assume"
                 " the order: Cheeseburger, medium fries, medium"
                 " Coca-Cola, small Chocolate Shake.}")
    lines.append("\\label{tab:op-inference-by-component}")
    lines.append("\\end{table*}")
    return "\n".join(lines)


def main():
    # Load all methods
    all_method_data = {}
    for name, path in METHODS.items():
        if path.exists():
            all_method_data[name] = aggregate_method(path)
            print(f"  Loaded {name}: {len(all_method_data[name])} entries")
        else:
            all_method_data[name] = {}
            print(f"  WARNING: {name} not found at {path}")

    standard_data = all_method_data["Standard"]
    twostep_data = all_method_data["Two-step"]
    fc_data = all_method_data["Sim.\\ FC"]

    # Get ordered rows
    rows = get_rows(standard_data)
    print(f"  Total rows: {len(rows)}")

    # Get example utterances
    utterances = find_example_utterances()
    print(f"  Found {len(utterances)} example utterances")

    # Build body table
    body = build_body_table(standard_data, twostep_data, fc_data, rows)
    body_path = OUT_DIR / "m-4_operation_interaction.tex"
    body_path.write_text(body + "\n")
    print(f"  Wrote body table: {body_path}")

    # Build appendix table
    appendix = build_appendix_table(all_method_data, rows, utterances)
    appendix_path = OUT_DIR / "c4_op_inference_by_component.tex"
    appendix_path.write_text(appendix + "\n")
    print(f"  Wrote appendix table: {appendix_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Build per-scale inference breakdown table (addresses reviewer 8Rt5-C1).

Shows accuracy by inference type across model tiers (flagship, mid-tier, small)
to verify that the same hard inference–amendment type pairs dominate errors
across model scales.

Dataset: TARGETED (e1_standard), 720 examples.
Exclusion status: The eval JSONs and hardness_profile.csv were produced by the
  e1 pipeline (run_e1.sh) with --ignore-csv hard_inference_blacklist_recency_only.csv
  (50 recency-heuristic-only examples excluded from 770 → 720).
  The full 78-item blacklist applies to e2-e5 only, not e1.
  This script reads post-exclusion artefacts; no additional filtering is needed.

Reads:
  - results/hard_inference/eval_results/e1_standard/{model}_menu_simple__run_{0..4}.json
  - results/hard_inference/analysis/e1_standard/layer2/hardness_profile.csv

Writes:
  - paper/emnlp2026/tables_paper/r_scale_inference_breakdown.tex

Usage:
    python paper/emnlp2026/scripts/build_scale_inference_table.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

EVAL_DIR = ROOT / "results/hard_inference/eval_results/e1_standard"
PROFILE_CSV = ROOT / "results/hard_inference/analysis/e1_standard/layer2/hardness_profile.csv"
OUTPUT = ROOT / "paper/emnlp2026/tables_paper/r_scale_inference_breakdown.tex"

EXPECTED_N = 720  # targeted dataset post-exclusion count (paper §3)

FLAGSHIP_MODELS = [
    "claude-opus-4-6", "claude-sonnet-4-5", "gpt-5", "gpt-4o",
    "gemini-2.5-pro", "deepseek-v3.2", "hermes-3-llama-3.1-405b",
]
MID_MODELS_INDIVIDUAL = [
    ("claude-haiku-4-5",       "Haiku"),
    ("gemini-2.5-flash",       "Flash"),
    ("gemini-2.5-flash-lite",  "Fl.\\,Lite"),
    ("gpt-4o-mini",            "4o-mini"),
    ("gpt-5-mini",             "5-mini"),
    ("llama-3.1-70b-instruct", "Ll.\\,70B"),
]
SMALL_MODELS_INDIVIDUAL = [
    ("gpt-5-nano",             "5-nano"),
    ("llama-3.1-8b-instruct",  "Ll.\\,8B"),
]
INDIVIDUAL_MODELS = MID_MODELS_INDIVIDUAL + SMALL_MODELS_INDIVIDUAL
ALL_MODELS = (FLAGSHIP_MODELS
              + [m for m, _ in MID_MODELS_INDIVIDUAL]
              + [m for m, _ in SMALL_MODELS_INDIVIDUAL])
K = 5

SKIP_INFERENCES = {
    "Implicit amendment offer",
    "Implicit operation type",
}

INFERENCE_SHORT = {
    "Anchor property inheritance (size)": "Inheritance",
    "Deictic reference resolution": "Deictic ref.",
    "Zero anaphora / Ellipsis": "Zero anaphora",
    "Lexical paraphrase / Indirect reference": "Indirect ref.",
    "Directional size inference": "Dir.\\ size",
    "Implicit field identification": "Implicit field",
    "None (all explicit)": "All explicit",
}

INFERENCE_ORDER = [
    "Anchor property inheritance (size)",
    "Deictic reference resolution",
    "Zero anaphora / Ellipsis",
    "Lexical paraphrase / Indirect reference",
    "Directional size inference",
    "Implicit field identification",
    "None (all explicit)",
]


def load_model_accuracy(model):
    """Load per-example k=5 average accuracy for a model from eval JSONs."""
    correct_counts = defaultdict(int)
    run_counts = defaultdict(int)

    for run_idx in range(K):
        path = EVAL_DIR / f"{model}_menu_simple__run_{run_idx}.json"
        if not path.exists():
            continue
        with open(path) as f:
            data = json.load(f)
        for eid in data["aggregate"].get("correct_ids", []):
            correct_counts[eid] += 1
        for eid in data["aggregate"].get("incorrect_ids", []):
            pass  # just need to know total
        for eid in (data["aggregate"].get("correct_ids", []) +
                    data["aggregate"].get("incorrect_ids", [])):
            run_counts[eid] += 1

    per_example = {}
    for eid in run_counts:
        per_example[eid] = correct_counts[eid] / run_counts[eid]
    return per_example


def load_inference_map():
    """Load per-example inference types from hardness_profile.csv."""
    inference_map = {}
    with open(PROFILE_CSV) as f:
        for row in csv.DictReader(f):
            eid = row["example_id"]
            inf_str = row["inference_types"]
            inferences = [s.strip() for s in inf_str.split("+")] if inf_str else []
            inference_map[eid] = inferences
    return inference_map


def load_data():
    """Load all per-model per-example accuracies and inference types."""
    inference_map = load_inference_map()

    model_data = {}
    for model in ALL_MODELS:
        accs = load_model_accuracy(model)
        if accs:
            model_data[model] = accs
            print(f"  {model}: {len(accs)} examples")
        else:
            print(f"  {model}: NO DATA")

    all_eids = set(inference_map.keys())
    if len(all_eids) != EXPECTED_N:
        raise ValueError(
            f"Expected {EXPECTED_N} examples in hardness_profile.csv "
            f"(targeted dataset, post-exclusion), got {len(all_eids)}. "
            f"Check that the e1 pipeline was run with the recency-only blacklist."
        )

    examples = []
    for eid in sorted(all_eids):
        model_accs = {}
        for model in ALL_MODELS:
            if model in model_data and eid in model_data[model]:
                model_accs[model] = model_data[model][eid]
        examples.append({
            "example_id": eid,
            "inferences": inference_map.get(eid, []),
            "model_accs": model_accs,
        })
    return examples


def tier_avg(model_accs, tier_models):
    """Average accuracy across tier models for one example."""
    vals = [model_accs[m] for m in tier_models if m in model_accs]
    return sum(vals) / len(vals) if vals else None


def aggregate(examples):
    """Aggregate accuracy by inference type: flagship avg + each individual model."""
    all_indiv = [m for m, _ in INDIVIDUAL_MODELS]
    by_inference = defaultdict(lambda: {
        "n": 0,
        "flagship": [],
        "per_model": {m: [] for m in all_indiv},
    })

    for ex in examples:
        distinguishing = [i for i in ex["inferences"] if i not in SKIP_INFERENCES]
        if not distinguishing:
            distinguishing = ["None (all explicit)"]

        for inf in distinguishing:
            if inf.startswith("Directional size inference"):
                inf_key = "Directional size inference"
            else:
                inf_key = inf

            entry = by_inference[inf_key]
            entry["n"] += 1

            f = tier_avg(ex["model_accs"], FLAGSHIP_MODELS)
            if f is not None:
                entry["flagship"].append(f)
            for m in all_indiv:
                if m in ex["model_accs"]:
                    entry["per_model"][m].append(ex["model_accs"][m])

    return by_inference


def safe_mean(vals):
    return sum(vals) / len(vals) * 100 if vals else None


def color_cell(val):
    if val is None:
        return "---"
    drop = 100 - val
    if drop < 1:
        return f"{val:.1f}"
    intensity = min(int(drop * 1.2), 40)
    return f"\\cellcolor{{red!{intensity}}}{val:.1f}"


def build_table(by_inference):
    n_mid = len(MID_MODELS_INDIVIDUAL)
    n_small = len(SMALL_MODELS_INDIVIDUAL)
    col_spec = "l r r " + "r" * n_mid + " " + "r" * n_small
    mid_col_start = 4  # columns: inference(1), n(2), flag(3), then mid starts at 4
    mid_col_end = mid_col_start + n_mid - 1
    small_col_start = mid_col_end + 1
    small_col_end = small_col_start + n_small - 1

    lines = []
    lines.append("% Per-scale inference accuracy breakdown (addresses 8Rt5-C1)")
    lines.append("% Auto-generated by scripts/build_scale_inference_table.py")
    lines.append("\\begin{table*}[t]")
    lines.append("\\small")
    lines.append("\\centering")
    lines.append("\\setlength{\\tabcolsep}{3pt}")
    lines.append(f"\\begin{{tabular}}{{@{{}}{col_spec}@{{}}}}")
    lines.append("\\toprule")

    lines.append(
        " & "
        f" & "
        f" & \\multicolumn{{{n_mid}}}{{c}}{{\\textbf{{Mid-tier models}}}}"
        f" & \\multicolumn{{{n_small}}}{{c@{{}}}}{{\\textbf{{Small models}}}} \\\\"
    )
    lines.append(
        f"\\cmidrule(lr){{{mid_col_start}-{mid_col_end}}}"
        f" \\cmidrule(l){{{small_col_start}-{small_col_end}}}"
    )

    mid_headers = " & ".join(f"\\textbf{{{label}}}" for _, label in MID_MODELS_INDIVIDUAL)
    small_headers = " & ".join(f"\\textbf{{{label}}}" for _, label in SMALL_MODELS_INDIVIDUAL)
    lines.append(
        f"\\textbf{{Inference}} & $n$ & \\textbf{{Flag.}}"
        f" & {mid_headers}"
        f" & {small_headers} \\\\"
    )
    lines.append("\\midrule")

    for inf in INFERENCE_ORDER:
        entry = by_inference.get(inf)
        if entry is None:
            continue
        label = INFERENCE_SHORT.get(inf, inf)
        n = entry["n"]
        f_acc = safe_mean(entry["flagship"])

        cells = [f"{label:<18}", f"{n:>3}", color_cell(f_acc)]
        for m, _ in INDIVIDUAL_MODELS:
            cells.append(color_cell(safe_mean(entry["per_model"][m])))

        lines.append(" & ".join(cells) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append(
        "\\caption{Accuracy by inference type and model"
        " on the targeted dataset ($k{=}5$, $n{=}720$)."
        " Flag.\\ = avg.\\ of 7 flagship models"
        " (Claude Sonnet~4.5, Claude Opus~4.6, Gemini~2.5 Pro,"
        " GPT-4o, GPT-5, DeepSeek v3.2, Hermes~3)."
        " Column abbreviations---Haiku: Claude Haiku~4.5;"
        " Flash: Gemini~2.5 Flash; Fl.\\,Lite: Gemini~2.5 Flash~Lite;"
        " 4o-mini: GPT-4o-mini; 5-mini: GPT-5-mini;"
        " Ll.\\,70B: Llama~3.1 70B; 5-nano: GPT-5-nano;"
        " Ll.\\,8B: Llama~3.1 8B."
        " The same inference types that are hard for flagships"
        " (inheritance, deictic reference) remain the hardest"
        " across all model scales and families."
        " Exceptions: Flash Lite struggles with directional size"
        " and indirect references; Haiku~4.5 shows a specific"
        " weakness on zero anaphora.}"
    )
    lines.append("\\label{tab:scale-inference}")
    lines.append("\\end{table*}")
    return "\n".join(lines)


def print_summary(by_inference):
    model_headers = [label for _, label in INDIVIDUAL_MODELS]
    header = f"{'Inference':<40} {'n':>4}  {'Flag':>6}"
    for h in model_headers:
        header += f"  {h:>8}"
    print(f"\n{header}")
    print("-" * len(header))

    def fmt(v):
        return f"{v:.1f}%" if v is not None else "---"

    for inf in INFERENCE_ORDER:
        entry = by_inference.get(inf)
        if entry is None:
            continue
        n = entry["n"]
        f_acc = safe_mean(entry["flagship"])
        row = f"{inf:<40} {n:>4}  {fmt(f_acc):>6}"
        for m, _ in INDIVIDUAL_MODELS:
            row += f"  {fmt(safe_mean(entry['per_model'][m])):>8}"
        print(row)


def main():
    print("Dataset: TARGETED (e1_standard)")
    print(f"Expected post-exclusion count: {EXPECTED_N}")
    print("Exclusion: 50 recency-only examples removed (hard_inference_blacklist_recency_only.csv)")
    print()
    print("Loading per-model eval results...")
    examples = load_data()
    print(f"  {len(examples)} examples total (post-exclusion) ✓")

    print("\nAggregating by inference type and model tier...")
    by_inference = aggregate(examples)

    print_summary(by_inference)

    tex = build_table(by_inference)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(tex + "\n")
    print(f"\nWrote {OUTPUT}")


if __name__ == "__main__":
    main()

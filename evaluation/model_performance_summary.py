#!/usr/bin/env python3
"""
Layer 1: Model Performance Summary

Produces a consolidated summary of model performance with:
  Table 1 — Model leaderboard (per-model: avg acc, pass@k, pass^k, provider, scale)
  Table 2 — Model-set summary (all, flagship, top5, high_acc aggregated metrics)
  Table 3 — Temp0 vs K5 comparison (per-model delta, summary stats)

Output formats:
  .txt  — human-readable
  .tex  — LaTeX tables (booktabs), ready to \\input{} in a paper
  .csv  — machine-readable

Usage:
    python -m evaluation.model_performance_summary \\
        --k5-dir results/broad/eval_results/k5 \\
        --temp0-dir results/broad/eval_results/temp0 \\
        -o results/broad/analysis

    # With explicit ignore list and flagship models
    python -m evaluation.model_performance_summary \\
        --k5-dir results/broad/eval_results/k5 \\
        --temp0-dir results/broad/eval_results/temp0 \\
        --ignore-csv exclusion_lists/examples_to_ignore_v2.csv \\
        -o results/broad/analysis
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from .compare_runs import compare_from_eval_results, compute_pass_at_k
except ImportError:
    try:
        from evaluation.compare_runs import compare_from_eval_results, compute_pass_at_k
    except ImportError:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from compare_runs import compare_from_eval_results, compute_pass_at_k

_CM_IMPORTS = (
    "get_model_info", "MODEL_INFO", "MODEL_COSTS", "estimate_cost",
    "load_results", "plot_leaderboard", "plot_cost_performance",
    "get_provider_color", "get_model_marker", "TYPE_STANDARD",
)
try:
    _cm = __import__("evaluation.compare_models", fromlist=_CM_IMPORTS)
except ImportError:
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        _cm = __import__("compare_models", fromlist=_CM_IMPORTS)
    except ImportError:
        raise

get_model_info = _cm.get_model_info
MODEL_INFO = _cm.MODEL_INFO
MODEL_COSTS = _cm.MODEL_COSTS
estimate_cost = _cm.estimate_cost
load_run_results = _cm.load_results
plot_leaderboard = _cm.plot_leaderboard
plot_cost_performance = _cm.plot_cost_performance
get_provider_color = _cm.get_provider_color
get_model_marker = _cm.get_model_marker
TYPE_STANDARD = _cm.TYPE_STANDARD

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from .compare_temperature import load_results as load_temp0_results
except ImportError:
    try:
        from evaluation.compare_temperature import load_results as load_temp0_results
    except ImportError:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from compare_temperature import load_results as load_temp0_results

DEFAULT_FLAGSHIP_MODELS = [
    "claude-opus-4-6",
    "claude-sonnet-4-5",
    "gpt-5",
    "gpt-4o",
    "gemini-2.5-pro",
    "hermes-3-llama-3.1-405b",
    "deepseek-v3.2",
]

HIGH_ACC_THRESHOLD = 95.0


def load_ignore_ids(csv_path: str) -> Set[str]:
    ids = set()
    with open(csv_path, "r") as f:
        for row in csv.DictReader(f):
            if "example_id" in row:
                ids.add(row["example_id"])
    return ids


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_k5_leaderboard(
    results_dir: str,
    instruction: str = "menu_simple",
    ignore_ids: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """Load k5 multi-run data and build per-model stats.

    Loads all run JSONs to compute average error count across runs,
    and run-0 for cost estimates.  Blacklisted ``ignore_ids`` are stripped
    from per-sample correctness before metric computation.
    """
    model_runs = compare_from_eval_results(results_dir, instruction)

    if ignore_ids:
        for model_name in model_runs:
            for run_idx in model_runs[model_name]:
                model_runs[model_name][run_idx] = {
                    sid: v
                    for sid, v in model_runs[model_name][run_idx].items()
                    if sid not in ignore_ids
                }

    k = max(
        (len(runs) for runs in model_runs.values()),
        default=5,
    )
    all_run_data = {}
    for ri in range(k):
        all_run_data[ri] = load_run_results(
            results_dir, instruction=instruction, run_idx=ri
        )

    entries = []
    for model_name, runs_data in model_runs.items():
        stats = compute_pass_at_k(runs_data)
        if not stats or stats["k"] < 2:
            continue
        info = get_model_info(model_name)

        r0 = all_run_data.get(0, {}).get(model_name, {})
        r0_usage = r0.get("usage", {})
        r0_agg = r0.get("aggregate", {})
        num_samples = stats.get("total_samples", r0_agg.get("total_samples", 0))
        cost = estimate_cost(model_name, r0_usage, num_samples)

        run_errors = []
        for ri in range(stats["k"]):
            rd = all_run_data.get(ri, {}).get(model_name, {})
            run_errors.append(rd.get("aggregate", {}).get("error_count", 0))
        avg_errors = sum(run_errors) / len(run_errors) if run_errors else 0

        entries.append({
            "model": model_name,
            "provider": info["provider"],
            "scale": info["scale"].title(),
            "avg_accuracy": stats["avg_accuracy"],
            "std_accuracy": stats.get("std_accuracy", 0),
            "pass_at_k": stats.get("pass_at_k", 0),
            "pass_pow_k": stats.get("pass_pow_k", 0),
            "k": stats["k"],
            "total_samples": num_samples,
            "per_run_accuracy": stats.get("per_run_accuracy", {}),
            "errors": avg_errors,
            "cost": cost,
            "color": get_provider_color(model_name, adjust_for_scale=True),
            "base_color": get_provider_color(model_name, adjust_for_scale=False),
            "marker": get_model_marker(model_name),
            "family": info.get("family", ""),
        })
    entries.sort(key=lambda e: e["avg_accuracy"], reverse=True)
    return entries


def build_model_sets(
    entries: List[Dict],
    flagship_models: Optional[List[str]] = None,
    high_acc_threshold: float = HIGH_ACC_THRESHOLD,
) -> Dict[str, List[Dict]]:
    """Partition leaderboard into model sets."""
    model_names = [e["model"] for e in entries]
    flagship_list = flagship_models or DEFAULT_FLAGSHIP_MODELS
    flagship = [e for e in entries if e["model"] in flagship_list]
    top5 = entries[:5]
    threshold_frac = high_acc_threshold / 100.0
    high_acc = [e for e in entries if e["avg_accuracy"] >= threshold_frac]
    return {
        "All": entries,
        "Flagship": flagship,
        "Top 5": top5,
        f"High-acc (>={high_acc_threshold:.0f}%)": high_acc,
    }


def aggregate_set(entries: List[Dict]) -> Dict[str, Any]:
    """Compute mean metrics over a model set."""
    if not entries:
        return {"n": 0, "avg_accuracy": None, "pass_at_k": None, "pass_pow_k": None}
    n = len(entries)
    avg_acc = sum(e["avg_accuracy"] for e in entries) / n
    avg_pak = sum(e["pass_at_k"] for e in entries) / n
    avg_ppk = sum(e["pass_pow_k"] for e in entries) / n
    return {"n": n, "avg_accuracy": avg_acc, "pass_at_k": avg_pak, "pass_pow_k": avg_ppk}


# ---------------------------------------------------------------------------
# Temp0 comparison
# ---------------------------------------------------------------------------

def build_temp0_comparison(
    entries: List[Dict],
    temp0_dir: str,
    instruction: str = "menu_simple",
    temp0_run_idx: Optional[int] = 0,
) -> List[Dict[str, Any]]:
    """Build per-model temp0 vs k5 comparison rows."""
    temp0_data = load_temp0_results(temp0_dir, instruction, run_idx=temp0_run_idx)
    rows = []
    for e in entries:
        model = e["model"]
        k5_avg = e["avg_accuracy"] * 100
        accs = list(e["per_run_accuracy"].values())
        k5_lo = min(accs) * 100 if accs else k5_avg
        k5_hi = max(accs) * 100 if accs else k5_avg

        t0_agg = temp0_data.get(model, {})
        t0_acc_raw = t0_agg.get("accuracy", None)
        if t0_acc_raw is not None and t0_acc_raw > 0:
            t0_acc = t0_acc_raw * 100
            delta = t0_acc - k5_avg
            if t0_acc < k5_lo:
                verdict = "BELOW"
            elif t0_acc > k5_hi:
                verdict = "ABOVE"
            else:
                verdict = "in range"
        else:
            t0_acc = None
            delta = None
            verdict = "N/A"

        rows.append({
            "model": model,
            "k5_avg": k5_avg,
            "k5_lo": k5_lo,
            "k5_hi": k5_hi,
            "temp0": t0_acc,
            "delta": delta,
            "verdict": verdict,
        })
    return rows


# ---------------------------------------------------------------------------
# Text output
# ---------------------------------------------------------------------------

def _fmt(v, fmt=".1f", suffix="%"):
    if v is None:
        return "N/A"
    return f"{v:{fmt}}{suffix}"


def write_txt(
    path: str,
    entries: List[Dict],
    model_sets: Dict[str, List[Dict]],
    temp0_rows: Optional[List[Dict]],
):
    lines = []
    w = lines.append

    w("=" * 110)
    w("MODEL PERFORMANCE SUMMARY")
    w("=" * 110)
    w("")

    # Table 1: Leaderboard
    w("TABLE 1: Model Leaderboard (k5, sorted by avg accuracy)")
    w("  Note: accuracy is computed over successfully parsed responses; API errors are excluded.")
    w("  Errors column shows average error count across all k runs.")
    w("-" * 120)
    w(f"{'Rank':<5} {'Model':<35} {'Provider':<10} {'Scale':<10} "
      f"{'Avg Acc':>8} {'pass@k':>8} {'pass^k':>8} {'Errors':>7} {'k':>3}")
    w("-" * 120)
    for i, e in enumerate(entries, 1):
        err = e.get("errors", 0)
        err_str = f"{err:.1f}" if err != int(err) else str(int(err))
        w(f"{i:<5} {e['model']:<35} {e['provider']:<10} {e['scale']:<10} "
          f"{e['avg_accuracy']*100:>7.1f}% {e['pass_at_k']*100:>7.1f}% "
          f"{e['pass_pow_k']*100:>7.1f}% {err_str:>7} {e['k']:>3}")
    w("")

    # Table 2: Model-set summary
    w("TABLE 2: Model-Set Summary")
    w("-" * 80)
    w(f"{'Model Set':<30} {'n':>4} {'Avg Acc':>10} {'Avg pass@k':>12} {'Avg pass^k':>12}")
    w("-" * 80)
    for set_name, set_entries in model_sets.items():
        agg = aggregate_set(set_entries)
        w(f"{set_name:<30} {agg['n']:>4} "
          f"{_fmt(agg['avg_accuracy']*100 if agg['avg_accuracy'] else None):>10} "
          f"{_fmt(agg['pass_at_k']*100 if agg['pass_at_k'] else None):>12} "
          f"{_fmt(agg['pass_pow_k']*100 if agg['pass_pow_k'] else None):>12}")
    w("")

    # Table 3: Temp0 vs K5
    if temp0_rows:
        w("TABLE 3: Temp0 vs K5 Comparison")
        w("-" * 110)
        w(f"{'Model':<35} {'K5 Avg':>8} {'K5 Range':>16} "
          f"{'Temp0':>8} {'Delta':>8} {'Verdict':>10}")
        w("-" * 110)
        deltas = []
        for r in temp0_rows:
            k5_str = f"{r['k5_avg']:.1f}%"
            range_str = f"[{r['k5_lo']:.1f}, {r['k5_hi']:.1f}]"
            t0_str = f"{r['temp0']:.1f}%" if r["temp0"] is not None else "N/A"
            d_str = f"{r['delta']:+.2f}%" if r["delta"] is not None else "N/A"
            w(f"{r['model']:<35} {k5_str:>8} {range_str:>16} "
              f"{t0_str:>8} {d_str:>8} {r['verdict']:>10}")
            if r["delta"] is not None:
                deltas.append(r["delta"])

        w("-" * 110)
        if deltas:
            above = sum(1 for d in deltas if d > 0)
            below = sum(1 for d in deltas if d < 0)
            mean_d = sum(deltas) / len(deltas)
            w(f"  Mean delta: {mean_d:+.2f}%  |  "
              f"{above} improved, {below} degraded, "
              f"{len(deltas)-above-below} unchanged  |  "
              f"{len(temp0_rows)-len(deltas)} missing temp0")
        w("")

    w("=" * 110)

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote {path}")


# ---------------------------------------------------------------------------
# LaTeX output
# ---------------------------------------------------------------------------

def _tex_esc(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def write_tex(
    path: str,
    entries: List[Dict],
    model_sets: Dict[str, List[Dict]],
    temp0_rows: Optional[List[Dict]],
):
    lines = []
    w = lines.append

    w(r"% Auto-generated by eval/model_performance_summary.py")
    w(r"% Usage: \input{model_performance_summary.tex}")
    w("")

    # Table 1: Leaderboard
    w(r"% --- Table 1: Model Leaderboard ---")
    w(r"\begin{table}[htbp]")
    w(r"\centering")
    w(r"\caption{Model leaderboard ($k{=}5$ runs, sorted by average accuracy).")
    w(r"  Accuracy is computed over successfully parsed responses; API errors (format failures) are excluded.")
    w(r"  The Errors column shows the average error count across all $k$ runs.}")
    w(r"\label{tab:model-leaderboard}")
    w(r"\small")
    w(r"\begin{tabular}{rlllrrrr}")
    w(r"\toprule")
    w(r"Rank & Model & Provider & Scale & Avg Acc & pass@$k$ & pass$^k$ & Errors \\")
    w(r"\midrule")
    for i, e in enumerate(entries, 1):
        model = _tex_esc(e["model"])
        provider = _tex_esc(e["provider"])
        scale = _tex_esc(e["scale"])
        err = e.get("errors", 0)
        err_str = f"{err:.1f}" if err != int(err) else str(int(err))
        w(f"{i} & {model} & {provider} & {scale} & "
          f"{e['avg_accuracy']*100:.1f}\\% & "
          f"{e['pass_at_k']*100:.1f}\\% & "
          f"{e['pass_pow_k']*100:.1f}\\% & "
          f"{err_str} \\\\")
    w(r"\bottomrule")
    w(r"\end{tabular}")
    w(r"\end{table}")
    w("")

    # Table 2: Model-set summary
    w(r"% --- Table 2: Model-Set Summary ---")
    w(r"\begin{table}[htbp]")
    w(r"\centering")
    w(r"\caption{Aggregated performance by model set.}")
    w(r"\label{tab:model-set-summary}")
    w(r"\begin{tabular}{lrrrr}")
    w(r"\toprule")
    w(r"Model Set & $n$ & Avg Acc & Avg pass@$k$ & Avg pass$^k$ \\")
    w(r"\midrule")
    for set_name, set_entries in model_sets.items():
        agg = aggregate_set(set_entries)
        name = _tex_esc(set_name)
        if agg["avg_accuracy"] is not None:
            w(f"{name} & {agg['n']} & "
              f"{agg['avg_accuracy']*100:.1f}\\% & "
              f"{agg['pass_at_k']*100:.1f}\\% & "
              f"{agg['pass_pow_k']*100:.1f}\\% \\\\")
        else:
            w(f"{name} & {agg['n']} & --- & --- & --- \\\\")
    w(r"\bottomrule")
    w(r"\end{tabular}")
    w(r"\end{table}")
    w("")

    # Table 3: Temp0 vs K5
    if temp0_rows:
        w(r"% --- Table 3: Temp0 vs K5 Comparison ---")
        w(r"\begin{table}[htbp]")
        w(r"\centering")
        w(r"\caption{Temperature 0 vs.\ k=5 average accuracy comparison.}")
        w(r"\label{tab:temp0-vs-k5}")
        w(r"\small")
        w(r"\begin{tabular}{lrrrrl}")
        w(r"\toprule")
        w(r"Model & K5 Avg & K5 Range & Temp0 & $\Delta$ & Verdict \\")
        w(r"\midrule")
        for r in temp0_rows:
            model = _tex_esc(r["model"])
            k5 = f"{r['k5_avg']:.1f}\\%"
            rng = f"[{r['k5_lo']:.1f}, {r['k5_hi']:.1f}]"
            t0 = f"{r['temp0']:.1f}\\%" if r["temp0"] is not None else "---"
            delta = f"{r['delta']:+.2f}\\%" if r["delta"] is not None else "---"
            verdict = _tex_esc(r["verdict"])
            w(f"{model} & {k5} & {rng} & {t0} & {delta} & {verdict} \\\\")
        w(r"\bottomrule")
        w(r"\end{tabular}")
        w(r"\end{table}")
    w("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote {path}")


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------

def write_csv(
    path: str,
    entries: List[Dict],
    model_sets: Dict[str, List[Dict]],
    temp0_rows: Optional[List[Dict]],
):
    base, _ = os.path.splitext(path)

    # T1: Leaderboard CSV
    lb_path = f"{base}_T1_leaderboard.csv"
    with open(lb_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "model", "provider", "scale",
                         "avg_accuracy", "pass_at_k", "pass_pow_k", "errors", "k"])
        for i, e in enumerate(entries, 1):
            err = e.get("errors", 0)
            err_str = f"{err:.1f}" if err != int(err) else str(int(err))
            writer.writerow([
                i, e["model"], e["provider"], e["scale"],
                f"{e['avg_accuracy']:.4f}",
                f"{e['pass_at_k']:.4f}",
                f"{e['pass_pow_k']:.4f}",
                err_str,
                e["k"],
            ])
    print(f"Wrote {lb_path}")

    # T2: Model-set CSV
    ms_path = f"{base}_T2_model_sets.csv"
    with open(ms_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model_set", "n", "avg_accuracy", "avg_pass_at_k", "avg_pass_pow_k"])
        for set_name, set_entries in model_sets.items():
            agg = aggregate_set(set_entries)
            writer.writerow([
                set_name, agg["n"],
                f"{agg['avg_accuracy']:.4f}" if agg["avg_accuracy"] else "",
                f"{agg['pass_at_k']:.4f}" if agg["pass_at_k"] else "",
                f"{agg['pass_pow_k']:.4f}" if agg["pass_pow_k"] else "",
            ])
    print(f"Wrote {ms_path}")

    # Temp0 comparison CSV
    if temp0_rows:
        t0_path = f"{base}_T3_temp0_comparison.csv"
        with open(t0_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["model", "k5_avg", "k5_lo", "k5_hi",
                             "temp0", "delta", "verdict"])
            for r in temp0_rows:
                writer.writerow([
                    r["model"],
                    f"{r['k5_avg']:.2f}",
                    f"{r['k5_lo']:.2f}",
                    f"{r['k5_hi']:.2f}",
                    f"{r['temp0']:.2f}" if r["temp0"] is not None else "",
                    f"{r['delta']:.2f}" if r["delta"] is not None else "",
                    r["verdict"],
                ])
        print(f"Wrote {t0_path}")


# ---------------------------------------------------------------------------
# Plot output
# ---------------------------------------------------------------------------

def _save_fig(fig, base_path: str, dpi: int = 150):
    """Save a figure as both PDF (vector) and PNG (preview)."""
    fig.savefig(f"{base_path}.pdf", bbox_inches="tight")
    fig.savefig(f"{base_path}.png", bbox_inches="tight", dpi=dpi)
    plt.close(fig)
    print(f"Wrote {base_path}.pdf / .png")


def _to_plot_entries(entries: List[Dict]) -> List[Dict]:
    """Translate our entry dicts into the format expected by compare_models plot functions.

    compare_models uses ``accuracy`` (not ``avg_accuracy``), ``error_rate``,
    ``model_type``, etc.
    """
    out = []
    for e in entries:
        total = e.get("total_samples", 0) or 1
        out.append({
            **e,
            "accuracy": e["avg_accuracy"],
            "error_rate": e.get("errors", 0) / total if total else 0,
            "model_type": get_model_info(e["model"]).get("type", TYPE_STANDARD),
            "total": total,
        })
    return out


def write_leaderboard_plot(path_base: str, entries: List[Dict]):
    """Horizontal bar chart of model accuracy, styled like compare_models.py."""
    plot_entries = _to_plot_entries(entries)
    fig, ax = plt.subplots(figsize=(12, max(6, len(entries) * 0.4)))
    plot_leaderboard(ax, plot_entries, k5_mode=True)
    _save_fig(fig, path_base)


def write_cost_scatter(path_base: str, entries: List[Dict]):
    """Cost vs accuracy scatter plot."""
    plot_entries = _to_plot_entries(entries)
    fig, ax = plt.subplots(figsize=(10, 7))
    plot_cost_performance(ax, plot_entries)
    _save_fig(fig, path_base)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Layer 1: Model Performance Summary",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--k5-dir", required=True,
                        help="k5 eval results directory")
    parser.add_argument("--temp0-dir", default=None,
                        help="temp0 eval results directory (optional)")
    parser.add_argument("-o", "--output-dir", required=True,
                        help="Output directory for summary files")
    parser.add_argument("--instruction", default="menu_simple")
    parser.add_argument("--flagship", default=None,
                        help="Comma-separated flagship model names (default: built-in list)")
    parser.add_argument("--high-acc-threshold", type=float, default=HIGH_ACC_THRESHOLD,
                        help=f"High-accuracy threshold %% (default: {HIGH_ACC_THRESHOLD})")
    parser.add_argument("--ignore-csv", default=None,
                        help="CSV with example_id column listing examples to exclude from metrics")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    flagship = [m.strip() for m in args.flagship.split(",")] if args.flagship else None

    ignore_ids = None
    if args.ignore_csv:
        ignore_ids = load_ignore_ids(args.ignore_csv)
        print(f"Ignoring {len(ignore_ids)} examples from {args.ignore_csv}")

    print(f"Loading k5 data from {args.k5_dir} ...")
    entries = load_k5_leaderboard(args.k5_dir, args.instruction, ignore_ids=ignore_ids)
    print(f"  {len(entries)} models loaded")

    model_sets = build_model_sets(entries, flagship, args.high_acc_threshold)
    for name, s in model_sets.items():
        models_str = ", ".join(e["model"] for e in s[:5])
        suffix = f", ..." if len(s) > 5 else ""
        print(f"  {name}: {len(s)} models ({models_str}{suffix})")

    temp0_rows = None
    if args.temp0_dir and os.path.isdir(args.temp0_dir):
        print(f"Loading temp0 data from {args.temp0_dir} ...")
        temp0_rows = build_temp0_comparison(entries, args.temp0_dir, args.instruction)
        n_with_data = sum(1 for r in temp0_rows if r["temp0"] is not None)
        print(f"  {n_with_data}/{len(temp0_rows)} models have temp0 data")

    base = os.path.join(args.output_dir, "model_performance_summary")
    write_txt(f"{base}.txt", entries, model_sets, temp0_rows)
    write_tex(f"{base}.tex", entries, model_sets, temp0_rows)
    write_csv(f"{base}.csv", entries, model_sets, temp0_rows)

    # Plots
    print("\nGenerating plots...")
    write_leaderboard_plot(os.path.join(args.output_dir, "P1_leaderboard"), entries)
    write_cost_scatter(os.path.join(args.output_dir, "P2_cost_vs_performance"), entries)

    print("\nDone.")


if __name__ == "__main__":
    main()

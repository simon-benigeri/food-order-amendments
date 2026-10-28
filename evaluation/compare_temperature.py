#!/usr/bin/env python3
"""Compare temp0 accuracy against k5 baseline (single run or avg over runs 0-4).

Modes:
  --baseline-run N   Compare temp0 against a single k5 run (default: run 0).
  --k5-avg           Compare temp0 against the average accuracy over all k5
                     runs and show whether temp0 falls within, above, or
                     below the k5 range [min, max].
"""
import json
import argparse
from pathlib import Path
from typing import Dict, Optional

try:
    from .compare_runs import compare_from_eval_results, compute_pass_at_k
except ImportError:
    try:
        from evaluation.compare_runs import compare_from_eval_results, compute_pass_at_k
    except ImportError:
        try:
            import sys, os
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from compare_runs import compare_from_eval_results, compute_pass_at_k
        except ImportError:
            compare_from_eval_results = None
            compute_pass_at_k = None


def load_results(results_dir: str, instruction: str = "menu_simple",
                 run_idx: Optional[int] = None) -> Dict[str, dict]:
    """Load aggregate accuracy from eval JSON files."""
    results = {}
    if run_idx is not None:
        pattern = f"*_{instruction}__run_{run_idx}.json"
        suffix = f"_{instruction}__run_{run_idx}"
    else:
        pattern = f"*_{instruction}.json"
        suffix = f"_{instruction}"
    for f in Path(results_dir).glob(pattern):
        model = f.stem.removesuffix(suffix)
        with open(f) as fh:
            data = json.load(fh)
        results[model] = data["aggregate"]
    return results


def load_k5_stats(results_dir: str, instruction: str) -> Dict[str, dict]:
    """Load k5 stats (avg_accuracy, per_run_accuracy, std) per model."""
    if not compare_from_eval_results or not compute_pass_at_k:
        raise RuntimeError("compare_runs module not available")
    model_runs = compare_from_eval_results(results_dir, instruction)
    stats = {}
    for model, runs in model_runs.items():
        stats[model] = compute_pass_at_k(runs)
    return stats


def print_single_run_comparison(baseline, compare, bl_label, cl_label,
                                baseline_tbd, missing_str):
    models = sorted(set(baseline) | set(compare))
    if not models:
        print("No models found in either directory.")
        return

    header = f"{'Model':<35} {bl_label+' %':>12} {cl_label+' %':>12} {'diff':>8} {'direction':>10}"
    print(header)
    print("-" * len(header))

    for model in models:
        b_acc = baseline[model]["accuracy"] * 100 if model in baseline else None
        c_acc = compare[model]["accuracy"] * 100 if model in compare else None

        b_valid = b_acc is not None and b_acc > 0 and model not in baseline_tbd
        c_valid = c_acc is not None and c_acc > 0
        b_str = f"{b_acc:.2f}%" if b_valid else missing_str
        c_str = f"{c_acc:.2f}%" if c_valid else missing_str

        if not b_valid or not c_valid:
            diff_str = "N/A"
            dir_str = "N/A"
        else:
            diff = c_acc - b_acc
            diff_str = f"{diff:+.2f}%"
            dir_str = "+" if diff > 0 else ("-" if diff < 0 else "=")

        print(f"{model:<35} {b_str:>12} {c_str:>12} {diff_str:>8} {dir_str:>10}")

    print_missing_models(baseline, compare, bl_label, cl_label)


def print_k5_avg_comparison(k5_stats, compare, cl_label, baseline_tbd, missing_str):
    models = sorted(set(k5_stats) | set(compare))
    if not models:
        print("No models found in either directory.")
        return

    header = (f"{'Model':<35} {'k5 avg %':>10} {'k5 range':>16} "
              f"{cl_label+' %':>10} {'vs avg':>8} {'vs range':>10}")
    print(header)
    print("-" * len(header))

    for model in models:
        stats = k5_stats.get(model)
        c_acc = compare[model]["accuracy"] * 100 if model in compare else None

        if not stats or model in baseline_tbd:
            avg_str = missing_str
            range_str = missing_str
            avg = None
            lo = hi = None
        else:
            avg = stats["avg_accuracy"] * 100
            accs = list(stats["per_run_accuracy"].values())
            lo, hi = min(accs) * 100, max(accs) * 100
            avg_str = f"{avg:.2f}%"
            range_str = f"[{lo:.1f}, {hi:.1f}]"

        c_valid = c_acc is not None and c_acc > 0
        c_str = f"{c_acc:.2f}%" if c_valid else missing_str

        if avg is None or not c_valid:
            diff_str = "N/A"
            verdict = "N/A"
        else:
            diff_str = f"{c_acc - avg:+.2f}%"
            if c_acc < lo:
                verdict = "BELOW"
            elif c_acc > hi:
                verdict = "ABOVE"
            else:
                verdict = "in range"

        print(f"{model:<35} {avg_str:>10} {range_str:>16} {c_str:>10} {diff_str:>8} {verdict:>10}")

    print_missing_models(k5_stats, compare, "k5", cl_label)


def print_missing_models(baseline_keys, compare_keys, bl_label, cl_label):
    only_bl = set(baseline_keys) - set(compare_keys)
    only_cl = set(compare_keys) - set(baseline_keys)
    if only_bl:
        print(f"\nOnly in {bl_label} (missing in {cl_label}): {', '.join(sorted(only_bl))}")
    if only_cl:
        print(f"\nOnly in {cl_label} (missing in {bl_label}): {', '.join(sorted(only_cl))}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare temp0 accuracy against k5 baseline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single-run comparison (run 0 vs temp0)
  python eval/compare_temperature.py

  # Average over all k5 runs vs temp0
  python eval/compare_temperature.py --k5-avg
""",
    )
    parser.add_argument("--baseline", default="results/broad/eval_results/k5",
                        help="Baseline eval results dir (k5)")
    parser.add_argument("--compare", default="results/broad/eval_results/temp0",
                        help="Comparison eval results dir (temp0)")
    parser.add_argument("--baseline-run", type=int, default=0,
                        help="Run index for single-run baseline (default: 0)")
    parser.add_argument("--compare-run", type=int, default=None,
                        help="Run index for compare dir (None = no run suffix)")
    parser.add_argument("--k5-avg", action="store_true",
                        help="Use average accuracy over all k5 runs as baseline")
    parser.add_argument("--instruction", default="menu_simple")
    parser.add_argument("--baseline-label", default=None)
    parser.add_argument("--compare-label", default=None)
    parser.add_argument("--missing", default="TBD",
                        help="Placeholder for missing models")
    parser.add_argument("--baseline-tbd-models", default="",
                        help="Comma-separated models to mark as TBD")
    args = parser.parse_args()

    baseline_tbd = set(m.strip() for m in args.baseline_tbd_models.split(",") if m.strip())
    cl_label = args.compare_label or (
        f"temp0_run_{args.compare_run}" if args.compare_run is not None else "temp0")

    compare = load_results(args.compare, args.instruction, run_idx=args.compare_run)

    if args.k5_avg:
        k5_stats = load_k5_stats(args.baseline, args.instruction)
        print_k5_avg_comparison(k5_stats, compare, cl_label, baseline_tbd, args.missing)
    else:
        bl_label = args.baseline_label or f"run_{args.baseline_run}"
        baseline = load_results(args.baseline, args.instruction, run_idx=args.baseline_run)
        print_single_run_comparison(baseline, compare, bl_label, cl_label,
                                    baseline_tbd, args.missing)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Compare predictions across multiple runs of the same model.

Computes per-run accuracy, pass@k, and pass^k metrics.

Definitions:
  - pass@k: fraction of samples where at least 1 of k runs is correct
            (optimistic - measures if the model CAN solve it)
  - pass^k: fraction of samples where ALL k runs are correct
            (conservative - measures consistency/reliability)
  - accuracy per run: standard single-run accuracy (= pass@1 = pass^1)

Usage:
    # Compare runs from eval results (pre-evaluated):
    python -m evaluation.compare_runs --results-dir results/broad/eval_results/k5 \\
        --instruction menu_simple

    # Compare runs from raw prediction files (evaluates on the fly):
    python -m evaluation.compare_runs --models-dir results/broad/model_outputs \\
        --dataset-name dataset_simple_constrained --instruction menu_simple

    # Single model only:
    python -m evaluation.compare_runs --results-dir results/broad/eval_results/k5 \\
        --instruction menu_simple --model gpt-5-nano
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from tabulate import tabulate


def discover_run_files(directory: Path, instruction: str, pattern_base: str, ext: str) -> Dict[int, Path]:
    """Find all run files in a directory matching the naming convention.
    
    Returns dict mapping run_idx -> file path.
    """
    runs = {}
    
    base_file = directory / f"{pattern_base}.{ext}"
    if base_file.exists():
        runs[0] = base_file
    
    idx = 1
    while True:
        run_file = directory / f"{pattern_base}__run_{idx}.{ext}"
        if run_file.exists():
            runs[idx] = run_file
            idx += 1
        else:
            break
    
    return runs


def load_eval_results(json_path: Path) -> Dict[str, bool]:
    """Load eval results JSON, return dict of sample_id -> correct (bool)."""
    with open(json_path) as f:
        data = json.load(f)
    
    per_sample = {}
    correct_ids = set(data.get("aggregate", {}).get("correct_ids", []))
    incorrect_ids = set(data.get("aggregate", {}).get("incorrect_ids", []))
    
    for sid in correct_ids:
        per_sample[str(sid)] = True
    for sid in incorrect_ids:
        per_sample[str(sid)] = False
    
    return per_sample, data.get("aggregate", {})


def load_predictions_correctness(predictions_path: Path, forgive: bool = False) -> Dict[str, bool]:
    """Load a predictions JSONL and evaluate correctness per sample.
    
    Returns dict of sample_id -> correct (bool), plus aggregate stats.
    """
    from .eval_orders import eval_order, validate_groundtruth_format
    from .evaluate_predictions import get_prediction_order
    
    per_sample = {}
    errors = 0
    
    with open(predictions_path) as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            sample_id = str(record.get("id", "unknown"))
            prediction = record.get("prediction")
            groundtruth = record.get("groundtruth")
            
            if prediction and isinstance(prediction, dict) and "error" in prediction:
                errors += 1
                continue
            
            is_valid, _ = validate_groundtruth_format(groundtruth)
            if not is_valid:
                errors += 1
                continue
            
            pred_order = get_prediction_order(prediction)
            is_correct = eval_order(groundtruth, pred_order, forgive=forgive)
            per_sample[sample_id] = is_correct
    
    total = len(per_sample)
    correct = sum(1 for v in per_sample.values() if v)
    aggregate = {
        "total_samples": total,
        "correct_count": correct,
        "accuracy": correct / total if total > 0 else 0.0,
        "error_count": errors,
    }
    
    return per_sample, aggregate


def compute_pass_at_k(runs_correctness: Dict[int, Dict[str, bool]]) -> Dict[str, dict]:
    """Compute pass@k and pass^k across all runs.
    
    Args:
        runs_correctness: Dict mapping run_idx -> {sample_id -> correct}
    
    Returns:
        Dict with keys: per_run_accuracy, pass_at_k, pass_pow_k, k,
                        per_sample_stats
    """
    if not runs_correctness:
        return {}
    
    all_sample_ids = set()
    for run_data in runs_correctness.values():
        all_sample_ids.update(run_data.keys())
    
    k = len(runs_correctness)
    run_indices = sorted(runs_correctness.keys())
    
    per_run_accuracy = {}
    for idx in run_indices:
        data = runs_correctness[idx]
        total = len(data)
        correct = sum(1 for v in data.values() if v)
        per_run_accuracy[idx] = correct / total if total > 0 else 0.0
    
    any_correct = 0  # pass@k numerator
    all_correct = 0  # pass^k numerator
    total_samples = len(all_sample_ids)
    
    per_sample_stats = {}
    for sid in sorted(all_sample_ids):
        results = []
        for idx in run_indices:
            results.append(runs_correctness[idx].get(sid, None))
        
        valid_results = [r for r in results if r is not None]
        if not valid_results:
            continue
        
        n_correct = sum(1 for r in valid_results if r)
        n_runs = len(valid_results)
        
        per_sample_stats[sid] = {
            "n_correct": n_correct,
            "n_runs": n_runs,
            "any_correct": n_correct > 0,
            "all_correct": n_correct == n_runs,
        }
        
        if n_correct > 0:
            any_correct += 1
        if n_correct == n_runs:
            all_correct += 1
    
    accs = list(per_run_accuracy.values())
    avg_accuracy = sum(accs) / len(accs) if accs else 0.0
    if len(accs) >= 2:
        variance = sum((a - avg_accuracy) ** 2 for a in accs) / len(accs)
        std_accuracy = variance ** 0.5
    else:
        std_accuracy = 0.0
    
    return {
        "k": k,
        "run_indices": run_indices,
        "per_run_accuracy": per_run_accuracy,
        "avg_accuracy": avg_accuracy,
        "std_accuracy": std_accuracy,
        "pass_at_k": any_correct / total_samples if total_samples > 0 else 0.0,
        "pass_pow_k": all_correct / total_samples if total_samples > 0 else 0.0,
        "total_samples": total_samples,
        "any_correct_count": any_correct,
        "all_correct_count": all_correct,
        "per_sample_stats": per_sample_stats,
    }


def compare_from_eval_results(results_dir: str, instruction: str, model_filter: Optional[str] = None,
                               exclude_models: Optional[Set[str]] = None):
    """Compare runs using pre-computed eval result JSON files."""
    results_path = Path(results_dir)
    if not results_path.exists():
        print(f"Error: Results directory not found: {results_dir}")
        return {}
    
    model_results = {}
    
    base_pattern = f"_{instruction}"
    for json_file in sorted(results_path.glob(f"*{base_pattern}*.json")):
        stem = json_file.stem
        
        if f"__run_" in stem:
            parts = stem.rsplit("__run_", 1)
            model_name = parts[0].replace(base_pattern, "")
            try:
                run_idx = int(parts[1])
            except ValueError:
                continue
        else:
            if not stem.endswith(base_pattern):
                continue
            model_name = stem.replace(base_pattern, "")
            run_idx = 0
        
        if model_filter and model_name != model_filter:
            continue
        if exclude_models and model_name in exclude_models:
            continue
        
        if model_name not in model_results:
            model_results[model_name] = {}
        
        per_sample, aggregate = load_eval_results(json_file)
        model_results[model_name][run_idx] = per_sample
    
    return model_results


def compare_from_predictions(models_dir: str, dataset_name: str, instruction: str,
                             model_filter: Optional[str] = None, exclude_models: Optional[Set[str]] = None,
                             forgive: bool = False):
    """Compare runs by loading raw prediction files and evaluating."""
    models_path = Path(models_dir)
    if not models_path.exists():
        print(f"Error: Models directory not found: {models_dir}")
        return {}
    
    model_results = {}
    
    for model_dir in sorted(models_path.iterdir()):
        if not model_dir.is_dir() or model_dir.name.startswith("."):
            continue
        
        model_name = model_dir.name
        if model_filter and model_name != model_filter:
            continue
        if exclude_models and model_name in exclude_models:
            continue
        
        instruction_dir = model_dir / instruction
        if not instruction_dir.exists():
            continue
        
        runs = discover_run_files(
            instruction_dir, instruction,
            f"{dataset_name}_predictions", "jsonl"
        )
        
        if not runs:
            continue
        
        model_results[model_name] = {}
        for run_idx, pred_file in runs.items():
            print(f"  Evaluating {model_name} run {run_idx}: {pred_file.name}")
            per_sample, _ = load_predictions_correctness(pred_file, forgive=forgive)
            model_results[model_name][run_idx] = per_sample
    
    return model_results


def print_comparison(model_results: Dict[str, Dict[int, Dict[str, bool]]],
                     min_runs: Optional[int] = None):
    """Print comparison table for all models."""
    if not model_results:
        print("No results to compare.")
        return
    
    rows = []
    for model_name in sorted(model_results.keys()):
        runs_data = model_results[model_name]
        stats = compute_pass_at_k(runs_data)
        
        if not stats:
            continue
        if min_runs is not None and stats["k"] < min_runs:
            continue
        
        k = stats["k"]
        
        if k == 1:
            run_idx = stats["run_indices"][0]
            acc = stats["per_run_accuracy"][run_idx]
            rows.append([
                model_name, k,
                f"{acc:.2%}",
                f"{acc:.2%}",
                "-", "-",
                stats["total_samples"]
            ])
        else:
            per_run_accs = [f"{stats['per_run_accuracy'][i]:.2%}" for i in stats["run_indices"]]
            avg_acc = stats.get("avg_accuracy", sum(stats["per_run_accuracy"].values()) / k)
            std_acc = stats.get("std_accuracy", 0.0)
            avg_str = f"{avg_acc:.2%} ± {std_acc:.2%}" if std_acc > 0 else f"{avg_acc:.2%}"
            rows.append([
                model_name, k,
                ", ".join(per_run_accs),
                avg_str,
                f"{stats['pass_at_k']:.2%}",
                f"{stats['pass_pow_k']:.2%}",
                stats["total_samples"]
            ])
    
    headers = ["Model", "k", "Per-run accuracy", "Avg", "pass@k", "pass^k", "Samples"]
    print()
    print(tabulate(rows, headers=headers, tablefmt="simple"))
    print()
    
    print("Definitions:")
    print("  Avg = mean ± std of per-run accuracies")
    print("  pass@k = fraction of samples correct in AT LEAST 1 of k runs (optimistic)")
    print("  pass^k = fraction of samples correct in ALL k runs (consistency)")
    print()
    
    for model_name in sorted(model_results.keys()):
        runs_data = model_results[model_name]
        stats = compute_pass_at_k(runs_data)
        if not stats or stats["k"] < 2:
            continue
        if min_runs is not None and stats["k"] < min_runs:
            continue
        
        flaky = {sid: s for sid, s in stats["per_sample_stats"].items()
                 if 0 < s["n_correct"] < s["n_runs"]}
        
        if flaky:
            print(f"{model_name}: {len(flaky)} flaky samples (correct in some runs but not all)")
            if len(flaky) <= 20:
                for sid, s in sorted(flaky.items()):
                    print(f"  {sid}: correct in {s['n_correct']}/{s['n_runs']} runs")
            else:
                print(f"  (showing first 20 of {len(flaky)})")
                for sid, s in sorted(flaky.items())[:20]:
                    print(f"  {sid}: correct in {s['n_correct']}/{s['n_runs']} runs")
            print()


def main():
    parser = argparse.ArgumentParser(
        description="Compare predictions across multiple runs (pass@k, pass^k)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # From eval results:
  python -m evaluation.compare_runs --results-dir results/broad/eval_results/k5 --instruction menu_simple

  # From raw predictions:
  python -m evaluation.compare_runs --models-dir results/broad/model_outputs --dataset-name dataset_simple_constrained --instruction menu_simple

  # Single model:
  python -m evaluation.compare_runs --models-dir results/broad/model_outputs --dataset-name dataset_simple_constrained --instruction menu_simple --model gpt-5-nano
"""
    )
    
    parser.add_argument("--results-dir", type=str, default=None,
                        help="Directory with eval result JSONs (use this OR --models-dir)")
    parser.add_argument("--models-dir", type=str, default=None,
                        help="Directory with model prediction files (use this OR --results-dir)")
    parser.add_argument("--dataset-name", type=str, default=None,
                        help="Dataset name for prediction file discovery (required with --models-dir)")
    parser.add_argument("--instruction", type=str, default="menu_simple",
                        help="Instruction name (default: menu_simple)")
    parser.add_argument("--model", type=str, default=None,
                        help="Filter to a single model")
    parser.add_argument("--exclude-models", type=str, default=None,
                        help="Comma-separated model names to exclude (e.g. gemini-2.5-pro,llama-3.1-70b-instruct)")
    parser.add_argument("--min-runs", type=int, default=None,
                        help="Only include models with at least this many runs (e.g. 5 for pass@5 comparison)")
    parser.add_argument("--forgive", action="store_true",
                        help="Lenient evaluation mode")
    
    args = parser.parse_args()
    
    exclude_models = None
    if args.exclude_models:
        exclude_models = {m.strip() for m in args.exclude_models.split(",") if m.strip()}
    
    if args.results_dir:
        print(f"Loading eval results from {args.results_dir}...")
        model_results = compare_from_eval_results(
            args.results_dir, args.instruction, model_filter=args.model,
            exclude_models=exclude_models
        )
    elif args.models_dir:
        if not args.dataset_name:
            parser.error("--dataset-name is required when using --models-dir")
        print(f"Loading predictions from {args.models_dir}...")
        model_results = compare_from_predictions(
            args.models_dir, args.dataset_name, args.instruction,
            model_filter=args.model, exclude_models=exclude_models, forgive=args.forgive
        )
    else:
        parser.error("Either --results-dir or --models-dir is required")
        return
    
    print_comparison(model_results, min_runs=args.min_runs)


if __name__ == "__main__":
    main()

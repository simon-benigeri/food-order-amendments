#!/usr/bin/env python3
"""
Export a long-format CSV of error details: one row per (example, model, run).

For every wrong prediction, diffs predicted vs expected using amendment-type-
aware classification from error_classifier.py.

Usage:
    python -m evaluation.export_error_details \
        --results-dir results/broad/eval_results/k5 \
        --models-dir results/broad/model_outputs \
        --instruction menu_simple \
        --dataset datasets/dataset_simple_constrained_v3.jsonl \
        --ignore-csv exclusion_lists/examples_to_ignore_v2.csv \
        --output results/broad/analysis/layer2/error_details_k5_summary.csv

    # Only top 5 models:
    python -m evaluation.export_error_details ... --top-n-models 5

    # Only examples where model failed >= 3 runs:
    python -m evaluation.export_error_details ... --min-fail-runs 3
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

try:
    from .compare_runs import compare_from_eval_results, compute_pass_at_k
except ImportError:
    try:
        from evaluation.compare_runs import compare_from_eval_results, compute_pass_at_k
    except ImportError:
        compare_from_eval_results = None
        compute_pass_at_k = None

try:
    from .error_classifier import classify_error, compact_order, format_edit_action
except ImportError:
    from evaluation.error_classifier import classify_error, compact_order, format_edit_action

try:
    from .evaluate_predictions import get_prediction_order
except ImportError:
    from evaluation.evaluate_predictions import get_prediction_order


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_dataset(dataset_path: str, ignore_ids: Optional[Set[str]] = None) -> Dict[str, Dict]:
    """Load dataset JSONL, keyed by sample_id."""
    if ignore_ids is None:
        ignore_ids = set()
    samples: Dict[str, Dict] = {}
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            sid = rec.get("sample_id")
            if sid and sid not in ignore_ids:
                samples[sid] = rec
    return samples


def load_ignore_ids(csv_path: str) -> Set[str]:
    ids: Set[str] = set()
    with open(csv_path, "r") as f:
        for row in csv.DictReader(f):
            if "example_id" in row:
                ids.add(row["example_id"])
    return ids


def load_predictions(pred_path: Path) -> Dict[str, Dict]:
    """Load a predictions JSONL file, keyed by id."""
    preds: Dict[str, Dict] = {}
    if not pred_path.exists():
        return preds
    with open(pred_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            sid = rec.get("id")
            if sid:
                preds[sid] = rec
    return preds


def _discover_prediction_file(
    models_dir: Path, model: str, instruction: str, run_idx: int,
    dataset_name: str,
) -> Path:
    """Resolve path to prediction JSONL for a given model/run."""
    base = f"{dataset_name}_predictions__run_{run_idx}.jsonl"
    return models_dir / model / instruction / base


def _get_pred_items(pred_record: Dict) -> Optional[List[Dict]]:
    """Extract predicted order items from a prediction record."""
    prediction = pred_record.get("prediction")
    if not prediction or not isinstance(prediction, dict):
        return None
    if "error" in prediction:
        return None
    order = prediction.get("order")
    if not order or not isinstance(order, dict):
        return None
    items = order.get("items")
    if not isinstance(items, list):
        return None
    return items


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

DEFAULT_FLAGSHIP_MODELS = [
    "claude-opus-4-6",
    "claude-sonnet-4-5",
    "gpt-5",
    "gpt-4o",
    "gemini-2.5-pro",
    "hermes-3-llama-3.1-405b",
    "deepseek-v3.2",
]



def export_error_details(
    dataset_path: str,
    results_dir: str,
    models_dir: str,
    instruction: str,
    output_path: str,
    ignore_ids: Optional[Set[str]] = None,
    top_n_models: Optional[int] = None,
    min_fail_runs: int = 1,
    dataset_name: str = "dataset_simple_constrained",
    high_accuracy_threshold: float = 95.0,
    flagship_models: Optional[List[str]] = None,
):
    if compare_from_eval_results is None or compute_pass_at_k is None:
        print("Error: compare_runs module not available")
        return

    # --- Load dataset ---
    print(f"Loading dataset from {dataset_path}...")
    dataset = load_dataset(dataset_path, ignore_ids=ignore_ids)
    print(f"  {len(dataset)} samples")

    # --- Load k5 eval results ---
    print(f"Loading k5 results from {results_dir}...")
    model_results = compare_from_eval_results(results_dir, instruction)
    if not model_results:
        print("Error: no results found")
        return
    print(f"  {len(model_results)} models")

    # --- Rank models by avg accuracy ---
    model_avg = []
    for model_name, runs_data in model_results.items():
        if len(runs_data) < 2:
            continue
        stats = compute_pass_at_k(runs_data)
        if stats:
            model_avg.append((model_name, stats.get("avg_accuracy", 0)))
    model_avg.sort(key=lambda x: x[1], reverse=True)

    # Model sets for tagging
    top5_set = {m for m, _ in model_avg[:5]}
    threshold_frac = high_accuracy_threshold / 100.0
    high_acc_set = {m for m, acc in model_avg if acc >= threshold_frac}
    _flagship_list = flagship_models if flagship_models is not None else DEFAULT_FLAGSHIP_MODELS
    flagship_set = {m for m in _flagship_list if m in model_results}

    print(f"  Top 5 models: {sorted(top5_set)}")
    print(f"  High-accuracy (>={high_accuracy_threshold}%): {len(high_acc_set)} models")
    print(f"  Flagship models: {sorted(flagship_set)}")

    model_sets = {
        "top5": top5_set,
        "high_acc": high_acc_set,
        "flagship": flagship_set,
    }

    # --- Optional: restrict to top N models ---
    if top_n_models:
        top_set = {m for m, _ in model_avg[:top_n_models]}
        model_results = {m: v for m, v in model_results.items() if m in top_set}
        print(f"  Restricted to top {top_n_models}: {sorted(model_results.keys())}")

    # --- Compute per-sample aggregate stats ---
    all_sample_ids = set()
    for runs_data in model_results.values():
        for per_sample in runs_data.values():
            all_sample_ids.update(per_sample.keys())

    # Per-model k5 score for each sample
    model_k5: Dict[str, Dict[str, Dict]] = {}
    for model_name, runs_data in model_results.items():
        stats = compute_pass_at_k(runs_data)
        model_k5[model_name] = stats.get("per_sample_stats", {}) if stats else {}

    # --- Per-sample stats for each model set ---
    all_models_set = set(model_results.keys())
    model_set_names = ["all", "top5", "high_acc", "flagship"]
    model_set_map = {
        "all": all_models_set,
        "top5": top5_set,
        "high_acc": high_acc_set,
        "flagship": flagship_set,
    }

    def _compute_subset_stats(sample_ids, model_subset):
        """Compute avg_accuracy, pass@k, pass^k per sample for a model subset."""
        avg_acc: Dict[str, float] = {}
        pak: Dict[str, float] = {}
        ppk: Dict[str, float] = {}
        for sid in sample_ids:
            accs = []
            n_any_correct = 0
            n_all_correct = 0
            for m in model_subset:
                ps = model_k5.get(m, {}).get(sid)
                if ps and ps["n_runs"] > 0:
                    accs.append(ps["n_correct"] / ps["n_runs"])
                    if ps["n_correct"] > 0:
                        n_any_correct += 1
                    if ps["n_correct"] == ps["n_runs"]:
                        n_all_correct += 1
            n = len(accs)
            avg_acc[sid] = sum(accs) / n if n else 1.0
            pak[sid] = n_any_correct / n if n else 1.0
            ppk[sid] = n_all_correct / n if n else 1.0
        return avg_acc, pak, ppk

    subset_stats: Dict[str, Dict[str, Dict[str, float]]] = {}
    for set_name in model_set_names:
        avg_acc, pak, ppk = _compute_subset_stats(all_sample_ids, model_set_map[set_name])
        subset_stats[set_name] = {
            "avg_accuracy": avg_acc,
            "pass_at_k": pak,
            "pass_pow_k": ppk,
        }

    sample_avg_acc = subset_stats["all"]["avg_accuracy"]

    # Per-run error counts
    run_error_counts: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for model_name, runs_data in model_results.items():
        for run_idx, per_sample in runs_data.items():
            for sid, correct in per_sample.items():
                if not correct:
                    run_error_counts[run_idx][sid] += 1

    # --- Build CSV rows ---
    print("Classifying errors...")
    models_path = Path(models_dir)
    dimension_cols = [
        "amendment_offer", "amendment_type", "target_item",
        "target_field", "target_field_value", "new_item", "new_item_size",
    ]
    difficulty_cols = [
        "component_count", "implicit_component_count", "max_implicitness", "total",
    ]

    rows: list[dict] = []
    pred_cache: Dict[str, Dict[str, Dict]] = {}
    n_classified = 0
    n_format_errors = 0

    for model_name in sorted(model_results.keys()):
        runs_data = model_results[model_name]
        k5_stats = model_k5.get(model_name, {})

        for run_idx in sorted(runs_data.keys()):
            per_sample = runs_data[run_idx]

            # Load predictions for this model/run (cached)
            cache_key = f"{model_name}__{run_idx}"
            if cache_key not in pred_cache:
                pred_file = _discover_prediction_file(
                    models_path, model_name, instruction, run_idx, dataset_name
                )
                pred_cache[cache_key] = load_predictions(pred_file)
            predictions = pred_cache[cache_key]

            for sid, correct in per_sample.items():
                if correct:
                    continue
                if sid not in dataset:
                    continue

                # Check min_fail_runs
                ps = k5_stats.get(sid, {})
                n_correct = ps.get("n_correct", 0)
                n_runs = ps.get("n_runs", 0)
                n_fail = n_runs - n_correct
                if n_fail < min_fail_runs:
                    continue

                sample = dataset[sid]
                pred_record = predictions.get(sid, {})
                pred_items = _get_pred_items(pred_record)

                if pred_items is None:
                    error_desc = "format_error: could not parse prediction"
                    pred_order_str = str(pred_record.get("prediction", ""))[:200]
                    n_format_errors += 1
                else:
                    error_desc = classify_error(sample, pred_items)
                    pred_order_str = compact_order(pred_items)
                    n_classified += 1

                gt_items = sample.get("groundtruth", {}).get("order", {}).get("items", [])
                dims = sample.get("dimensions", {})
                diff = sample.get("difficulty", {})
                meta = sample.get("metadata", {})

                row = {
                    "example_id": sid,
                    "amendment_type": meta.get("amendment_type", ""),
                    "template_id": meta.get("template_id", ""),
                    "edit_action": format_edit_action(sample),
                    "model": model_name,
                    "run": run_idx,
                    "operation": (sample.get("edit_params") or {}).get("operation", ""),
                    "edit_target": (
                        (sample.get("edit_params") or {}).get("target", {}).get("name", "")
                    ),
                    "error_description": error_desc,
                    "utterance_original": sample.get("original_order_utterance", ""),
                    "utterance_amendment": sample.get("amendment_utterance", ""),
                    "expected_order": compact_order(gt_items),
                    "predicted_order": pred_order_str,
                }

                for dc in dimension_cols:
                    row[f"dim_{dc}"] = dims.get(dc, "")
                for dc in difficulty_cols:
                    row[dc] = diff.get(dc, "")

                row["k5_score"] = f"{n_correct}/{n_runs}" if n_runs else ""
                row["k5_avg_accuracy"] = f"{sample_avg_acc.get(sid, 0):.2%}"
                row["n_models_wrong_this_run"] = run_error_counts[run_idx].get(sid, 0)
                row["is_top5"] = model_name in top5_set
                row["is_high_acc"] = model_name in high_acc_set
                row["is_flagship"] = model_name in flagship_set

                rows.append(row)

    # --- Sort: hardest examples first, then model, then run ---
    rows.sort(key=lambda r: (
        sample_avg_acc.get(r["example_id"], 1.0),
        r["example_id"],
        r["model"],
        r["run"],
    ))

    # --- Write CSV ---
    if not rows:
        print("No error rows to export!")
        return

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    n_examples = len({r["example_id"] for r in rows})
    n_models_used = len({r["model"] for r in rows})
    print(f"\nExported {len(rows)} error rows to {output_path}")
    print(f"  {n_examples} unique examples, {n_models_used} models")
    print(f"  {n_classified} classified, {n_format_errors} format errors")

    # --- Aggregate: per (example, model) ---
    by_model_path = output_path.replace(".csv", "_by_model.csv")
    by_model_rows = _aggregate_by_model(rows, dataset, sample_avg_acc, model_k5, model_sets)
    _write_csv(by_model_path, by_model_rows)
    print(f"  Per-(example,model) summary: {len(by_model_rows)} rows -> {by_model_path}")

    # --- Aggregate: per example ---
    summary_path = output_path.replace(".csv", "_summary.csv")
    summary_rows = _aggregate_by_example(
        rows, dataset, sample_avg_acc, model_k5, len(model_results), model_sets,
        subset_stats=subset_stats,
        all_sample_ids=all_sample_ids,
    )
    _write_csv(summary_path, summary_rows)
    print(f"  Per-example summary: {len(summary_rows)} rows -> {summary_path}")


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def _summarize_errors_across_runs(run_descs: list[str]) -> str:
    """Condense error descriptions from multiple runs into a summary.

    If all runs have the same description, return it once.
    Otherwise return counts, e.g. 'wrong_size x3; correct x2'.
    """
    counts: Dict[str, int] = defaultdict(int)
    for d in run_descs:
        counts[d] += 1

    if len(counts) == 1:
        desc, n = next(iter(counts.items()))
        return f"{desc} [x{n}]" if n > 1 else desc

    parts = []
    for desc, n in sorted(counts.items(), key=lambda x: -x[1]):
        tag = desc.split(":")[0].split(";")[0].strip()
        parts.append(f"{tag} x{n}")
    return "; ".join(parts)


def _aggregate_by_model(
    rows: list[dict],
    dataset: Dict[str, Dict],
    sample_avg_acc: Dict[str, float],
    model_k5: Dict[str, Dict],
    model_sets: Optional[Dict[str, set]] = None,
) -> list[dict]:
    """One row per (example_id, model) with aggregated error info."""
    from collections import defaultdict as dd

    _sets = model_sets or {}
    grouped: Dict[tuple, list[dict]] = dd(list)
    for r in rows:
        grouped[(r["example_id"], r["model"])].append(r)

    agg_rows: list[dict] = []
    for (sid, model), group in sorted(
        grouped.items(),
        key=lambda kv: (sample_avg_acc.get(kv[0][0], 1.0), kv[0][0], kv[0][1]),
    ):
        run_descs = [r["error_description"] for r in group]
        first = group[0]
        ps = model_k5.get(model, {}).get(sid, {})
        n_correct = ps.get("n_correct", 0)
        n_runs = ps.get("n_runs", 0)

        sample = dataset.get(sid, {})
        meta = sample.get("metadata", {})

        row = {
            "example_id": sid,
            "amendment_type": first["amendment_type"],
            "template_id": meta.get("template_id", ""),
            "edit_action": first["edit_action"],
            "model": model,
            "error_summary": _summarize_errors_across_runs(run_descs),
            "n_fail_runs": n_runs - n_correct,
            "n_total_runs": n_runs,
            "k5_score": f"{n_correct}/{n_runs}" if n_runs else "",
            "k5_avg_accuracy": f"{sample_avg_acc.get(sid, 0):.2%}",
            "is_top5": model in _sets.get("top5", set()),
            "is_high_acc": model in _sets.get("high_acc", set()),
            "is_flagship": model in _sets.get("flagship", set()),
            "utterance_original": first["utterance_original"],
            "utterance_amendment": first["utterance_amendment"],
            "expected_order": first["expected_order"],
        }
        agg_rows.append(row)

    return agg_rows


def _aggregate_by_example(
    rows: list[dict],
    dataset: Dict[str, Dict],
    sample_avg_acc: Dict[str, float],
    model_k5: Dict[str, Dict],
    total_models: int,
    model_sets: Optional[Dict[str, set]] = None,
    subset_stats: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
    all_sample_ids: Optional[set] = None,
) -> list[dict]:
    """One row per example_id with dominant error + model breakdown.

    If all_sample_ids is provided, also emits rows for perfect examples
    (those evaluated but with zero errors).
    """
    from collections import defaultdict as dd

    _sets = model_sets or {}
    grouped: Dict[str, list[dict]] = dd(list)
    for r in rows:
        grouped[r["example_id"]].append(r)

    summary_rows: list[dict] = []
    for sid in sorted(
        grouped.keys(),
        key=lambda s: (sample_avg_acc.get(s, 1.0), s),
    ):
        group = grouped[sid]
        first = group[0]
        sample = dataset.get(sid, {})
        dims = sample.get("dimensions", {})
        diff = sample.get("difficulty", {})
        meta = sample.get("metadata", {})

        # Models that failed (at least one run wrong)
        models_failed = sorted({r["model"] for r in group})
        top5_failed = sorted(m for m in models_failed if m in _sets.get("top5", set()))
        high_acc_failed = sorted(m for m in models_failed if m in _sets.get("high_acc", set()))
        flagship_failed = sorted(m for m in models_failed if m in _sets.get("flagship", set()))

        # Dominant error: most common first phrase across all rows
        error_counts: Dict[str, int] = dd(int)
        for r in group:
            tag = r["error_description"].split(";")[0].strip()
            error_counts[tag] += 1
        dominant = max(error_counts, key=error_counts.get) if error_counts else "?"

        # Per-model summary strings
        model_summaries = []
        by_model: Dict[str, list] = dd(list)
        for r in group:
            by_model[r["model"]].append(r["error_description"])
        for model in sorted(by_model.keys()):
            ps = model_k5.get(model, {}).get(sid, {})
            nc = ps.get("n_correct", 0)
            nr = ps.get("n_runs", 0)
            summary = _summarize_errors_across_runs(by_model[model])
            tag = summary.split(":")[0].split(";")[0].strip()
            model_summaries.append(f"{model} ({nc}/{nr}): {tag}")

        dimension_cols = [
            "amendment_offer", "amendment_type", "target_item",
            "target_field", "target_field_value", "new_item", "new_item_size",
        ]

        row = {
            "example_id": sid,
            "amendment_type": first["amendment_type"],
            "template_id": meta.get("template_id", ""),
            "edit_action": first["edit_action"],
            "k5_avg_accuracy": f"{sample_avg_acc.get(sid, 0):.2%}",
            "n_models_failed": len(models_failed),
            "n_models_total": total_models,
            "dominant_error": dominant,
            "utterance_original": first["utterance_original"],
            "utterance_amendment": first["utterance_amendment"],
            "expected_order": first["expected_order"],
        }
        for dc in dimension_cols:
            row[f"dim_{dc}"] = dims.get(dc, "")
        row["component_count"] = diff.get("component_count", "")
        row["implicit_component_count"] = diff.get("implicit_component_count", "")
        row["max_implicitness"] = diff.get("max_implicitness", "")
        row["total"] = diff.get("total", "")
        row["template_string"] = meta.get("template_string", "")
        row["models_failed"] = "; ".join(models_failed)
        row["n_top5_failed"] = len(top5_failed)
        row["top5_failed"] = "; ".join(top5_failed) if top5_failed else ""
        row["n_high_acc_failed"] = len(high_acc_failed)
        row["n_flagship_failed"] = len(flagship_failed)
        row["flagship_failed"] = "; ".join(flagship_failed) if flagship_failed else ""

        _ss = subset_stats or {}
        for set_name in ["all", "top5", "high_acc", "flagship"]:
            ss = _ss.get(set_name, {})
            suffix = "" if set_name == "all" else f"_{set_name}"
            for metric in ["avg_accuracy", "pass_at_k", "pass_pow_k"]:
                if metric == "avg_accuracy" and set_name == "all":
                    continue  # already present as k5_avg_accuracy
                val = ss.get(metric, {}).get(sid)
                col = f"{metric}{suffix}"
                row[col] = f"{val:.2%}" if val is not None else ""

        row["model_error_breakdown"] = " | ".join(model_summaries)

        summary_rows.append(row)

    # --- Append rows for perfect examples (zero errors across all models/runs) ---
    if all_sample_ids is not None:
        error_sids = set(grouped.keys())
        perfect_sids = sorted(all_sample_ids - error_sids)
        dimension_cols = [
            "amendment_offer", "amendment_type", "target_item",
            "target_field", "target_field_value", "new_item", "new_item_size",
        ]
        for sid in perfect_sids:
            sample = dataset.get(sid, {})
            if not sample:
                continue
            dims = sample.get("dimensions", {})
            diff = sample.get("difficulty", {})
            meta = sample.get("metadata", {})
            gt_items = sample.get("groundtruth", {}).get("order", {}).get("items", [])

            row = {
                "example_id": sid,
                "amendment_type": meta.get("amendment_type", ""),
                "template_id": meta.get("template_id", ""),
                "edit_action": format_edit_action(sample),
                "k5_avg_accuracy": f"{sample_avg_acc.get(sid, 1.0):.2%}",
                "n_models_failed": 0,
                "n_models_total": total_models,
                "dominant_error": "",
                "utterance_original": sample.get("original_order_utterance", ""),
                "utterance_amendment": sample.get("amendment_utterance", ""),
                "expected_order": compact_order(gt_items),
            }
            for dc in dimension_cols:
                row[f"dim_{dc}"] = dims.get(dc, "")
            row["component_count"] = diff.get("component_count", "")
            row["implicit_component_count"] = diff.get("implicit_component_count", "")
            row["max_implicitness"] = diff.get("max_implicitness", "")
            row["total"] = diff.get("total", "")
            row["template_string"] = meta.get("template_string", "")
            row["models_failed"] = ""
            row["n_top5_failed"] = 0
            row["top5_failed"] = ""
            row["n_high_acc_failed"] = 0
            row["n_flagship_failed"] = 0
            row["flagship_failed"] = ""

            _ss = subset_stats or {}
            for set_name in ["all", "top5", "high_acc", "flagship"]:
                ss = _ss.get(set_name, {})
                suffix = "" if set_name == "all" else f"_{set_name}"
                for metric in ["avg_accuracy", "pass_at_k", "pass_pow_k"]:
                    if metric == "avg_accuracy" and set_name == "all":
                        continue
                    val = ss.get(metric, {}).get(sid)
                    col = f"{metric}{suffix}"
                    row[col] = f"{val:.2%}" if val is not None else ""

            row["model_error_breakdown"] = ""
            summary_rows.append(row)

    return summary_rows


def _write_csv(path: str, rows: list[dict]):
    if not rows:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Export error details CSV (one row per example/model/run)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--results-dir", required=True,
                        help="Directory with eval result JSONs (e.g. results/broad/eval_results/k5)")
    parser.add_argument("--models-dir", default="results/broad/model_outputs",
                        help="Directory with model prediction files")
    parser.add_argument("--instruction", default="menu_simple",
                        help="Instruction subdirectory (default: menu_simple)")
    parser.add_argument("--dataset", required=True,
                        help="Dataset JSONL path")
    parser.add_argument("--output", "-o", required=True,
                        help="Output CSV path")
    parser.add_argument("--ignore-csv", default=None,
                        help="CSV with example_id column for examples to ignore")
    parser.add_argument("--top-n-models", type=int, default=None,
                        help="Restrict to top N models by avg k5 accuracy")
    parser.add_argument("--min-fail-runs", type=int, default=1,
                        help="Only include (example, model) pairs where model failed >= N runs (default: 1)")
    parser.add_argument("--dataset-name", default="dataset_simple_constrained",
                        help="Prediction filename prefix (default: dataset_simple_constrained)")
    parser.add_argument("--high-accuracy-threshold", type=float, default=95.0,
                        help="Avg accuracy %% threshold for 'high accuracy' model set (default: 95)")
    parser.add_argument("--flagship-models", default=None,
                        help="Comma-separated list of flagship model names (default: built-in list)")

    args = parser.parse_args()

    ignore_ids = None
    if args.ignore_csv:
        ignore_ids = load_ignore_ids(args.ignore_csv)
        print(f"Loaded {len(ignore_ids)} example IDs to ignore")

    flagship = None
    if args.flagship_models:
        flagship = [m.strip() for m in args.flagship_models.split(",")]

    export_error_details(
        dataset_path=args.dataset,
        results_dir=args.results_dir,
        models_dir=args.models_dir,
        instruction=args.instruction,
        output_path=args.output,
        ignore_ids=ignore_ids,
        top_n_models=args.top_n_models,
        min_fail_runs=args.min_fail_runs,
        dataset_name=args.dataset_name,
        high_accuracy_threshold=args.high_accuracy_threshold,
        flagship_models=flagship,
    )


if __name__ == "__main__":
    main()

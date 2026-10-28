"""
Analyze E7 (clarification experiment) results.

Computes:
  1. Order accuracy (using eval_orders.eval_order)
  2. Clarification metrics (rate, slot recall/precision, unnecessary rate)
  3. pass@k / pass^k (when k>1 runs available)
  4. Comparison to E1/E3 baselines on same sample IDs
  5. Split by clean vs blacklisted (truly ambiguous) subsets

Supports both the main dataset (330 examples) and the recency-ambiguous dataset (50 examples).

Usage:
    cd submission

    # Main dataset (k=5):
    python -m evaluation.analyze_clarification \
        --predictions-dir results/hard_inference/model_outputs_clarification/ \
        --dataset datasets/e6_clarification_subset.jsonl \
        --baseline-dir results/hard_inference/eval_results/ \
        -o results/hard_inference/analysis/e6_clarification/

    # Recency ambiguous dataset (k=5):
    python -m evaluation.analyze_clarification \
        --predictions-dir results/hard_inference/model_outputs_clarification/ \
        --dataset datasets/e6_recency_ambiguous.jsonl \
        -o results/hard_inference/analysis/e6_clarification/recency/
"""

import json
import argparse
import re
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Set, Optional, Tuple

from .eval_orders import eval_order
from .evaluate_predictions import get_prediction_order

# ============================================================================
# Constants
# ============================================================================

DIMENSION_TO_SLOT = {
    "target_item": "target_item",
    "target_field": "target_field",
    "target_field_value": "size",
    "new_item_size": "new_item_size",
    "amendment_type": "operation",
    "delete_action": "operation",
    "add_action": "operation",
}

E7_MODELS = [
    "gemini-2.5-flash", "gemini-2.5-pro",
    "gpt-4o", "gpt-5",
    "claude-haiku-4-5", "claude-sonnet-4-5", "claude-opus-4-6",
    "hermes-3-llama-3.1-405b", "deepseek-v3.2",
]

FLAGSHIP_MODELS = [
    "claude-opus-4-6", "claude-sonnet-4-5",
    "gpt-5", "gpt-4o",
    "gemini-2.5-pro",
    "hermes-3-llama-3.1-405b", "deepseek-v3.2",
]


# ============================================================================
# Helpers
# ============================================================================

def get_ground_truth_slots(dimensions: dict) -> Set[str]:
    """Get the set of truly implicit slots for an example."""
    slots = set()
    for dim_key, dim_val in dimensions.items():
        if isinstance(dim_val, str) and "implicit" in dim_val:
            slot = DIMENSION_TO_SLOT.get(dim_key)
            if slot:
                slots.add(slot)
    return slots


def count_implicit_dims(dimensions: dict) -> int:
    count = 0
    for v in dimensions.values():
        if isinstance(v, str) and "implicit" in v:
            count += 1
    return count


def load_dataset(dataset_path: Path) -> Dict[str, dict]:
    """Load dataset JSONL into {sample_id: record} lookup."""
    lookup = {}
    with open(dataset_path) as f:
        for line in f:
            if not line.strip():
                continue
            ex = json.loads(line)
            sid = ex.get("sample_id", ex.get("id"))
            if sid:
                lookup[sid] = ex
    return lookup


def is_blacklisted(example: dict) -> bool:
    """Check if example is flagged as blacklisted (truly ambiguous)."""
    meta = example.get("e6_metadata", example.get("metadata", {}))
    if isinstance(meta, dict):
        return meta.get("blacklisted", False)
    return False


def load_predictions_file(path: Path) -> List[dict]:
    """Load a predictions JSONL file."""
    preds = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                preds.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return preds


def find_run_files(model_dir: Path, dataset_stem: str) -> List[Tuple[int, Path]]:
    """Find all run files for a model+dataset, returns sorted (run_idx, path) pairs."""
    instruction_dir = model_dir / "menu_simple_clarification"
    if not instruction_dir.exists():
        return []

    runs = []
    for f in instruction_dir.iterdir():
        if not f.name.startswith(dataset_stem) or not f.name.endswith(".jsonl"):
            continue
        # Parse run index from filename
        m = re.search(r"__run_(\d+)\.jsonl$", f.name)
        if m:
            runs.append((int(m.group(1)), f))
        elif f.name == f"{dataset_stem}_predictions.jsonl":
            runs.append((0, f))

    return sorted(runs, key=lambda x: x[0])


# ============================================================================
# Per-run evaluation
# ============================================================================

def evaluate_run(predictions: List[dict], dataset_lookup: Dict[str, dict],
                 subset_ids: Optional[Set[str]] = None) -> dict:
    """
    Evaluate a single run: accuracy + clarification metrics.

    Returns dict with per-example results and aggregate metrics.
    """
    per_example = {}

    for pred in predictions:
        sid = pred.get("id")
        if not sid:
            continue
        if subset_ids and sid not in subset_ids:
            continue

        prediction = pred.get("prediction", {})
        if isinstance(prediction, dict) and "error" in prediction:
            per_example[sid] = {"correct": None, "error": True,
                                "asked": False, "slots_asked": set()}
            continue

        # Accuracy
        groundtruth = pred.get("groundtruth")
        if not groundtruth:
            ds_rec = dataset_lookup.get(sid, {})
            groundtruth = ds_rec.get("groundtruth")

        if groundtruth:
            pred_order = get_prediction_order(prediction)
            correct = eval_order(groundtruth, pred_order)
        else:
            correct = None

        # Clarification
        asked = pred.get("asked_clarification", False)
        clar_call = pred.get("clarification_call")
        slots_asked = set()
        if asked and clar_call:
            slots_asked = set(clar_call.get("missing_slots", []))

        per_example[sid] = {
            "correct": correct,
            "error": False,
            "asked": asked,
            "slots_asked": slots_asked,
        }

    return per_example


def compute_metrics(per_example: dict, dataset_lookup: Dict[str, dict]) -> dict:
    """Compute aggregate metrics from per-example results."""
    total = 0
    correct_count = 0
    errors = 0
    asked_count = 0
    acc_when_asked = []
    acc_when_not_asked = []

    # Slot metrics (overall and conditional on asking)
    total_gt_slots = 0
    total_pred_slots = 0
    correct_slots = 0
    gt_slots_when_asked = 0
    correct_slots_when_asked = 0

    # Per-slot tracking
    by_slot_gt = defaultdict(lambda: {"total": 0, "recalled": 0})
    by_slot_pred = defaultdict(lambda: {"total": 0, "correct": 0})

    # Unnecessary clarification (on explicit/vanilla examples)
    explicit_total = 0
    unnecessary_asks = 0

    # By dim count
    by_dim_count = defaultdict(lambda: {"total": 0, "asked": 0, "correct": 0})

    for sid, result in per_example.items():
        if result["error"]:
            errors += 1
            continue

        total += 1
        is_correct = result["correct"]
        asked = result["asked"]
        slots_asked = result["slots_asked"]

        if is_correct:
            correct_count += 1

        # Get ground truth slots
        ds_rec = dataset_lookup.get(sid, {})
        dimensions = ds_rec.get("dimensions", {})
        gt_slots = get_ground_truth_slots(dimensions)
        n_implicit = len(gt_slots)
        dim_count = count_implicit_dims(dimensions)

        by_dim_count[dim_count]["total"] += 1
        if is_correct:
            by_dim_count[dim_count]["correct"] += 1

        if asked:
            asked_count += 1
            by_dim_count[dim_count]["asked"] += 1
            if is_correct is not None:
                acc_when_asked.append(is_correct)

            # Slot recall/precision
            total_gt_slots += len(gt_slots)
            total_pred_slots += len(slots_asked)
            hits = slots_asked & gt_slots
            correct_slots += len(hits)

            # Conditional slot recall (only among examples that asked)
            gt_slots_when_asked += len(gt_slots)
            correct_slots_when_asked += len(hits)

            for slot in gt_slots:
                by_slot_gt[slot]["total"] += 1
                if slot in slots_asked:
                    by_slot_gt[slot]["recalled"] += 1

            for slot in slots_asked:
                by_slot_pred[slot]["total"] += 1
                if slot in gt_slots:
                    by_slot_pred[slot]["correct"] += 1

            # Unnecessary: asked on explicit example
            if n_implicit == 0:
                explicit_total += 1
                unnecessary_asks += 1
        else:
            if is_correct is not None:
                acc_when_not_asked.append(is_correct)
            total_gt_slots += len(gt_slots)
            for slot in gt_slots:
                by_slot_gt[slot]["total"] += 1
            if n_implicit == 0:
                explicit_total += 1

    metrics = {
        "n": total,
        "errors": errors,
        "accuracy": (correct_count / total * 100) if total else 0,
        "correct_count": correct_count,
        "clarification_rate": (asked_count / total * 100) if total else 0,
        "acc_when_asked": (sum(acc_when_asked) / len(acc_when_asked) * 100) if acc_when_asked else None,
        "acc_when_not_asked": (sum(acc_when_not_asked) / len(acc_when_not_asked) * 100) if acc_when_not_asked else None,
        "slot_recall": (correct_slots / total_gt_slots * 100) if total_gt_slots else 0,
        "slot_recall_when_asked": (correct_slots_when_asked / gt_slots_when_asked * 100) if gt_slots_when_asked else None,
        "slot_precision": (correct_slots / total_pred_slots * 100) if total_pred_slots else 0,
        "unnecessary_rate": (unnecessary_asks / explicit_total * 100) if explicit_total else 0,
        "asked_count": asked_count,
        "did_not_ask_count": total - asked_count,
    }

    # Per-slot recall
    metrics["per_slot_recall"] = {}
    for slot, d in sorted(by_slot_gt.items()):
        metrics["per_slot_recall"][slot] = {
            "n": d["total"],
            "recalled": d["recalled"],
            "recall": (d["recalled"] / d["total"] * 100) if d["total"] else 0,
        }

    # Per-slot precision
    metrics["per_slot_precision"] = {}
    for slot, d in sorted(by_slot_pred.items()):
        metrics["per_slot_precision"][slot] = {
            "n": d["total"],
            "correct": d["correct"],
            "precision": (d["correct"] / d["total"] * 100) if d["total"] else 0,
        }

    # By dim count
    metrics["by_dim_count"] = {}
    for k in sorted(by_dim_count.keys()):
        d = by_dim_count[k]
        metrics["by_dim_count"][str(k)] = {
            "n": d["total"],
            "asked": d["asked"],
            "ask_rate": (d["asked"] / d["total"] * 100) if d["total"] else 0,
            "accuracy": (d["correct"] / d["total"] * 100) if d["total"] else 0,
        }

    return metrics


# ============================================================================
# 2x2 Breakdown: Asked x Correct
# ============================================================================

def compute_e6_only_confusion(all_per_example_runs: List[dict],
                              target_ids: Set[str]) -> Optional[dict]:
    """
    Compute E6-only 2x2: (Asked/NoAsk) x (Correct/Wrong).

    Returns average counts per run and percentages.
    """
    n_runs = len(all_per_example_runs)
    if n_runs == 0:
        return None

    cells = defaultdict(int)
    total = 0

    for per_example in all_per_example_runs:
        for sid in target_ids:
            result = per_example.get(sid)
            if not result or result["error"] or result["correct"] is None:
                continue
            total += 1
            cells[(result["asked"], result["correct"])] += 1

    if total == 0:
        return None

    n_per_run = total / n_runs

    return {
        "n_total": total,
        "n_runs": n_runs,
        "n_per_run": n_per_run,
        # Raw counts (summed across all runs)
        "ask_correct": cells[(True, True)],
        "ask_wrong": cells[(True, False)],
        "noask_correct": cells[(False, True)],
        "noask_wrong": cells[(False, False)],
        # Averages per run
        "ask_correct_per_run": cells[(True, True)] / n_runs,
        "ask_wrong_per_run": cells[(True, False)] / n_runs,
        "noask_correct_per_run": cells[(False, True)] / n_runs,
        "noask_wrong_per_run": cells[(False, False)] / n_runs,
        # Percentages (of total)
        "ask_correct_pct": cells[(True, True)] / total * 100,
        "ask_wrong_pct": cells[(True, False)] / total * 100,
        "noask_correct_pct": cells[(False, True)] / total * 100,
        "noask_wrong_pct": cells[(False, False)] / total * 100,
    }


def compute_e1_cross_confusion(all_per_example_runs: List[dict],
                               e1_per_run_correct: List[Dict[str, bool]],
                               target_ids: Set[str]) -> Optional[dict]:
    """
    Compute 2x2x2: (E1 correct/wrong) x (Asked/NoAsk) x (E6 correct/wrong).

    Paired by run index. Returns average counts per run and percentages.
    """
    if not e1_per_run_correct:
        return None

    cells = defaultdict(int)
    total = 0
    n_runs = min(len(all_per_example_runs), len(e1_per_run_correct))

    for run_idx in range(n_runs):
        e6_run = all_per_example_runs[run_idx]
        e1_run = e1_per_run_correct[run_idx]

        for sid in target_ids:
            e6_result = e6_run.get(sid)
            if not e6_result or e6_result["error"] or e6_result["correct"] is None:
                continue
            if sid not in e1_run:
                continue

            total += 1
            e1_correct = e1_run[sid]
            e6_correct = e6_result["correct"]
            asked = e6_result["asked"]
            cells[(e1_correct, asked, e6_correct)] += 1

    if total == 0:
        return None

    n_per_run = total / n_runs if n_runs else 0

    return {
        "n_total": total,
        "n_runs": n_runs,
        "n_per_run": n_per_run,
        # E1 correct branch (avg per run)
        "e1right_noask_e6right": cells[(True, False, True)] / n_runs,
        "e1right_ask_e6right": cells[(True, True, True)] / n_runs,
        "e1right_ask_e6wrong": cells[(True, True, False)] / n_runs,
        "e1right_noask_e6wrong": cells[(True, False, False)] / n_runs,
        # E1 wrong branch (avg per run)
        "e1wrong_ask_e6right": cells[(False, True, True)] / n_runs,
        "e1wrong_ask_e6wrong": cells[(False, True, False)] / n_runs,
        "e1wrong_noask_e6right": cells[(False, False, True)] / n_runs,
        "e1wrong_noask_e6wrong": cells[(False, False, False)] / n_runs,
        # Key rates (percentages of total)
        "asking_helped_pct": cells[(False, True, True)] / total * 100,
        "asking_hurt_pct": cells[(True, True, False)] / total * 100,
        "should_have_asked_pct": cells[(False, False, False)] / total * 100,
        "unnecessary_harmless_pct": cells[(True, True, True)] / total * 100,
        # E1 breakdown
        "e1_correct_pct": sum(v for (e1c, _, _), v in cells.items() if e1c) / total * 100,
        "e1_wrong_pct": sum(v for (e1c, _, _), v in cells.items() if not e1c) / total * 100,
    }


def load_e1_per_run_correctness(raw_predictions_base: Path, model: str,
                                 target_ids: Set[str]) -> List[Dict[str, bool]]:
    """
    Load E1 per-example correctness for each of k=5 runs from raw prediction files.

    Returns a list of dicts: [{sample_id: bool}, ...] for each run.
    """
    model_dir = raw_predictions_base / "model_outputs" / model / "menu_simple"
    if not model_dir.exists():
        return []

    runs = []
    for run_idx in range(5):
        fname = f"hard_inference_dataset_predictions__run_{run_idx}.jsonl"
        fpath = model_dir / fname
        if not fpath.exists():
            continue

        run_correct = {}
        with open(fpath) as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    pred_record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sid = pred_record.get("id", "")
                if sid not in target_ids:
                    continue
                prediction = pred_record.get("prediction")
                groundtruth = pred_record.get("groundtruth")
                if prediction is None or groundtruth is None:
                    continue
                try:
                    correct = eval_order(groundtruth, prediction)
                except Exception:
                    correct = False
                run_correct[sid] = correct
        runs.append(run_correct)

    return runs


# ============================================================================
# Multi-run aggregation (pass@k, pass^k)
# ============================================================================

def compute_pass_at_k(runs_per_example: Dict[str, List[bool]]) -> dict:
    """
    Compute pass@k and pass^k from multiple runs.

    pass@k: fraction of examples where at least 1 of k runs is correct
    pass^k: fraction of examples where all k runs are correct
    avg: simple average accuracy across runs
    """
    if not runs_per_example:
        return {"pass_at_k": None, "pass_pow_k": None, "avg_accuracy": None, "k": 0}

    k_values = [len(v) for v in runs_per_example.values()]
    k = min(k_values) if k_values else 0

    pass_at_k_count = 0
    pass_pow_k_count = 0
    total_correct = 0
    total_attempts = 0
    n = len(runs_per_example)

    for sid, results in runs_per_example.items():
        valid = [r for r in results if r is not None]
        if not valid:
            continue
        if any(valid):
            pass_at_k_count += 1
        if all(valid):
            pass_pow_k_count += 1
        total_correct += sum(valid)
        total_attempts += len(valid)

    return {
        "pass_at_k": (pass_at_k_count / n * 100) if n else None,
        "pass_pow_k": (pass_pow_k_count / n * 100) if n else None,
        "avg_accuracy": (total_correct / total_attempts * 100) if total_attempts else None,
        "k": k,
        "n_examples": n,
    }


def aggregate_clarification_metrics(all_run_metrics: List[dict]) -> dict:
    """Average clarification metrics across multiple runs."""
    if not all_run_metrics:
        return {}

    k = len(all_run_metrics)
    keys_to_avg = ["clarification_rate", "slot_recall", "slot_recall_when_asked",
                   "slot_precision", "unnecessary_rate", "acc_when_asked", "acc_when_not_asked"]

    avg = {"k": k}
    for key in keys_to_avg:
        values = [m[key] for m in all_run_metrics if m.get(key) is not None]
        avg[key] = sum(values) / len(values) if values else None

    # Average asked_count per run
    asked_counts = [m.get("asked_count", 0) for m in all_run_metrics]
    avg["asked_count"] = sum(asked_counts) / len(asked_counts) if asked_counts else 0

    return avg


# ============================================================================
# Baseline loading
# ============================================================================

def load_baseline_accuracy(baseline_dir: Path, experiment: str, model: str,
                           target_ids: Set[str]) -> Optional[dict]:
    """
    Load baseline (E1 or E3) per-example accuracy for a model on specific IDs.

    Returns dict with avg accuracy over k=5 runs, pass@k, pass^k on target_ids.
    """
    exp_dir = baseline_dir / experiment
    if not exp_dir.exists():
        return None

    # Find instruction prefix
    instr_map = {"e1_standard": "menu_simple", "e3_fc": "menu_simple_fc"}
    instr = instr_map.get(experiment, "menu_simple")

    runs_per_example: Dict[str, List[bool]] = defaultdict(list)

    for run_idx in range(5):
        fname = f"{model}_{instr}__run_{run_idx}.json"
        fpath = exp_dir / fname
        if not fpath.exists():
            continue

        with open(fpath) as f:
            data = json.load(f)

        agg = data.get("aggregate", {})
        correct_ids = set(agg.get("correct_ids", []))
        incorrect_ids = set(agg.get("incorrect_ids", []))

        for sid in target_ids:
            if sid in correct_ids:
                runs_per_example[sid].append(True)
            elif sid in incorrect_ids:
                runs_per_example[sid].append(False)

    if not runs_per_example:
        return None

    pass_k = compute_pass_at_k(runs_per_example)

    # Also compute raw accuracy per run and average
    n_runs = max(len(v) for v in runs_per_example.values()) if runs_per_example else 0

    return {
        "avg_accuracy": pass_k["avg_accuracy"],
        "pass_at_k": pass_k["pass_at_k"],
        "pass_pow_k": pass_k["pass_pow_k"],
        "k": n_runs,
        "n_examples_matched": len(runs_per_example),
    }


def load_baseline_from_raw_predictions(predictions_base_dir: Path, experiment: str,
                                        model: str, target_ids: Set[str],
                                        dataset_lookup: Dict[str, dict]) -> Optional[dict]:
    """
    Load baseline accuracy from raw prediction JSONL files (for IDs not in eval_results).

    Used when the target IDs were excluded from the standard evaluation (e.g. recency-
    blacklisted examples). Computes order-level accuracy directly from prediction files.
    """
    # Map experiment to output directory and instruction prefix
    dir_map = {
        "e1_standard": ("model_outputs", "menu_simple"),
        "e3_fc": ("model_outputs_fc", "menu_simple_fc"),
    }
    if experiment not in dir_map:
        return None

    output_subdir, instr = dir_map[experiment]
    model_instr_dir = predictions_base_dir / output_subdir / model / instr
    if not model_instr_dir.exists():
        return None

    runs_per_example: Dict[str, List[bool]] = defaultdict(list)

    for run_idx in range(5):
        fname = f"hard_inference_dataset_predictions__run_{run_idx}.jsonl"
        fpath = model_instr_dir / fname
        if not fpath.exists():
            continue

        with open(fpath) as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    pred_record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sid = pred_record.get("id", "")
                if sid not in target_ids:
                    continue

                prediction = pred_record.get("prediction")
                groundtruth = pred_record.get("groundtruth")
                if prediction is None or groundtruth is None:
                    continue

                # Use eval_order for consistency
                try:
                    correct = eval_order(prediction, groundtruth)
                except Exception:
                    correct = False
                runs_per_example[sid].append(correct)

    if not runs_per_example:
        return None

    pass_k = compute_pass_at_k(runs_per_example)
    n_runs = max(len(v) for v in runs_per_example.values()) if runs_per_example else 0

    return {
        "avg_accuracy": pass_k["avg_accuracy"],
        "pass_at_k": pass_k["pass_at_k"],
        "pass_pow_k": pass_k["pass_pow_k"],
        "k": n_runs,
        "n_examples_matched": len(runs_per_example),
    }


# ============================================================================
# Main analysis
# ============================================================================

def analyze_model(model_name: str, predictions_dir: Path, dataset_lookup: Dict[str, dict],
                  dataset_stem: str, baseline_dir: Optional[Path] = None,
                  raw_predictions_base: Optional[Path] = None) -> Optional[dict]:
    """Full analysis for one model: all runs, accuracy, clarification, baselines."""
    model_dir = predictions_dir / model_name
    run_files = find_run_files(model_dir, dataset_stem)

    if not run_files:
        return None

    # Determine clean vs blacklisted IDs
    all_ids = set(dataset_lookup.keys())
    blacklisted_ids = {sid for sid, ex in dataset_lookup.items() if is_blacklisted(ex)}
    clean_ids = all_ids - blacklisted_ids

    # Evaluate each run
    all_per_example_runs = []
    all_metrics_clean = []
    all_metrics_ambig = []
    all_metrics_full = []

    for run_idx, run_path in run_files:
        preds = load_predictions_file(run_path)
        per_example = evaluate_run(preds, dataset_lookup)
        all_per_example_runs.append(per_example)

        # Compute metrics on clean subset
        clean_results = {k: v for k, v in per_example.items() if k in clean_ids}
        if clean_results:
            all_metrics_clean.append(compute_metrics(clean_results, dataset_lookup))

        # Compute metrics on blacklisted subset
        ambig_results = {k: v for k, v in per_example.items() if k in blacklisted_ids}
        if ambig_results:
            all_metrics_ambig.append(compute_metrics(ambig_results, dataset_lookup))

        # Full dataset metrics
        all_metrics_full.append(compute_metrics(per_example, dataset_lookup))

    # Multi-run aggregation
    k = len(run_files)

    # Build per-example accuracy across runs for pass@k
    runs_per_example_clean: Dict[str, List[bool]] = defaultdict(list)
    runs_per_example_ambig: Dict[str, List[bool]] = defaultdict(list)
    runs_per_example_full: Dict[str, List[bool]] = defaultdict(list)

    for per_example in all_per_example_runs:
        for sid, result in per_example.items():
            if result["error"] or result["correct"] is None:
                continue
            runs_per_example_full[sid].append(result["correct"])
            if sid in clean_ids:
                runs_per_example_clean[sid].append(result["correct"])
            elif sid in blacklisted_ids:
                runs_per_example_ambig[sid].append(result["correct"])

    # Compute pass@k
    pass_k_clean = compute_pass_at_k(runs_per_example_clean)
    pass_k_ambig = compute_pass_at_k(runs_per_example_ambig)
    pass_k_full = compute_pass_at_k(runs_per_example_full)

    # Average clarification metrics across runs
    avg_clar_clean = aggregate_clarification_metrics(all_metrics_clean)
    avg_clar_full = aggregate_clarification_metrics(all_metrics_full)

    # Load baselines (E1, E3) for comparison — use clean_ids only
    baselines = {}
    if baseline_dir:
        for exp in ["e1_standard", "e3_fc"]:
            bl = load_baseline_accuracy(baseline_dir, exp, model_name, clean_ids)
            if bl:
                baselines[exp] = bl

    # Load baselines for blacklisted/all IDs from raw prediction files
    # (needed when blacklisted IDs were excluded from eval_results)
    baselines_blacklisted = {}
    baselines_all = {}
    if raw_predictions_base and blacklisted_ids:
        for exp in ["e1_standard", "e3_fc"]:
            bl = load_baseline_from_raw_predictions(
                raw_predictions_base, exp, model_name, blacklisted_ids, dataset_lookup)
            if bl:
                baselines_blacklisted[exp] = bl
        # Also compute for all IDs (union)
        all_ids_set = clean_ids | blacklisted_ids
        for exp in ["e1_standard", "e3_fc"]:
            bl = load_baseline_from_raw_predictions(
                raw_predictions_base, exp, model_name, all_ids_set, dataset_lookup)
            if bl:
                baselines_all[exp] = bl
    elif raw_predictions_base and not clean_ids:
        # All examples are blacklisted (recency dataset): load for all IDs
        all_ids_set = set(dataset_lookup.keys())
        for exp in ["e1_standard", "e3_fc"]:
            bl = load_baseline_from_raw_predictions(
                raw_predictions_base, exp, model_name, all_ids_set, dataset_lookup)
            if bl:
                baselines_all[exp] = bl
                baselines_blacklisted[exp] = bl

    # Build result
    result = {
        "model": model_name,
        "k": k,
        "n_clean": len(clean_ids),
        "n_blacklisted": len(blacklisted_ids),
        "clean": {
            "accuracy": pass_k_clean["avg_accuracy"],
            "pass_at_k": pass_k_clean["pass_at_k"],
            "pass_pow_k": pass_k_clean["pass_pow_k"],
            **avg_clar_clean,
        },
    }

    # Add first-run detailed metrics (for full breakdown)
    if all_metrics_clean:
        result["clean"]["per_slot_recall"] = all_metrics_clean[0].get("per_slot_recall", {})
        result["clean"]["per_slot_precision"] = all_metrics_clean[0].get("per_slot_precision", {})
        result["clean"]["by_dim_count"] = all_metrics_clean[0].get("by_dim_count", {})

    if blacklisted_ids:
        result["blacklisted"] = {
            "accuracy": pass_k_ambig["avg_accuracy"],
            "pass_at_k": pass_k_ambig["pass_at_k"],
            "pass_pow_k": pass_k_ambig["pass_pow_k"],
            **(aggregate_clarification_metrics(all_metrics_ambig) if all_metrics_ambig else {}),
        }

    result["full"] = {
        "accuracy": pass_k_full["avg_accuracy"],
        "pass_at_k": pass_k_full["pass_at_k"],
        "pass_pow_k": pass_k_full["pass_pow_k"],
        **avg_clar_full,
    }

    # Baselines (clean)
    if baselines:
        result["baselines"] = baselines
        e1 = baselines.get("e1_standard", {})
        e3 = baselines.get("e3_fc", {})
        e7_acc = result["clean"]["accuracy"]
        if e7_acc is not None:
            if e1.get("avg_accuracy") is not None:
                result["delta_vs_e1"] = e7_acc - e1["avg_accuracy"]
            if e3.get("avg_accuracy") is not None:
                result["delta_vs_e3"] = e7_acc - e3["avg_accuracy"]

    # Baselines (blacklisted / full) — from raw predictions
    if baselines_blacklisted:
        result["baselines_blacklisted"] = baselines_blacklisted
        e1_bl = baselines_blacklisted.get("e1_standard", {})
        bl_acc = result.get("blacklisted", {}).get("accuracy")
        if bl_acc is not None and e1_bl.get("avg_accuracy") is not None:
            result["delta_vs_e1_blacklisted"] = bl_acc - e1_bl["avg_accuracy"]
    if baselines_all:
        result["baselines_all"] = baselines_all
        if not baselines and baselines_all:
            result["baselines"] = baselines_all
            e1 = baselines_all.get("e1_standard", {})
            e3 = baselines_all.get("e3_fc", {})
            full_acc = result["full"]["accuracy"]
            if full_acc is not None:
                if e1.get("avg_accuracy") is not None:
                    result["delta_vs_e1"] = full_acc - e1["avg_accuracy"]
                if e3.get("avg_accuracy") is not None:
                    result["delta_vs_e3"] = full_acc - e3["avg_accuracy"]

    # Confusion matrices (2x2 breakdowns)
    # Table A: E6-only (Asked x Correct) on clean subset
    target_for_confusion = clean_ids if clean_ids else set(dataset_lookup.keys())
    e6_confusion = compute_e6_only_confusion(all_per_example_runs, target_for_confusion)
    if e6_confusion:
        result["confusion_e6"] = e6_confusion

    # Table B: E1 x E6 cross-reference (paired by run)
    if raw_predictions_base:
        e1_runs = load_e1_per_run_correctness(raw_predictions_base, model_name, target_for_confusion)
        e1_cross = compute_e1_cross_confusion(all_per_example_runs, e1_runs, target_for_confusion)
        if e1_cross:
            result["confusion_e1_cross"] = e1_cross

    return result


# ============================================================================
# Output formatting
# ============================================================================

def _fmt_pct(v, default="n/a"):
    """Format a percentage value, handling None."""
    if v is None:
        return default
    return f"{v:.1f}%"


def print_model_summary(result: dict):
    """Print a concise summary for one model."""
    model = result["model"]
    k = result["k"]
    clean = result.get("clean", {})
    bl = result.get("blacklisted", {})

    print(f"\n{'='*70}")
    print(f"  {model}  (k={k})")
    print(f"{'='*70}")

    # Clean subset
    if result["n_clean"] > 0:
        print(f"\n  CLEAN (n={result['n_clean']}):")
        print(f"    Accuracy:            {_fmt_pct(clean.get('accuracy'))}")
        if k > 1:
            print(f"    pass@{k}:             {_fmt_pct(clean.get('pass_at_k'))}")
            print(f"    pass^{k}:             {_fmt_pct(clean.get('pass_pow_k'))}")
        print(f"    Clarification rate:  {_fmt_pct(clean.get('clarification_rate'))}")
        print(f"    Slot recall:         {_fmt_pct(clean.get('slot_recall'))}")
        print(f"    Slot recall|asked:   {_fmt_pct(clean.get('slot_recall_when_asked'))}")
        print(f"    Slot precision:      {_fmt_pct(clean.get('slot_precision'))}")
        print(f"    Unnecessary rate:    {_fmt_pct(clean.get('unnecessary_rate'))}")

        acc_asked = clean.get("acc_when_asked")
        acc_not = clean.get("acc_when_not_asked")
        if acc_asked is not None:
            print(f"    Acc when asked:      {acc_asked:.1f}%")
        if acc_not is not None:
            print(f"    Acc when NOT asked:  {acc_not:.1f}%")

    # Blacklisted subset
    if bl and result["n_blacklisted"] > 0:
        print(f"\n  BLACKLISTED / AMBIGUOUS (n={result['n_blacklisted']}):")
        print(f"    Accuracy:            {_fmt_pct(bl.get('accuracy'))}")
        print(f"    Clarification rate:  {_fmt_pct(bl.get('clarification_rate'))}")
        print(f"    Slot recall:         {_fmt_pct(bl.get('slot_recall'))}")
        print(f"    Slot recall|asked:   {_fmt_pct(bl.get('slot_recall_when_asked'))}")
        print(f"    Slot precision:      {_fmt_pct(bl.get('slot_precision'))}")

    # Baselines
    baselines = result.get("baselines", {})
    if baselines:
        subset_label = "clean" if result["n_clean"] > 0 else "all"
        print(f"\n  BASELINES (on {subset_label} examples):")
        for exp, bl_data in baselines.items():
            label = "E1" if "e1" in exp else "E3"
            print(f"    {label} avg accuracy:   {bl_data['avg_accuracy']:.1f}% (k={bl_data['k']})")

        delta_e1 = result.get("delta_vs_e1")
        delta_e3 = result.get("delta_vs_e3")
        if delta_e1 is not None:
            sign = "+" if delta_e1 > 0 else ""
            print(f"    E6 - E1 delta:       {sign}{delta_e1:.1f}pp")
        if delta_e3 is not None:
            sign = "+" if delta_e3 > 0 else ""
            print(f"    E6 - E3 delta:       {sign}{delta_e3:.1f}pp")

    # Baselines on blacklisted (if separate from clean baselines)
    bl_bl = result.get("baselines_blacklisted", {})
    if bl_bl and result["n_clean"] > 0:
        print(f"\n  BASELINES (on blacklisted examples):")
        for exp, bl_data in bl_bl.items():
            label = "E1" if "e1" in exp else "E3"
            print(f"    {label} avg accuracy:   {bl_data['avg_accuracy']:.1f}% (k={bl_data['k']})")
        delta = result.get("delta_vs_e1_blacklisted")
        if delta is not None:
            sign = "+" if delta > 0 else ""
            print(f"    E6 - E1 delta:       {sign}{delta:.1f}pp")


def compute_group_average(results: Dict[str, dict], model_list: List[str],
                          subset_key: str = "clean") -> dict:
    """Compute average metrics across a group of models."""
    keys_to_avg = ["accuracy", "pass_at_k", "pass_pow_k",
                   "clarification_rate", "slot_recall", "slot_recall_when_asked",
                   "slot_precision", "unnecessary_rate",
                   "acc_when_asked", "acc_when_not_asked"]

    group_data = {}
    for key in keys_to_avg:
        values = []
        for model in model_list:
            r = results.get(model)
            if not r:
                continue
            sub = r.get(subset_key, {})
            v = sub.get(key)
            if v is not None:
                values.append(v)
        group_data[key] = (sum(values) / len(values)) if values else None

    # Baseline averages
    for exp in ["e1_standard", "e3_fc"]:
        values = []
        for model in model_list:
            r = results.get(model)
            if not r:
                continue
            bl = r.get("baselines", {}).get(exp, {})
            v = bl.get("avg_accuracy")
            if v is not None:
                values.append(v)
        group_data[f"{exp}_avg"] = (sum(values) / len(values)) if values else None

    # Delta averages
    for delta_key in ["delta_vs_e1", "delta_vs_e3"]:
        values = []
        for model in model_list:
            r = results.get(model)
            if not r:
                continue
            v = r.get(delta_key)
            if v is not None:
                values.append(v)
        group_data[delta_key] = (sum(values) / len(values)) if values else None

    return group_data


def write_summary_csv(results: Dict[str, dict], output_path: Path, subset_key: str = "clean"):
    """Write summary CSV with key metrics per model, plus group averages."""

    def fmt(v):
        if v is None or v == "":
            return ""
        return f"{v:.2f}"

    with open(output_path, "w") as f:
        header = ("model,k,n,accuracy,pass_at_k,pass_pow_k,"
                  "clar_rate,slot_recall,slot_recall_when_asked,slot_precision,"
                  "unnecessary_rate,acc_when_asked,acc_when_not_asked,"
                  "e1_accuracy,e3_accuracy,delta_e1,delta_e3")
        f.write(header + "\n")

        for model in E7_MODELS:
            r = results.get(model)
            if not r:
                continue

            # Use clean if available, otherwise full (for recency dataset)
            if r["n_clean"] > 0:
                sub = r.get("clean", {})
                n = r["n_clean"]
            else:
                sub = r.get("full", r.get("blacklisted", {}))
                n = r.get("n_blacklisted", 0)

            bl = r.get("baselines", {})
            e1_acc = bl.get("e1_standard", {}).get("avg_accuracy", "")
            e3_acc = bl.get("e3_fc", {}).get("avg_accuracy", "")
            delta_e1 = r.get("delta_vs_e1", "")
            delta_e3 = r.get("delta_vs_e3", "")

            row = [
                model, str(r["k"]), str(n),
                fmt(sub.get("accuracy")), fmt(sub.get("pass_at_k")), fmt(sub.get("pass_pow_k")),
                fmt(sub.get("clarification_rate")), fmt(sub.get("slot_recall")),
                fmt(sub.get("slot_recall_when_asked")), fmt(sub.get("slot_precision")),
                fmt(sub.get("unnecessary_rate")),
                fmt(sub.get("acc_when_asked")), fmt(sub.get("acc_when_not_asked")),
                fmt(e1_acc), fmt(e3_acc), fmt(delta_e1), fmt(delta_e3),
            ]
            f.write(",".join(row) + "\n")

        # Group averages
        for label, model_list in [("FLAGSHIP_AVG", FLAGSHIP_MODELS), ("ALL_AVG", E7_MODELS)]:
            g = compute_group_average(results, model_list, subset_key)
            row = [
                label, "", "",
                fmt(g.get("accuracy")), fmt(g.get("pass_at_k")), fmt(g.get("pass_pow_k")),
                fmt(g.get("clarification_rate")), fmt(g.get("slot_recall")),
                fmt(g.get("slot_recall_when_asked")), fmt(g.get("slot_precision")),
                fmt(g.get("unnecessary_rate")),
                fmt(g.get("acc_when_asked")), fmt(g.get("acc_when_not_asked")),
                fmt(g.get("e1_standard_avg")), fmt(g.get("e3_fc_avg")),
                fmt(g.get("delta_vs_e1")), fmt(g.get("delta_vs_e3")),
            ]
            f.write(",".join(row) + "\n")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Analyze E6 clarification experiment results")
    parser.add_argument(
        "--predictions-dir", type=str,
        default="results/hard_inference/model_outputs_clarification",
    )
    parser.add_argument(
        "--dataset", type=str,
        default="datasets/e6_clarification_subset.jsonl",
    )
    parser.add_argument(
        "--baseline-dir", type=str, default=None,
        help="Directory containing E1/E3 eval results (e.g. results/hard_inference/eval_results/)",
    )
    parser.add_argument(
        "--raw-predictions-base", type=str, default="results/hard_inference",
        help="Base dir containing model_outputs/ and model_outputs_fc/ for raw baseline computation",
    )
    parser.add_argument(
        "-o", "--output-dir", type=str,
        default="results/hard_inference/analysis/e6_clarification",
    )
    parser.add_argument("--model", type=str, default=None, help="Analyze single model only")
    args = parser.parse_args()

    predictions_dir = Path(args.predictions_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = Path(args.dataset)
    baseline_dir = Path(args.baseline_dir) if args.baseline_dir else None
    raw_predictions_base = Path(args.raw_predictions_base) if args.raw_predictions_base else None

    # Determine dataset stem (for finding prediction files)
    dataset_stem = dataset_path.stem  # e.g. "e6_clarification_subset" or "e6_recency_ambiguous"

    print(f"Dataset: {dataset_path}")
    print(f"Predictions: {predictions_dir}")
    if baseline_dir:
        print(f"Baselines: {baseline_dir}")

    # Load dataset
    dataset_lookup = load_dataset(dataset_path)
    print(f"Loaded {len(dataset_lookup)} examples from dataset")

    blacklisted_ids = {sid for sid, ex in dataset_lookup.items() if is_blacklisted(ex)}
    clean_ids = set(dataset_lookup.keys()) - blacklisted_ids
    print(f"  Clean: {len(clean_ids)}, Blacklisted: {len(blacklisted_ids)}")

    # Determine which models to analyze
    if args.model:
        models = [args.model]
    else:
        models = [d.name for d in predictions_dir.iterdir()
                  if d.is_dir() and d.name != "debug" and d.name in E7_MODELS]
        models.sort(key=lambda m: E7_MODELS.index(m) if m in E7_MODELS else 99)

    # Analyze each model
    all_results = {}
    for model in models:
        result = analyze_model(model, predictions_dir, dataset_lookup,
                               dataset_stem, baseline_dir, raw_predictions_base)
        if result:
            all_results[model] = result
            print_model_summary(result)

    # Write outputs
    if not all_results:
        print("\nNo results found!")
        return

    # Determine primary subset (use "full" if no clean examples, else "clean")
    use_full = (len(clean_ids) == 0)
    subset_label = "Full" if use_full else "Clean"
    subset_key = "full" if use_full else "clean"

    # JSON output
    json_path = output_dir / f"{dataset_stem}_analysis.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n\nJSON results: {json_path}")

    # CSV summary
    csv_path = output_dir / f"{dataset_stem}_summary.csv"
    write_summary_csv(all_results, csv_path, subset_key=subset_key)
    print(f"CSV summary:  {csv_path}")

    # Print comparison table

    def f(v, fmt=".1f"):
        return f"{v:{fmt}}" if v is not None else "-"

    def fd(v):
        if v is None:
            return "-"
        sign = "+" if v > 0 else ""
        return f"{sign}{v:.1f}"

    print(f"\n{'='*110}")
    print(f"COMPARISON TABLE ({subset_label} subset)")
    print(f"{'='*110}")
    print(f"{'Model':<28} {'E7 Acc':>7} {'E1 Acc':>7} {'E3 Acc':>7} {'Δ E1':>6} {'Δ E3':>6} "
          f"{'Clar%':>6} {'n_ask':>6} {'SlotR':>6} {'R|ask':>6} {'SlotP':>6}")
    print("-" * 110)

    for model in E7_MODELS:
        r = all_results.get(model)
        if not r:
            continue
        sub = r.get(subset_key, {})
        bl = r.get("baselines", {})
        e1 = bl.get("e1_standard", {}).get("avg_accuracy")
        e3 = bl.get("e3_fc", {}).get("avg_accuracy")
        d1 = r.get("delta_vs_e1")
        d3 = r.get("delta_vs_e3")
        n_asked = sub.get("asked_count")
        n_ask_str = f"{n_asked:.0f}" if n_asked is not None else "-"

        print(f"{model:<28} {f(sub.get('accuracy')):>7} {f(e1):>7} {f(e3):>7} "
              f"{fd(d1):>6} {fd(d3):>6} {f(sub.get('clarification_rate')):>6} "
              f"{n_ask_str:>6} {f(sub.get('slot_recall')):>6} "
              f"{f(sub.get('slot_recall_when_asked')):>6} {f(sub.get('slot_precision')):>6}")

    # Group averages
    print("-" * 110)
    for label, model_list in [("Flagship (avg)", FLAGSHIP_MODELS), ("All models (avg)", E7_MODELS)]:
        g = compute_group_average(all_results, model_list, subset_key)
        print(f"{label:<28} {f(g.get('accuracy')):>7} {f(g.get('e1_standard_avg')):>7} "
              f"{f(g.get('e3_fc_avg')):>7} {fd(g.get('delta_vs_e1')):>6} "
              f"{fd(g.get('delta_vs_e3')):>6} {f(g.get('clarification_rate')):>6} "
              f"{'':>6} {f(g.get('slot_recall')):>6} "
              f"{f(g.get('slot_recall_when_asked')):>6} {f(g.get('slot_precision')):>6}")

    # ===== Confusion Matrix Tables =====

    # Table A: E6-only 2x2 (Asked x Correct)
    print(f"\n{'='*100}")
    print("TABLE A: E6 Confusion Matrix — Asked x Correct (avg per run)")
    print(f"{'='*100}")
    print(f"{'Model':<28} {'Ask+Correct':>12} {'Ask+Wrong':>10} {'NoAsk+Correct':>14} {'NoAsk+Wrong':>12} {'n/run':>6}")
    print("-" * 100)

    for model in E7_MODELS:
        r = all_results.get(model)
        if not r:
            continue
        cm = r.get("confusion_e6")
        if not cm:
            continue
        n = cm["n_per_run"]
        print(f"{model:<28} "
              f"{cm['ask_correct_per_run']:>5.1f} ({cm['ask_correct_pct']:>4.1f}%) "
              f"{cm['ask_wrong_per_run']:>4.1f} ({cm['ask_wrong_pct']:>4.1f}%) "
              f"{cm['noask_correct_per_run']:>7.1f} ({cm['noask_correct_pct']:>4.1f}%) "
              f"{cm['noask_wrong_per_run']:>5.1f} ({cm['noask_wrong_pct']:>4.1f}%) "
              f"{n:>5.0f}")

    # Averages
    print("-" * 100)
    for label, model_list in [("Flagship (avg)", FLAGSHIP_MODELS), ("All models (avg)", E7_MODELS)]:
        vals = {"ac": [], "aw": [], "nc": [], "nw": []}
        for m in model_list:
            r = all_results.get(m)
            if not r or "confusion_e6" not in r:
                continue
            cm = r["confusion_e6"]
            vals["ac"].append(cm["ask_correct_pct"])
            vals["aw"].append(cm["ask_wrong_pct"])
            vals["nc"].append(cm["noask_correct_pct"])
            vals["nw"].append(cm["noask_wrong_pct"])
        if vals["ac"]:
            avg = {k: sum(v)/len(v) for k, v in vals.items()}
            print(f"{label:<28} {'':>5} ({avg['ac']:>4.1f}%) "
                  f"{'':>4} ({avg['aw']:>4.1f}%) "
                  f"{'':>7} ({avg['nc']:>4.1f}%) "
                  f"{'':>5} ({avg['nw']:>4.1f}%)")

    # Table B: E1 x E6 cross-reference
    has_cross = any("confusion_e1_cross" in r for r in all_results.values())
    if has_cross:
        print(f"\n{'='*120}")
        print("TABLE B: E1 x E6 Cross-Reference — Does asking rescue E1 failures? (avg per run)")
        print(f"{'='*120}")
        print(f"{'Model':<28} {'Helped':>8} {'No help':>8} {'Missed':>8} {'Harmless':>9} {'Hurt':>6} {'E1 wrong':>9} {'n/run':>6}")
        print(f"{'':28} {'ask+fix':>8} {'ask+fail':>8} {'noask+fail':>8} {'ask+ok':>9} {'ask+brk':>6} {'total':>9}")
        print("-" * 120)

        for model in E7_MODELS:
            r = all_results.get(model)
            if not r:
                continue
            cm = r.get("confusion_e1_cross")
            if not cm:
                continue
            n = cm["n_per_run"]
            e1_wrong_n = (cm["e1wrong_ask_e6right"] + cm["e1wrong_ask_e6wrong"] +
                          cm["e1wrong_noask_e6right"] + cm["e1wrong_noask_e6wrong"])
            print(f"{model:<28} "
                  f"{cm['e1wrong_ask_e6right']:>5.1f} ({cm['asking_helped_pct']:>4.1f}%) "
                  f"{cm['e1wrong_ask_e6wrong']:>4.1f} "
                  f"{cm['e1wrong_noask_e6wrong']:>5.1f} ({cm['should_have_asked_pct']:>4.1f}%) "
                  f"{cm['e1right_ask_e6right']:>5.1f} ({cm['unnecessary_harmless_pct']:>4.1f}%) "
                  f"{cm['e1right_ask_e6wrong']:>4.1f} ({cm['asking_hurt_pct']:>4.1f}%) "
                  f"{e1_wrong_n:>6.1f} "
                  f"{n:>5.0f}")

        # Averages
        print("-" * 120)
        for label, model_list in [("Flagship (avg)", FLAGSHIP_MODELS), ("All models (avg)", E7_MODELS)]:
            keys = ["asking_helped_pct", "should_have_asked_pct", "unnecessary_harmless_pct", "asking_hurt_pct"]
            avgs = {}
            n_models = 0
            for m in model_list:
                r = all_results.get(m)
                if not r or "confusion_e1_cross" not in r:
                    continue
                cm = r["confusion_e1_cross"]
                for k in keys:
                    avgs[k] = avgs.get(k, 0) + cm[k]
                n_models += 1
            if n_models:
                avgs = {k: v / n_models for k, v in avgs.items()}
                print(f"{label:<28} "
                      f"{'':>5} ({avgs['asking_helped_pct']:>4.1f}%) "
                      f"{'':>4} "
                      f"{'':>5} ({avgs['should_have_asked_pct']:>4.1f}%) "
                      f"{'':>5} ({avgs['unnecessary_harmless_pct']:>4.1f}%) "
                      f"{'':>4} ({avgs['asking_hurt_pct']:>4.1f}%)")

    # Write confusion matrix CSV
    cm_csv_path = output_dir / f"{dataset_stem}_confusion_matrix.csv"
    with open(cm_csv_path, "w") as fout:
        fout.write("model,ask_correct,ask_correct_pct,ask_wrong,ask_wrong_pct,"
                   "noask_correct,noask_correct_pct,noask_wrong,noask_wrong_pct,n_per_run,"
                   "e1_asking_helped_pct,e1_asking_hurt_pct,e1_should_have_asked_pct,"
                   "e1_unnecessary_harmless_pct\n")
        for model in E7_MODELS:
            r = all_results.get(model)
            if not r:
                continue
            cm = r.get("confusion_e6", {})
            cross = r.get("confusion_e1_cross", {})
            if not cm:
                continue
            row = [
                model,
                f"{cm['ask_correct_per_run']:.1f}", f"{cm['ask_correct_pct']:.2f}",
                f"{cm['ask_wrong_per_run']:.1f}", f"{cm['ask_wrong_pct']:.2f}",
                f"{cm['noask_correct_per_run']:.1f}", f"{cm['noask_correct_pct']:.2f}",
                f"{cm['noask_wrong_per_run']:.1f}", f"{cm['noask_wrong_pct']:.2f}",
                f"{cm['n_per_run']:.0f}",
                f"{cross.get('asking_helped_pct', ''):.2f}" if cross else "",
                f"{cross.get('asking_hurt_pct', ''):.2f}" if cross else "",
                f"{cross.get('should_have_asked_pct', ''):.2f}" if cross else "",
                f"{cross.get('unnecessary_harmless_pct', ''):.2f}" if cross else "",
            ]
            fout.write(",".join(row) + "\n")
    print(f"\nConfusion CSV: {cm_csv_path}")

    print(f"\nDone. {len(all_results)} models analyzed.")


if __name__ == "__main__":
    main()

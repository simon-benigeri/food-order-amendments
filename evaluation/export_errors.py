#!/usr/bin/env python3
"""
Export evaluation errors to CSV for analysis.

Generates a comprehensive CSV with:
- Example metadata (ID, template, dimensions, utterances)
- Error count across models (k5: across all runs; single-run: from that run)
- Per-model results (correct/incorrect + model output)
- k5 mode: n_correct_runs, pass_at_k, hard columns per model

Usage:
    python -m evaluation.export_errors --output errors.csv
    
    # Export for a specific model
    python -m evaluation.export_errors --model gpt-4.1 --output gpt-4.1_errors.csv
    python -m evaluation.export_errors --only-errors --output errors_only.csv
    python -m evaluation.export_errors --k5 --only-errors --output errors_k5.csv
"""

import json
import csv
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, Any, Optional, Set

try:
    from .compare_runs import compare_from_eval_results, compute_pass_at_k
except ImportError:
    try:
        from evaluation.compare_runs import compare_from_eval_results, compute_pass_at_k
    except ImportError:
        compare_from_eval_results = None
        compute_pass_at_k = None


def load_ignore_ids(csv_path: str) -> Set[str]:
    ignore_ids = set()
    with open(csv_path, 'r') as f:
        for row in csv.DictReader(f):
            if 'example_id' in row:
                ignore_ids.add(row['example_id'])
    return ignore_ids


def load_dataset(dataset_path: str) -> Dict[str, Dict]:
    """Load dataset JSONL, keyed by sample_id."""
    samples = {}
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                sample = json.loads(line)
                sample_id = sample.get('sample_id')
                if sample_id:
                    samples[sample_id] = sample
    return samples


def load_predictions(predictions_path: str) -> Dict[str, Dict]:
    """Load predictions JSONL, keyed by id."""
    predictions = {}
    with open(predictions_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                sample_id = record.get('id')
                if sample_id:
                    predictions[sample_id] = record
    return predictions


def load_eval_results(results_path: str) -> Dict[str, Any]:
    with open(results_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_model_correct_status(eval_results: Dict, sample_id: str):
    """Returns True (correct), False (incorrect), or None (API error)."""
    aggregate = eval_results.get('aggregate', {})
    if sample_id in aggregate.get('incorrect_ids', []):
        return False
    if sample_id in aggregate.get('error_ids', []):
        return None
    return True


def _resolve_predictions_basename(file_pattern: Optional[str], dataset_name: str,
                                    results_dir: str, k5: bool) -> str:
    """Return the base predictions filename (without run suffix)."""
    if file_pattern:
        return file_pattern
    pred_dataset = dataset_name
    if k5 and 'k5' in str(results_dir):
        pred_dataset = 'dataset_simple_constrained'
    return f"{pred_dataset}_predictions.jsonl"


def _with_run_suffix(basename: str, run_idx: int) -> str:
    return basename.replace('.jsonl', f'__run_{run_idx}.jsonl')


def _discover_models(results_path: Path, instruction: str,
                     run_idx: Optional[int]) -> list[str]:
    """Find model names from eval JSON files in results_path."""
    if run_idx is not None:
        pattern = f"*_{instruction}__run_{run_idx}.json"
        suffix = f"_{instruction}__run_{run_idx}"
    else:
        pattern = f"*_{instruction}.json"
        suffix = f"_{instruction}"
    return sorted(
        f.stem.removesuffix(suffix) for f in results_path.glob(pattern)
    )


def _compute_k5_error_counts(model_data: Dict[str, Dict]) -> Dict[str, int]:
    """Count errors per sample using k5 data: a model 'fails' if it got the
    sample wrong in at least one of its k runs (i.e. all_correct is False)."""
    counts: Dict[str, int] = defaultdict(int)
    for _model, data in model_data.items():
        k5_stats = data.get('k5_stats')
        if not k5_stats:
            continue
        for sample_id, ps in k5_stats.get('per_sample_stats', {}).items():
            if not ps.get('all_correct', False):
                counts[sample_id] += 1
    return counts


def _compute_single_run_error_counts(model_data: Dict[str, Dict]) -> Dict[str, int]:
    """Count errors per sample from a single eval run."""
    counts: Dict[str, int] = defaultdict(int)
    for _model, data in model_data.items():
        for sample_id in data['eval'].get('aggregate', {}).get('incorrect_ids', []):
            counts[sample_id] += 1
    return counts


def export_errors_csv(
    dataset_path: str,
    models_dir: str,
    results_dir: str,
    output_path: str,
    dataset_name: str = 'dataset',
    model_filter: Optional[str] = None,
    only_errors: bool = False,
    instruction: str = 'menu',
    file_pattern: Optional[str] = None,
    ignore_ids: Optional[Set[str]] = None,
    run_idx: Optional[int] = None,
    k5: bool = False,
):
    if ignore_ids is None:
        ignore_ids = set()

    print(f"Loading dataset from {dataset_path}...")
    dataset = load_dataset(dataset_path)
    print(f"  Loaded {len(dataset)} samples")
    if ignore_ids:
        print(f"  Ignoring {len(ignore_ids)} examples from ignore list")

    base_predictions = _resolve_predictions_basename(
        file_pattern, dataset_name, results_dir, k5)

    models_path = Path(models_dir)
    results_path = Path(results_dir)

    # --- Discover model names ---
    if model_filter:
        model_names = [model_filter]
    else:
        model_names = _discover_models(results_path, instruction, run_idx)

    # --- k5: load multi-run data, override model list ---
    k5_model_results = {}
    if k5 and compare_from_eval_results and compute_pass_at_k:
        k5_model_results = compare_from_eval_results(
            results_dir, instruction, model_filter=model_filter)
        if k5_model_results:
            model_names = sorted(k5_model_results.keys())

    print(f"Found {len(model_names)} models"
          + (f" (run {run_idx})" if run_idx is not None else ""))

    # --- Load per-model eval + predictions (single run; k5 uses run 0) ---
    load_run = run_idx if run_idx is not None else (0 if k5 else None)
    model_data: Dict[str, Dict] = {}
    for model_name in model_names:
        if load_run is not None:
            eval_file = results_path / f"{model_name}_{instruction}__run_{load_run}.json"
            pred_fname = _with_run_suffix(base_predictions, load_run)
        else:
            eval_file = results_path / f"{model_name}_{instruction}.json"
            pred_fname = base_predictions

        if not eval_file.exists():
            print(f"  Warning: No eval results for {model_name}")
            continue

        pred_file = models_path / model_name / instruction / pred_fname
        predictions = load_predictions(str(pred_file)) if pred_file.exists() else {}

        k5_runs = k5_model_results.get(model_name)
        k5_stats = compute_pass_at_k(k5_runs) if k5_runs and compute_pass_at_k else None

        model_data[model_name] = {
            'eval': load_eval_results(str(eval_file)),
            'predictions': predictions,
            'k5_runs': k5_runs,
            'k5_stats': k5_stats,
        }
        print(f"  Loaded {model_name}"
              + (f" (k5, {len(k5_runs)} runs)" if k5_runs else ""))

    if not model_data:
        print("Error: No model data found!")
        return

    # --- Error counts: k5 uses all runs, single-run uses that run ---
    if k5 and any(d.get('k5_stats') for d in model_data.values()):
        error_counts = _compute_k5_error_counts(model_data)
    else:
        error_counts = _compute_single_run_error_counts(model_data)

    # --- Build CSV rows ---
    dimension_cols = [
        'amendment_offer', 'amendment_type', 'target_item',
        'target_field', 'target_field_value', 'new_item', 'new_item_size',
    ]
    rows = []
    ignored_count = 0

    for sample_id, sample in dataset.items():
        if sample_id in ignore_ids:
            ignored_count += 1
            continue

        num_errors = error_counts.get(sample_id, 0)
        if only_errors and num_errors == 0:
            continue

        metadata = sample.get('metadata', {})
        dimensions = sample.get('dimensions', {})
        difficulty = sample.get('difficulty', {})

        original_utterance = sample.get('original_order_utterance', '')
        amendment_utterance = sample.get('amendment_utterance', '')
        utterances = f"{original_utterance} {amendment_utterance}".strip()

        row = {
            'example_id': sample_id,
            'template_id': metadata.get('template_id', ''),
            'amendment_type': metadata.get('amendment_type', ''),
            'component_count': difficulty.get('component_count', difficulty.get('breadth', '')),
            'implicit_component_count': difficulty.get('implicit_component_count', ''),
            'max_implicitness': difficulty.get('max_implicitness', difficulty.get('depth', '')),
            'utterances': utterances,
            'error_count': num_errors,
            'total_models': len(model_data),
        }

        for dim in dimension_cols:
            row[f'dim_{dim}'] = dimensions.get(dim, '')

        for model_name in sorted(model_data.keys()):
            data = model_data[model_name]

            is_correct = get_model_correct_status(data['eval'], sample_id)
            if is_correct is None:
                row[f'{model_name}_correct'] = 'API_ERROR'
            else:
                row[f'{model_name}_correct'] = 'TRUE' if is_correct else 'FALSE'

            k5_stats = data.get('k5_stats')
            if k5_stats:
                ps = k5_stats.get('per_sample_stats', {}).get(sample_id, {})
                n_correct = ps.get('n_correct', 0)
                n_runs = ps.get('n_runs', 0)
                row[f'{model_name}_n_correct_runs'] = f"{n_correct}/{n_runs}" if n_runs else ""
                row[f'{model_name}_pass_at_k'] = '1' if ps.get('any_correct') else '0'
                row[f'{model_name}_hard'] = '1' if not ps.get('any_correct') else '0'

            pred_record = data['predictions'].get(sample_id, {})
            prediction = pred_record.get('prediction', {})
            if prediction and isinstance(prediction, dict):
                if 'error' in prediction:
                    row[f'{model_name}_output'] = f"ERROR: {prediction['error'][:100]}"
                else:
                    row[f'{model_name}_output'] = json.dumps(
                        prediction, separators=(',', ':'))[:500]
            else:
                row[f'{model_name}_output'] = str(prediction)[:500] if prediction else ''

        rows.append(row)

    rows.sort(key=lambda r: r['error_count'], reverse=True)

    if not rows:
        print("No rows to export!")
        return

    fieldnames = list(rows[0].keys())
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nExported {len(rows)} examples to {output_path}")
    print(f"  Columns: {len(fieldnames)}")
    print(f"  Models: {len(model_data)}")

    if error_counts:
        max_errors = max(error_counts.values())
        universal = sum(1 for c in error_counts.values() if c == len(model_data))
        print(f"\nError summary:")
        print(f"  Examples with errors: {len(error_counts)}")
        print(f"  Max errors on single example: {max_errors}")
        print(f"  Examples wrong for ALL models: {universal}")


SUBDIR_MAP = {
    'dataset': 'full_dataset',
    'test_subset': 'test_subset',
    'dataset_simple': 'full_dataset_simple',
    'test_subset_simple': 'test_subset_simple',
    'dataset_simple_constrained': 'constrained_size',
}

DATASET_FILE_MAP = {
    'test_subset': 'test_subset.jsonl',
    'dataset_simple': 'dataset_simple.jsonl',
    'test_subset_simple': 'test_subset_simple.jsonl',
}


def main():
    parser = argparse.ArgumentParser(
        description='Export evaluation errors to CSV',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m evaluation.export_errors --output results/all_examples.csv
  python -m evaluation.export_errors --only-errors --output results/errors_only.csv
  python -m evaluation.export_errors --k5 --only-errors --output results/errors_k5.csv
  python -m evaluation.export_errors --model gpt-4.1 --output results/gpt-4.1_results.csv
""",
    )

    parser.add_argument('--output', '-o', default='results/error_analysis.csv',
                        help='Output CSV path')
    parser.add_argument('--dataset-file', default='datasets/dataset_simple_constrained_v3.jsonl',
                        help='Path to dataset JSONL')
    parser.add_argument('--models-dir', default='results/broad/model_outputs',
                        help='Path to model_outputs directory')
    parser.add_argument('--results-dir', default=None,
                        help='Path to eval_results directory')
    parser.add_argument('--dataset', default='dataset',
                        choices=list(SUBDIR_MAP.keys()),
                        help='Which dataset predictions to use')
    parser.add_argument('--model', default=None,
                        help='Filter to a specific model')
    parser.add_argument('--only-errors', action='store_true',
                        help='Only include examples with at least one error')
    parser.add_argument('--instruction', default='menu',
                        help='Instruction subdirectory (default: menu)')
    parser.add_argument('--file-pattern', default=None,
                        help='Custom predictions filename')
    parser.add_argument('--ignore-csv', default=None,
                        help='CSV with example_id column listing examples to ignore')
    parser.add_argument('--run-idx', type=int, default=None,
                        help='Run index for k5 (loads *__run_N.json)')
    parser.add_argument('--k5', action='store_true',
                        help='Load all runs 0-4; error_count uses all runs')

    args = parser.parse_args()

    ignore_ids = None
    if args.ignore_csv:
        ignore_ids = load_ignore_ids(args.ignore_csv)
        print(f"Loaded {len(ignore_ids)} example IDs to ignore from {args.ignore_csv}")

    results_dir = args.results_dir
    if results_dir is None:
        subdir = SUBDIR_MAP.get(args.dataset, 'full_dataset')
        results_dir = f"results/eval_results/{subdir}"

    dataset_file = args.dataset_file
    if args.dataset in DATASET_FILE_MAP and 'dataset.jsonl' in dataset_file:
        dataset_file = dataset_file.replace('dataset.jsonl', DATASET_FILE_MAP[args.dataset])

    if results_dir and 'k5' in results_dir:
        constrained = Path(dataset_file).parent / 'dataset_simple_constrained.jsonl'
        if constrained.exists():
            dataset_file = str(constrained)

    export_errors_csv(
        dataset_path=dataset_file,
        models_dir=args.models_dir,
        results_dir=results_dir,
        output_path=args.output,
        dataset_name=args.dataset,
        model_filter=args.model,
        only_errors=args.only_errors,
        instruction=args.instruction,
        file_pattern=args.file_pattern,
        ignore_ids=ignore_ids,
        run_idx=args.run_idx,
        k5=args.k5,
    )


if __name__ == "__main__":
    main()

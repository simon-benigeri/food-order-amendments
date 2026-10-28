#!/usr/bin/env python3
"""
Identify hard examples from k5 evaluation results.

Outputs a CSV of samples that fail across many models/runs, with dimensions
and metadata for analysis.

Output columns (sample-level metrics, bottom-up data-driven):
    example_id              Sample ID from the dataset
    n_models                Number of models (top-N) used
    avg_accuracy            Mean of (correct_runs/k) over top-N models. Top models got this right X% of the time on average.
    pass_at_k               Fraction of top-N models correct in ≥1 run
    pass_pow_k              Fraction of top-N models correct in ALL k runs
    dim_amendment_offer     Dimension: explicitly_mentioned | not_mentioned | requires_inference | N/A
    dim_amendment_type      Dimension: explicit | implicit | N/A
    dim_target_item         Dimension: N/A | explicit | implicit__that | implicit__indirect | implicit__not_mentioned
    dim_new_values          Dimension: N/A | explicit | implicit | implicit__up | implicit__down
    meta_amendment_type     metadata.amendment_type: modify_size | substitute | delete | etc.
    meta_edge_case          metadata.edge_case: constrained_size or empty
    dim_is_compound         dimensions.is_compound: True | False (substitute = delete+add)
    original_utterance      Full original order utterance from dataset
    amendment_utterance     Full amendment utterance (empty for vanilla samples)

Usage:
    python -m evaluation.identify_hard_examples \
        --results-dir results/broad/eval_results/k5 \
        --instruction menu_simple \
        --output results/broad/eval_results/k5/hard_examples.csv

    # Only samples that failed for at least 5 models (all runs wrong):
    python -m evaluation.identify_hard_examples ... --min-fail-models 5

    # Use only top 5 models by avg accuracy when defining "hard":
    python -m evaluation.identify_hard_examples ... --top-n-models 5

    # Write dimension analysis (which dimension values matter for hardness):
    python -m evaluation.identify_hard_examples ... --dimensions-summary hard_dimensions.csv

Dimension summary columns (--dimensions-summary):
    One table per amendment_type. Each row = dimension combination (simplified to explicit/implicit/N/A).
    offer, type, target, new   Simplified dims (explicit|implicit|N/A)
    constrained_size           For modify_size only: yes|no
    is_compound                For substitute only: True|False
    n_hard, n_total, hard_rate Counts and rate
"""

import json
import csv
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Set, Any

# Import from compare_runs - avoid pulling eval package init
try:
    from .compare_runs import compare_from_eval_results, compute_pass_at_k
except ImportError:
    try:
        from evaluation.compare_runs import compare_from_eval_results, compute_pass_at_k
    except ImportError:
        compare_from_eval_results = None
        compute_pass_at_k = None


def load_dataset(dataset_path: str, ignore_ids: Optional[Set[str]] = None) -> Dict[str, Dict]:
    """Load dataset as dict keyed by sample_id."""
    if ignore_ids is None:
        ignore_ids = set()
    samples = {}
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            sample = json.loads(line)
            sample_id = sample.get('sample_id')
            if sample_id and sample_id not in ignore_ids:
                samples[sample_id] = sample
    return samples


def infer_dataset_path(results_dir: str) -> Optional[str]:
    """Infer dataset path from results dir (e.g. constrained_size_k5 -> dataset_simple_constrained)."""
    path = Path(results_dir).resolve()
    if 'constrained' not in path.name and 'k5' not in path.name:
        return None
    # Walk up from results dir to find project root (dir containing 'datasets')
    current = path
    for _ in range(6):  # limit depth
        candidate = current / 'datasets' / 'dataset_simple_constrained_v3.jsonl'
        if candidate.exists():
            return str(candidate)
        candidate = current / 'datasets' / 'dataset_simple_constrained_v3.jsonl'
        if candidate.exists():
            return str(candidate)
        if current.parent == current:
            break
        current = current.parent
    # Fallback: try from cwd
    cwd_candidate = Path.cwd() / 'datasets' / 'dataset_simple_constrained_v3.jsonl'
    if cwd_candidate.exists():
        return str(cwd_candidate)
    return None


def get_top_models_by_accuracy(
    model_results: Dict[str, Dict[int, Dict[str, bool]]],
    min_runs: int = 2,
    top_n: Optional[int] = None,
) -> Dict[str, Dict[int, Dict[str, bool]]]:
    """Filter to top N models by avg accuracy (from compute_pass_at_k)."""
    if top_n is None or top_n <= 0:
        return model_results
    model_avg = []
    for model_name, runs_data in model_results.items():
        if len(runs_data) < min_runs:
            continue
        stats = compute_pass_at_k(runs_data) if compute_pass_at_k else {}
        if stats:
            model_avg.append((model_name, stats.get('avg_accuracy', 0)))
    model_avg.sort(key=lambda x: x[1], reverse=True)
    top_models = {m for m, _ in model_avg[:top_n]}
    return {m: model_results[m] for m in top_models if m in model_results}


def compute_per_sample_hardness(
    model_results: Dict[str, Dict[int, Dict[str, bool]]],
    min_runs: int = 2,
) -> Dict[str, Dict[str, Any]]:
    """
    For each sample, compute sample-level metrics (bottom-up, data-driven).
    
    Metrics (aggregate over top-N models):
      - avg_accuracy: mean of (correct_runs/k) per model. Top models got this right X% of the time on average.
      - pass_at_k: fraction of models correct in >=1 run
      - pass_pow_k: fraction of models correct in all k runs
    
    Returns: sample_id -> {
        n_models: int,
        avg_accuracy: float [0,1],
        pass_at_k: float [0,1],
        pass_pow_k: float [0,1],
        per_model: {model: {n_correct, n_runs, accuracy, any_correct, all_correct}},
    }
    """
    if compute_pass_at_k is None:
        return {}
    
    all_sample_ids = set()
    for runs_data in model_results.values():
        for per_sample in runs_data.values():
            all_sample_ids.update(per_sample.keys())
    
    sample_stats = {}
    for sample_id in sorted(all_sample_ids):
        per_model = {}
        accuracies = []
        pass_at_k_flags = []
        pass_pow_k_flags = []
        
        for model_name, runs_data in model_results.items():
            if len(runs_data) < min_runs:
                continue
            stats = compute_pass_at_k(runs_data)
            if not stats:
                continue
            ps = stats.get('per_sample_stats', {}).get(sample_id)
            if ps is None:
                continue
            
            n_correct = ps['n_correct']
            n_runs = ps['n_runs']
            accuracy_m = n_correct / n_runs if n_runs > 0 else 0
            any_correct = n_correct > 0
            all_correct = n_correct == n_runs
            
            per_model[model_name] = {
                'n_correct': n_correct,
                'n_runs': n_runs,
                'accuracy': accuracy_m,
                'any_correct': any_correct,
                'all_correct': all_correct,
            }
            accuracies.append(accuracy_m)
            pass_at_k_flags.append(1 if any_correct else 0)
            pass_pow_k_flags.append(1 if all_correct else 0)
        
        n_models = len(per_model)
        sample_stats[sample_id] = {
            'n_models': n_models,
            'avg_accuracy': sum(accuracies) / n_models if n_models > 0 else 0,
            'pass_at_k': sum(pass_at_k_flags) / n_models if n_models > 0 else 0,
            'pass_pow_k': sum(pass_pow_k_flags) / n_models if n_models > 0 else 0,
            'per_model': per_model,
        }
    
    return sample_stats


def _simplify_dim(sample: Dict, dim: str) -> str:
    """Simplify dimension to explicit/implicit/N/A."""
    dims = sample.get('dimensions') or {}
    meta = sample.get('metadata') or {}
    if dim == 'amendment_offer':
        v = dims.get('amendment_offer')
        if v in (None, 'N/A', ''):
            return 'N/A'
        if v == 'explicitly_mentioned':
            return 'explicit'
        if v in ('not_mentioned', 'requires_inference'):
            return 'implicit'
        return str(v)
    if dim == 'amendment_type':
        v = dims.get('amendment_type')
        if v in (None, 'N/A', ''):
            return 'N/A'
        return 'explicit' if v == 'explicit' else 'implicit'
    if dim == 'target_item':
        v = dims.get('target_item')
        if v in (None, 'N/A', ''):
            return 'N/A'
        return 'explicit' if v == 'explicit' else 'implicit'
    if dim in ('target_field', 'target_field_value', 'new_item', 'new_item_size', 'new_values'):
        v = dims.get(dim)
        if v in (None, 'N/A', ''):
            return 'N/A'
        return 'explicit' if v == 'explicit' else 'implicit'
    if dim == 'constrained_size':
        v = meta.get('edge_case')
        return 'yes' if v == 'constrained_size' else 'no'
    if dim == 'is_compound':
        v = dims.get('is_compound')
        return 'True' if v is True else 'False'
    return 'N/A'


def compute_dimensions_summary(
    hard_sample_ids: Set[str],
    dataset: Dict[str, Dict],
) -> List[Dict[str, Any]]:
    """
    Compute dimension combinations per amendment type.
    Simplified encoding: each dim -> explicit|implicit|N/A.
    One table per meta_amendment_type. For modify_size: + constrained_size. For substitute: + is_compound.
    """
    hard_set = set(hard_sample_ids)
    base_dims = [
        'amendment_offer', 'amendment_type', 'target_item',
        'target_field', 'target_field_value', 'new_item', 'new_item_size',
    ]
    rows = []
    by_meta = defaultdict(list)
    for sample_id, sample in dataset.items():
        meta_type = (sample.get('metadata') or {}).get('amendment_type') or 'unknown'
        by_meta[meta_type].append((sample_id, sample))
    dim_cols = ['offer', 'type', 'target', 'field', 'field_val', 'new_item', 'new_size']
    dim_key_map = {
        'offer': 'amendment_offer', 'type': 'amendment_type', 'target': 'target_item',
        'field': 'target_field', 'field_val': 'target_field_value',
        'new_item': 'new_item', 'new_size': 'new_item_size',
    }
    for meta_type in sorted(by_meta.keys()):
        keys_for_type = list(dim_cols)
        if meta_type == 'modify_size':
            keys_for_type.append('constrained_size')
        elif meta_type == 'substitute':
            keys_for_type.append('is_compound')
        combo_counts = defaultdict(lambda: {'hard': 0, 'total': 0})
        for sample_id, sample in by_meta[meta_type]:
            dim_vals = []
            for k in keys_for_type:
                d = dim_key_map.get(k, k)
                dim_vals.append(_simplify_dim(sample, d))
            combo = tuple(dim_vals)
            combo_counts[combo]['total'] += 1
            if sample_id in hard_set:
                combo_counts[combo]['hard'] += 1
        for combo, counts in sorted(combo_counts.items(), key=lambda x: (-x[1]['hard'], x[0])):
            if counts['total'] == 0:
                continue
            hard_rate = counts['hard'] / counts['total']
            row = {
                'amendment_type': meta_type,
                'n_hard': counts['hard'],
                'n_total': counts['total'],
                'hard_rate': f"{hard_rate:.1%}",
            }
            for i, col in enumerate(keys_for_type):
                row[col] = combo[i]
            rows.append(row)
    return rows


def run(
    results_dir: str,
    output_path: str,
    instruction: str = 'menu_simple',
    dataset_path: Optional[str] = None,
    min_fail_models: Optional[int] = None,
    min_runs: int = 2,
    exclude_models: Optional[Set[str]] = None,
    ignore_ids: Optional[Set[str]] = None,
    top_n_models: Optional[int] = None,
    dimensions_summary_path: Optional[str] = None,
):
    """Identify hard examples and write CSV."""
    if compare_from_eval_results is None or compute_pass_at_k is None:
        print("Error: compare_runs module not available")
        return
    
    print(f"Loading k5 results from {results_dir}...")
    model_results = compare_from_eval_results(
        results_dir, instruction, exclude_models=exclude_models or set()
    )
    if not model_results:
        print("Error: No results found")
        return
    
    print(f"Found {len(model_results)} models")
    
    if top_n_models is not None:
        model_results = get_top_models_by_accuracy(model_results, min_runs=min_runs, top_n=top_n_models)
        print(f"  Using top {top_n_models} models by avg accuracy: {', '.join(sorted(model_results.keys()))}")
        # Add _top{N} to output paths
        def _path_with_top(p: str, n: int) -> str:
            path = Path(p)
            return str(path.parent / f"{path.stem}_top{n}{path.suffix}")
        output_path = _path_with_top(output_path, top_n_models)
        if dimensions_summary_path:
            dimensions_summary_path = _path_with_top(dimensions_summary_path, top_n_models)
    
    print("Computing per-sample hardness...")
    sample_stats = compute_per_sample_hardness(model_results, min_runs=min_runs)
    print(f"  {len(sample_stats)} samples")
    
    # Load dataset for dimensions/metadata
    if not dataset_path:
        dataset_path = infer_dataset_path(results_dir)
    dataset = {}
    if dataset_path and Path(dataset_path).exists():
        print(f"Loading dataset from {dataset_path}...")
        dataset = load_dataset(dataset_path, ignore_ids=ignore_ids)
        print(f"  Loaded {len(dataset)} samples")
    
    # Filter by min_fail_models (models with pass^k=0)
    if min_fail_models is not None:
        def n_failed(s):
            return sum(1 for m, pm in s['per_model'].items() if not pm['any_correct'])
        sample_stats = {
            sid: s for sid, s in sample_stats.items()
            if n_failed(s) >= min_fail_models
        }
        print(f"Filtered to {len(sample_stats)} samples with ≥{min_fail_models} models failed (pass^k=0)")
    
    # Build CSV rows - use empty string for None, full utterances (no truncation)
    def _val(v):
        """Coerce to string; use '' for None."""
        return '' if v is None else str(v)

    primary_dims = [
        'amendment_offer', 'amendment_type', 'target_item',
        'target_field', 'target_field_value', 'new_item', 'new_item_size',
    ]
    rows = []
    # Sort by hardness: lowest avg_accuracy first, then lowest pass_at_k
    for sample_id in sorted(sample_stats.keys(), key=lambda s: (sample_stats[s]['avg_accuracy'], -sample_stats[s]['pass_at_k'], s)):
        s = sample_stats[sample_id]
        sample = dataset.get(sample_id, {})
        dims = sample.get('dimensions') or {}
        meta = sample.get('metadata') or {}

        row = {
            'example_id': sample_id,
            'n_models': s['n_models'],
            'avg_accuracy': f"{s['avg_accuracy']:.2%}",
            'pass_at_k': f"{s['pass_at_k']:.2%}",
            'pass_pow_k': f"{s['pass_pow_k']:.2%}",
        }
        for dim in primary_dims:
            row[f'dim_{dim}'] = _val(dims.get(dim))
        row['meta_amendment_type'] = _val(meta.get('amendment_type'))
        row['meta_edge_case'] = _val(meta.get('edge_case'))
        row['dim_is_compound'] = _val(dims.get('is_compound'))
        row['original_utterance'] = _val(sample.get('original_order_utterance'))
        row['amendment_utterance'] = _val(sample.get('amendment_utterance'))
        rows.append(row)
    
    # Write CSV
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fieldnames = list(rows[0].keys())
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} rows to {output_path}")
        
        # Dimension summary: combinations per amendment type
        if dimensions_summary_path and dataset:
            hard_ids = {r['example_id'] for r in rows}
            dim_rows = compute_dimensions_summary(hard_ids, dataset)
            if dim_rows:
                Path(dimensions_summary_path).parent.mkdir(parents=True, exist_ok=True)
                fieldnames = ['amendment_type', 'offer', 'type', 'target', 'new',
                             'constrained_size', 'is_compound', 'n_hard', 'n_total', 'hard_rate']
                with open(dimensions_summary_path, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
                    writer.writeheader()
                    writer.writerows(dim_rows)
                print(f"Wrote dimension summary to {dimensions_summary_path}")
    else:
        print("No hard examples to write")


def main():
    parser = argparse.ArgumentParser(
        description='Identify hard examples from k5 eval results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('--results-dir', type=str, required=True,
                        help='Directory with eval result JSONs')
    parser.add_argument('--output', '-o', type=str, required=True,
                        help='Output CSV path')
    parser.add_argument('--instruction', type=str, default='menu_simple',
                        help='Instruction name (default: menu_simple)')
    parser.add_argument('--dataset', type=str, default=None,
                        help='Dataset JSONL path (auto-inferred if not set)')
    parser.add_argument('--min-fail-models', type=int, default=None,
                        help='Only include samples that failed for ≥N models (all runs wrong)')
    parser.add_argument('--min-runs', type=int, default=2,
                        help='Minimum runs per model to include (default: 2)')
    parser.add_argument('--exclude-models', type=str, default=None,
                        help='Comma-separated models to exclude')
    parser.add_argument('--ignore-csv', type=str, default=None,
                        help='CSV with example_id column for examples to ignore')
    parser.add_argument('--top-n-models', type=int, default=None,
                        help='Use only top N models by avg accuracy when defining "hard" (e.g. 5)')
    parser.add_argument('--dimensions-summary', type=str, default=None,
                        help='Write dimension analysis CSV (which dimension values matter for hardness)')
    
    args = parser.parse_args()
    
    ignore_ids = None
    if args.ignore_csv:
        ignore_ids = set()
        with open(args.ignore_csv) as f:
            for row in csv.DictReader(f):
                if 'example_id' in row:
                    ignore_ids.add(row['example_id'])
    
    exclude_models = None
    if args.exclude_models:
        exclude_models = {m.strip() for m in args.exclude_models.split(',') if m.strip()}
    
    run(
        results_dir=args.results_dir,
        output_path=args.output,
        instruction=args.instruction,
        dataset_path=args.dataset,
        min_fail_models=args.min_fail_models,
        min_runs=args.min_runs,
        exclude_models=exclude_models,
        ignore_ids=ignore_ids,
        top_n_models=args.top_n_models,
        dimensions_summary_path=args.dimensions_summary,
    )


if __name__ == '__main__':
    main()

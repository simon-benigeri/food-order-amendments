#!/usr/bin/env python3
"""
Difficulty analysis: framework metrics + empirical hardness by amendment dimensions.

Uses the dimension framework metrics (component_count, implicit_component_count,
max_implicitness, total) from the dataset's precomputed difficulty field:
  1. Framework difficulty metrics per sample (from dimension_utils.compute_difficulty_metrics)
  2. Empirical hardness per sample from k5 runs (avg_accuracy, pass@k, pass^k)
  3. Dimension-level breakdown of empirical metrics
  4. Correlation between framework metrics and empirical difficulty
  5. Identification of hard examples with residuals

Outputs:
  --output-samples    Per-sample CSV with both scores + dimensions
  --output-dimensions Per-dimension-value aggregated empirical metrics CSV
  --output-combos     Per-dimension-combination aggregated CSV
  --output-stats      Summary statistics + correlation (text)

Usage:
    python -m evaluation.difficulty_analysis \
        --results-dir results/broad/eval_results/k5 \
        --dataset datasets/dataset_simple_constrained_v3.jsonl \
        --output-samples results/analysis/difficulty_samples.csv \
        --output-dimensions results/analysis/difficulty_by_dimension.csv \
        --output-combos results/analysis/difficulty_by_combo.csv \
        --output-stats results/analysis/difficulty_stats.txt
"""

import json
import csv
import argparse
import math
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Set, Any, Tuple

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


# ---------------------------------------------------------------------------
# Dimensions
# ---------------------------------------------------------------------------

DIMENSIONS = [
    'amendment_offer', 'amendment_type', 'target_item',
    'target_field', 'target_field_value', 'new_item', 'new_item_size',
]

# Difficulty metrics from our framework (computed by dimension_utils.compute_difficulty_metrics)
DIFFICULTY_METRICS = ['component_count', 'implicit_component_count', 'max_implicitness', 'total']


def get_dim_value(sample: Dict, dim: str) -> str:
    """Get the raw dimension value, normalized to a known key."""
    dims = sample.get('dimensions') or {}
    value = dims.get(dim)
    if value in (None, '', 'N/A'):
        return 'N/A'
    return str(value)


# ---------------------------------------------------------------------------
# Theoretical difficulty (from our framework metrics)
# ---------------------------------------------------------------------------

def compute_theoretical_scores(sample: Dict) -> Dict[str, float]:
    """Extract difficulty metrics from the sample's precomputed difficulty field.

    Returns dict with:
        component_count:          # of non-N/A dimensions (score > 0)
        implicit_component_count: # of implicit dimensions (score >= 2)
        max_implicitness:         max score across dimensions (0/1/2)
        total:                    sum of all dimension scores
        dim_<name>_value:         raw dimension value per dimension
    """
    result = {}
    for dim in DIMENSIONS:
        result[f'dim_{dim}_value'] = get_dim_value(sample, dim)

    diff = sample.get('difficulty') or {}
    result['component_count'] = diff.get('component_count', 0)
    result['implicit_component_count'] = diff.get('implicit_component_count', 0)
    result['max_implicitness'] = diff.get('max_implicitness', 0)
    result['total'] = diff.get('total', 0)
    return result


# ---------------------------------------------------------------------------
# Empirical hardness from k5
# ---------------------------------------------------------------------------

def compute_empirical_hardness(
    model_results: Dict[str, Dict[int, Dict[str, bool]]],
    top_n: Optional[int] = None,
    min_runs: int = 2,
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """Compute per-sample empirical hardness across models.

    Returns:
        sample_stats: sample_id -> {avg_accuracy, pass_at_k, pass_pow_k, n_models,
                                     emp_difficulty, per_model}
        model_names: list of model names used (after top-N filtering)
    """
    if not compute_pass_at_k:
        return {}, []

    # Rank models by avg accuracy to select top-N
    model_avg = []
    model_stats_cache = {}
    for model_name, runs_data in model_results.items():
        if len(runs_data) < min_runs:
            continue
        stats = compute_pass_at_k(runs_data)
        if stats:
            model_stats_cache[model_name] = stats
            model_avg.append((model_name, stats.get('avg_accuracy', 0)))

    model_avg.sort(key=lambda x: x[1], reverse=True)
    if top_n and top_n > 0:
        selected = {m for m, _ in model_avg[:top_n]}
    else:
        selected = {m for m, _ in model_avg}

    model_names = sorted(selected)

    # Gather all sample IDs
    all_sample_ids = set()
    for model_name in model_names:
        stats = model_stats_cache.get(model_name, {})
        all_sample_ids.update(stats.get('per_sample_stats', {}).keys())

    sample_stats = {}
    for sample_id in sorted(all_sample_ids):
        accuracies = []
        pass_at_k_flags = []
        pass_pow_k_flags = []
        per_model = {}

        for model_name in model_names:
            stats = model_stats_cache.get(model_name, {})
            ps = stats.get('per_sample_stats', {}).get(sample_id)
            if ps is None:
                continue
            n_correct = ps['n_correct']
            n_runs = ps['n_runs']
            acc = n_correct / n_runs if n_runs > 0 else 0
            any_correct = n_correct > 0
            all_correct = n_correct == n_runs

            per_model[model_name] = {
                'n_correct': n_correct, 'n_runs': n_runs,
                'accuracy': acc, 'any_correct': any_correct, 'all_correct': all_correct,
            }
            accuracies.append(acc)
            pass_at_k_flags.append(1 if any_correct else 0)
            pass_pow_k_flags.append(1 if all_correct else 0)

        n = len(per_model)
        avg_acc = sum(accuracies) / n if n else 0
        sample_stats[sample_id] = {
            'avg_accuracy': avg_acc,
            'pass_at_k': sum(pass_at_k_flags) / n if n else 0,
            'pass_pow_k': sum(pass_pow_k_flags) / n if n else 0,
            'emp_difficulty': 1.0 - avg_acc,
            'n_models': n,
            'per_model': per_model,
        }

    return sample_stats, model_names


# ---------------------------------------------------------------------------
# Aggregation by dimension
# ---------------------------------------------------------------------------

def _agg_metrics(items: list) -> Dict[str, Any]:
    n = len(items)
    avg_acc = sum(i['avg_accuracy'] for i in items) / n
    result = {
        'n_samples': n,
        'avg_accuracy': avg_acc,
        'avg_pass_at_k': sum(i['pass_at_k'] for i in items) / n,
        'avg_pass_pow_k': sum(i['pass_pow_k'] for i in items) / n,
        'avg_emp_difficulty': 1.0 - avg_acc,
    }
    for metric in DIFFICULTY_METRICS:
        result[f'avg_{metric}'] = sum(i.get(metric, 0) for i in items) / n
    return result


def aggregate_by_dimension(
    sample_data: List[Dict[str, Any]],
) -> Tuple[List[Dict], List[Dict]]:
    """Aggregate empirical metrics by individual dimension values and combos.

    Uses full (raw) dimension values, not simplified classes.

    Returns:
        (by_dim_rows, by_combo_rows)
        by_dim_rows: one row per (dimension, value) with aggregated metrics
        by_combo_rows: one row per full dimension combination
    """
    # --- Per-dimension (full values) ---
    dim_buckets: Dict[str, Dict[str, list]] = {d: defaultdict(list) for d in DIMENSIONS}
    # --- Full combo ---
    combo_buckets: Dict[tuple, list] = defaultdict(list)

    for s in sample_data:
        combo_key = tuple(s.get(f'dim_{d}_value', 'N/A') for d in DIMENSIONS)
        combo_buckets[combo_key].append(s)
        for d in DIMENSIONS:
            val = s.get(f'dim_{d}_value', 'N/A')
            dim_buckets[d][val].append(s)

    by_dim_rows = []
    for dim in DIMENSIONS:
        for val in sorted(dim_buckets[dim].keys()):
            agg = _agg_metrics(dim_buckets[dim][val])
            by_dim_rows.append({'dimension': dim, 'value': val, **agg})

    # Also add amendment_type (metadata) as a grouping dimension
    meta_type_buckets: Dict[str, list] = defaultdict(list)
    for s in sample_data:
        meta_type_buckets[s.get('meta_amendment_type', '?')].append(s)
    for val in sorted(meta_type_buckets):
        agg = _agg_metrics(meta_type_buckets[val])
        by_dim_rows.append({'dimension': 'meta_amendment_type', 'value': val, **agg})

    by_combo_rows = []
    for combo_key in sorted(combo_buckets, key=lambda k: -len(combo_buckets[k])):
        agg = _agg_metrics(combo_buckets[combo_key])
        row = {f'dim_{d}': combo_key[i] for i, d in enumerate(DIMENSIONS)}
        row.update(agg)
        by_combo_rows.append(row)

    return by_dim_rows, by_combo_rows


# ---------------------------------------------------------------------------
# Correlation / regression
# ---------------------------------------------------------------------------

def compute_correlation(xs: List[float], ys: List[float]) -> Dict[str, float]:
    """Pearson r and simple OLS between xs (theoretical) and ys (empirical)."""
    n = len(xs)
    if n < 3:
        return {'r': float('nan'), 'beta0': float('nan'), 'beta1': float('nan'), 'r_squared': float('nan')}
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))

    r = sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else 0.0
    beta1 = sxy / sxx if sxx > 0 else 0.0
    beta0 = my - beta1 * mx
    return {'r': r, 'beta0': beta0, 'beta1': beta1, 'r_squared': r ** 2}


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_analysis(
    results_dir: str,
    dataset_path: str,
    instruction: str = 'menu_simple',
    ignore_csv: Optional[str] = None,
    top_n_models: Optional[int] = None,
    min_runs: int = 2,
    exclude_models: Optional[Set[str]] = None,
    output_samples: Optional[str] = None,
    output_dimensions: Optional[str] = None,
    output_combos: Optional[str] = None,
    output_stats: Optional[str] = None,
):
    if not compare_from_eval_results or not compute_pass_at_k:
        print("Error: compare_runs module not available")
        return

    # Load ignore list
    ignore_ids: Set[str] = set()
    if ignore_csv:
        with open(ignore_csv) as f:
            for row in csv.DictReader(f):
                if 'example_id' in row:
                    ignore_ids.add(row['example_id'])
        print(f"Ignoring {len(ignore_ids)} examples from {ignore_csv}")

    # Load dataset
    print(f"Loading dataset from {dataset_path}...")
    dataset: Dict[str, Dict] = {}
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            sample = json.loads(line)
            sample_id = sample.get('sample_id')
            if sample_id and sample_id not in ignore_ids:
                dataset[sample_id] = sample
    print(f"  {len(dataset)} samples (after ignoring)")

    # Load k5 results
    print(f"Loading k5 eval results from {results_dir}...")
    model_results = compare_from_eval_results(
        results_dir, instruction, exclude_models=exclude_models or set())
    if not model_results:
        print("Error: no model results found")
        return
    print(f"  {len(model_results)} models")

    # Compute empirical hardness
    print("Computing empirical hardness...")
    emp_stats, model_names = compute_empirical_hardness(
        model_results, top_n=top_n_models, min_runs=min_runs)
    print(f"  {len(emp_stats)} samples, {len(model_names)} models"
          + (f" (top {top_n_models})" if top_n_models else ""))
    if top_n_models:
        print(f"  Models: {', '.join(model_names)}")

    # Build per-sample records
    sample_data = []
    for sample_id, sample in dataset.items():
        emp = emp_stats.get(sample_id)
        if not emp:
            continue

        theory = compute_theoretical_scores(sample)
        meta = sample.get('metadata') or {}
        dims = sample.get('dimensions') or {}

        record = {
            'example_id': sample_id,
            'meta_amendment_type': meta.get('amendment_type', ''),
            'meta_edge_case': meta.get('edge_case', ''),
            'is_compound': str(dims.get('is_compound', False)),
        }
        for d in DIMENSIONS:
            record[f'dim_{d}_value'] = theory[f'dim_{d}_value']

        for metric in DIFFICULTY_METRICS:
            record[metric] = theory.get(metric, 0)

        record['avg_accuracy'] = emp['avg_accuracy']
        record['pass_at_k'] = emp['pass_at_k']
        record['pass_pow_k'] = emp['pass_pow_k']
        record['emp_difficulty'] = emp['emp_difficulty']
        record['n_models'] = emp['n_models']

        original = sample.get('original_order_utterance', '')
        amendment = sample.get('amendment_utterance', '')
        record['utterance'] = f"{original} {amendment}".strip()

        sample_data.append(record)

    sample_data.sort(key=lambda r: (r['avg_accuracy'], r['example_id']))
    print(f"  {len(sample_data)} matched samples")

    # --- Dimension aggregation ---
    print("Aggregating by dimension...")
    by_dim_rows, by_combo_rows = aggregate_by_dimension(sample_data)

    # --- Correlation: each framework metric vs empirical difficulty ---
    ys_emp = [r['emp_difficulty'] for r in sample_data]
    correlations = {}
    for metric in DIFFICULTY_METRICS:
        xs = [r[metric] for r in sample_data]
        correlations[metric] = compute_correlation(xs, ys_emp)

    # Compute residuals using 'total' as the primary predictor
    primary = 'total'
    corr_primary = correlations[primary]
    for r in sample_data:
        predicted = corr_primary['beta0'] + corr_primary['beta1'] * r[primary]
        r['residual'] = r['emp_difficulty'] - predicted

    # --- Output ---
    def _ensure_dir(path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    if output_samples and sample_data:
        _ensure_dir(output_samples)
        fieldnames = list(sample_data[0].keys())
        with open(output_samples, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(sample_data)
        print(f"Wrote {len(sample_data)} samples to {output_samples}")

    if output_dimensions and by_dim_rows:
        _ensure_dir(output_dimensions)
        fieldnames = list(by_dim_rows[0].keys())
        with open(output_dimensions, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in by_dim_rows:
                fmt = {k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()}
                writer.writerow(fmt)
        print(f"Wrote {len(by_dim_rows)} dimension rows to {output_dimensions}")

    if output_combos and by_combo_rows:
        _ensure_dir(output_combos)
        fieldnames = list(by_combo_rows[0].keys())
        with open(output_combos, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in by_combo_rows:
                fmt = {k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()}
                writer.writerow(fmt)
        print(f"Wrote {len(by_combo_rows)} combo rows to {output_combos}")

    # Stats report
    stats_lines = _build_stats_report(
        sample_data, by_dim_rows, model_names, correlations, top_n_models)

    if output_stats:
        _ensure_dir(output_stats)
        with open(output_stats, 'w') as f:
            f.write('\n'.join(stats_lines))
        print(f"Wrote stats to {output_stats}")
    else:
        print()
        for line in stats_lines:
            print(line)


def _build_stats_report(sample_data, by_dim_rows, model_names,
                        correlations, top_n) -> List[str]:
    lines = []
    lines.append("=" * 72)
    lines.append("DIFFICULTY ANALYSIS REPORT")
    lines.append("=" * 72)
    lines.append(f"Samples: {len(sample_data)}")
    lines.append(f"Models:  {len(model_names)}" + (f" (top {top_n})" if top_n else ""))
    lines.append(f"Models:  {', '.join(model_names)}")
    lines.append("")

    avg_acc = sum(r['avg_accuracy'] for r in sample_data) / len(sample_data)
    avg_pak = sum(r['pass_at_k'] for r in sample_data) / len(sample_data)
    avg_ppk = sum(r['pass_pow_k'] for r in sample_data) / len(sample_data)
    lines.append(f"Overall empirical: avg_accuracy={avg_acc:.4f}  "
                 f"pass@k={avg_pak:.4f}  pass^k={avg_ppk:.4f}")
    lines.append("")

    lines.append("--- Correlation: framework metrics vs empirical difficulty ---")
    for metric, corr in correlations.items():
        lines.append(f"  {metric:<30s}  r={corr['r']:.4f}  R²={corr['r_squared']:.4f}  "
                     f"β₀={corr['beta0']:.4f}  β₁={corr['beta1']:.4f}")
    lines.append("")

    # Dimension breakdown
    lines.append("--- Empirical metrics by dimension ---")
    current_dim = None
    for row in by_dim_rows:
        dim = row['dimension']
        if dim != current_dim:
            lines.append(f"\n  {dim}:")
            current_dim = dim
        lines.append(f"    {row['value']:<30s}  n={row['n_samples']:>4d}  "
                     f"acc={row['avg_accuracy']:.4f}  "
                     f"p@k={row['avg_pass_at_k']:.4f}  "
                     f"p^k={row['avg_pass_pow_k']:.4f}")

    def _sample_block(r):
        """Format a single sample entry with metrics + utterance."""
        return [
            f"  {r['example_id']}",
            f"    acc={r['avg_accuracy']:.4f}  p@k={r['pass_at_k']:.4f}  p^k={r['pass_pow_k']:.4f}  "
            f"total={r.get('total', 0)}  implicit={r.get('implicit_component_count', 0)}  "
            f"residual={r.get('residual', 0):+.4f}",
            f"    type={r['meta_amendment_type']}  "
            f"target={r.get('dim_target_item_value', '')}  "
            f"field_val={r.get('dim_target_field_value_value', '')}  "
            f"new_size={r.get('dim_new_item_size_value', '')}",
            f"    \"{r.get('utterance', '')}\"",
            "",
        ]

    lines.append("")
    lines.append("--- 20 hardest samples (by avg_accuracy) ---")
    for r in sample_data[:20]:
        lines.extend(_sample_block(r))

    by_resid = sorted(sample_data, key=lambda r: -r.get('residual', 0))
    lines.append("")
    lines.append("--- 10 largest positive residuals (harder than theory predicts) ---")
    for r in by_resid[:10]:
        lines.extend(_sample_block(r))

    lines.append("")
    lines.append("--- 10 largest negative residuals (easier than theory predicts) ---")
    for r in by_resid[-10:]:
        lines.extend(_sample_block(r))

    return lines


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Difficulty analysis: theoretical + empirical hardness by dimensions',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('--results-dir', required=True,
                        help='k5 eval results directory')
    parser.add_argument('--dataset', required=True,
                        help='Dataset JSONL path')
    parser.add_argument('--instruction', default='menu_simple')
    parser.add_argument('--ignore-csv', default=None,
                        help='CSV with example_id column to ignore')
    parser.add_argument('--top-n-models', type=int, default=None,
                        help='Use only top N models by accuracy')
    parser.add_argument('--min-runs', type=int, default=2,
                        help='Min runs per model (default: 2)')
    parser.add_argument('--exclude-models', default=None,
                        help='Comma-separated models to exclude')
    parser.add_argument('--output-samples', '-o', default=None,
                        help='Per-sample CSV output')
    parser.add_argument('--output-dimensions', default=None,
                        help='Per-dimension-value aggregated CSV')
    parser.add_argument('--output-combos', default=None,
                        help='Per-dimension-combination aggregated CSV')
    parser.add_argument('--output-stats', default=None,
                        help='Summary stats text file (prints to stdout if omitted)')

    args = parser.parse_args()

    exclude = None
    if args.exclude_models:
        exclude = {m.strip() for m in args.exclude_models.split(',') if m.strip()}

    run_analysis(
        results_dir=args.results_dir,
        dataset_path=args.dataset,
        instruction=args.instruction,
        ignore_csv=args.ignore_csv,
        top_n_models=args.top_n_models,
        min_runs=args.min_runs,
        exclude_models=exclude,
        output_samples=args.output_samples,
        output_dimensions=args.output_dimensions,
        output_combos=args.output_combos,
        output_stats=args.output_stats,
    )


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Analyze accuracy patterns across models to identify challenging example types.

Breaks down accuracy by:
- Amendment type
- Dimension values (amendment_offer, amendment_type, target_item, target_field,
  target_field_value, new_item, new_item_size)
- Difficulty (component_count, implicit_component_count, max_implicitness)
- Combinations of dimensions
- Per-model breakdown

Usage:
    # Basic analysis
    python -m evaluation.analyze_errors --results-dir results/hard_inference/eval_results/e1_standard --instruction menu_simple
    
    # Filter to specific models (e.g., top LiveBench performers)
    python -m evaluation.analyze_errors --results-dir results/hard_inference/eval_results/e1_standard --instruction menu_simple \
        --models gpt-4o,claude-3-5-sonnet,gemini-2.0-flash
    
    # Full dimension combination analysis
    python -m evaluation.analyze_errors --results-dir results/hard_inference/eval_results/e1_standard --instruction menu_simple \
        --full-dimensions
"""

import json
import csv
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Any, Optional, Set, Tuple


def load_ignore_ids(csv_path: str) -> Set[str]:
    """Load example IDs to ignore from a CSV file."""
    ignore_ids = set()
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if 'example_id' in row:
                ignore_ids.add(row['example_id'])
    return ignore_ids


def load_eval_results(results_dir: str, instruction: str, model_filter: Optional[List[str]] = None,
                      run_idx: Optional[int] = None) -> Dict[str, Dict]:
    """Load all evaluation result files, optionally filtered to specific models.
    
    When run_idx is set, loads *_{instruction}__run_{run_idx}.json (k5 convention).
    """
    results_path = Path(results_dir)
    model_results = {}
    
    if run_idx is not None:
        pattern = f'*_{instruction}__run_{run_idx}.json'
        suffix_to_strip = f'_{instruction}__run_{run_idx}'
    else:
        pattern = f'*_{instruction}.json'
        suffix_to_strip = f'_{instruction}'
    
    for f in results_path.glob(pattern):
        model_name = f.stem.replace(suffix_to_strip, '')
        
        if model_filter and model_name not in model_filter:
            continue
            
        with open(f, 'r') as fp:
            model_results[model_name] = json.load(fp)
    
    return model_results


def load_eval_results_k5(results_dir: str, instruction: str, model_filter: Optional[List[str]] = None
                         ) -> Dict[str, Dict]:
    """Load k5 multi-run data and convert to model_results with aggregate correctness (pass@k per sample).
    
    Returns model_results in same format as load_eval_results, but correctness = True if any run correct.
    """
    try:
        from .compare_runs import compare_from_eval_results, compute_pass_at_k
    except ImportError:
        try:
            from evaluation.compare_runs import compare_from_eval_results, compute_pass_at_k
        except ImportError:
            return {}
    
    exclude = None
    if model_filter:
        all_models = set()
        for f in Path(results_dir).glob(f'*_{instruction}*.json'):
            stem = f.stem
            if '__run_' in stem:
                model_name = stem.rsplit('__run_', 1)[0].replace(f'_{instruction}', '')
            else:
                model_name = stem.replace(f'_{instruction}', '')
            all_models.add(model_name)
        exclude = all_models - set(model_filter)
    
    k5_data = compare_from_eval_results(results_dir, instruction, exclude_models=exclude)
    if not k5_data:
        return {}
    
    # Convert to model_results format: aggregate.correct_ids, incorrect_ids from pass@k
    model_results = {}
    for model_name, runs_data in k5_data.items():
        stats = compute_pass_at_k(runs_data)
        if not stats:
            continue
        per_sample = stats.get('per_sample_stats', {})
        correct_ids = [sid for sid, s in per_sample.items() if s.get('any_correct')]
        incorrect_ids = [sid for sid, s in per_sample.items() if not s.get('any_correct')]
        model_results[model_name] = {
            'aggregate': {
                'correct_ids': correct_ids,
                'incorrect_ids': incorrect_ids,
                'error_ids': [],
                'total_samples': stats.get('total_samples', 0),
                'correct_count': len(correct_ids),
                'accuracy': stats.get('pass_at_k', 0),
            },
        }
    
    return model_results


def load_dataset(dataset_path: str, ignore_ids: Optional[Set[str]] = None) -> Dict[str, Dict]:
    """Load dataset as dict keyed by sample_id."""
    if ignore_ids is None:
        ignore_ids = set()
    
    samples = {}
    with open(dataset_path, 'r') as f:
        for line in f:
            if line.strip():
                sample = json.loads(line)
                sample_id = sample.get('sample_id')
                if sample_id and sample_id not in ignore_ids:
                    samples[sample_id] = sample
    return samples


def analyze_accuracy(model_results: Dict[str, Dict], dataset: Dict[str, Dict], 
                     full_dimensions: bool = False) -> Dict[str, Any]:
    """
    Analyze accuracy across different factors.
    
    Returns dict with accuracy stats by various groupings.
    """
    model_names = list(model_results.keys())
    model_count = len(model_names)
    
    # Build per-sample, per-model correctness matrix
    # correctness[sample_id][model_name] = True/False
    correctness = defaultdict(dict)
    
    for model_name, results in model_results.items():
        incorrect_ids = set(results.get('aggregate', {}).get('incorrect_ids', []))
        error_ids = set(results.get('aggregate', {}).get('error_ids', []))
        failed_ids = incorrect_ids | error_ids
        
        for sample_id in dataset:
            correctness[sample_id][model_name] = sample_id not in failed_ids
    
    # Dimension names (7-column schema)
    dim_names = [
        'amendment_offer', 'amendment_type', 'target_item',
        'target_field', 'target_field_value', 'new_item', 'new_item_size',
    ]
    
    # Difficulty metric names
    diff_metrics = ['component_count', 'implicit_component_count', 'max_implicitness']
    
    # Initialize tracking structures
    # Each stores: {category_value: {model_name: {'correct': N, 'total': N}}}
    by_amendment_type = defaultdict(lambda: defaultdict(lambda: {'correct': 0, 'total': 0}))
    by_dimension = {dn: defaultdict(lambda: defaultdict(lambda: {'correct': 0, 'total': 0})) for dn in dim_names}
    by_difficulty = {m: defaultdict(lambda: defaultdict(lambda: {'correct': 0, 'total': 0})) for m in diff_metrics}
    
    # Combination tracking (type + metric)
    by_type_metric = {m: defaultdict(lambda: defaultdict(lambda: {'correct': 0, 'total': 0})) for m in diff_metrics}
    
    # Dimension pairs (2-way combinations)
    by_dim_pairs = {f"{d1}+{d2}": defaultdict(lambda: defaultdict(lambda: {'correct': 0, 'total': 0}))
                    for i, d1 in enumerate(dim_names) for d2 in dim_names[i+1:]}
    
    # Full dimension combinations
    by_full_dimensions = defaultdict(lambda: defaultdict(lambda: {'correct': 0, 'total': 0}))
    by_full_plus_diff = defaultdict(lambda: defaultdict(lambda: {'correct': 0, 'total': 0}))
    
    # Process each sample
    for sample_id, sample in dataset.items():
        metadata = sample.get('metadata', {})
        dimensions = sample.get('dimensions', {})
        difficulty = sample.get('difficulty', {})
        
        amendment_type = metadata.get('amendment_type', 'unknown')
        comp = difficulty.get('component_count', difficulty.get('breadth', 0))
        implicit = difficulty.get('implicit_component_count', 0)
        max_impl = difficulty.get('max_implicitness', difficulty.get('depth', 0))
        metric_vals = {'component_count': comp, 'implicit_component_count': implicit, 'max_implicitness': max_impl}
        
        dim_values = {dn: dimensions.get(dn, 'N/A') for dn in dim_names}
        
        for model_name in model_names:
            is_correct = correctness[sample_id].get(model_name, False)
            correct_inc = 1 if is_correct else 0
            
            by_amendment_type[amendment_type][model_name]['correct'] += correct_inc
            by_amendment_type[amendment_type][model_name]['total'] += 1
            
            for dn in dim_names:
                dv = dim_values[dn]
                by_dimension[dn][dv][model_name]['correct'] += correct_inc
                by_dimension[dn][dv][model_name]['total'] += 1
            
            for m in diff_metrics:
                val = metric_vals[m]
                by_difficulty[m][val][model_name]['correct'] += correct_inc
                by_difficulty[m][val][model_name]['total'] += 1
                
                key = f"{amendment_type}_{m[0]}{val}"
                by_type_metric[m][key][model_name]['correct'] += correct_inc
                by_type_metric[m][key][model_name]['total'] += 1
            
            for i, d1 in enumerate(dim_names):
                for d2 in dim_names[i+1:]:
                    pair_name = f"{d1}+{d2}"
                    pair_key = f"{dim_values[d1]}|{dim_values[d2]}"
                    by_dim_pairs[pair_name][pair_key][model_name]['correct'] += correct_inc
                    by_dim_pairs[pair_name][pair_key][model_name]['total'] += 1
            
            if full_dimensions:
                full_key = "|".join(dim_values[d] for d in dim_names)
                by_full_dimensions[full_key][model_name]['correct'] += correct_inc
                by_full_dimensions[full_key][model_name]['total'] += 1
                
                key_plus = f"{full_key}|c{comp}|i{implicit}|m{max_impl}"
                by_full_plus_diff[key_plus][model_name]['correct'] += correct_inc
                by_full_plus_diff[key_plus][model_name]['total'] += 1
    
    return {
        'model_names': model_names,
        'model_count': model_count,
        'total_samples': len(dataset),
        'correctness': dict(correctness),
        'by_amendment_type': {k: dict(v) for k, v in by_amendment_type.items()},
        'by_dimension': {dn: {k: dict(v) for k, v in dd.items()} for dn, dd in by_dimension.items()},
        'by_difficulty': {m: {k: dict(v) for k, v in dd.items()} for m, dd in by_difficulty.items()},
        'by_type_metric': {m: {k: dict(v) for k, v in dd.items()} for m, dd in by_type_metric.items()},
        'by_dim_pairs': {pn: {k: dict(v) for k, v in pd.items()} for pn, pd in by_dim_pairs.items()},
        'by_full_dimensions': {k: dict(v) for k, v in by_full_dimensions.items()} if full_dimensions else {},
        'by_full_plus_diff': {k: dict(v) for k, v in by_full_plus_diff.items()} if full_dimensions else {},
    }


def compute_category_stats(category_data: Dict[str, Dict], model_names: List[str]) -> Dict:
    """
    Compute aggregate and per-model accuracy for a category.
    
    category_data: {model_name: {'correct': N, 'total': N}}
    
    Returns: {
        'total_samples': N,
        'avg_accuracy': float,
        'per_model': {model: accuracy},
        'min_accuracy': float,
        'max_accuracy': float,
    }
    """
    total_correct = 0
    total_predictions = 0
    per_model_acc = {}
    
    for model_name in model_names:
        stats = category_data.get(model_name, {'correct': 0, 'total': 0})
        correct = stats['correct']
        total = stats['total']
        total_correct += correct
        total_predictions += total
        
        acc = correct / total if total > 0 else 0
        per_model_acc[model_name] = acc
    
    avg_accuracy = total_correct / total_predictions if total_predictions > 0 else 0
    total_samples = category_data.get(model_names[0], {}).get('total', 0) if model_names else 0
    
    accuracies = list(per_model_acc.values())
    
    return {
        'total_samples': total_samples,
        'avg_accuracy': avg_accuracy,
        'per_model': per_model_acc,
        'min_accuracy': min(accuracies) if accuracies else 0,
        'max_accuracy': max(accuracies) if accuracies else 0,
        'std_accuracy': (sum((a - avg_accuracy)**2 for a in accuracies) / len(accuracies))**0.5 if accuracies else 0,
    }


def print_report(analysis: Dict, output_path: Optional[str] = None, top_n: int = 20):
    """Print accuracy analysis report and optionally save to file."""
    lines = []
    
    def p(text=""):
        lines.append(text)
        print(text)
    
    model_names = analysis['model_names']
    model_count = analysis['model_count']
    
    p("=" * 100)
    p("ACCURACY ANALYSIS REPORT")
    p("=" * 100)
    p(f"Models analyzed: {model_count}")
    p(f"Total samples: {analysis['total_samples']}")
    p()
    
    # Overall model accuracies
    p("=" * 100)
    p("OVERALL MODEL ACCURACY (sorted best to worst)")
    p("=" * 100)
    p(f"{'Model':<45} {'Accuracy':>12}")
    p("-" * 60)
    
    # Calculate overall accuracy per model
    model_overall = {}
    for model_name in model_names:
        correct = sum(1 for sid, mc in analysis['correctness'].items() if mc.get(model_name, False))
        total = len(analysis['correctness'])
        model_overall[model_name] = correct / total if total > 0 else 0
    
    for model, acc in sorted(model_overall.items(), key=lambda x: x[1], reverse=True):
        p(f"{model:<45} {acc:>11.1%}")
    p()
    
    # By amendment type
    p("=" * 100)
    p("BY AMENDMENT TYPE (sorted by avg accuracy, lowest first = hardest)")
    p("=" * 100)
    p(f"{'Type':<30} {'Samples':>8} {'AvgAcc':>10} {'MinAcc':>10} {'MaxAcc':>10} {'StdDev':>10}")
    p("-" * 100)
    
    type_stats = []
    for atype, data in analysis['by_amendment_type'].items():
        stats = compute_category_stats(data, model_names)
        type_stats.append((atype, stats))
    
    type_stats.sort(key=lambda x: x[1]['avg_accuracy'])
    
    for atype, stats in type_stats:
        p(f"{atype:<30} {stats['total_samples']:>8} {stats['avg_accuracy']:>9.1%} {stats['min_accuracy']:>9.1%} {stats['max_accuracy']:>9.1%} {stats['std_accuracy']:>9.2%}")
    p()
    
    # By each dimension
    dim_names = [
        'amendment_offer', 'amendment_type', 'target_item',
        'target_field', 'target_field_value', 'new_item', 'new_item_size',
    ]
    for dim_name in dim_names:
        dim_data = analysis['by_dimension'].get(dim_name, {})
        if not dim_data:
            continue
            
        p("=" * 100)
        p(f"BY {dim_name.upper()} (sorted by avg accuracy, lowest first = hardest)")
        p("=" * 100)
        p(f"{'Value':<40} {'Samples':>8} {'AvgAcc':>10} {'MinAcc':>10} {'MaxAcc':>10}")
        p("-" * 100)
        
        dim_stats = []
        for value, data in dim_data.items():
            stats = compute_category_stats(data, model_names)
            dim_stats.append((value, stats))
        
        dim_stats.sort(key=lambda x: x[1]['avg_accuracy'])
        
        for value, stats in dim_stats:
            p(f"{str(value):<40} {stats['total_samples']:>8} {stats['avg_accuracy']:>9.1%} {stats['min_accuracy']:>9.1%} {stats['max_accuracy']:>9.1%}")
        p()
    
    # By difficulty metrics
    metric_labels = {
        'component_count': 'COMPONENT COUNT (# reasoning steps)',
        'implicit_component_count': 'IMPLICIT COMPONENT COUNT (# requiring inference)',
        'max_implicitness': 'MAX IMPLICITNESS (highest inference level)',
    }
    for metric, label in metric_labels.items():
        metric_data = analysis.get('by_difficulty', {}).get(metric, {})
        if not metric_data:
            continue
        p("=" * 100)
        p(f"BY {label}")
        p("=" * 100)
        p(f"{'Value':<20} {'Samples':>8} {'AvgAcc':>10} {'MinAcc':>10} {'MaxAcc':>10}")
        p("-" * 60)
        
        for val in sorted(metric_data.keys()):
            data = metric_data[val]
            stats = compute_category_stats(data, model_names)
            p(f"{val:<20} {stats['total_samples']:>8} {stats['avg_accuracy']:>9.1%} {stats['min_accuracy']:>9.1%} {stats['max_accuracy']:>9.1%}")
        p()
    
    # Dimension pairs (show hardest combinations)
    for pair_name, pair_data in sorted(analysis['by_dim_pairs'].items()):
        p("=" * 100)
        p(f"DIMENSION PAIR: {pair_name.upper()} (top {top_n} hardest, min 3 samples)")
        p("=" * 100)
        p(f"{'Combination':<55} {'Samples':>8} {'AvgAcc':>10} {'MinAcc':>10} {'MaxAcc':>10}")
        p("-" * 100)
        
        pair_stats = []
        for combo, data in pair_data.items():
            stats = compute_category_stats(data, model_names)
            if stats['total_samples'] >= 3:
                pair_stats.append((combo, stats))
        
        pair_stats.sort(key=lambda x: x[1]['avg_accuracy'])
        
        for combo, stats in pair_stats[:top_n]:
            p(f"{combo:<55} {stats['total_samples']:>8} {stats['avg_accuracy']:>9.1%} {stats['min_accuracy']:>9.1%} {stats['max_accuracy']:>9.1%}")
        p()
    
    # Full 7-dimension combinations (if available)
    if analysis.get('by_full_dimensions'):
        p("=" * 160)
        p(f"FULL 7-DIMENSION COMBINATIONS (top {top_n} hardest, min 3 samples)")
        p("offer | type | target | target_field | target_field_value | new_item | new_item_size")
        p("=" * 160)
        p(f"{'Combination':<115} {'Samples':>8} {'AvgAcc':>10} {'MinAcc':>10} {'MaxAcc':>10}")
        p("-" * 160)
        
        full_stats = []
        for combo, data in analysis['by_full_dimensions'].items():
            stats = compute_category_stats(data, model_names)
            if stats['total_samples'] >= 3:
                full_stats.append((combo, stats))
        
        full_stats.sort(key=lambda x: x[1]['avg_accuracy'])
        
        for combo, stats in full_stats[:top_n]:
            p(f"{combo:<115} {stats['total_samples']:>8} {stats['avg_accuracy']:>9.1%} {stats['min_accuracy']:>9.1%} {stats['max_accuracy']:>9.1%}")
        p()
    
    # Full dimensions + difficulty (if available)
    if analysis.get('by_full_plus_diff'):
        p("=" * 180)
        p(f"7-DIMENSION + DIFFICULTY COMBINATIONS (top {top_n} hardest, min 3 samples)")
        p("offer | type | target | target_field | target_field_value | new_item | new_item_size | comp | implicit | max_impl")
        p("=" * 180)
        p(f"{'Combination':<135} {'Samples':>8} {'AvgAcc':>10} {'MinAcc':>10} {'MaxAcc':>10}")
        p("-" * 180)
        
        plus_stats = []
        for combo, data in analysis['by_full_plus_diff'].items():
            stats = compute_category_stats(data, model_names)
            if stats['total_samples'] >= 3:
                plus_stats.append((combo, stats))
        
        plus_stats.sort(key=lambda x: x[1]['avg_accuracy'])
        
        for combo, stats in plus_stats[:top_n]:
            p(f"{combo:<135} {stats['total_samples']:>8} {stats['avg_accuracy']:>9.1%} {stats['min_accuracy']:>9.1%} {stats['max_accuracy']:>9.1%}")
        p()
    
    # Type + difficulty metric hardest combinations
    metric_short = {
        'component_count': 'COMPONENT COUNT',
        'implicit_component_count': 'IMPLICIT COMPONENT COUNT',
        'max_implicitness': 'MAX IMPLICITNESS',
    }
    for metric, label in metric_short.items():
        tm_data = analysis.get('by_type_metric', {}).get(metric, {})
        if not tm_data:
            continue
        p("=" * 100)
        p(f"TYPE + {label} COMBINATIONS (top {top_n} hardest)")
        p("=" * 100)
        p(f"{'Combination':<40} {'Samples':>8} {'AvgAcc':>10} {'MinAcc':>10} {'MaxAcc':>10}")
        p("-" * 100)
        
        tm_stats = []
        for combo, data in tm_data.items():
            stats = compute_category_stats(data, model_names)
            if stats['total_samples'] >= 3:
                tm_stats.append((combo, stats))
        
        tm_stats.sort(key=lambda x: x[1]['avg_accuracy'])
        
        for combo, stats in tm_stats[:top_n]:
            p(f"{combo:<40} {stats['total_samples']:>8} {stats['avg_accuracy']:>9.1%} {stats['min_accuracy']:>9.1%} {stats['max_accuracy']:>9.1%}")
        p()
    
    # Keep backward-compat display for by_type_breadth / by_type_depth if present
    td_stats = []
    for combo, data in analysis.get('by_type_depth', analysis.get('by_type_metric', {}).get('max_implicitness', {})).items():
        stats = compute_category_stats(data, model_names)
        if stats['total_samples'] >= 3:
            td_stats.append((combo, stats))
    
    td_stats.sort(key=lambda x: x[1]['avg_accuracy'])
    
    for combo, stats in td_stats[:top_n]:
        p(f"{combo:<40} {stats['total_samples']:>8} {stats['avg_accuracy']:>9.1%} {stats['min_accuracy']:>9.1%} {stats['max_accuracy']:>9.1%}")
    p()
    
    if output_path:
        with open(output_path, 'w') as f:
            f.write('\n'.join(lines))
        print(f"\nReport saved to: {output_path}")


def print_model_breakdown(analysis: Dict, model_names: List[str], output_path: Optional[str] = None):
    """Print per-model accuracy breakdown by category."""
    lines = []
    
    def p(text=""):
        lines.append(text)
        print(text)
    
    all_models = analysis['model_names']
    
    # Filter to requested models
    models_to_show = [m for m in model_names if m in all_models]
    if not models_to_show:
        print(f"Warning: None of the specified models found. Available: {', '.join(all_models)}")
        return
    
    p("=" * 120)
    p(f"PER-MODEL ACCURACY BREAKDOWN")
    p(f"Models: {', '.join(models_to_show)}")
    p("=" * 120)
    p()
    
    # By amendment type
    p("BY AMENDMENT TYPE:")
    p("-" * 120)
    header = f"{'Type':<25}"
    for m in models_to_show:
        header += f" {m[:15]:>15}"
    p(header)
    p("-" * 120)
    
    for atype, data in sorted(analysis['by_amendment_type'].items()):
        row = f"{atype:<25}"
        for m in models_to_show:
            stats = data.get(m, {'correct': 0, 'total': 0})
            acc = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
            row += f" {acc:>14.1%}"
        p(row)
    p()
    
    # By each dimension
    for dim_name in ['amendment_offer', 'amendment_type', 'target_item',
                     'target_field', 'target_field_value', 'new_item', 'new_item_size']:
        dim_data = analysis['by_dimension'].get(dim_name, {})
        if not dim_data:
            continue
        
        p(f"BY {dim_name.upper()}:")
        p("-" * 120)
        header = f"{'Value':<25}"
        for m in models_to_show:
            header += f" {m[:15]:>15}"
        p(header)
        p("-" * 120)
        
        for value, data in sorted(dim_data.items(), key=lambda x: str(x[0])):
            row = f"{str(value)[:24]:<25}"
            for m in models_to_show:
                stats = data.get(m, {'correct': 0, 'total': 0})
                acc = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
                row += f" {acc:>14.1%}"
            p(row)
        p()
    
    if output_path:
        with open(output_path, 'w') as f:
            f.write('\n'.join(lines))
        print(f"\nModel breakdown saved to: {output_path}")


def export_csv(analysis: Dict, output_path: str):
    """Export analysis to CSV for further processing."""
    model_names = analysis['model_names']
    rows = []
    
    # By amendment type
    for atype, data in analysis['by_amendment_type'].items():
        stats = compute_category_stats(data, model_names)
        rows.append({
            'category': 'amendment_type',
            'value': atype,
            'samples': stats['total_samples'],
            'avg_accuracy': stats['avg_accuracy'],
            'min_accuracy': stats['min_accuracy'],
            'max_accuracy': stats['max_accuracy'],
            'std_accuracy': stats['std_accuracy'],
        })
    
    # By difficulty metrics
    for metric, metric_data in analysis.get('by_difficulty', {}).items():
        for val, data in metric_data.items():
            stats = compute_category_stats(data, model_names)
            rows.append({
                'category': metric,
                'value': val,
                'samples': stats['total_samples'],
                'avg_accuracy': stats['avg_accuracy'],
                'min_accuracy': stats['min_accuracy'],
                'max_accuracy': stats['max_accuracy'],
                'std_accuracy': stats['std_accuracy'],
            })
    
    # By dimensions
    for dim_name, dim_data in analysis['by_dimension'].items():
        for value, data in dim_data.items():
            stats = compute_category_stats(data, model_names)
            rows.append({
                'category': f'dim_{dim_name}',
                'value': value,
                'samples': stats['total_samples'],
                'avg_accuracy': stats['avg_accuracy'],
                'min_accuracy': stats['min_accuracy'],
                'max_accuracy': stats['max_accuracy'],
                'std_accuracy': stats['std_accuracy'],
            })
    
    # Dimension pairs
    for pair_name, pair_data in analysis['by_dim_pairs'].items():
        for combo, data in pair_data.items():
            stats = compute_category_stats(data, model_names)
            rows.append({
                'category': f'pair_{pair_name}',
                'value': combo,
                'samples': stats['total_samples'],
                'avg_accuracy': stats['avg_accuracy'],
                'min_accuracy': stats['min_accuracy'],
                'max_accuracy': stats['max_accuracy'],
                'std_accuracy': stats['std_accuracy'],
            })
    
    # Full 4-dimension combinations
    for combo, data in analysis.get('by_full_dimensions', {}).items():
        stats = compute_category_stats(data, model_names)
        rows.append({
            'category': 'full_4_dimensions',
            'value': combo,
            'samples': stats['total_samples'],
            'avg_accuracy': stats['avg_accuracy'],
            'min_accuracy': stats['min_accuracy'],
            'max_accuracy': stats['max_accuracy'],
            'std_accuracy': stats['std_accuracy'],
        })
    
    # Type + metric combinations
    for metric, metric_data in analysis.get('by_type_metric', {}).items():
        for combo, data in metric_data.items():
            stats = compute_category_stats(data, model_names)
            rows.append({
                'category': f'type_{metric}',
                'value': combo,
                'samples': stats['total_samples'],
                'avg_accuracy': stats['avg_accuracy'],
                'min_accuracy': stats['min_accuracy'],
                'max_accuracy': stats['max_accuracy'],
                'std_accuracy': stats['std_accuracy'],
            })
    
    # Full dimensions + difficulty
    for combo, data in analysis.get('by_full_plus_diff', {}).items():
        stats = compute_category_stats(data, model_names)
        rows.append({
            'category': 'full_dims_plus_difficulty',
            'value': combo,
            'samples': stats['total_samples'],
            'avg_accuracy': stats['avg_accuracy'],
            'min_accuracy': stats['min_accuracy'],
            'max_accuracy': stats['max_accuracy'],
            'std_accuracy': stats['std_accuracy'],
        })
    
    # Write CSV
    with open(output_path, 'w', newline='') as f:
        fieldnames = ['category', 'value', 'samples', 'avg_accuracy', 'min_accuracy', 'max_accuracy', 'std_accuracy']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    
    print(f"CSV exported to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Analyze accuracy patterns to identify challenging example types',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic analysis
  python -m evaluation.analyze_errors --results-dir results/hard_inference/eval_results/e1_standard --instruction menu_simple
  
  # Filter to specific models (e.g., top LiveBench performers)
  python -m evaluation.analyze_errors --results-dir results/hard_inference/eval_results/e1_standard --instruction menu_simple \\
    --models gpt-4o,claude-3-5-sonnet,gemini-2.0-flash
  
  # Full 4-dimension combination analysis
  python -m evaluation.analyze_errors --results-dir results/hard_inference/eval_results/e1_standard --instruction menu_simple \\
    --full-dimensions
  
  # Per-model breakdown for specific models
  python -m evaluation.analyze_errors --results-dir results/hard_inference/eval_results/e1_standard --instruction menu_simple \\
    --model-breakdown gpt-4o,claude-3-5-sonnet
"""
    )
    
    parser.add_argument(
        '--results-dir', '-r',
        type=str,
        required=True,
        help='Directory containing evaluation result JSON files'
    )
    parser.add_argument(
        '--instruction',
        type=str,
        default='menu_simple',
        help='Instruction name to match result files (default: menu_simple)'
    )
    parser.add_argument(
        '--dataset',
        type=str,
        default='datasets/dataset_simple_constrained_v3.jsonl',
        help='Path to dataset JSONL file'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='Save text report to file'
    )
    parser.add_argument(
        '--csv',
        type=str,
        default=None,
        help='Export analysis to CSV'
    )
    parser.add_argument(
        '--ignore-csv',
        type=str,
        default=None,
        help='Path to CSV file with example_id column listing examples to ignore'
    )
    parser.add_argument(
        '--models',
        type=str,
        default=None,
        help='Comma-separated list of model names to include in analysis (default: all)'
    )
    parser.add_argument(
        '--full-dimensions',
        action='store_true',
        help='Enable full 7-dimension combination analysis'
    )
    parser.add_argument(
        '--model-breakdown',
        type=str,
        default=None,
        help='Comma-separated list of models to show detailed per-model breakdown'
    )
    parser.add_argument(
        '--list-models',
        action='store_true',
        help='List available models and exit'
    )
    parser.add_argument(
        '--top-n',
        type=int,
        default=20,
        help='Number of hardest combinations to show (default: 20)'
    )
    parser.add_argument(
        '--run-idx',
        type=int,
        default=None,
        help='Run index for k5 (loads *__run_N.json)'
    )
    parser.add_argument(
        '--k5',
        action='store_true',
        help='Load all runs 0-4, use pass@k for correctness (multi-run aggregation)'
    )
    
    args = parser.parse_args()
    
    # Parse model filter
    model_filter = None
    if args.models:
        model_filter = [m.strip() for m in args.models.split(',')]
    
    # Load ignore IDs
    ignore_ids = None
    if args.ignore_csv:
        ignore_ids = load_ignore_ids(args.ignore_csv)
        print(f"Ignoring {len(ignore_ids)} examples from {args.ignore_csv}")
    
    # Load data
    print(f"Loading evaluation results from {args.results_dir}...")
    
    # If listing models, load all first then list
    if args.list_models:
        if args.k5:
            all_results = load_eval_results_k5(args.results_dir, args.instruction)
        else:
            all_results = load_eval_results(args.results_dir, args.instruction, run_idx=args.run_idx)
        print(f"\nAvailable models ({len(all_results)}):")
        for model in sorted(all_results.keys()):
            print(f"  - {model}")
        return
    
    if args.k5:
        model_results = load_eval_results_k5(args.results_dir, args.instruction, model_filter)
        print(f"  (k5: pass@k aggregation)")
    else:
        model_results = load_eval_results(args.results_dir, args.instruction, model_filter, run_idx=args.run_idx)
    print(f"  Found {len(model_results)} models")
    if model_filter:
        print(f"  (filtered to: {', '.join(model_filter)})")
        not_found = set(model_filter) - set(model_results.keys())
        if not_found:
            print(f"  Warning: These models were not found: {', '.join(not_found)}")
    
    print(f"Loading dataset from {args.dataset}...")
    dataset = load_dataset(args.dataset, ignore_ids)
    print(f"  Loaded {len(dataset)} samples")
    
    # Analyze
    print("Analyzing accuracy patterns...")
    analysis = analyze_accuracy(model_results, dataset, full_dimensions=args.full_dimensions)
    
    # Output
    print_report(analysis, args.output, top_n=args.top_n)
    
    # Per-model breakdown if requested
    if args.model_breakdown:
        breakdown_models = [m.strip() for m in args.model_breakdown.split(',')]
        breakdown_output = args.output.replace('.txt', '_model_breakdown.txt') if args.output else None
        print_model_breakdown(analysis, breakdown_models, breakdown_output)
    
    if args.csv:
        export_csv(analysis, args.csv)


if __name__ == "__main__":
    main()

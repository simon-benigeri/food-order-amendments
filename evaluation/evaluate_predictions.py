"""
Evaluate model predictions against groundtruth.

Uses the existing eval module for order comparison.

Usage:
    cd submission
    
    # Single file evaluation:
    python -m evaluation.evaluate_predictions -p PATH [--verbose] [--forgive] [-o OUTPUT]
    
    # Batch evaluation (all models):
    python -m evaluation.evaluate_predictions --batch [--dataset {dataset|test_subset}]
    
    # Batch with custom paths:
    python -m evaluation.evaluate_predictions --batch --models-dir PATH --output-dir PATH

Examples:
    # Evaluate single model predictions:
    python -m evaluation.evaluate_predictions -p results/broad/model_outputs/gpt-4.1/menu_simple/dataset_simple_constrained_predictions.jsonl
    
    # Re-run evaluation on all models (full dataset):
    python -m evaluation.evaluate_predictions --batch
    
    # Re-run evaluation on all models (test subset):
    python -m evaluation.evaluate_predictions --batch --dataset test_subset

Directory structure expected:
    Input:  results/model_outputs/{model}/menu/{dataset}_predictions.jsonl
    Output: results/eval_results/{full_dataset|test_subset}/{model}_menu.json
"""

import json
import argparse
import csv
import io
import sys
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Any, Optional, Tuple, Set

from tabulate import tabulate

from .eval_orders import eval_order, validate_groundtruth_format


def load_ignore_ids(csv_path: str) -> Set[str]:
    """Load example IDs to ignore from a CSV file.
    
    Args:
        csv_path: Path to CSV file with 'example_id' column
        
    Returns:
        Set of example IDs to ignore
    """
    ignore_ids = set()
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if 'example_id' in row:
                ignore_ids.add(row['example_id'])
    return ignore_ids


def format_number(n: int) -> str:
    """Format number with commas for readability."""
    return f"{n:,}"


def categorize_api_error(error_message: str) -> str:
    """
    Categorize an API error message into a human-readable category.
    
    Args:
        error_message: The raw error message string
        
    Returns:
        A category string like "Internal server error", "Rate limit", etc.
    """
    error_lower = error_message.lower()
    
    # ========================================
    # Parsing/Format errors (from our code)
    # ========================================
    if 'invalid format after extraction' in error_lower:
        return 'Invalid format (parsing)'
    elif 'invalid groundtruth' in error_lower:
        return 'Invalid groundtruth'
    
    # ========================================
    # Model behavior issues (not API errors)
    # ========================================
    if 'output suppressed' in error_lower:
        return 'Model refusal (output suppressed)'
    elif 'do you mean' in error_lower or 'did you mean' in error_lower:
        return 'Model asked clarification'
    elif 'invalid modification' in error_lower or 'cannot be modified' in error_lower:
        return 'Model rejected request'
    elif 'i cannot' in error_lower or "i can't" in error_lower:
        return 'Model refusal'
    
    # ========================================
    # API/Network errors
    # ========================================
    if 'timed out' in error_lower or 'timeout' in error_lower:
        return 'Request timeout'
    elif 'internal server error' in error_lower:
        return 'Internal server error (500)'
    elif 'rate limit' in error_lower or 'rate_limit' in error_lower or '429' in error_message:
        return 'Rate limit exceeded (429)'
    elif 'overloaded' in error_lower:
        return 'Server overloaded'
    elif 'bad gateway' in error_lower or '502' in error_message:
        return 'Bad gateway (502)'
    elif 'service unavailable' in error_lower or '503' in error_message:
        return 'Service unavailable (503)'
    elif '500' in error_message:
        return 'Server error (500)'
    elif 'authentication' in error_lower or 'auth' in error_lower or 'api key' in error_lower:
        return 'Authentication error'
    elif 'quota' in error_lower:
        return 'Quota exceeded'
    elif 'context' in error_lower and ('length' in error_lower or 'too long' in error_lower):
        return 'Context length exceeded'
    elif 'connection' in error_lower:
        return 'Connection error'
    elif 'invalid' in error_lower and 'request' in error_lower:
        return 'Invalid request'
    else:
        # Try to extract a short description from API error format
        # Look for 'message': '...' pattern
        import re
        match = re.search(r"'message':\s*'([^']+)'", error_message)
        if match:
            msg = match.group(1)
            if len(msg) < 50:
                return msg
        
        # If error message is short enough, use it directly
        if len(error_message) < 40:
            return error_message
        
        return 'Unknown error'


# ============================================================================
# Core Evaluation
# ============================================================================

def get_prediction_order(prediction: Any) -> Dict:
    """Extract order dict from prediction (handles various formats)."""
    if prediction is None:
        return {"order": {"items": []}}
    
    if isinstance(prediction, dict):
        if 'error' in prediction:
            return {"order": {"items": []}}
        if 'order' in prediction:
            return prediction
        if 'items' in prediction:
            return {"order": prediction}
    
    return {"order": {"items": []}}


def _load_dataset_lookup(dataset_path: str) -> Dict[str, Dict]:
    """Load dataset JSONL into a {sample_id: record} lookup dict."""
    lookup = {}
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            sid = rec.get('sample_id')
            if sid:
                lookup[sid] = rec
    return lookup


def evaluate_predictions(predictions_path: str, forgive: bool = False, verbose: bool = False,
                         ignore_ids: Optional[Set[str]] = None,
                         dataset_path: Optional[str] = None,
                         groundtruth_from_preds: bool = False,
                         fc_fallback_as_error: bool = False) -> Dict[str, Any]:
    """
    Evaluate all predictions in a JSONL file.
    
    Args:
        predictions_path: Path to predictions JSONL file
        forgive: If True, be lenient with null/"null" comparisons
        verbose: If True, print individual results
        ignore_ids: Optional set of example IDs to skip during evaluation
        dataset_path: Optional path to dataset JSONL. When provided, metadata
            (dimensions, difficulty, metadata) and groundtruth are loaded from
            the dataset instead of the prediction file.
        groundtruth_from_preds: If True (and dataset_path is set), use
            groundtruth from the prediction file instead of the dataset.
            Metadata still comes from the dataset.
        
    Returns:
        Dictionary with aggregate and per-sample results
    """
    if ignore_ids is None:
        ignore_ids = set()
    
    dataset_lookup = _load_dataset_lookup(dataset_path) if dataset_path else {}
    results = []
    by_amendment_type = defaultdict(list)
    by_dimension = {
        'amendment_offer': defaultdict(list),
        'amendment_type': defaultdict(list),
        'target_item': defaultdict(list),
        'target_field': defaultdict(list),
        'target_field_value': defaultdict(list),
        'new_item': defaultdict(list),
        'new_item_size': defaultdict(list),
    }
    by_difficulty = {
        'component_count': defaultdict(list),
        'implicit_component_count': defaultdict(list),
        'max_implicitness': defaultdict(list),
    }
    errors = []
    error_categories = defaultdict(int)  # Track error counts by category
    
    # Track usage/token info
    usage_stats = {
        'prompt_tokens': 0,
        'completion_tokens': 0,
        'total_tokens': 0,
        'cached_tokens': 0,
        'samples_with_usage': 0,
    }
    model_info = {
        'model': None,
        'model_used': None,
        'prompt': None,
        'dataset': None,
    }
    
    ignored_count = 0
    with open(predictions_path, 'r') as f:
        for line in f:
            record = json.loads(line)
            
            sample_id = record.get('id', 'unknown')
            
            # Skip ignored examples
            if sample_id in ignore_ids:
                ignored_count += 1
                continue
            
            prediction = record.get('prediction')
            
            # Resolve sources: dataset overrides preds for metadata;
            # groundtruth comes from dataset unless --groundtruth-from-preds
            ds_rec = dataset_lookup.get(sample_id, {})
            if ds_rec:
                metadata = ds_rec.get('metadata', record.get('metadata', {}))
                if groundtruth_from_preds:
                    groundtruth = record.get('groundtruth')
                else:
                    groundtruth = ds_rec.get('groundtruth', record.get('groundtruth'))
            else:
                metadata = record.get('metadata', {})
                groundtruth = record.get('groundtruth')
            if model_info['model'] is None:
                model_info['model'] = metadata.get('model')
                model_info['prompt'] = metadata.get('prompt')
                model_info['dataset'] = metadata.get('dataset')
            
            # Extract usage info
            usage = record.get('usage', {})
            if usage:
                usage_stats['prompt_tokens'] += usage.get('prompt_tokens', 0)
                usage_stats['completion_tokens'] += usage.get('completion_tokens', 0)
                usage_stats['total_tokens'] += usage.get('total_tokens', 0)
                usage_stats['cached_tokens'] += usage.get('cached_tokens', 0)
                usage_stats['samples_with_usage'] += 1
                if model_info['model_used'] is None:
                    model_info['model_used'] = usage.get('model_used')
            
            # Infer amendment type from metadata or sample_id
            amendment_type = metadata.get('amendment_type')
            if not amendment_type:
                amendment_type = sample_id.split('_')[0] if '_' in sample_id else 'unknown'
            
            # Check for API errors
            if prediction and isinstance(prediction, dict) and 'error' in prediction:
                error_msg = prediction['error']
                error_category = categorize_api_error(error_msg)
                errors.append({'id': sample_id, 'error': error_msg, 'category': error_category})
                error_categories[error_category] += 1
                continue
            
            # FC fallback: model returned a full order instead of operations
            if fc_fallback_as_error and record.get('fc_fallback', False):
                error_msg = "fc_fallback: model returned full order instead of edit operations"
                error_category = "fc_fallback"
                errors.append({'id': sample_id, 'error': error_msg, 'category': error_category})
                error_categories[error_category] += 1
                continue
            
            # Validate groundtruth format
            is_valid, error_msg = validate_groundtruth_format(groundtruth)
            if not is_valid:
                error_category = 'Invalid groundtruth'
                errors.append({'id': sample_id, 'error': f"Invalid groundtruth: {error_msg}", 'category': error_category})
                error_categories[error_category] += 1
                continue
            
            # Get prediction in order format
            pred_order = get_prediction_order(prediction)
            
            # Evaluate using existing eval module
            is_correct = eval_order(groundtruth, pred_order, forgive=forgive)
            
            # Dimensions/difficulty: prefer dataset, fall back to prediction record
            if ds_rec:
                dimensions = ds_rec.get('dimensions', record.get('dimensions', {}))
                difficulty = ds_rec.get('difficulty', record.get('difficulty', {}))
            else:
                dimensions = record.get('dimensions', {})
                difficulty = record.get('difficulty', {})
            
            result = {
                'id': sample_id,
                'amendment_type': amendment_type,
                'correct': is_correct,
                'dimensions': dimensions,
                'difficulty': difficulty,
            }
            
            if 'fc_response' in record:
                result['fc_response'] = record['fc_response']
                result['fc_fallback'] = record.get('fc_fallback', False)
            
            results.append(result)
            by_amendment_type[amendment_type].append(result)
            
            # Group by dimension values
            for dim in by_dimension:
                dim_value = dimensions.get(dim, 'unknown')
                if dim_value:
                    by_dimension[dim][dim_value].append(result)
            
            # Group by difficulty
            comp = difficulty.get('component_count', difficulty.get('breadth', 'unknown'))
            implicit = difficulty.get('implicit_component_count', 'unknown')
            max_impl = difficulty.get('max_implicitness', difficulty.get('depth', 'unknown'))
            if comp is not None:
                by_difficulty['component_count'][comp].append(result)
            if implicit is not None:
                by_difficulty['implicit_component_count'][implicit].append(result)
            if max_impl is not None:
                by_difficulty['max_implicitness'][max_impl].append(result)
            
            if verbose:
                status = "✓" if is_correct else "✗"
                print(f"{status} {sample_id}")
                if not is_correct:
                    print(f"   GT:   {groundtruth}")
                    print(f"   Pred: {pred_order}")
    
    # Aggregate metrics
    total = len(results)
    correct_count = sum(1 for r in results if r['correct'])
    correct_ids = [r['id'] for r in results if r['correct']]
    incorrect_ids = [r['id'] for r in results if not r['correct']]
    error_ids = [e['id'] for e in errors]
    
    # Total attempted = evaluated + errors (for error rate calculation)
    total_attempted = total + len(errors)
    
    aggregate = {
        'total_samples': total,  # Successfully evaluated (excludes errors and ignored)
        'total_attempted': total_attempted,  # Including API errors (excludes ignored)
        'ignored_count': ignored_count,  # Examples skipped via ignore list
        'correct_count': correct_count,
        'incorrect_count': len(incorrect_ids),
        'accuracy': correct_count / total if total > 0 else 0.0,
        'error_count': len(errors),
        'error_rate': len(errors) / total_attempted if total_attempted > 0 else 0.0,
        'error_categories': dict(error_categories),  # Breakdown by error type
        'forgive_mode': forgive,
        'correct_ids': correct_ids,
        'incorrect_ids': incorrect_ids,
        'error_ids': error_ids,
    }
    
    # By amendment type
    by_type_summary = {}
    for atype, type_results in sorted(by_amendment_type.items()):
        n = len(type_results)
        correct = sum(1 for r in type_results if r['correct'])
        type_incorrect_ids = [r['id'] for r in type_results if not r['correct']]
        by_type_summary[atype] = {
            'count': n,
            'correct': correct,
            'accuracy': correct / n if n > 0 else 0.0,
            'incorrect_ids': type_incorrect_ids,
        }
    
    # By dimension value
    def summarize_group(group_dict):
        summary = {}
        for value, group_results in sorted(group_dict.items(), key=lambda x: str(x[0])):
            n = len(group_results)
            correct = sum(1 for r in group_results if r['correct'])
            group_incorrect_ids = [r['id'] for r in group_results if not r['correct']]
            summary[value] = {
                'count': n,
                'correct': correct,
                'accuracy': correct / n if n > 0 else 0.0,
                'incorrect_ids': group_incorrect_ids,
            }
        return summary
    
    by_dimension_summary = {
        dim: summarize_group(dim_dict) 
        for dim, dim_dict in by_dimension.items()
    }
    
    by_difficulty_summary = {
        metric: summarize_group(metric_dict) 
        for metric, metric_dict in by_difficulty.items()
    }
    
    return {
        'aggregate': aggregate,
        'by_amendment_type': by_type_summary,
        'by_dimension': by_dimension_summary,
        'by_difficulty': by_difficulty_summary,
        'individual_results': results,
        'errors': errors,
        'model_info': model_info,
        'usage': usage_stats,
    }


# ============================================================================
# Report Formatting
# ============================================================================

def print_evaluation_report(eval_results: Dict[str, Any], file=None) -> str:
    """
    Print a formatted evaluation report with nice tables.
    
    Args:
        eval_results: Dictionary containing evaluation results
        file: Optional file-like object to write to (default: stdout)
        
    Returns:
        The report as a string
    """
    # Capture output to both stdout and string
    output_buffer = io.StringIO()
    
    def write(text=""):
        """Write to both stdout and buffer."""
        print(text, file=file)
        output_buffer.write(text + "\n")
    
    agg = eval_results['aggregate']
    by_type = eval_results['by_amendment_type']
    by_dimension = eval_results.get('by_dimension', {})
    by_difficulty = eval_results.get('by_difficulty', {})
    model_info = eval_results.get('model_info', {})
    usage = eval_results.get('usage', {})
    errors = eval_results['errors']
    
    write()
    write("=" * 72)
    write("                         EVALUATION REPORT")
    write("=" * 72)
    
    # Model Info Table
    model_rows = []
    if model_info.get('model'):
        model_rows.append(["Model", model_info['model']])
    if model_info.get('model_used'):
        model_rows.append(["API Model", model_info['model_used']])
    if model_info.get('prompt'):
        model_rows.append(["Prompt", model_info['prompt']])
    if model_info.get('dataset'):
        model_rows.append(["Dataset", model_info['dataset']])
    if model_rows:
        write("\n" + tabulate(model_rows, tablefmt="rounded_outline"))
    
    # Overall Results
    mode = "lenient" if agg['forgive_mode'] else "strict"
    results_rows = [
        ["Accuracy", f"{agg['accuracy']:.1%} ({agg['correct_count']}/{agg['total_samples']})"],
        ["Incorrect", agg['incorrect_count']],
    ]
    if agg['error_count'] > 0:
        error_rate = agg.get('error_rate', 0)
        results_rows.append(["API Errors", f"{agg['error_count']} ({error_rate:.1%} of {agg.get('total_attempted', agg['total_samples'])} attempted)"])
    write(f"\n📊 OVERALL RESULTS ({mode} mode)")
    write(tabulate(results_rows, tablefmt="rounded_outline"))
    
    # Usage/Token Stats
    if usage.get('samples_with_usage', 0) > 0:
        avg_tokens = usage['total_tokens'] / usage['samples_with_usage']
        usage_rows = [
            ["Prompt Tokens", format_number(usage['prompt_tokens'])],
            ["Completion Tokens", format_number(usage['completion_tokens'])],
            ["Total Tokens", format_number(usage['total_tokens'])],
            ["Cached Tokens", format_number(usage['cached_tokens'])],
            ["Avg per Sample", f"{avg_tokens:,.0f}"],
        ]
        write("\n💰 TOKEN USAGE")
        write(tabulate(usage_rows, tablefmt="rounded_outline"))
    
    # By Amendment Type
    write("\n📋 BY AMENDMENT TYPE")
    headers = ["Type", "Count", "Correct", "Accuracy"]
    rows = [[atype, stats['count'], stats['correct'], f"{stats['accuracy']:.1%}"] 
            for atype, stats in by_type.items()]
    write(tabulate(rows, headers=headers, tablefmt="rounded_outline"))
    
    # By Dimension
    for dim_name, dim_stats in by_dimension.items():
        if dim_stats:
            write(f"\n📐 BY {dim_name.upper()}")
            rows = [[str(value), stats['count'], stats['correct'], f"{stats['accuracy']:.1%}"]
                    for value, stats in dim_stats.items()]
            write(tabulate(rows, headers=["Value", "Count", "Correct", "Accuracy"], tablefmt="rounded_outline"))
    
    # By Difficulty
    if by_difficulty:
        for metric_name, metric_stats in by_difficulty.items():
            if metric_stats:
                write(f"\n🎯 BY DIFFICULTY ({metric_name.upper()})")
                rows = [[str(level), stats['count'], stats['correct'], f"{stats['accuracy']:.1%}"]
                        for level, stats in sorted(metric_stats.items(), key=lambda x: (isinstance(x[0], str), x[0]))]
                write(tabulate(rows, headers=["Level", "Count", "Correct", "Accuracy"], tablefmt="rounded_outline"))
    
    # Incorrect Predictions
    incorrect_ids = agg.get('incorrect_ids', [])
    if incorrect_ids:
        write(f"\n❌ INCORRECT PREDICTIONS ({len(incorrect_ids)})")
        incorrect_rows = [[sid] for sid in incorrect_ids[:15]]
        write(tabulate(incorrect_rows, headers=["Sample ID"], tablefmt="rounded_outline"))
        if len(incorrect_ids) > 15:
            write(f"   ... and {len(incorrect_ids) - 15} more")
    
    # Errors
    if errors:
        write(f"\n⚠️  API ERRORS ({len(errors)})")
        
        # Show error breakdown by category
        error_categories = agg.get('error_categories', {})
        if error_categories:
            write("\nError Breakdown by Type:")
            category_rows = [[cat, count] for cat, count in sorted(error_categories.items(), key=lambda x: x[1], reverse=True)]
            write(tabulate(category_rows, headers=["Error Type", "Count"], tablefmt="rounded_outline"))
        
        # Show sample errors
        write("\nSample Errors:")
        error_rows = [[err['id'], err.get('category', 'Unknown'), err['error'][:40] + "..."] for err in errors[:5]]
        write(tabulate(error_rows, headers=["ID", "Category", "Error"], tablefmt="rounded_outline"))
        if len(errors) > 5:
            write(f"   ... and {len(errors) - 5} more")
    
    write("\n" + "=" * 72)
    
    return output_buffer.getvalue()


def evaluate_single(predictions_path: str, output_path: Optional[str], forgive: bool, verbose: bool,
                     ignore_ids: Optional[Set[str]] = None,
                     dataset_path: Optional[str] = None,
                     groundtruth_from_preds: bool = False,
                     fc_fallback_as_error: bool = False) -> Dict[str, Any]:
    """Evaluate a single predictions file and optionally save results."""
    eval_results = evaluate_predictions(
        predictions_path, 
        forgive=forgive, 
        verbose=verbose,
        ignore_ids=ignore_ids,
        dataset_path=dataset_path,
        groundtruth_from_preds=groundtruth_from_preds,
        fc_fallback_as_error=fc_fallback_as_error,
    )
    report_text = print_evaluation_report(eval_results)
    
    if output_path:
        # Include model_info and usage in output
        output_data = {
            'model_info': eval_results['model_info'],
            'usage': eval_results['usage'],
            'aggregate': eval_results['aggregate'],
            'by_amendment_type': eval_results['by_amendment_type'],
            'by_dimension': eval_results['by_dimension'],
            'by_difficulty': eval_results['by_difficulty'],
            'errors': eval_results['errors'],
        }
        # Create output directory if it doesn't exist
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save JSON results
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"\nResults saved to: {output_path}")
        
        # Save text report (same name but .txt extension)
        report_path = out_path.with_suffix('.txt')
        if report_path == out_path:
            report_path = out_path.with_name(out_path.stem + '_report.txt')
        with open(report_path, 'w') as f:
            f.write(report_text)
        print(f"Report saved to: {report_path}")
    
    return eval_results


def _apply_run_idx(filename: str, run_idx: Optional[int]) -> str:
    """Apply run index suffix to a filename.
    
    run_idx=None = no suffix (legacy base file).
    run_idx=0,1,2,... = __run_N suffix (explicit run 0 uses __run_0 to distinguish from legacy).
    """
    if run_idx is None:
        return filename
    stem = filename.replace(".jsonl", "").replace(".json", "")
    ext = ".jsonl" if filename.endswith(".jsonl") else ".json"
    return f"{stem}__run_{run_idx}{ext}"


def run_batch_evaluation(models_dir: str, dataset: str, output_dir: str, forgive: bool, verbose: bool,
                         instruction: str = "menu", file_pattern: str = None, ignore_ids: Optional[Set[str]] = None,
                         run_idx: Optional[int] = None,
                         dataset_path: Optional[str] = None,
                         groundtruth_from_preds: bool = False,
                         fc_fallback_as_error: bool = False):
    """
    Run evaluation on all models in the models directory.
    
    Args:
        models_dir: Path to model_outputs directory (e.g., results/broad/model_outputs)
        dataset: Which dataset to evaluate ('dataset' for full, 'test_subset' for test)
        output_dir: Where to save results (e.g., results/broad/eval_results/k5)
        forgive: Use lenient mode
        verbose: Print individual sample results
        instruction: Instruction subdirectory (default: 'menu', can be 'menu_simple', etc.)
        file_pattern: Custom file pattern (default: '{dataset}_predictions.jsonl')
        ignore_ids: Optional set of example IDs to skip during evaluation
    """
    models_path = Path(models_dir)
    output_path = Path(output_dir)
    
    if not models_path.exists():
        print(f"Error: Models directory not found: {models_dir}")
        return
    
    # Find all model directories
    model_dirs = [d for d in models_path.iterdir() if d.is_dir() and not d.name.startswith('.')]
    
    if not model_dirs:
        print(f"Error: No model directories found in {models_dir}")
        return
    
    # Determine predictions filename pattern
    if file_pattern:
        predictions_filename = _apply_run_idx(file_pattern, run_idx)
    else:
        predictions_filename = _apply_run_idx(f"{dataset}_predictions.jsonl", run_idx)
    
    print(f"Found {len(model_dirs)} model directories")
    print(f"Instruction: {instruction}")
    print(f"Predictions file: {predictions_filename}")
    if run_idx is not None:
        print(f"Run index: {run_idx}")
    print(f"Output: {output_dir}")
    print("=" * 60)
    
    # Track results summary
    summary = []
    skipped = []
    
    for model_dir in sorted(model_dirs):
        model_name = model_dir.name
        
        # Look for predictions file: {model}/{instruction}/{predictions_filename}
        predictions_file = model_dir / instruction / predictions_filename
        
        if not predictions_file.exists():
            skipped.append((model_name, "predictions file not found"))
            continue
        
        print(f"\n{'='*60}")
        print(f"Evaluating: {model_name}")
        print(f"{'='*60}")
        
        # Output file: {output_dir}/{model_name}_{instruction}[__run_N].json
        eval_output_name = _apply_run_idx(f"{model_name}_{instruction}.json", run_idx)
        model_output = output_path / eval_output_name
        
        try:
            eval_results = evaluate_single(
                str(predictions_file),
                str(model_output),
                forgive=forgive,
                verbose=verbose,
                ignore_ids=ignore_ids,
                dataset_path=dataset_path,
                groundtruth_from_preds=groundtruth_from_preds,
                fc_fallback_as_error=fc_fallback_as_error,
            )
            
            agg = eval_results['aggregate']
            summary.append({
                'model': model_name,
                'accuracy': agg['accuracy'],
                'correct': agg['correct_count'],
                'total': agg['total_samples'],
                'errors': agg['error_count'],
                'error_rate': agg.get('error_rate', 0),
            })
            
        except Exception as e:
            skipped.append((model_name, str(e)))
            print(f"Error evaluating {model_name}: {e}")
    
    # Print summary
    print("\n" + "=" * 80)
    print("BATCH EVALUATION SUMMARY")
    print("=" * 80)
    
    if summary:
        # Sort by accuracy
        summary.sort(key=lambda x: x['accuracy'], reverse=True)
        
        print(f"\n{'Rank':<5} {'Model':<35} {'Accuracy':<12} {'Correct':<12} {'Errors':<10}")
        print("-" * 80)
        for i, s in enumerate(summary, 1):
            err_str = f"{s['errors']} ({s['error_rate']:.1%})" if s['errors'] > 0 else "0"
            print(f"{i:<5} {s['model']:<35} {s['accuracy']*100:>6.1f}%     "
                  f"{s['correct']}/{s['total']:<6}   {err_str}")
    
    if skipped:
        print(f"\nSkipped {len(skipped)} models:")
        for model, reason in skipped:
            print(f"  - {model}: {reason}")
    
    print(f"\nResults saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate model predictions',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single file evaluation:
  python -m evaluation.evaluate_predictions -p results/broad/model_outputs/gpt-4.1/menu_simple/dataset_simple_constrained_predictions.jsonl
  
  # Batch evaluation (all models, full dataset):
  python -m evaluation.evaluate_predictions --batch
  
  # Batch evaluation (test subset):
  python -m evaluation.evaluate_predictions --batch --dataset test_subset
  
  # Batch with custom paths:
  python -m evaluation.evaluate_predictions --batch --models-dir results/broad/model_outputs --output-dir results/hard_inference/eval_results/e1_standard
"""
    )
    
    # Single file mode
    parser.add_argument(
        '--predictions', '-p',
        type=str,
        help='Path to predictions JSONL file (single file mode)'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='Save results to JSON file (single file mode)'
    )
    
    # Batch mode
    parser.add_argument(
        '--batch', '-b',
        action='store_true',
        help='Run batch evaluation on all models'
    )
    parser.add_argument(
        '--models-dir',
        type=str,
        default='results/broad/model_outputs',
        help='Directory containing model output folders (default: results/broad/model_outputs)'
    )
    parser.add_argument(
        '--dataset',
        type=str,
        default='dataset',
        choices=['dataset', 'test_subset', 'dataset_simple', 'test_subset_simple',
                 'dataset_simple_constrained'],
        help='Which dataset to evaluate (default: dataset = full dataset)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory for batch results (default: results/eval_results/{full_dataset|test_subset})'
    )
    parser.add_argument(
        '--instruction',
        type=str,
        default='menu',
        help='Instruction subdirectory to look for predictions (default: menu)'
    )
    parser.add_argument(
        '--file-pattern',
        type=str,
        default=None,
        help='Custom predictions filename pattern (default: {dataset}_predictions.jsonl)'
    )
    
    # Common options
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Print individual sample results'
    )
    parser.add_argument(
        '--forgive',
        action='store_true',
        help='Use lenient mode (treat "null" string as None)'
    )
    parser.add_argument(
        '--ignore-csv',
        type=str,
        default=None,
        help='Path to CSV file with example_id column listing examples to ignore'
    )
    parser.add_argument(
        '--run-idx',
        type=int,
        default=None,
        help='Run index to evaluate (default: None = run 0 / no suffix). For run N>0, appends __run_N to filenames.'
    )
    parser.add_argument(
        '--dataset-path',
        type=str,
        default=None,
        help='Path to dataset JSONL to use as source of truth for metadata/dimensions/groundtruth'
    )
    parser.add_argument(
        '--groundtruth-from-preds',
        action='store_true',
        help='When --dataset-path is set, still use groundtruth from prediction files (metadata from dataset)'
    )
    parser.add_argument(
        '--fc-fallback-as-error',
        action='store_true',
        help='Treat FC fallback predictions (model returned full order instead of edit operations) as errors'
    )
    
    args = parser.parse_args()
    
    # Load ignore IDs if specified
    ignore_ids = None
    if args.ignore_csv:
        ignore_ids = load_ignore_ids(args.ignore_csv)
        print(f"Ignoring {len(ignore_ids)} examples from {args.ignore_csv}")
    
    # Determine mode
    if args.batch:
        # Batch mode
        output_dir = args.output_dir
        if output_dir is None:
            # Default output directory based on dataset
            subdir_map = {
                'dataset': 'full_dataset',
                'test_subset': 'test_subset',
                'dataset_simple': 'full_dataset_simple',
                'test_subset_simple': 'test_subset_simple',
                'dataset_simple_constrained': 'constrained_size',
            }
            subdir = subdir_map.get(args.dataset, 'full_dataset')
            output_dir = f"results/eval_results/{subdir}"
        
        run_batch_evaluation(
            models_dir=args.models_dir,
            dataset=args.dataset,
            output_dir=output_dir,
            forgive=args.forgive,
            verbose=args.verbose,
            instruction=args.instruction,
            file_pattern=args.file_pattern,
            ignore_ids=ignore_ids,
            run_idx=args.run_idx,
            dataset_path=args.dataset_path,
            groundtruth_from_preds=args.groundtruth_from_preds,
            fc_fallback_as_error=args.fc_fallback_as_error,
        )
    elif args.predictions:
        # Single file mode
        print(f"Evaluating: {args.predictions}")
        evaluate_single(
            args.predictions,
            args.output,
            forgive=args.forgive,
            verbose=args.verbose,
            ignore_ids=ignore_ids,
            dataset_path=args.dataset_path,
            groundtruth_from_preds=args.groundtruth_from_preds,
            fc_fallback_as_error=args.fc_fallback_as_error,
        )
    else:
        parser.error("Either --predictions or --batch is required")


if __name__ == "__main__":
    main()

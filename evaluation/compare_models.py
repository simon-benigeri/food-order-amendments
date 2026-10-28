#!/usr/bin/env python3
"""
Compare evaluation results across all models.

Generates a comprehensive PDF report with:
1. Overall leaderboard table
2. Accuracy by amendment type heatmap
3. Accuracy by dimension comparison
4. Accuracy vs difficulty curves
5. Cost vs performance scatter plot
6. Error overlap analysis

Usage:
    python -m evaluation.compare_models --results_dir results/broad/eval_results/k5
    python -m evaluation.compare_models --results_dir results/broad/eval_results/k5 --output results/comparison_report.pdf
"""

import json
import csv
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Set, Optional, Dict, Any, List
import matplotlib.pyplot as plt

try:
    from .compare_runs import compare_from_eval_results, compute_pass_at_k
except ImportError:
    try:
        from evaluation.compare_runs import compare_from_eval_results, compute_pass_at_k
    except ImportError:
        compare_from_eval_results = None
        compute_pass_at_k = None
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
import warnings
warnings.filterwarnings('ignore')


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

# Cost estimates per 1M tokens (input/output)
MODEL_COSTS = {
    # OpenAI
    "gpt-5-nano": (0.05, 0.40),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5": (1.25, 10.00),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    # Gemini
    "gemini-2.5-flash-lite": (0.02, 0.05),
    "gemini-2.5-flash": (0.08, 0.30),
    "gemini-2.5-pro": (2.50, 10.00),
    # DeepInfra (Llama/DeepSeek)
    "llama-3.2-3b-instruct": (0.06, 0.06),
    "llama-3.3-70b-instruct-turbo": (0.10, 0.32),
    "llama-3.1-70b-instruct": (0.10, 0.32),
    "hermes-3-llama-3.1-405b": (1.00, 1.00),
    "deepseek-v3.2": (0.26, 0.38),
    "deepseek-v3.1-terminus": (0.21, 0.79),
    # MiniMax (via DeepInfra)
    "minimax-m2.5": (0.27, 0.95),
    "minimax-m2.1": (0.27, 0.95),
    # Anthropic
    "claude-3-haiku-20240307": (0.25, 1.25),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-opus-4-5": (5.00, 25.00),
    "claude-opus-4-6": (5.00, 25.00),
    "claude-3-opus-20240229": (15.00, 75.00),
}

# =============================================================================
# Model Classification System
# =============================================================================

# Provider base colors (will be adjusted by scale for intensity)
PROVIDER_COLORS = {
    "OpenAI": "#10a37f",      # Green
    "Google": "#4285f4",      # Blue
    "Anthropic": "#d4a574",   # Tan/Brown
    "Meta": "#0668E1",        # Meta Blue
    "DeepSeek": "#5c6bc0",    # Purple
    "MiniMax": "#e91e63",     # Pink
    "Other": "#666666",       # Gray
}

# Scale tiers
SCALE_FULL = "full"       # Pro/Opus/Large models
SCALE_STANDARD = "standard"  # Mini/Flash/Sonnet
SCALE_LITE = "lite"       # Nano/Lite/Haiku/Small

# Model type
TYPE_STANDARD = "standard"
TYPE_REASONING = "reasoning"  # Reasoning-focused models (GPT-4o variants)

# Comprehensive model classification
MODEL_INFO = {
    # OpenAI GPT-5 family
    "gpt-5": {"provider": "OpenAI", "scale": SCALE_FULL, "type": TYPE_STANDARD, "family": "GPT-5"},
    "gpt-5-mini": {"provider": "OpenAI", "scale": SCALE_STANDARD, "type": TYPE_STANDARD, "family": "GPT-5"},
    "gpt-5-nano": {"provider": "OpenAI", "scale": SCALE_LITE, "type": TYPE_STANDARD, "family": "GPT-5"},
    # OpenAI GPT-4.1 family
    "gpt-4.1": {"provider": "OpenAI", "scale": SCALE_FULL, "type": TYPE_STANDARD, "family": "GPT-4.1"},
    "gpt-4.1-mini": {"provider": "OpenAI", "scale": SCALE_STANDARD, "type": TYPE_STANDARD, "family": "GPT-4.1"},
    "gpt-4.1-nano": {"provider": "OpenAI", "scale": SCALE_LITE, "type": TYPE_STANDARD, "family": "GPT-4.1"},
    # OpenAI GPT-4o family (reasoning-focused)
    "gpt-4o": {"provider": "OpenAI", "scale": SCALE_FULL, "type": TYPE_REASONING, "family": "GPT-4o"},
    "gpt-4o-mini": {"provider": "OpenAI", "scale": SCALE_STANDARD, "type": TYPE_REASONING, "family": "GPT-4o"},
    # Google Gemini
    "gemini-2.5-pro": {"provider": "Google", "scale": SCALE_FULL, "type": TYPE_STANDARD, "family": "Gemini-2.5"},
    "gemini-2.5-flash": {"provider": "Google", "scale": SCALE_STANDARD, "type": TYPE_STANDARD, "family": "Gemini-2.5"},
    "gemini-2.5-flash-lite": {"provider": "Google", "scale": SCALE_LITE, "type": TYPE_STANDARD, "family": "Gemini-2.5"},
    # Anthropic Claude 4.5
    "claude-opus-4-5": {"provider": "Anthropic", "scale": SCALE_FULL, "type": TYPE_STANDARD, "family": "Claude-4.5"},
    "claude-opus-4-6": {"provider": "Anthropic", "scale": SCALE_FULL, "type": TYPE_STANDARD, "family": "Claude-4.6"},
    "claude-sonnet-4-5": {"provider": "Anthropic", "scale": SCALE_STANDARD, "type": TYPE_STANDARD, "family": "Claude-4.5"},
    "claude-haiku-4-5": {"provider": "Anthropic", "scale": SCALE_LITE, "type": TYPE_STANDARD, "family": "Claude-4.5"},
    # Anthropic Claude 3
    "claude-3-opus-20240229": {"provider": "Anthropic", "scale": SCALE_FULL, "type": TYPE_STANDARD, "family": "Claude-3"},
    "claude-3-haiku-20240307": {"provider": "Anthropic", "scale": SCALE_LITE, "type": TYPE_STANDARD, "family": "Claude-3"},
    # Meta/DeepInfra Llama
    "llama-3.3-70b-instruct-turbo": {"provider": "Meta", "scale": SCALE_FULL, "type": TYPE_STANDARD, "family": "Llama-3.3"},
    "llama-3.1-70b-instruct": {"provider": "Meta", "scale": SCALE_FULL, "type": TYPE_STANDARD, "family": "Llama-3.1"},
    "llama-3.2-3b-instruct": {"provider": "Meta", "scale": SCALE_LITE, "type": TYPE_STANDARD, "family": "Llama-3.2"},
    "hermes-3-llama-3.1-405b": {"provider": "Meta", "scale": SCALE_FULL, "type": TYPE_STANDARD, "family": "Hermes-3"},
    # DeepSeek
    "deepseek-v3.2": {"provider": "DeepSeek", "scale": SCALE_FULL, "type": TYPE_STANDARD, "family": "DeepSeek-V3"},
    "deepseek-v3.1-terminus": {"provider": "DeepSeek", "scale": SCALE_STANDARD, "type": TYPE_STANDARD, "family": "DeepSeek-V3"},
    # MiniMax (via DeepInfra)
    "minimax-m2.5": {"provider": "MiniMax", "scale": SCALE_FULL, "type": TYPE_STANDARD, "family": "MiniMax-M2"},
    "minimax-m2.1": {"provider": "MiniMax", "scale": SCALE_FULL, "type": TYPE_STANDARD, "family": "MiniMax-M2"},
}

# Scale intensity multipliers (for color brightness)
SCALE_INTENSITY = {
    SCALE_FULL: 1.0,      # Full brightness
    SCALE_STANDARD: 0.7,  # Medium brightness
    SCALE_LITE: 0.5,      # Lower brightness
}

# Marker shapes for scatter plots
SCALE_MARKERS = {
    SCALE_FULL: "o",      # Circle
    SCALE_STANDARD: "s",  # Square
    SCALE_LITE: "^",      # Triangle
}


def get_model_info(model_name):
    """Get full model info, with fallback for unknown models."""
    if model_name in MODEL_INFO:
        return MODEL_INFO[model_name]
    
    # Fallback: try to infer from name
    model_lower = model_name.lower()
    
    # Infer provider
    provider = "Other"
    if model_lower.startswith("gpt"):
        provider = "OpenAI"
    elif model_lower.startswith("gemini"):
        provider = "Google"
    elif model_lower.startswith("claude"):
        provider = "Anthropic"
    elif model_lower.startswith("llama") or model_lower.startswith("hermes"):
        provider = "Meta"
    elif model_lower.startswith("deepseek"):
        provider = "DeepSeek"
    
    # Infer scale
    scale = SCALE_FULL
    if "nano" in model_lower or "lite" in model_lower or "haiku" in model_lower or "3b" in model_lower:
        scale = SCALE_LITE
    elif "mini" in model_lower or "flash" in model_lower or "sonnet" in model_lower:
        scale = SCALE_STANDARD
    
    # Infer type
    model_type = TYPE_REASONING if "4o" in model_lower else TYPE_STANDARD
    
    return {"provider": provider, "scale": scale, "type": model_type, "family": "Unknown"}


def adjust_color_intensity(hex_color, intensity):
    """Adjust color intensity (0.0 = darker, 1.0 = original)."""
    # Convert hex to RGB
    hex_color = hex_color.lstrip('#')
    r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    
    # Adjust intensity (blend toward a lighter version for lower intensity = more transparent look)
    # Actually, for "lite" models we want lighter colors
    # intensity 1.0 = original, intensity 0.5 = lighter (more white mixed in)
    white = 255
    r = int(r + (white - r) * (1 - intensity))
    g = int(g + (white - g) * (1 - intensity))
    b = int(b + (white - b) * (1 - intensity))
    
    return f'#{r:02x}{g:02x}{b:02x}'


def get_provider_color(model_name, adjust_for_scale=True):
    """Get color based on model provider, optionally adjusted for scale."""
    info = get_model_info(model_name)
    provider = info["provider"]
    base_color = PROVIDER_COLORS.get(provider, PROVIDER_COLORS["Other"])
    
    if adjust_for_scale:
        intensity = SCALE_INTENSITY.get(info["scale"], 1.0)
        return adjust_color_intensity(base_color, intensity)
    
    return base_color


def get_provider_name(model_name):
    """Get provider name based on model."""
    return get_model_info(model_name)["provider"]


def get_model_scale(model_name):
    """Get model scale tier."""
    return get_model_info(model_name)["scale"]


def get_model_marker(model_name):
    """Get marker shape based on model scale."""
    scale = get_model_scale(model_name)
    return SCALE_MARKERS.get(scale, "o")


def is_reasoning_model(model_name):
    """Check if model is reasoning-focused."""
    return get_model_info(model_name)["type"] == TYPE_REASONING


# =============================================================================
# Amendment Type Grouping
# =============================================================================

# Group amendment types into high-level categories
AMENDMENT_TYPE_GROUPS = {
    "Addition": ["add_new", "add_existing_same_size", "add_existing_different_size"],
    "Deletion": ["delete"],
    "Substitution": ["substitute"],
    "Modification": ["modify_size", "modify_ingredients"],
    "Vanilla": ["vanilla"],
}

# Reverse mapping: detailed type -> group
AMENDMENT_TYPE_TO_GROUP = {}
for group, types in AMENDMENT_TYPE_GROUPS.items():
    for t in types:
        AMENDMENT_TYPE_TO_GROUP[t] = group

# Colors for amendment type groups
AMENDMENT_GROUP_COLORS = {
    "Addition": "#2ecc71",      # Green
    "Deletion": "#e74c3c",      # Red
    "Substitution": "#9b59b6",  # Purple
    "Modification": "#f39c12",  # Orange
    "Vanilla": "#3498db",       # Blue
}


def get_amendment_group(amendment_type):
    """Get the high-level group for an amendment type."""
    return AMENDMENT_TYPE_TO_GROUP.get(amendment_type, "Other")


def aggregate_by_amendment_group(by_type_data):
    """Aggregate detailed amendment type stats into groups.
    
    Args:
        by_type_data: Dict mapping amendment_type -> {count, correct, accuracy, incorrect_ids}
        
    Returns:
        Dict mapping group -> {count, correct, accuracy, incorrect_ids, subtypes: {...}}
    """
    grouped = {}
    
    for group, types in AMENDMENT_TYPE_GROUPS.items():
        group_count = 0
        group_correct = 0
        group_incorrect_ids = []
        subtypes = {}
        
        for atype in types:
            if atype in by_type_data:
                stats = by_type_data[atype]
                group_count += stats.get("count", 0)
                group_correct += stats.get("correct", 0)
                group_incorrect_ids.extend(stats.get("incorrect_ids", []))
                subtypes[atype] = stats
        
        if group_count > 0:
            grouped[group] = {
                "count": group_count,
                "correct": group_correct,
                "accuracy": group_correct / group_count,
                "incorrect_ids": group_incorrect_ids,
                "subtypes": subtypes,
            }
    
    return grouped


def estimate_cost(model_name, usage, num_samples=774):
    """Estimate cost based on token usage.
    
    If token data is missing (e.g., Google API), use average estimates:
    - ~2100 prompt tokens per sample
    - ~140 completion tokens per sample
    """
    if model_name not in MODEL_COSTS:
        return None
    
    input_cost, output_cost = MODEL_COSTS[model_name]
    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)
    
    # If no token data, estimate based on typical usage
    if prompt_tokens == 0 and completion_tokens == 0:
        # Average from OpenAI models: ~2100 input, ~140 output per sample
        prompt_tokens = num_samples * 2100
        completion_tokens = num_samples * 140
    
    # Cost per 1M tokens -> cost for actual tokens
    cost = (prompt_tokens * input_cost / 1_000_000) + (completion_tokens * output_cost / 1_000_000)
    return cost


def load_results(results_dir, instruction="menu", run_idx=None):
    """Load all JSON result files from directory.
    
    Args:
        results_dir: Directory containing eval result JSON files
        instruction: Instruction name to match (default: menu)
        run_idx: If None, loads *_{instruction}.json (legacy, no suffix).
                 If N (including 0), loads *_{instruction}__run_{N}.json (k5 convention).
    """
    results = {}
    results_path = Path(results_dir)
    
    if run_idx is not None:
        # k5 convention: run 0 = __run_0, run 1 = __run_1, etc.
        pattern = f"*_{instruction}__run_{run_idx}.json"
        suffix_to_strip = f"_{instruction}__run_{run_idx}"
    else:
        # Legacy: no suffix
        pattern = f"*_{instruction}.json"
        suffix_to_strip = f"_{instruction}"
    
    for json_file in results_path.glob(pattern):
        model_name = json_file.stem.replace(suffix_to_strip, "")
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
                results[model_name] = data
        except Exception as e:
            print(f"Warning: Could not load {json_file}: {e}")
    
    return results


def load_dataset(dataset_path, ignore_ids: Optional[Set[str]] = None):
    """Load JSONL dataset for stats.
    
    Args:
        dataset_path: Path to dataset JSONL file
        ignore_ids: Optional set of sample IDs to skip
    """
    if ignore_ids is None:
        ignore_ids = set()
    samples = []
    ignored = 0
    try:
        with open(dataset_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    sample = json.loads(line)
                    sample_id = sample.get('sample_id', sample.get('id'))
                    if sample_id in ignore_ids:
                        ignored += 1
                        continue
                    samples.append(sample)
        if ignored > 0:
            print(f"  Ignored {ignored} samples from ignore list")
    except Exception as e:
        print(f"Warning: Could not load dataset: {e}")
    return samples


def analyze_dataset(samples):
    """Analyze dataset distribution."""
    if not samples:
        return None
    
    # By amendment type
    type_counts = defaultdict(int)
    for sample in samples:
        atype = sample.get('metadata', {}).get('amendment_type', 'unknown')
        type_counts[atype] += 1
    
    # Dimension value distribution
    CORE_DIMENSIONS = [
        'amendment_offer', 'amendment_type', 'target_item',
        'target_field', 'target_field_value', 'new_item', 'new_item_size',
    ]
    dim_counts = {dim: defaultdict(int) for dim in CORE_DIMENSIONS}
    
    for sample in samples:
        dims = sample.get('dimensions', {})
        for dim in CORE_DIMENSIONS:
            value = dims.get(dim, 'N/A')
            dim_counts[dim][value] += 1
    
    # Difficulty distribution
    comp_counts = defaultdict(int)
    implicit_counts = defaultdict(int)
    max_impl_counts = defaultdict(int)
    
    for sample in samples:
        diff = sample.get('difficulty', {})
        comp_counts[diff.get('component_count', diff.get('breadth', 0))] += 1
        implicit_counts[diff.get('implicit_component_count', 0)] += 1
        max_impl_counts[diff.get('max_implicitness', diff.get('depth', 0))] += 1
    
    return {
        'total': len(samples),
        'by_type': dict(type_counts),
        'dimensions': {dim: dict(counts) for dim, counts in dim_counts.items()},
        'component_count': dict(comp_counts),
        'implicit_component_count': dict(implicit_counts),
        'max_implicitness': dict(max_impl_counts),
    }


def plot_dataset_overview(ax, stats):
    """Plot dataset overview - samples by amendment type."""
    if not stats:
        ax.text(0.5, 0.5, 'No dataset stats available', ha='center', va='center', transform=ax.transAxes)
        return
    
    by_type = stats['by_type']
    types = sorted(by_type.keys())
    counts = [by_type[t] for t in types]
    total = stats['total']
    
    # Define colors for amendment types
    type_colors = {
        'vanilla': '#3498db',
        'add_new': '#2ecc71',
        'add_existing_same_size': '#27ae60',
        'add_existing_different_size': '#1abc9c',
        'delete': '#e74c3c',
        'substitute': '#9b59b6',
        'modify_size': '#f39c12',
        'modify_ingredients': '#e67e22',
    }
    colors = [type_colors.get(t, '#95a5a6') for t in types]
    
    y_pos = np.arange(len(types))
    bars = ax.barh(y_pos, counts, color=colors, edgecolor='white', linewidth=0.5)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels([t.replace('_', ' ').title() for t in types], fontsize=9)
    ax.set_xlabel('Number of Samples', fontsize=10)
    ax.set_title(f'Dataset Overview: {total} Total Samples by Amendment Type', fontsize=12, fontweight='bold')
    ax.invert_yaxis()
    
    # Add count labels
    for bar, count in zip(bars, counts):
        pct = count / total * 100
        ax.text(bar.get_width() + 2, bar.get_y() + bar.get_height()/2, 
                f'{count} ({pct:.1f}%)', va='center', fontsize=8)
    
    ax.grid(axis='x', alpha=0.3)


def plot_dataset_dimensions(fig, stats):
    """Plot dimension value distributions as a grid."""
    if not stats:
        return
    
    dimensions = [
        'amendment_offer', 'amendment_type', 'target_item',
        'target_field', 'target_field_value', 'new_item', 'new_item_size',
    ]
    dim_labels = [
        'Amendment Offer', 'Amendment Type', 'Target Item',
        'Target Field', 'Target Field Value', 'New Item', 'New Item Size',
    ]
    total = stats['total']
    
    def is_inference(dim, value):
        if dim == 'amendment_offer':
            return value in ('requires_inference', 'not_mentioned')
        elif dim == 'amendment_type':
            return value == 'implicit'
        else:
            return value.startswith('implicit')
    
    nrows, ncols = 3, 3
    axes = fig.subplots(nrows, ncols)
    
    for idx, (dim, label) in enumerate(zip(dimensions, dim_labels)):
        ax = axes[idx // ncols, idx % ncols]
        
        counts = stats['dimensions'].get(dim, {})
        if not counts:
            ax.text(0.5, 0.5, f'No data for {dim}', ha='center', va='center', transform=ax.transAxes)
            continue
        
        values = sorted(counts.keys())
        cnts = [counts[v] for v in values]
        
        # Color based on whether it requires inference
        colors = ['#e74c3c' if is_inference(dim, v) else '#3498db' for v in values]
        
        y_pos = np.arange(len(values))
        bars = ax.barh(y_pos, cnts, color=colors, edgecolor='white', linewidth=0.5)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels([v.replace('__', ': ').replace('_', ' ') for v in values], fontsize=7)
        ax.set_xlabel('Count', fontsize=9)
        ax.set_title(label, fontsize=10, fontweight='bold')
        ax.invert_yaxis()
        
        # Add count/pct labels
        for bar, cnt in zip(bars, cnts):
            pct = cnt / total * 100
            ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, 
                    f'{cnt} ({pct:.0f}%)', va='center', fontsize=6)
        
        ax.grid(axis='x', alpha=0.3)
    
    # Hide unused subplot cells
    for idx in range(len(dimensions), nrows * ncols):
        axes[idx // ncols, idx % ncols].set_visible(False)
    
    inference_patch = mpatches.Patch(color='#e74c3c', label='Requires Inference')
    explicit_patch = mpatches.Patch(color='#3498db', label='Explicit/N/A')
    fig.legend(handles=[inference_patch, explicit_patch], loc='lower center', ncol=2, fontsize=9)


def plot_dataset_difficulty(ax, stats):
    """Plot difficulty distribution."""
    if not stats:
        ax.text(0.5, 0.5, 'No dataset stats available', ha='center', va='center', transform=ax.transAxes)
        return
    
    comp = stats.get('component_count', stats.get('breadth', {}))
    implicit = stats.get('implicit_component_count', {})
    max_impl = stats.get('max_implicitness', stats.get('depth', {}))
    total = stats['total']
    
    width = 0.25
    
    comp_levels = sorted(comp.keys())
    comp_counts = [comp[l] for l in comp_levels]
    
    implicit_levels = sorted(implicit.keys())
    implicit_counts = [implicit[l] for l in implicit_levels]
    
    max_impl_levels = sorted(max_impl.keys())
    max_impl_counts = [max_impl[l] for l in max_impl_levels]
    
    ax.bar(comp_levels, comp_counts, width, label='Component Count', color='#3498db', alpha=0.85)
    ax.bar([l + width for l in implicit_levels], implicit_counts, width, label='Implicit Count', color='#f39c12', alpha=0.85)
    ax.bar([l + 2 * width for l in max_impl_levels], max_impl_counts, width, label='Max Implicitness', color='#e74c3c', alpha=0.85)
    
    ax.set_xlabel('Difficulty Level', fontsize=10)
    ax.set_ylabel('Number of Samples', fontsize=10)
    ax.set_title('Dataset Difficulty Distribution', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    
    for i, (level, count) in enumerate(zip(comp_levels, comp_counts)):
        pct = count / total * 100
        ax.text(level, count + 5, f'{pct:.0f}%', ha='center', fontsize=8)


def create_leaderboard(results):
    """Create leaderboard data sorted by accuracy."""
    leaderboard = []
    
    for model, data in results.items():
        agg = data.get("aggregate", {})
        usage = data.get("usage", {})
        num_samples = agg.get("total_samples", 774)
        total_attempted = agg.get("total_attempted", num_samples)
        error_count = agg.get("error_count", 0)
        
        # Get token count, estimate if missing
        total_tokens = usage.get("total_tokens", 0)
        if total_tokens == 0:
            # Estimate: ~2240 tokens per sample average
            total_tokens = num_samples * 2240
        
        # Model classification info
        model_info = get_model_info(model)
        
        entry = {
            "model": model,
            "provider": model_info["provider"],
            "scale": model_info["scale"],
            "model_type": model_info["type"],
            "family": model_info["family"],
            "accuracy": agg.get("accuracy", 0),
            "correct": agg.get("correct_count", 0),
            "incorrect": agg.get("incorrect_count", 0),
            "total": num_samples,  # Successfully evaluated (excludes errors)
            "total_attempted": total_attempted,
            "errors": error_count,
            "error_rate": agg.get("error_rate", error_count / total_attempted if total_attempted > 0 else 0),
            "error_categories": agg.get("error_categories", {}),  # Breakdown by error type
            "cost": estimate_cost(model, usage, num_samples),
            "tokens": total_tokens,
            "color": get_provider_color(model, adjust_for_scale=True),
            "base_color": get_provider_color(model, adjust_for_scale=False),
            "marker": get_model_marker(model),
        }
        leaderboard.append(entry)
    
    return sorted(leaderboard, key=lambda x: x["accuracy"], reverse=True)


def create_leaderboard_k5(model_results: Dict[str, Dict[int, Dict[str, bool]]],
                          run0_data: Dict[str, Dict],
                          min_runs: Optional[int] = None,
                          exclude_models: Optional[Set[str]] = None) -> List[Dict]:
    """Create leaderboard from multi-run (k5) data.
    
    Args:
        model_results: From compare_from_eval_results: model -> run_idx -> sample_id -> correct
        run0_data: Full JSON data per model for run 0 (for usage/cost, correct/incorrect counts)
        min_runs: Minimum runs required (default 5 when k5)
        exclude_models: Models to exclude
    """
    if compute_pass_at_k is None:
        return []
    
    leaderboard = []
    for model_name, runs_data in model_results.items():
        if exclude_models and model_name in exclude_models:
            continue
        stats = compute_pass_at_k(runs_data)
        if not stats:
            continue
        if min_runs is not None and stats["k"] < min_runs:
            continue
        
        # Usage/cost from run 0
        r0 = run0_data.get(model_name, {})
        usage = r0.get("usage", {})
        agg = r0.get("aggregate", {})
        num_samples = stats.get("total_samples", agg.get("total_samples", 774))
        
        total_tokens = usage.get("total_tokens", 0)
        if total_tokens == 0:
            total_tokens = num_samples * 2240
        
        model_info = get_model_info(model_name)
        k = stats["k"]
        avg_acc = stats.get("avg_accuracy", 0)
        std_acc = stats.get("std_accuracy", 0)
        
        # Correct/incorrect from run 0 for display (or use pass^k * total for "all correct")
        correct_r0 = agg.get("correct_count", 0)
        total_r0 = agg.get("total_samples", num_samples)
        incorrect_r0 = agg.get("incorrect_count", 0)
        error_count = agg.get("error_count", 0)
        
        entry = {
            "model": model_name,
            "provider": model_info["provider"],
            "scale": model_info["scale"],
            "model_type": model_info["type"],
            "family": model_info["family"],
            "accuracy": avg_acc,
            "std_accuracy": std_acc,
            "pass_at_k": stats.get("pass_at_k", 0),
            "pass_pow_k": stats.get("pass_pow_k", 0),
            "k": k,
            "correct": correct_r0,
            "incorrect": incorrect_r0,
            "total": total_r0,
            "total_attempted": agg.get("total_attempted", total_r0),
            "errors": error_count,
            "error_rate": error_count / total_r0 if total_r0 > 0 else 0,
            "error_categories": agg.get("error_categories", {}),
            "cost": estimate_cost(model_name, usage, num_samples),
            "tokens": total_tokens,
            "color": get_provider_color(model_name, adjust_for_scale=True),
            "base_color": get_provider_color(model_name, adjust_for_scale=False),
            "marker": get_model_marker(model_name),
            "per_run_accuracy": stats.get("per_run_accuracy", {}),
            "run_indices": stats.get("run_indices", []),
        }
        leaderboard.append(entry)
    
    return sorted(leaderboard, key=lambda x: x["accuracy"], reverse=True)


def plot_leaderboard(ax, leaderboard, k5_mode=False):
    """Plot the leaderboard as a horizontal bar chart with scale-based coloring.
    
    When k5_mode=True, adds error bars for ±std and uses avg accuracy.
    """
    models = [e["model"] for e in leaderboard]
    accuracies = [e["accuracy"] * 100 for e in leaderboard]
    colors = [e["color"] for e in leaderboard]
    error_rates = [e["error_rate"] * 100 for e in leaderboard]
    
    y_pos = np.arange(len(models))
    xerr = None
    if k5_mode:
        stds = [e.get("std_accuracy", 0) * 100 for e in leaderboard]
        if any(s > 0 for s in stds):
            xerr = stds
    bars = ax.barh(y_pos, accuracies, color=colors, edgecolor='white', linewidth=0.5, xerr=xerr, capsize=2)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(models, fontsize=9)
    ax.set_xlabel('Accuracy (%)', fontsize=10)
    title = 'Model Leaderboard - Avg Accuracy ± std (k=5 runs)' if k5_mode else 'Model Leaderboard - Overall Accuracy (errors excluded from accuracy)'
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    
    # Add accuracy and error rate labels
    for i, (bar, acc, err_rate) in enumerate(zip(bars, accuracies, error_rates)):
        label = f'{acc:.1f}%'
        if k5_mode and leaderboard[i].get("pass_at_k") is not None:
            label += f' (p@k:{leaderboard[i]["pass_at_k"]*100:.0f}%)'
        if err_rate > 0:
            label += f' (err: {err_rate:.1f}%)'
        x_offset = (xerr[i] if xerr and i < len(xerr) else 1) + 1
        ax.text(acc + x_offset, bar.get_y() + bar.get_height()/2, 
                label, va='center', fontsize=7)
    
    # Create legend showing provider + scale
    # Group by provider, show scale intensity
    handles = []
    
    # Provider colors (base)
    seen_providers = set()
    for entry in leaderboard:
        provider = entry["provider"]
        if provider not in seen_providers:
            handles.append(mpatches.Patch(color=entry["base_color"], label=provider))
            seen_providers.add(provider)
    
    # Add scale legend items
    handles.append(mpatches.Patch(color='none', label=''))  # Spacer
    handles.append(mpatches.Patch(color='#333333', label='Full (dark)'))
    handles.append(mpatches.Patch(color='#777777', label='Standard (medium)'))
    handles.append(mpatches.Patch(color='#bbbbbb', label='Lite (light)'))
    
    ax.legend(handles=handles, loc='lower right', fontsize=7, ncol=2)
    
    ax.grid(axis='x', alpha=0.3)


def plot_multi_run_table(ax, leaderboard):
    """Plot multi-run metrics table (k5): Model | k | Avg ± std | pass@k | pass^k | Samples."""
    if not leaderboard or 'k' not in leaderboard[0]:
        ax.text(0.5, 0.5, 'No k5 data', ha='center', va='center', transform=ax.transAxes)
        return
    rows = []
    for e in leaderboard:
        avg = e['accuracy'] * 100
        std = e.get('std_accuracy', 0) * 100
        avg_str = f"{avg:.1f} ± {std:.1f}" if std > 0 else f"{avg:.1f}"
        rows.append([
            e['model'], e['k'], avg_str,
            f"{e.get('pass_at_k', 0)*100:.1f}%", f"{e.get('pass_pow_k', 0)*100:.1f}%",
            e.get('total', 0)
        ])
    cols = ['Model', 'k', 'Avg ± std', 'pass@k', 'pass^k', 'Samples']
    ax.axis('off')
    table = ax.table(cellText=rows, colLabels=cols, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 2)
    ax.set_title('Multi-Run Metrics (k=5)', fontsize=12, fontweight='bold')


def plot_run_breakdown_table(ax, leaderboard):
    """Plot run breakdown: runs 1-5 (1-indexed) with per-run accuracy and avg ± std."""
    if not leaderboard or 'per_run_accuracy' not in leaderboard[0]:
        ax.text(0.5, 0.5, 'No run breakdown data', ha='center', va='center', transform=ax.transAxes)
        return
    # Build rows: Model | Run1 | Run2 | Run3 | Run4 | Run5 | Avg ± std
    run_indices = sorted(set().union(*(e.get('run_indices', []) for e in leaderboard)))
    if not run_indices:
        return
    cols = ['Model'] + [f'Run {i+1}' for i in run_indices] + ['Avg ± std']
    rows = []
    for e in leaderboard:
        per_run = e.get('per_run_accuracy', {})
        row = [e['model']]
        for ri in run_indices:
            acc = per_run.get(ri, 0) * 100
            row.append(f"{acc:.1f}%" if acc > 0 else "-")
        avg = e['accuracy'] * 100
        std = e.get('std_accuracy', 0) * 100
        row.append(f"{avg:.1f} ± {std:.1f}" if std > 0 else f"{avg:.1f}")
        rows.append(row)
    ax.axis('off')
    table = ax.table(cellText=rows, colLabels=cols, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.1, 1.8)
    ax.set_title('Run Breakdown (1-indexed)', fontsize=12, fontweight='bold')


def plot_amendment_type_heatmap(ax, results, grouped=False):
    """Plot heatmap of accuracy by amendment type.
    
    Args:
        ax: Matplotlib axis
        results: Model results dict
        grouped: If True, show grouped amendment types (Addition, Deletion, etc.)
    """
    # Sort models by overall accuracy
    models = sorted(results.keys(), 
                   key=lambda m: results[m].get("aggregate", {}).get("accuracy", 0),
                   reverse=True)
    
    if grouped:
        # Use grouped amendment types
        groups = list(AMENDMENT_TYPE_GROUPS.keys())
        
        # Build matrix
        matrix = []
        for model in models:
            row = []
            by_type = results[model].get("by_amendment_type", {})
            grouped_stats = aggregate_by_amendment_group(by_type)
            for group in groups:
                acc = grouped_stats.get(group, {}).get("accuracy", 0)
                row.append(acc * 100)
            matrix.append(row)
        
        matrix = np.array(matrix)
        labels = groups
        title = 'Accuracy by Amendment Type Group (%)'
    else:
        # Use detailed amendment types
        amendment_types = set()
        for data in results.values():
            amendment_types.update(data.get("by_amendment_type", {}).keys())
        amendment_types = sorted(amendment_types)
        
        # Build matrix
        matrix = []
        for model in models:
            row = []
            by_type = results[model].get("by_amendment_type", {})
            for atype in amendment_types:
                acc = by_type.get(atype, {}).get("accuracy", 0)
                row.append(acc * 100)
            matrix.append(row)
        
        matrix = np.array(matrix)
        labels = amendment_types
        title = 'Accuracy by Amendment Type - Detailed (%)'
    
    im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=50, vmax=100)
    
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(models)))
    ax.set_xticklabels([l.replace('_', '\n') for l in labels], fontsize=7 if not grouped else 9, rotation=45, ha='right')
    ax.set_yticklabels(models, fontsize=8)
    
    # Add text annotations
    for i in range(len(models)):
        for j in range(len(labels)):
            val = matrix[i, j]
            color = 'white' if val < 70 else 'black'
            ax.text(j, i, f'{val:.0f}', ha='center', va='center', fontsize=6 if not grouped else 8, color=color)
    
    ax.set_title(title, fontsize=12, fontweight='bold')
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Accuracy %', fontsize=8)


def plot_single_dimension(ax, results, dimension, title):
    """Plot accuracy by a single dimension, showing all models."""
    # Get all unique dimension values
    dim_values = set()
    for data in results.values():
        by_dim = data.get("by_dimension", {})
        if dimension in by_dim:
            dim_values.update(by_dim[dimension].keys())
    
    values = sorted([v for v in dim_values if v != "N/A"])
    
    if not values:
        ax.text(0.5, 0.5, f'No data for {dimension}', ha='center', va='center', transform=ax.transAxes)
        return
    
    # Sort models by overall accuracy
    models = sorted(results.keys(), 
                   key=lambda m: results[m].get("aggregate", {}).get("accuracy", 0),
                   reverse=True)
    
    x = np.arange(len(values))
    width = 0.8 / len(models)
    
    # Track min accuracy for y-axis scaling
    all_accs = []
    
    for i, model in enumerate(models):
        by_dim = results[model].get("by_dimension", {}).get(dimension, {})
        accs = [by_dim.get(v, {}).get("accuracy", 0) * 100 for v in values]
        all_accs.extend([a for a in accs if a > 0])
        offset = (i - len(models)/2 + 0.5) * width
        ax.bar(x + offset, accs, width, label=model, color=get_provider_color(model), alpha=0.85)
    
    ax.set_xlabel(dimension.replace('_', ' ').title(), fontsize=10)
    ax.set_ylabel('Accuracy (%)', fontsize=10)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([v.replace('__', '\n').replace('implicit\n', 'implicit:\n') for v in values], 
                       fontsize=8, rotation=45, ha='right')
    
    # Set y-axis limits based on data
    if all_accs:
        min_acc = min(all_accs)
        y_min = max(0, min_acc - 10) if min_acc > 50 else 0
        ax.set_ylim(y_min, 105)
    else:
        ax.set_ylim(0, 105)
    
    # Add provider legend
    handles = []
    seen_providers = set()
    for model in models:
        provider = get_provider_name(model)
        if provider not in seen_providers:
            handles.append(mpatches.Patch(color=get_provider_color(model), label=provider))
            seen_providers.add(provider)
    ax.legend(handles=handles, fontsize=8, loc='lower left')
    ax.grid(axis='y', alpha=0.3)


def plot_dimension_comparison(ax, results):
    """Plot accuracy by dimension values (legacy, for target_item)."""
    plot_single_dimension(ax, results, "target_item", "Accuracy by Target Item Dimension")


DIFFICULTY_METRIC_LABELS = {
    'component_count': 'Component Count (# reasoning steps)',
    'implicit_component_count': 'Implicit Component Count (# requiring inference)',
    'max_implicitness': 'Max Implicitness (highest inference level)',
    'breadth': 'Breadth (# inferences)',
    'depth': 'Depth (deepest inference level)',
}


def plot_difficulty_curves(ax, results, difficulty_type="component_count"):
    """Plot accuracy vs difficulty for a specific metric."""
    models = sorted(results.keys(), 
                   key=lambda m: results[m].get("aggregate", {}).get("accuracy", 0),
                   reverse=True)
    
    all_accs = []
    all_levels = set()
    
    for model in models:
        by_diff = results[model].get("by_difficulty", {}).get(difficulty_type, {})
        if not by_diff:
            continue
        
        levels = sorted([k for k in by_diff.keys() if isinstance(k, int) or (isinstance(k, str) and k.isdigit())], 
                       key=lambda x: int(x))
        
        if not levels:
            continue
        
        int_levels = [int(l) for l in levels]
        all_levels.update(int_levels)
        accs = [by_diff[l]["accuracy"] * 100 for l in levels]
        all_accs.extend(accs)
        
        ax.plot(int_levels, accs, marker='o', label=model, 
                color=get_provider_color(model), linewidth=2, markersize=6, alpha=0.85)
    
    type_label = DIFFICULTY_METRIC_LABELS.get(difficulty_type, difficulty_type)
    ax.set_xlabel(type_label, fontsize=10)
    ax.set_ylabel('Accuracy (%)', fontsize=10)
    ax.set_title(f'Accuracy vs {type_label}', fontsize=12, fontweight='bold')
    
    if all_levels:
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlim(min(all_levels) - 0.2, max(all_levels) + 0.2)
    
    handles = []
    seen_providers = set()
    for model in models:
        provider = get_provider_name(model)
        if provider not in seen_providers:
            handles.append(mpatches.Patch(color=get_provider_color(model), label=provider))
            seen_providers.add(provider)
    ax.legend(handles=handles, fontsize=9, loc='lower left')
    
    # Set y-axis limits based on data (avoid whitespace)
    if all_accs:
        min_acc = min(all_accs)
        y_min = max(0, min_acc - 10) if min_acc > 50 else 0
        ax.set_ylim(y_min, 102)
    else:
        ax.set_ylim(0, 102)
    
    ax.grid(alpha=0.3)


def plot_cost_performance(ax, leaderboard):
    """Plot cost vs performance scatter with provider color coding and scale markers."""
    # Filter entries with cost data
    entries = [e for e in leaderboard if e["cost"] is not None]
    
    if not entries:
        ax.text(0.5, 0.5, 'No cost data available', ha='center', va='center', transform=ax.transAxes)
        return
    
    # Plot each point with its marker shape based on scale
    for entry in entries:
        ax.scatter(entry["cost"], entry["accuracy"] * 100, 
                  c=entry["color"], s=150, alpha=0.85, 
                  edgecolors='black' if entry["model_type"] == TYPE_REASONING else 'white',
                  linewidth=2 if entry["model_type"] == TYPE_REASONING else 1,
                  marker=entry["marker"], zorder=3)
    
    # Add labels
    for entry in entries:
        ax.annotate(entry["model"], (entry["cost"], entry["accuracy"] * 100), fontsize=6, 
                   xytext=(5, 5), textcoords='offset points', alpha=0.9)
    
    ax.set_xlabel('Estimated Cost ($) for Dataset', fontsize=10)
    ax.set_ylabel('Accuracy (%)', fontsize=10)
    ax.set_title('Cost vs Performance (marker shape = scale, black border = reasoning model)', fontsize=11, fontweight='bold')
    ax.set_xscale('log')
    
    # Set y-axis limits based on data (avoid whitespace)
    accs = [e["accuracy"] * 100 for e in entries]
    min_acc = min(accs)
    y_min = max(0, min_acc - 10) if min_acc > 50 else 0
    ax.set_ylim(y_min, 102)
    
    # Create comprehensive legend
    handles = []
    
    # Provider colors
    seen_providers = set()
    for entry in entries:
        provider = entry["provider"]
        if provider not in seen_providers:
            handles.append(mpatches.Patch(color=entry["base_color"], label=provider))
            seen_providers.add(provider)
    
    # Scale markers
    handles.append(mpatches.Patch(color='none', label=''))  # Spacer
    handles.append(Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', 
                         markersize=8, label='Full'))
    handles.append(Line2D([0], [0], marker='s', color='w', markerfacecolor='gray', 
                         markersize=8, label='Standard'))
    handles.append(Line2D([0], [0], marker='^', color='w', markerfacecolor='gray', 
                         markersize=8, label='Lite'))
    
    ax.legend(handles=handles, fontsize=7, loc='lower right', ncol=2)
    
    ax.grid(alpha=0.3)


def plot_error_overlap(ax, results):
    """Plot which examples are most frequently incorrect across models.
    
    Shows a bar chart with:
    - X-axis: Example IDs (sorted by error frequency)
    - Y-axis: Number of models that got it wrong
    """
    # Count errors per sample
    error_counts = defaultdict(int)
    
    for model, data in results.items():
        incorrect = data.get("aggregate", {}).get("incorrect_ids", [])
        for sample_id in incorrect:
            error_counts[sample_id] += 1
    
    if not error_counts:
        ax.text(0.5, 0.5, 'No incorrect predictions found', ha='center', va='center', transform=ax.transAxes)
        return
    
    num_models = len(results)
    
    # Sort samples by error count (most errors first)
    sorted_samples = sorted(error_counts.items(), key=lambda x: x[1], reverse=True)
    
    # Limit to top 50 for readability (or fewer if less)
    top_n = min(50, len(sorted_samples))
    top_samples = sorted_samples[:top_n]
    
    sample_ids = [s[0] for s in top_samples]
    counts = [s[1] for s in top_samples]
    
    # Color based on severity (more models = more red)
    colors = [plt.cm.Reds(c / num_models) for c in counts]
    
    x_pos = np.arange(len(sample_ids))
    bars = ax.bar(x_pos, counts, color=colors, edgecolor='white', linewidth=0.5)
    
    ax.set_xlabel('Example ID (sorted by error frequency)', fontsize=10)
    ax.set_ylabel('Number of Models Incorrect', fontsize=10)
    ax.set_title(f'Most Frequently Incorrect Examples (top {top_n} of {len(error_counts)})', fontsize=12, fontweight='bold')
    
    # X-axis labels - show every nth label to avoid overlap
    if top_n <= 20:
        ax.set_xticks(x_pos)
        ax.set_xticklabels(sample_ids, rotation=90, fontsize=6, ha='center')
    else:
        # Show fewer labels
        step = max(1, top_n // 15)
        ax.set_xticks(x_pos[::step])
        ax.set_xticklabels([sample_ids[i] for i in range(0, len(sample_ids), step)], 
                          rotation=90, fontsize=6, ha='center')
    
    ax.set_ylim(0, num_models + 0.5)
    ax.axhline(y=num_models, color='red', linestyle='--', alpha=0.5, label=f'All {num_models} models')
    
    # Add annotation
    universal_fails = [s for s, c in error_counts.items() if c == num_models]
    high_fails = [s for s, c in error_counts.items() if c >= num_models * 0.5]
    
    annotation = f"Total incorrect samples: {len(error_counts)}\n"
    annotation += f"Failed by ALL models: {len(universal_fails)}\n"
    annotation += f"Failed by 50%+ models: {len(high_fails)}"
    
    ax.text(0.98, 0.98, annotation,
           transform=ax.transAxes, ha='right', va='top', fontsize=8,
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
    
    ax.grid(axis='y', alpha=0.3)


def plot_errors_vs_mistakes(ax, leaderboard):
    """Plot stacked bar chart showing API errors vs incorrect predictions per model."""
    # Sort by accuracy (same order as leaderboard)
    models = [e["model"] for e in leaderboard]
    errors = [e["errors"] for e in leaderboard]
    incorrect = [e["incorrect"] for e in leaderboard]
    correct = [e["correct"] for e in leaderboard]
    colors = [e["color"] for e in leaderboard]
    
    y_pos = np.arange(len(models))
    
    # Stack: Correct (green), Incorrect (orange), Errors (red)
    bars_correct = ax.barh(y_pos, correct, color='#2ecc71', label='Correct', edgecolor='white', linewidth=0.5)
    bars_incorrect = ax.barh(y_pos, incorrect, left=correct, color='#f39c12', label='Incorrect', edgecolor='white', linewidth=0.5)
    bars_errors = ax.barh(y_pos, errors, left=[c + i for c, i in zip(correct, incorrect)], 
                          color='#e74c3c', label='API Errors', edgecolor='white', linewidth=0.5)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(models, fontsize=9)
    ax.set_xlabel('Number of Samples', fontsize=10)
    ax.set_title('Breakdown: Correct vs Incorrect vs API Errors', fontsize=12, fontweight='bold')
    ax.invert_yaxis()
    
    # Add legend
    ax.legend(loc='lower right', fontsize=9)
    
    # Add percentage labels
    for i, (c, inc, err) in enumerate(zip(correct, incorrect, errors)):
        total = c + inc + err
        if total > 0:
            # Show accuracy and error rate
            acc_pct = c / (c + inc) * 100 if (c + inc) > 0 else 0
            err_pct = err / total * 100
            label = f'{acc_pct:.0f}% acc'
            if err > 0:
                label += f', {err_pct:.1f}% err'
            ax.text(total + 5, i, label, va='center', fontsize=7)
    
    ax.grid(axis='x', alpha=0.3)


def create_summary_table(leaderboard, k5_mode=False):
    """Create text summary table."""
    lines = []
    lines.append("=" * 140)
    lines.append("MODEL COMPARISON SUMMARY" + (" (k5 multi-run)" if k5_mode else ""))
    lines.append("=" * 140)
    lines.append("")
    if k5_mode:
        lines.append(f"{'Rank':<5} {'Model':<30} {'Provider':<10} {'Scale':<10} {'Avg±std':<14} {'pass@k':<8} {'pass^k':<8} {'Correct':<12} {'Errors':<20} {'Est. Cost':<10}")
    else:
        lines.append(f"{'Rank':<5} {'Model':<30} {'Provider':<10} {'Scale':<10} {'Accuracy':<10} {'Correct':<12} {'Errors':<20} {'Est. Cost':<10}")
    lines.append("-" * 140)
    
    for i, entry in enumerate(leaderboard, 1):
        cost_str = f"${entry['cost']:.2f}" if entry['cost'] else "N/A"
        
        # Build error string with main category if available
        if entry['errors'] > 0:
            error_cats = entry.get('error_categories', {})
            if error_cats:
                # Get the most common error category
                main_cat = max(error_cats.items(), key=lambda x: x[1])[0]
                # Shorten category name
                main_cat_short = main_cat[:15] + "..." if len(main_cat) > 15 else main_cat
                error_str = f"{entry['errors']} ({main_cat_short})"
            else:
                error_str = f"{entry['errors']} ({entry['error_rate']*100:.1f}%)"
        else:
            error_str = "0"
        
        scale_display = entry['scale'].title()
        if k5_mode and 'pass_at_k' in entry and 'pass_pow_k' in entry:
            avg_str = f"{entry['accuracy']*100:.1f}±{entry.get('std_accuracy', 0)*100:.1f}%" if entry.get('std_accuracy') else f"{entry['accuracy']*100:.1f}%"
            lines.append(f"{i:<5} {entry['model']:<30} {entry['provider']:<10} {scale_display:<10} "
                        f"{avg_str:<14} {entry['pass_at_k']*100:>5.0f}%   {entry['pass_pow_k']*100:>5.0f}%   "
                        f"{entry['correct']}/{entry['total']:<6} {error_str:<20} {cost_str:<10}")
        else:
            lines.append(f"{i:<5} {entry['model']:<30} {entry['provider']:<10} {scale_display:<10} "
                        f"{entry['accuracy']*100:>6.1f}%   {entry['correct']}/{entry['total']:<6} {error_str:<20} {cost_str:<10}")
    
    lines.append("=" * 140)
    
    # Add error category summary if any model has errors
    all_error_cats = defaultdict(int)
    for entry in leaderboard:
        for cat, count in entry.get('error_categories', {}).items():
            all_error_cats[cat] += count
    
    if all_error_cats:
        lines.append("")
        lines.append("API ERROR BREAKDOWN (across all models):")
        lines.append("-" * 50)
        for cat, count in sorted(all_error_cats.items(), key=lambda x: x[1], reverse=True):
            lines.append(f"  {cat}: {count}")
    
    return "\n".join(lines)


def generate_report(results_dir, output_path, dataset_path=None, instruction="menu", ignore_ids: Optional[Set[str]] = None,
                    run_idx=None, k5=False, min_runs=None, exclude_models: Optional[Set[str]] = None):
    """Generate the full comparison report."""
    k5_mode = k5 and compare_from_eval_results is not None and compute_pass_at_k is not None
    
    if k5_mode:
        print(f"Loading k5 results from {results_dir}...")
        exclude_set = exclude_models or set()
        model_results = compare_from_eval_results(results_dir, instruction, exclude_models=exclude_set)
        if not model_results:
            print("Error: No k5 results found!")
            return
        min_runs = min_runs if min_runs is not None else 5
        # Load run 0 full data for heatmaps and cost
        run0_data = load_results(results_dir, instruction=instruction, run_idx=0)
        leaderboard = create_leaderboard_k5(model_results, run0_data, min_runs=min_runs, exclude_models=exclude_set)
        # Results for heatmaps: use run 0, only for models in leaderboard
        leaderboard_models = {e['model'] for e in leaderboard}
        results = {m: run0_data[m] for m in leaderboard_models if m in run0_data}
        print(f"Found {len(leaderboard)} models with ≥{min_runs} runs")
    else:
        print(f"Loading results from {results_dir}...")
        if run_idx is not None:
            print(f"Run index: {run_idx}")
        results = load_results(results_dir, instruction=instruction, run_idx=run_idx)
        if not results:
            print("Error: No results found!")
            return
        print(f"Found {len(results)} model results")
        leaderboard = create_leaderboard(results)
    
    # Load and analyze dataset if provided
    dataset_stats = None
    if dataset_path:
        print(f"Loading dataset from {dataset_path}...")
        samples = load_dataset(dataset_path, ignore_ids=ignore_ids)
        if samples:
            dataset_stats = analyze_dataset(samples)
            print(f"Loaded {dataset_stats['total']} samples")
    
    # Print summary to console
    print(create_summary_table(leaderboard, k5_mode=k5_mode))
    
    # Create PDF report
    print(f"\nGenerating PDF report: {output_path}")
    
    with PdfPages(output_path) as pdf:
        # Pages 1-3: Dataset Stats (if available)
        if dataset_stats:
            # Page 1: Dataset Overview
            fig, ax = plt.subplots(figsize=(12, 8))
            plot_dataset_overview(ax, dataset_stats)
            plt.tight_layout()
            pdf.savefig(fig, dpi=150)
            plt.close()
            
            # Page 2: Dimension Distributions
            fig = plt.figure(figsize=(14, 10))
            fig.suptitle('Dataset Dimension Distributions', fontsize=14, fontweight='bold')
            plot_dataset_dimensions(fig, dataset_stats)
            plt.tight_layout(rect=[0, 0.03, 1, 0.95])
            pdf.savefig(fig, dpi=150)
            plt.close()
            
            # Page 3: Difficulty Distribution
            fig, ax = plt.subplots(figsize=(12, 8))
            plot_dataset_difficulty(ax, dataset_stats)
            plt.tight_layout()
            pdf.savefig(fig, dpi=150)
            plt.close()
        
        # Page 4: Leaderboard
        fig, ax = plt.subplots(figsize=(12, 10))
        plot_leaderboard(ax, leaderboard, k5_mode=k5_mode)
        plt.tight_layout()
        pdf.savefig(fig, dpi=150)
        plt.close()
        
        # Pages 4b-4c: k5 multi-run tables (when k5)
        if k5_mode:
            fig, ax = plt.subplots(figsize=(14, 10))
            plot_multi_run_table(ax, leaderboard)
            plt.tight_layout()
            pdf.savefig(fig, dpi=150)
            plt.close()
            fig, ax = plt.subplots(figsize=(14, 10))
            plot_run_breakdown_table(ax, leaderboard)
            plt.tight_layout()
            pdf.savefig(fig, dpi=150)
            plt.close()
        
        # Page 5: Amendment Type Heatmap (Grouped)
        fig, ax = plt.subplots(figsize=(12, 10))
        plot_amendment_type_heatmap(ax, results, grouped=True)
        plt.tight_layout()
        pdf.savefig(fig, dpi=150)
        plt.close()
        
        # Page 6: Amendment Type Heatmap (Detailed)
        fig, ax = plt.subplots(figsize=(14, 10))
        plot_amendment_type_heatmap(ax, results, grouped=False)
        plt.tight_layout()
        pdf.savefig(fig, dpi=150)
        plt.close()
        
        # Pages 7-13: Individual Dimension Plots
        dimension_configs = [
            ("amendment_offer", "Accuracy by Amendment Offer Dimension"),
            ("amendment_type", "Accuracy by Amendment Type Dimension"),
            ("target_item", "Accuracy by Target Item Dimension"),
            ("target_field", "Accuracy by Target Field Dimension"),
            ("target_field_value", "Accuracy by Target Field Value Dimension"),
            ("new_item", "Accuracy by New Item Dimension"),
            ("new_item_size", "Accuracy by New Item Size Dimension"),
        ]
        
        for dim, title in dimension_configs:
            fig, ax = plt.subplots(figsize=(14, 8))
            plot_single_dimension(ax, results, dim, title)
            plt.tight_layout()
            pdf.savefig(fig, dpi=150)
            plt.close()
        
        # Pages 11-13: Difficulty Curves (one per metric)
        for metric in ('component_count', 'implicit_component_count', 'max_implicitness'):
            fig, ax = plt.subplots(figsize=(12, 8))
            plot_difficulty_curves(ax, results, difficulty_type=metric)
            plt.tight_layout()
            pdf.savefig(fig, dpi=150)
            plt.close()
        
        # Page 13: Cost vs Performance
        fig, ax = plt.subplots(figsize=(12, 8))
        plot_cost_performance(ax, leaderboard)
        plt.tight_layout()
        pdf.savefig(fig, dpi=150)
        plt.close()
        
        # Page 14: Errors vs Mistakes Breakdown
        fig, ax = plt.subplots(figsize=(12, 10))
        plot_errors_vs_mistakes(ax, leaderboard)
        plt.tight_layout()
        pdf.savefig(fig, dpi=150)
        plt.close()
        
        # Page 15: Error Overlap (Incorrect predictions distribution)
        fig, ax = plt.subplots(figsize=(12, 8))
        plot_error_overlap(ax, results)
        plt.tight_layout()
        pdf.savefig(fig, dpi=150)
        plt.close()
    
    print(f"\n✅ Report saved to: {output_path}")
    
    # Also save summary as text
    summary_path = output_path.replace('.pdf', '_summary.txt')
    with open(summary_path, 'w') as f:
        f.write(create_summary_table(leaderboard))
    print(f"✅ Summary saved to: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description='Compare model evaluation results')
    parser.add_argument(
        '--results_dir', '-r',
        type=str,
        default='results/broad/eval_results/k5',
        help='Directory containing *_menu.json result files'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='results/model_comparison_report.pdf',
        help='Output PDF path'
    )
    parser.add_argument(
        '--dataset', '-d',
        type=str,
        default='datasets/dataset_simple_constrained_v3.jsonl',
        help='Path to dataset JSONL file for stats (optional)'
    )
    parser.add_argument(
        '--instruction',
        type=str,
        default='menu',
        help='Instruction name to match result files (default: menu, looks for *_menu.json)'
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
        help='Run index to load (default: None = legacy base files; use 0 for __run_0.json)'
    )
    parser.add_argument(
        '--k5',
        action='store_true',
        help='Load all runs 0-4 and include multi-run metrics (avg±std, pass@k, pass^k)'
    )
    parser.add_argument(
        '--min-runs',
        type=int,
        default=None,
        help='Only include models with at least this many runs (default: 5 when --k5)'
    )
    parser.add_argument(
        '--exclude-models',
        type=str,
        default=None,
        help='Comma-separated models to exclude (e.g. gemini-2.5-pro,llama-3.1-70b-instruct)'
    )
    
    args = parser.parse_args()
    
    # Load ignore IDs if specified
    ignore_ids = None
    if args.ignore_csv:
        ignore_ids = load_ignore_ids(args.ignore_csv)
        print(f"Ignoring {len(ignore_ids)} examples from {args.ignore_csv}")
    
    exclude_models = None
    if args.exclude_models:
        exclude_models = {m.strip() for m in args.exclude_models.split(",") if m.strip()}
    
    # Create output directory if needed
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Check if dataset exists
    dataset_path = args.dataset if Path(args.dataset).exists() else None
    
    generate_report(args.results_dir, str(output_path), dataset_path, instruction=args.instruction,
                    ignore_ids=ignore_ids, run_idx=args.run_idx, k5=args.k5,
                    min_runs=args.min_runs, exclude_models=exclude_models)


if __name__ == "__main__":
    main()


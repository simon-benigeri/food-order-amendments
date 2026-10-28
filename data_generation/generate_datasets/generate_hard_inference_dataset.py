#!/usr/bin/env python3
"""
Hard-Inference Dataset Generator (4D Constrained Sampler).

Reads hard_inference_targets.json (profile configs from enumerate_difficulty_profiles.py)
and generates a dataset that covers every difficulty profile with the specified target counts.

For each profile, the sampler:
  1. Filters templates (handling new_item_size=depends expansion)
  2. Instantiates the correct generator
  3. Generates examples via round-robin template selection
  4. Validates resolved dimensions match the intended profile
  5. Deduplicates per-template on exact utterance match

Usage:
    cd data_generation
    python -m generate_datasets.generate_hard_inference_dataset [OPTIONS]

    --targets PATH       hard_inference_targets.json (default: auto-detected)
    --templates-dir PATH Templates CSV directory (default: templates_csv/)
    --output PATH        Output JSONL (default: hard_inference_dataset.jsonl)
    --seed INT           Random seed for reproducibility
    --vanilla-count INT  Number of vanilla examples (default: 50)
    --dry-run            Print profile summary only, don't generate
"""

import sys
import json
import copy
import random
import argparse
import itertools
from pathlib import Path
from typing import Dict, Any, List, Optional
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from order_system import generate_order, fill_order_template
from amendment_system.template_repository import TemplateRepository
from amendment_system.dimension_utils import resolve_actual_dimensions
from amendment_system.generators import (
    AddNewGenerator,
    AddExistingSameSizeGenerator,
    AddExistingDifferentSizeGenerator,
    DeleteGenerator,
    SubstituteGenerator,
    ModifySizeGenerator,
    ModifyIngredientsGenerator,
)
from edit_function.edit_executor import apply_edit


GENERATORS = {
    'add_new': AddNewGenerator,
    'add_existing_same_size': AddExistingSameSizeGenerator,
    'add_existing_different_size': AddExistingDifferentSizeGenerator,
    'delete': DeleteGenerator,
    'substitute': SubstituteGenerator,
    'modify_size': ModifySizeGenerator,
    'modify_ingredients': ModifyIngredientsGenerator,
}

MAX_RETRIES = 60
MAX_EXPLICIT_AO_RATIO = 0.20
PROFILE_DIMS = ['target_item', 'new_item_size', 'target_field_value']
RUNTIME_EXPANDABLE = {'depends', 'flexible'}
CATEGORY_ORDER = ('main', 'side', 'drink', 'dessert')


# ============================================================================
# Dedup key
# ============================================================================

def _order_signature(order: Dict[str, Any]) -> str:
    """Compact signature of items + sizes in the order."""
    parts = []
    for cat in CATEGORY_ORDER:
        item = order.get(cat)
        if item is None:
            continue
        size = item.get('size') or ''
        parts.append(f"{item['name']}:{size}")
    return '|'.join(parts)


def dedup_key(sample: Dict[str, Any]) -> str:
    """Per-template dedup key: order items/sizes + amendment utterance.

    Two samples from the same template are duplicates only if both the
    utterance and the order contents are identical.  This allows fixed-
    utterance templates (e.g. "another one of {that_those}") to produce
    unique examples when applied to different orders.
    """
    return _order_signature(sample['original_order']) + '||' + sample['amendment_utterance']


# ============================================================================
# Template filtering
# ============================================================================

def filter_templates_for_profile(
    repo: TemplateRepository,
    profile: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Filter templates matching a profile, handling depends expansion.

    When template_filter says new_item_size=implicit or explicit, templates
    with new_item_size=depends are also included because generation_choices
    forces the correct resolution at runtime.
    """
    tf = profile['template_filter']
    amendment_type = tf['amendment_type']
    all_templates = repo.get_all_templates(amendment_type)

    filtered = []
    for t in all_templates:
        if t.get('unique') is False or t.get('unique') == '0':
            continue
        if t.get('is_constrained') == '1':
            continue
        match = True
        for key, expected in tf.items():
            if key == 'amendment_type':
                continue
            actual = t.get(key, 'N/A') or 'N/A'
            if key == 'new_item_size' and actual in RUNTIME_EXPANDABLE:
                continue
            if actual != expected:
                match = False
                break
        if match:
            filtered.append(t)
    return filtered


# ============================================================================
# Per-generator adapter
# ============================================================================

def call_generate_amendment(
    generator,
    order: Dict[str, Any],
    template: Dict[str, Any],
    profile: Dict[str, Any],
):
    """Call generate_amendment with the right kwargs per generator type."""
    gen_choices = profile.get('generation_choices', {})
    atype = profile['template_filter']['amendment_type']

    if atype == 'substitute' and gen_choices:
        return generator.generate_amendment(
            order, template, generation_choices=gen_choices
        )

    if atype == 'add_existing_same_size' and 'include_new_size' in gen_choices:
        include_size = gen_choices['include_new_size']
        return generator.generate_amendment(order, template, include_size=include_size)

    return generator.generate_amendment(order, template)


# ============================================================================
# Sample assembly (mirrors base.generate_sample but with explicit choices)
# ============================================================================

def assemble_sample(
    generator,
    order: Dict[str, Any],
    template: Dict[str, Any],
    amendment_data: Dict[str, Any],
    profile: Dict[str, Any],
    sample_id: str,
) -> Optional[Dict[str, Any]]:
    """Assemble a full sample dict from amendment_data."""
    try:
        edit_params = generator.get_edit_params(amendment_data)
        updated_order = apply_edit(order, edit_params)
        utterance = generator.fill_template(
            template['template'], amendment_data['template_values']
        )
        original_utterance = fill_order_template(order)
        groundtruth = generator.flatten_order_to_items(updated_order)

        template_dims = generator.get_template_dimensions(template)
        target_item = amendment_data.get('target_item') or amendment_data.get('item')
        replacement_item = amendment_data.get('new_item')

        resolution_choices = dict(profile.get('generation_choices', {}))
        resolution_choices.update(amendment_data.get('generation_choices', {}))

        actual_dims = resolve_actual_dimensions(
            template_dims, target_item, resolution_choices, replacement_item
        )

        return {
            'sample_id': sample_id,
            'original_order': order,
            'original_order_utterance': original_utterance,
            'amendment_utterance': utterance,
            'updated_order': updated_order,
            'groundtruth': groundtruth,
            'edit_params': edit_params,
            'dimensions': {
                k: v for k, v in actual_dims.items() if k != 'difficulty'
            },
            'difficulty': actual_dims.get('difficulty', {}),
            'metadata': {
                'amendment_type': profile['template_filter']['amendment_type'],
                'template_id': template.get('index'),
                'index_map': template.get('index_map', template.get('index')),
                'template_string': template.get('template'),
                'recency_heuristic': bool(template.get('recency_heuristic')),
                'profile_tag': profile['profile'],
                'profile_id': profile.get('profile_id', ''),
                'difficulty_band': profile['difficulty_band'],
                'combo_key': profile['combo_key'],
                'n_implicit_drivers': profile['n_implicit_drivers'],
                'inferences': profile.get('inferences', []),
            },
        }
    except Exception as e:
        return None


# ============================================================================
# Dimension validation
# ============================================================================

def dimensions_match(sample: Dict[str, Any], profile: Dict[str, Any]) -> bool:
    """Verify resolved dimensions match the profile's expected key."""
    tf = profile['template_filter']
    dims = sample['dimensions']
    for dim in PROFILE_DIMS:
        expected = tf.get(dim)
        if expected and dims.get(dim) != expected:
            return False
    return True


# ============================================================================
# Vanilla generation
# ============================================================================

def generate_vanilla_sample(sample_id: str) -> Dict[str, Any]:
    """Generate a vanilla order with no amendment."""
    order = generate_order()
    order_utterance = fill_order_template(order)

    items = []
    for cat in ['main', 'side', 'drink', 'dessert']:
        if cat in order and order[cat] is not None:
            item = order[cat]
            items.append({
                'name': item['name'],
                'category': item['category'],
                'size': item.get('size') if item.get('size') else "",
                'modifications': item.get('modifications') if item.get('modifications') else []
            })

    return {
        'sample_id': sample_id,
        'original_order': order,
        'original_order_utterance': order_utterance,
        'amendment_utterance': None,
        'updated_order': order,
        'groundtruth': {'order': {'items': items}},
        'edit_params': None,
        'dimensions': {
            'amendment_offer': 'N/A', 'amendment_type': 'N/A',
            'target_item': 'N/A', 'target_field': 'N/A',
            'target_field_value': 'N/A', 'new_item': 'N/A',
            'new_item_size': 'N/A',
        },
        'difficulty': {
            'component_count': 0, 'implicit_component_count': 0,
            'max_implicitness': 0, 'total': 0, 'scores': {}
        },
        'metadata': {
            'amendment_type': 'vanilla',
            'template_id': None, 'template_string': None,
            'profile_tag': 'vanilla', 'difficulty_band': 'Vanilla',
            'combo_key': 'N/A', 'n_implicit_drivers': 0,
        }
    }


# ============================================================================
# Main generation loop
# ============================================================================

def generate_hard_inference_dataset(
    targets_path: str,
    templates_dir: str,
    output_path: str,
    seed: Optional[int] = None,
    vanilla_count: int = 50,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Generate the hard-inference dataset from profile targets."""

    if seed is not None:
        random.seed(seed)

    with open(targets_path) as f:
        profiles = json.load(f)
    print(f"Loaded {len(profiles)} profiles from {targets_path}")

    repo = TemplateRepository(templates_dir)
    print(f"Loaded templates from {templates_dir}")

    total_target = sum(p['target_count'] for p in profiles) + vanilla_count
    print(f"Total target: {total_target} examples "
          f"({sum(p['target_count'] for p in profiles)} amendment + {vanilla_count} vanilla)\n")

    # Dry-run: print summary and exit
    if dry_run:
        _print_dry_run(profiles, repo, vanilla_count)
        return {}

    all_samples = []
    profile_stats = []

    # Generate amendment samples per profile
    for pi, profile in enumerate(profiles):
        atype = profile['template_filter']['amendment_type']
        tag = profile['profile']
        target = profile['target_count']

        templates = filter_templates_for_profile(repo, profile)
        if not templates:
            print(f"  [{pi+1}/{len(profiles)}] SKIP {tag} — no matching templates")
            profile_stats.append({
                'profile': tag, 'target': target, 'generated': 0,
                'n_templates': 0, 'skipped': True,
            })
            continue

        generator_class = GENERATORS.get(atype)
        if not generator_class:
            print(f"  [{pi+1}/{len(profiles)}] SKIP {tag} — no generator for {atype}")
            continue
        generator = generator_class()

        random.shuffle(templates)
        template_cycle = itertools.cycle(templates)
        seen_per_template = defaultdict(set)

        generated = []
        n_explicit_ao = 0
        total_attempts = 0

        for i in range(target):
            template = next(template_cycle)
            success = False

            for attempt in range(MAX_RETRIES):
                total_attempts += 1
                order = generate_order()
                order_copy = copy.deepcopy(order)

                amendment_data = call_generate_amendment(
                    generator, order_copy, template, profile
                )
                if amendment_data is None:
                    continue

                sid = f"hard_{atype}_{len(all_samples) + len(generated) + 1:04d}"
                sample = assemble_sample(
                    generator, order_copy, template,
                    amendment_data, profile, sid,
                )
                if sample is None:
                    continue

                if not dimensions_match(sample, profile):
                    continue

                ao = sample.get('dimensions', {}).get('amendment_offer', '')
                if ao == 'explicitly_mentioned':
                    max_allowed = max(1, int(target * MAX_EXPLICIT_AO_RATIO))
                    if n_explicit_ao >= max_allowed:
                        template = next(template_cycle)
                        continue

                tpl_id = template.get('index', '')
                dk = dedup_key(sample)
                if dk in seen_per_template[tpl_id]:
                    continue
                seen_per_template[tpl_id].add(dk)

                if ao == 'explicitly_mentioned':
                    n_explicit_ao += 1
                generated.append(sample)
                success = True
                break

            if not success and i < target:
                pass  # silently under-generate; reported in stats

        all_samples.extend(generated)
        n_tpl = len(templates)
        print(f"  [{pi+1}/{len(profiles)}] {tag}")
        print(f"    {len(generated)}/{target} generated, "
              f"{n_tpl} templates, {total_attempts} attempts")

        profile_stats.append({
            'profile': tag, 'target': target, 'generated': len(generated),
            'n_templates': n_tpl, 'attempts': total_attempts,
            'difficulty_band': profile['difficulty_band'],
        })

    # Generate vanilla samples
    vanilla_samples = []
    for i in range(vanilla_count):
        sid = f"hard_vanilla_{i+1:04d}"
        vanilla_samples.append(generate_vanilla_sample(sid))
    all_samples.extend(vanilla_samples)
    print(f"\n  Vanilla: {len(vanilla_samples)} generated")

    # Write output
    print(f"\nWriting {len(all_samples)} samples to {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        for sample in all_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    # Write summary JSON alongside
    summary_path = Path(output_path).with_suffix('.summary.json')
    summary = {
        'total_generated': len(all_samples),
        'total_amendment': len(all_samples) - len(vanilla_samples),
        'total_vanilla': len(vanilla_samples),
        'seed': seed,
        'profiles': profile_stats,
    }
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Wrote summary to {summary_path}")

    _print_summary(profile_stats, len(vanilla_samples))
    return summary


def _print_dry_run(profiles, repo, vanilla_count):
    """Print profile summary without generating."""
    print(f"{'Profile':<70s} {'Target':>6s} {'Tpls':>5s} {'Band':<12s}")
    print("-" * 100)
    total = 0
    for p in profiles:
        templates = filter_templates_for_profile(repo, p)
        n = len(templates)
        print(f"{p['profile']:<70s} {p['target_count']:>6d} {n:>5d} {p['difficulty_band']:<12s}")
        total += p['target_count']
    print("-" * 100)
    print(f"{'Amendment total':<70s} {total:>6d}")
    print(f"{'Vanilla':<70s} {vanilla_count:>6d}")
    print(f"{'Grand total':<70s} {total + vanilla_count:>6d}")


def _print_summary(profile_stats, n_vanilla):
    """Print generation summary."""
    print(f"\n{'=' * 100}")
    print(f"GENERATION SUMMARY")
    print(f"{'=' * 100}")

    by_band = defaultdict(lambda: {'target': 0, 'generated': 0, 'profiles': 0})
    under = []

    for ps in profile_stats:
        band = ps.get('difficulty_band', 'Unknown')
        by_band[band]['target'] += ps['target']
        by_band[band]['generated'] += ps['generated']
        by_band[band]['profiles'] += 1
        if ps['generated'] < ps['target']:
            under.append(ps)

    for band in ['Hard', 'Moderate', 'Control']:
        b = by_band.get(band)
        if b:
            print(f"  {band:12s}: {b['profiles']:3d} profiles, "
                  f"{b['generated']:4d}/{b['target']:4d} generated")

    total_gen = sum(ps['generated'] for ps in profile_stats)
    total_tgt = sum(ps['target'] for ps in profile_stats)
    print(f"\n  Amendment: {total_gen}/{total_tgt}")
    print(f"  Vanilla:   {n_vanilla}")
    print(f"  Total:     {total_gen + n_vanilla}")

    if under:
        print(f"\n  Under-generated profiles ({len(under)}):")
        for ps in under:
            print(f"    {ps['profile']}: {ps['generated']}/{ps['target']}")

    print()


# ============================================================================
# CLI
# ============================================================================

def main():
    script_dir = Path(__file__).parent
    dataset_gen_dir = script_dir.parent
    project_root = dataset_gen_dir.parent

    default_targets = dataset_gen_dir / 'hard_inference_targets.json'
    default_templates = dataset_gen_dir / 'templates_csv'
    default_output = (project_root / 'datasets' /
                      'hard_inference_dataset.jsonl')

    parser = argparse.ArgumentParser(
        description="Generate the hard-inference benchmark dataset from "
                    "profile targets (4D constrained sampler)."
    )
    parser.add_argument('--targets', default=str(default_targets),
                        help='hard_inference_targets.json path')
    parser.add_argument('--templates-dir', default=str(default_templates),
                        help='Templates CSV directory')
    parser.add_argument('--output', '-o', default=str(default_output),
                        help='Output JSONL path')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')
    parser.add_argument('--vanilla-count', type=int, default=50,
                        help='Number of vanilla examples (default: 50)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print profile summary only, do not generate')
    args = parser.parse_args()

    generate_hard_inference_dataset(
        targets_path=args.targets,
        templates_dir=args.templates_dir,
        output_path=args.output,
        seed=args.seed,
        vanilla_count=args.vanilla_count,
        dry_run=args.dry_run,
    )


if __name__ == '__main__':
    main()

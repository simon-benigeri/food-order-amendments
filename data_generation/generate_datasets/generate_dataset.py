"""
Dataset Generation Script

Generates the full dataset from all amendment templates + vanilla orders.

Usage:
    cd data_generation/generate_datasets
    python generate_dataset.py [--output PATH] [--seed SEED] [--vanilla COUNT]

Output format (JSONL):
    {
        "sample_id": "add_new_001",
        "original_order": {...},
        "original_order_utterance": "...",
        "amendment_utterance": "...",  # null for vanilla
        "updated_order": {...},
        "groundtruth": {"order": {"items": [...]}},
        "edit_params": {...},  # null for vanilla
        "dimensions": {
            "amendment_offer": "requires_inference",
            "amendment_type": "implicit",
            "target_item": "implicit__that",
            "target_field_value": "implicit",
            ...
        },
        "difficulty": {"component_count": 3, "implicit_component_count": 2, "max_implicitness": 2, "total": 6},
        "metadata": {...}
    }
"""

import sys
import json
import random
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))         # data_generation/
sys.path.insert(0, str(Path(__file__).parent.parent.parent))  # project_root/

from order_system import generate_order, fill_order_template
from amendment_system.template_repository import TemplateRepository
from amendment_system.generators import (
    AddNewGenerator,
    AddExistingSameSizeGenerator,
    AddExistingDifferentSizeGenerator,
    DeleteGenerator,
    SubstituteGenerator,
    ModifySizeGenerator,
    ModifyIngredientsGenerator,
)


# =============================================================================
# Generator Registry
# =============================================================================

GENERATORS = {
    'add_new': AddNewGenerator,
    'add_existing_same_size': AddExistingSameSizeGenerator,
    'add_existing_different_size': AddExistingDifferentSizeGenerator,
    'delete': DeleteGenerator,
    'substitute': SubstituteGenerator,
    'modify_size': ModifySizeGenerator,
    'modify_ingredients': ModifyIngredientsGenerator,
}


# =============================================================================
# Dimension Boosting Configuration
# =============================================================================
# Templates with these dimension values get extra samples to ensure coverage
# Format: {dimension: {value: samples_per_template}}
# Adjust multipliers > 1 to boost rare dimensions

DIMENSION_MULTIPLIERS = {
    'amendment_offer': {
        'explicitly_mentioned': 1,
        'not_mentioned': 1,
        'requires_inference': 1,
    },
    'amendment_type': {
        'explicit': 1,
        'implicit': 1,
    },
    'target_item': {
        'explicit': 1,
        'implicit': 1,
        'implicit__that': 1,
        'implicit__indirect': 1,
        'implicit__not_mentioned': 3,  # Rare (~25 templates) -> boost to ~75 samples
    },
    'target_field_value': {
        'explicit': 1,
        'implicit': 1,
        'implicit__up': 4,    # Rare (~16 templates) -> boost to ~64 samples
        'implicit__down': 5,  # Rare (~12 templates) -> boost to ~60 samples
        'N/A': 1,
    },
    'new_item_size': {
        'explicit': 1,
        'implicit': 1,
        'depends': 1,
        'N/A': 1,
    },
}


def get_samples_per_template(template: Dict[str, Any]) -> int:
    """
    Determine how many samples to generate for a template based on its dimensions.
    
    Returns the maximum multiplier across all dimensions (so if a template
    has both a boosted target_item and boosted target_field_value, use the higher one).
    """
    max_multiplier = 1
    
    for dim, value_map in DIMENSION_MULTIPLIERS.items():
        template_value = template.get(dim, '')
        if template_value in value_map:
            max_multiplier = max(max_multiplier, value_map[template_value])
    
    return max_multiplier


# =============================================================================
# Sample Generation
# =============================================================================

def generate_vanilla_sample(sample_id: str) -> Dict[str, Any]:
    """Generate a vanilla order (no amendment)."""
    order = generate_order()
    order_utterance = fill_order_template(order)
    
    # Flatten order to groundtruth format (simple format: "" for no size, [] for no mods)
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
        'updated_order': order,  # Same as original for vanilla
        'groundtruth': {'order': {'items': items}},
        'edit_params': None,
        'dimensions': {
            'amendment_offer': 'N/A',
            'amendment_type': 'N/A',
            'target_item': 'N/A',
            'target_field': 'N/A',
            'target_field_value': 'N/A',
            'new_item': 'N/A',
            'new_item_size': 'N/A',
        },
        'difficulty': {
            'component_count': 0,
            'implicit_component_count': 0,
            'max_implicitness': 0,
            'total': 0,
            'scores': {}
        },
        'metadata': {
            'amendment_type': 'vanilla',
            'template_id': None,
            'template_string': None,
        }
    }


def generate_amendment_sample(
    generator,
    template: Dict[str, Any],
    sample_id: str,
    generation_choices: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    """
    Generate a single amendment sample.
    
    Args:
        generator: The generator instance
        template: Template dict from repository
        sample_id: Sample ID string
        generation_choices: Optional overrides for generation
        
    Returns:
        Sample dict or None if generation failed
    """
    # Generate a random order
    max_attempts = 10
    for _ in range(max_attempts):
        order = generate_order()
        
        # Try to generate with this order
        try:
            if generation_choices:
                result = generator.generate_sample(order, template, generation_choices)
            else:
                result = generator.generate_sample(order, template)
            
            if result is None:
                continue  # Try another order
            
            # Build the sample
            return {
                'sample_id': sample_id,
                'original_order': result['original_order'],
                'original_order_utterance': result['original_order_utterance'],
                'amendment_utterance': result['amendment_utterance'],
                'updated_order': result['updated_order'],
                'groundtruth': result['groundtruth'],
                'edit_params': result['edit_params'],
                'dimensions': {
                    k: v for k, v in result['actual_dimensions'].items()
                    if k != 'difficulty'
                },
                'difficulty': result['actual_dimensions'].get('difficulty', {}),
                'metadata': result['metadata'],
            }
        except Exception as e:
            print(f"  Warning: Error generating sample: {e}")
            continue
    
    return None  # Failed after max attempts


def generate_for_amendment_type(
    amendment_type: str,
    templates: List[Dict[str, Any]],
    start_idx: int = 1
) -> List[Dict[str, Any]]:
    """
    Generate samples for all templates of an amendment type.
    
    Args:
        amendment_type: The amendment type
        templates: List of template dicts
        start_idx: Starting index for sample IDs
        
    Returns:
        List of sample dicts
    """
    generator_class = GENERATORS.get(amendment_type)
    if not generator_class:
        print(f"  Warning: No generator for {amendment_type}")
        return []
    
    generator = generator_class()
    samples = []
    idx = start_idx
    
    for template in templates:
        template_id = template.get('index', '?')
        size_pattern = template.get('size_pattern', '')
        
        # Get number of samples to generate for this template
        samples_per_template = get_samples_per_template(template)
        
        # Check if this template needs multiple versions (add_existing_same_size flexible)
        if amendment_type == 'add_existing_same_size' and size_pattern == 'flexible':
            # Generate both with-size and without-size versions, with boosting
            for include_size in [True, False]:
                for _ in range(samples_per_template):
                    sample_id = f"{amendment_type}_{idx:03d}"
                    sample = generate_amendment_sample(
                        generator, template, sample_id,
                        generation_choices={'include_size': include_size}
                    )
                    if sample:
                        samples.append(sample)
                        idx += 1
                    else:
                        print(f"  Warning: Failed to generate {sample_id} (template {template_id}, include_size={include_size})")
        
        elif amendment_type == 'substitute' and size_pattern == 'flexible':
            # Substitute flexible templates handle size variations internally
            # Apply boosting
            for _ in range(samples_per_template):
                sample_id = f"{amendment_type}_{idx:03d}"
                sample = generate_amendment_sample(generator, template, sample_id)
                if sample:
                    samples.append(sample)
                    idx += 1
                else:
                    print(f"  Warning: Failed to generate {sample_id} (template {template_id})")
        
        else:
            # Standard: apply boosting
            for _ in range(samples_per_template):
                sample_id = f"{amendment_type}_{idx:03d}"
                sample = generate_amendment_sample(generator, template, sample_id)
                if sample:
                    samples.append(sample)
                    idx += 1
                else:
                    print(f"  Warning: Failed to generate {sample_id} (template {template_id})")
    
    return samples


# =============================================================================
# Main Generation
# =============================================================================

def generate_dataset(
    output_path: str,
    templates_dir: str,
    vanilla_count: int = 100,
    seed: Optional[int] = None
) -> Dict[str, int]:
    """
    Generate the full dataset.
    
    Args:
        output_path: Path to output JSONL file
        templates_dir: Path to templates CSV directory
        vanilla_count: Number of vanilla orders to generate
        seed: Random seed for reproducibility
        
    Returns:
        Dict with counts per amendment type
    """
    if seed is not None:
        random.seed(seed)
        print(f"Random seed: {seed}")
    
    # Load templates
    print(f"\nLoading templates from: {templates_dir}")
    repo = TemplateRepository(templates_dir)
    
    all_samples = []
    counts = {}
    
    # Generate vanilla orders
    print(f"\nGenerating {vanilla_count} vanilla orders...")
    for i in range(1, vanilla_count + 1):
        sample_id = f"vanilla_{i:03d}"
        sample = generate_vanilla_sample(sample_id)
        all_samples.append(sample)
    counts['vanilla'] = vanilla_count
    print(f"  Generated {vanilla_count} vanilla orders")
    
    # Generate amendment samples
    amendment_types = [
        'add_new',
        'add_existing_same_size',
        'add_existing_different_size',
        'delete',
        'substitute',
        'modify_size',
        'modify_ingredients',
    ]
    
    for amendment_type in amendment_types:
        templates = repo.get_all_templates(amendment_type)
        if not templates:
            print(f"\n{amendment_type}: No templates found")
            counts[amendment_type] = 0
            continue
        
        print(f"\n{amendment_type}: {len(templates)} templates")
        samples = generate_for_amendment_type(amendment_type, templates)
        all_samples.extend(samples)
        counts[amendment_type] = len(samples)
        print(f"  Generated {len(samples)} samples")
    
    # Write output
    print(f"\nWriting {len(all_samples)} samples to: {output_path}")
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for sample in all_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')
    
    # Summary
    print("\n" + "="*50)
    print("GENERATION SUMMARY")
    print("="*50)
    total = sum(counts.values())
    for atype, count in counts.items():
        pct = (count / total * 100) if total > 0 else 0
        print(f"  {atype:30} {count:5} ({pct:5.1f}%)")
    print("-"*50)
    print(f"  {'TOTAL':30} {total:5}")
    
    return counts


# =============================================================================
# CLI
# =============================================================================

def main():
    # Default paths relative to project root (submission/)
    script_dir = Path(__file__).parent       # generate_datasets/
    dataset_gen_dir = script_dir.parent      # data_generation/
    project_root = dataset_gen_dir.parent    # submission/
    default_output = project_root / 'datasets' / 'dataset.jsonl'
    default_templates = dataset_gen_dir / 'templates_csv'
    
    parser = argparse.ArgumentParser(description='Generate amendment dataset')
    parser.add_argument(
        '--output', '-o',
        default=str(default_output),
        help=f'Output JSONL file path (default: {default_output})'
    )
    parser.add_argument(
        '--templates', '-t',
        default=str(default_templates),
        help=f'Templates directory (default: {default_templates})'
    )
    parser.add_argument(
        '--vanilla', '-v',
        type=int,
        default=100,
        help='Number of vanilla orders (default: 100)'
    )
    parser.add_argument(
        '--seed', '-s',
        type=int,
        default=None,
        help='Random seed for reproducibility'
    )
    
    args = parser.parse_args()
    
    templates_dir = args.templates
    
    print("="*50)
    print("DATASET GENERATION")
    print("="*50)
    print(f"Output: {args.output}")
    print(f"Templates: {templates_dir}")
    print(f"Vanilla orders: {args.vanilla}")
    print(f"Seed: {args.seed or 'random'}")
    
    generate_dataset(
        output_path=args.output,
        templates_dir=templates_dir,
        vanilla_count=args.vanilla,
        seed=args.seed
    )
    
    print("\nDone!")


if __name__ == "__main__":
    main()


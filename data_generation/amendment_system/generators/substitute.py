"""
Substitute amendment generator.

Handles: Customer replaces one item with a different item.
Edit operation: substitute

Sampling Logic:
---------------
- Category: Random from categories that have an item in the order.
  If template has {size} placeholder or size_pattern='new_implicit', only sized items are valid.

- New item: Sample DIFFERENT item from same category (excludes current item name).

- Size handling (for size_pattern='flexible'):
  Two scenarios with different inference requirements:
  
  SCENARIO A: Different sizes (e.g., large fries → small salad)
    - Old item size: 50/50 stylistic (no inference impact)
    - New item size: ALWAYS explicit (model must know the different size)
    - new_item_size = explicit
  
  SCENARIO B: Same sizes (e.g., large fries → large salad)
    Four combinations with different inference difficulty:
    | include_old | include_new | new_item_size | Difficulty |
    |-------------|-------------|---------------|------------|
    | True        | True        | explicit      | None       |
    | False       | True        | explicit      | None       |
    | True        | False       | implicit      | Medium     |
    | False       | False       | implicit      | HARD       |

- Default distribution (configurable via SUBSTITUTE_WEIGHTS):
  - 30% different size (always explicit)
  - 70% same size:
    - 10% old=✓, new=✓ (no inference)
    - 10% old=✗, new=✓ (no inference)
    - 40% old=✓, new=✗ (medium inference)
    - 40% old=✗, new=✗ (hard inference)
  Result: 44% no inference, 56% inference required

- Compound substitutes: Some templates have is_compound=True with separate delete/add actions.

- Caller can override with generation_choices:
  {
      'same_size': True/False,      # Force same or different size
      'include_old_size': True/False,
      'include_new_size': True/False,
  }
"""

import copy
import random
from typing import Dict, Optional, Any

from .base import BaseAmendmentGenerator
from order_system.menu_lookups import sample_item, get_available_sizes


# =============================================================================
# Configurable Weights
# =============================================================================

SUBSTITUTE_WEIGHTS = {
    # Probability of same size vs different size
    'same_size_prob': 0.70,  # 70% same, 30% different
    
    # Within same size, probabilities for each combo (must sum to 1.0)
    'same_size_combos': {
        # (include_old, include_new): weight
        (True, True): 0.10,    # No inference
        (False, True): 0.10,   # No inference
        (True, False): 0.40,   # Medium inference
        (False, False): 0.40,  # Hard inference
    },
    
    # For different size, probability of including old size (stylistic)
    'different_size_include_old_prob': 0.50,
}

# Issue 4: Item pairs where implicit size inheritance is unfair.
# Within the same category, some items are dissimilar enough that inheriting
# size silently (e.g., "medium fries" → salad inherits "medium") is unreasonable.
DISSIMILAR_SIZE_ITEMS = {
    # side: fries and salad have different size connotations
    frozenset({'fries', 'salad'}),
    # drink: water vs any flavoured drink
    frozenset({'water', 'Coca-Cola'}),
    frozenset({'water', 'Dr. Pepper'}),
    frozenset({'water', 'Sprite'}),
    frozenset({'water', 'Lemonade'}),
    frozenset({'water', 'Sweet Tea'}),
}

# Cross-category pairs are always dissimilar
DISSIMILAR_SIZE_CATEGORIES = {
    frozenset({'side', 'drink'}),
}


def _is_dissimilar_size_pair(old_item: dict, new_item: dict) -> bool:
    """Check whether two items make implicit size inheritance unfair."""
    old_cat = old_item.get('category', '')
    new_cat = new_item.get('category', '')
    if frozenset({old_cat, new_cat}) in DISSIMILAR_SIZE_CATEGORIES:
        return True
    old_name = old_item.get('name', '')
    new_name = new_item.get('name', '')
    return frozenset({old_name, new_name}) in DISSIMILAR_SIZE_ITEMS


class SubstituteGenerator(BaseAmendmentGenerator):
    """Generator for substitute amendments."""
    
    @property
    def amendment_type(self) -> str:
        return 'substitute'
    
    def get_required_item_properties(self, template: Dict[str, Any]) -> Dict[str, Any]:
        """
        Substitute may require size for size inheritance.
        """
        constraints = {}
        
        template_str = template.get('template', '')
        size_pattern = template.get('size_pattern', 'flexible')
        
        # If template references old item's size
        if '{size}' in template_str:
            constraints['has_size'] = True
        
        # If new_implicit, need old item to have size for inheritance
        if size_pattern == 'new_implicit':
            constraints['has_size'] = True
        
        return constraints
    
    def generate_amendment(
        self,
        order: Dict[str, Any],
        template: Dict[str, Any],
        generation_choices: Optional[Dict[str, Any]] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Generate a substitute amendment.
        
        Args:
            order: The original order dict
            template: Template dict from repository
            generation_choices: Optional overrides:
                - 'same_size': True/False - force same or different size
                - 'include_old_size': True/False - include old item's size
                - 'include_new_size': True/False - include new item's size
            
        Returns:
            Amendment data dict with old_item, new_item, template_values
        """
        generation_choices = generation_choices or {}
        constraints = self.get_required_item_properties(template)
        require_size = constraints.get('has_size', False)
        
        needs_size_inheritance = (
            generation_choices.get('include_new_size') == False
            and generation_choices.get('same_size', False)
        )
        if needs_size_inheritance:
            require_size = True

        valid_categories = self.get_valid_categories(order, require_size=require_size)
        if not valid_categories:
            return None
        
        if template.get('recency_heuristic'):
            category = valid_categories[-1]
        else:
            category = random.choice(valid_categories)
        old_item = order[category]
        
        # Sample DIFFERENT item in same category
        new_item = sample_item(category, restricted=[old_item['name']])
        new_item = self.ensure_item_fields(new_item, category)
        
        # Handle size based on size_pattern
        size_pattern = template.get('size_pattern', 'flexible')
        nis_type = template.get('new_item_size', 'explicit')
        
        # Determine size handling
        size_choices = self._determine_size_handling(
            old_item, new_item, size_pattern, nis_type, generation_choices
        )
        
        # Issue 4: Force explicit size when items are dissimilar
        if _is_dissimilar_size_pair(old_item, new_item) and not size_choices['include_new_size']:
            size_choices['include_new_size'] = True
        
        # Apply size choices to new_item (only if new item supports sizes)
        new_item_available_sizes = get_available_sizes(new_item)
        new_item_supports_size = new_item_available_sizes is not None and len(new_item_available_sizes) > 0
        
        if new_item_supports_size and old_item.get('size'):
            if size_choices['same_size']:
                # Inherit size from old item
                new_item['size'] = old_item['size']
            else:
                # Pick a different size
                other_sizes = [s for s in new_item_available_sizes if s != old_item['size']]
                if other_sizes:
                    new_item['size'] = random.choice(other_sizes)
                else:
                    # Can't get different size, fall back to same
                    new_item['size'] = old_item['size']
                    size_choices['same_size'] = True  # Update since we had to use same
        elif not new_item_supports_size:
            # New item doesn't have sizes, clear any size
            new_item['size'] = None
        
        # Determine target reference type
        target_explicit = template.get('target_item') == 'explicit'
        
        # Build template values
        template_values = self._build_template_values(
            old_item, new_item, category, target_explicit,
            size_choices['include_old_size'],
            size_choices['include_new_size']
        )
        
        # Determine actual new_item_size dimension
        if size_choices['include_new_size']:
            actual_new_item_size = 'explicit'
        elif old_item.get('size') and size_choices['same_size']:
            actual_new_item_size = 'implicit'
        else:
            actual_new_item_size = 'N/A'
        
        return {
            'type': 'substitute',
            'category': category,
            'old_item': old_item,
            'target_item': old_item,  # Alias for resolve_actual_dimensions
            'new_item': new_item,
            'target_explicit': target_explicit,
            'size_pattern': size_pattern,
            'template_values': template_values,
            # Size handling details
            'same_size': size_choices['same_size'],
            'include_old_size': size_choices['include_old_size'],
            'include_new_size': size_choices['include_new_size'],
            'actual_new_item_size': actual_new_item_size,
            # For resolve_actual_dimensions in dimension_utils.py
            'generation_choices': {
                'size_explicit': size_choices['include_new_size'],
                'same_size': size_choices['same_size'],
                'include_old_size': size_choices['include_old_size'],
            },
        }
    
    def get_edit_params(self, amendment_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get edit_params for substitute operation.
        
        Returns:
            {
                'operation': 'substitute',
                'target': {'category': ..., 'name': ...},
                'new_item': {...}
            }
        """
        return {
            'operation': 'substitute',
            'target': {
                'category': amendment_data['category'],
                'name': amendment_data['old_item']['name']
            },
            'new_item': amendment_data['new_item']
        }
    
    def _determine_size_handling(
        self,
        old_item: Dict[str, Any],
        new_item: Dict[str, Any],
        size_pattern: str,
        nis_type: str,
        generation_choices: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Determine size handling based on size_pattern and generation_choices.
        
        Returns:
            {
                'same_size': bool,
                'include_old_size': bool,
                'include_new_size': bool,
            }
        """
        # Non-flexible patterns
        if size_pattern == 'new_implicit':
            return {
                'same_size': True,
                'include_old_size': True,  # Template likely has {size}
                'include_new_size': False,
            }
        
        if nis_type == 'explicit' and size_pattern != 'flexible':
            return {
                'same_size': False,  # Doesn't matter, size is explicit
                'include_old_size': True,
                'include_new_size': True,
            }
        
        # Flexible pattern - use weights or generation_choices
        old_has_size = bool(old_item.get('size'))
        new_has_size = bool(new_item.get('size'))
        both_have_size = old_has_size and new_has_size
        
        if not both_have_size:
            # Can't do meaningful size inference without both having sizes
            # But still respect explicit generation_choices if provided
            return {
                'same_size': True,
                'include_old_size': generation_choices.get('include_old_size', old_has_size),
                'include_new_size': generation_choices.get('include_new_size', new_has_size),
            }
        
        # Check for explicit overrides
        if 'same_size' in generation_choices:
            same_size = generation_choices['same_size']
        else:
            same_size = random.random() < SUBSTITUTE_WEIGHTS['same_size_prob']
        
        if same_size:
            # Same size scenario - pick from 4 combos
            if 'include_old_size' in generation_choices and 'include_new_size' in generation_choices:
                include_old = generation_choices['include_old_size']
                include_new = generation_choices['include_new_size']
            else:
                # Random based on weights
                combos = list(SUBSTITUTE_WEIGHTS['same_size_combos'].keys())
                weights = list(SUBSTITUTE_WEIGHTS['same_size_combos'].values())
                include_old, include_new = random.choices(combos, weights=weights, k=1)[0]
            
            return {
                'same_size': True,
                'include_old_size': include_old,
                'include_new_size': include_new,
            }
        else:
            # Different size scenario
            if 'include_old_size' in generation_choices:
                include_old = generation_choices['include_old_size']
            else:
                include_old = random.random() < SUBSTITUTE_WEIGHTS['different_size_include_old_prob']
            
            return {
                'same_size': False,
                'include_old_size': include_old,
                'include_new_size': True,  # Must be explicit for different size
            }
    
    def _build_template_values(
        self,
        old_item: Dict[str, Any],
        new_item: Dict[str, Any],
        category: str,
        target_explicit: bool,
        include_old_size: bool,
        include_new_size: bool
    ) -> Dict[str, Any]:
        """Build the template placeholder values."""
        values = {}
        
        # Old item references
        if target_explicit:
            values['name'] = old_item['name']
            if old_item.get('size') and include_old_size:
                values['size'] = self.format_size_standalone(old_item['size'])
                values['item_template'] = f"{self.format_size_with_name(old_item['size'])} {old_item['name']}"
            else:
                values['item_template'] = old_item['name']
            values['item_with_article'] = self.format_item_with_article(
                old_item, definite=True, include_size=include_old_size
            )
        else:
            alt_name = self.get_alternative_name(old_item)
            values.update(self.build_indirect_ref(old_item, alt_name))
        
        # New item references
        values['new_name'] = new_item['name']
        
        if new_item.get('size') and include_new_size:
            values['new_size'] = self.format_size_standalone(new_item['size'])
            values['new_item'] = f"{self.format_size_with_name(new_item['size'])} {new_item['name']}"
        else:
            values['new_item'] = new_item['name']
        
        values['new_item_with_article'] = self.format_item_with_article(
            new_item, definite=False, include_size=include_new_size
        )
        values['new_name_with_article'] = self.format_item_with_article(
            {'name': new_item['name'], 'category': category}, definite=False, include_size=False
        )
        
        return values


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    generator = SubstituteGenerator()
    
    order = {
        'main': {'name': 'Big Mac', 'category': 'main', 'size': '', 'modifications': []},
        'side': {'name': 'fries', 'category': 'side', 'size': 'medium', 'modifications': []},
        'drink': {'name': 'Coca-Cola', 'category': 'drink', 'size': 'large', 'modifications': []},
    }
    
    template = {
        'index': 1,
        'template': "Change my {item_template} to {new_item_with_article}.",
        'amendment_type': 'substitute',
        'target_item': 'explicit',
        'new_item_size': 'depends',
        'size_pattern': 'flexible',
    }
    
    print("=== Testing substitute with different scenarios ===\n")
    
    # Test same size, no inference (both sizes mentioned)
    print("1. Same size, both mentioned (no inference):")
    result = generator.generate_amendment(order, template, {
        'same_size': True, 'include_old_size': True, 'include_new_size': True
    })
    if result:
        utterance = generator.fill_template(template['template'], result['template_values'])
        print(f"   {utterance}")
        print(f"   actual_new_item_size: {result['actual_new_item_size']}\n")
    
    # Test same size, hard inference (neither size mentioned)
    print("2. Same size, neither mentioned (HARD inference):")
    result = generator.generate_amendment(order, template, {
        'same_size': True, 'include_old_size': False, 'include_new_size': False
    })
    if result:
        utterance = generator.fill_template(template['template'], result['template_values'])
        print(f"   {utterance}")
        print(f"   actual_new_item_size: {result['actual_new_item_size']}\n")
    
    # Test different size (always explicit)
    print("3. Different size (always explicit):")
    result = generator.generate_amendment(order, template, {
        'same_size': False, 'include_old_size': False
    })
    if result:
        utterance = generator.fill_template(template['template'], result['template_values'])
        print(f"   {utterance}")
        print(f"   old: {result['old_item'].get('size')}, new: {result['new_item'].get('size')}")
        print(f"   actual_new_item_size: {result['actual_new_item_size']}")

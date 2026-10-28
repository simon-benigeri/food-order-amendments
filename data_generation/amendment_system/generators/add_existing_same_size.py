"""
Add Existing Same Size amendment generator.

Handles: Customer adds another of an item already in the order, same size.
Edit operation: add

Sampling Logic:
---------------
- Category: Random from categories that have an item in the order.
  If template has {size} placeholder, only categories with sized items are valid.

- Size inclusion (for size_pattern='flexible' templates):
  IMPORTANT: For full coverage, the CALLER must generate BOTH versions:
    1. Call with include_size=True  -> "another large Coke" (new_item_size = explicit)
    2. Call with include_size=False -> "another Coke" (new_item_size = implicit, if item has size)
  
  The generator accepts an optional `include_size` parameter:
    - If provided: Uses that value (True or False)
    - If not provided (None): Falls back to random 50/50 for backward compatibility
  
  For production data generation, ALWAYS call twice for flexible templates to ensure coverage.

- Dimensions:
  - target_item: explicit or implicit (from template)
  - new_item_size: depends on size_pattern and include_size choice
    - If {size} in template -> explicit
    - If size_pattern='flexible' and include_size=True -> explicit
    - If size_pattern='flexible' and include_size=False -> implicit (if item has size) or N/A
"""

import copy
import random
from typing import Dict, Optional, Any

from .base import BaseAmendmentGenerator


class AddExistingSameSizeGenerator(BaseAmendmentGenerator):
    """Generator for add_existing_same_size amendments."""
    
    @property
    def amendment_type(self) -> str:
        return 'add_existing_same_size'
    
    def get_required_item_properties(self, template: Dict[str, Any]) -> Dict[str, Any]:
        """
        Add existing same size needs an existing item.
        
        new_item_size: if 'implicit' and item has no size, actual is N/A.
        """
        constraints = {}
        
        # Check if template requires size in the reference
        template_str = template.get('template', '')
        if '{size}' in template_str:
            constraints['has_size'] = True
        
        return constraints
    
    def generate_amendment(
        self,
        order: Dict[str, Any],
        template: Dict[str, Any],
        include_size: Optional[bool] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Generate an add_existing_same_size amendment.
        
        Args:
            order: The original order dict
            template: Template dict from repository
            include_size: For flexible templates, whether to include size in utterance.
                - True: Include size (new_item_size = explicit)
                - False: Omit size (new_item_size = implicit if item has size)
                - None: Random choice (NOT recommended for production - use explicit True/False)
            
        Returns:
            Amendment data dict with existing_item, new_item, template_values
            
        Usage for full coverage (flexible templates):
            # Generate BOTH versions for each flexible template:
            result_with_size = generator.generate_amendment(order, template, include_size=True)
            result_without_size = generator.generate_amendment(order, template, include_size=False)
        """
        constraints = self.get_required_item_properties(template)
        require_size = constraints.get('has_size', False)
        
        valid_categories = self.get_valid_categories(order, require_size=require_size)
        if not valid_categories:
            return None
        
        if template.get('recency_heuristic'):
            category = valid_categories[-1]
        else:
            category = random.choice(valid_categories)
        existing_item = order[category]
        
        # Create copy with same size (duplicate)
        new_item = copy.deepcopy(existing_item)
        new_item = self.ensure_item_fields(new_item, category)
        
        # Determine target reference type
        target_explicit = template.get('target_item') == 'explicit'
        
        # Handle size inclusion
        size_pattern = template.get('size_pattern', '')
        if size_pattern == 'flexible':
            if include_size is None:
                # Fallback to random (not recommended for production)
                include_size = random.choice([True, False])
            # else: use the provided value
        else:
            # For non-flexible templates (e.g., with {size} placeholder), always include
            include_size = True
        
        # Build template values
        filter_ambig = template.get('filter_ambiguous_alts', False)
        template_values = self._build_template_values(
            existing_item, category, target_explicit,
            include_size=include_size, filter_ambiguous=filter_ambig,
        )
        
        return {
            'type': 'add_existing_same_size',
            'category': category,
            'existing_item': existing_item,
            'target_item': existing_item,  # Alias for resolve_actual_dimensions
            'new_item': new_item,
            'target_explicit': target_explicit,
            'include_size': include_size,
            'size_pattern': size_pattern,
            'template_values': template_values,
            # For resolve_actual_dimensions in dimension_utils.py
            'generation_choices': {'size_explicit': include_size},
        }
    
    def get_edit_params(self, amendment_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get edit_params for add operation.
        
        Returns:
            {
                'operation': 'add',
                'item': {...}
            }
        """
        return {
            'operation': 'add',
            'item': amendment_data['new_item']
        }
    
    def _build_template_values(
        self,
        item: Dict[str, Any],
        category: str,
        target_explicit: bool,
        include_size: bool = True,
        filter_ambiguous: bool = False,
    ) -> Dict[str, Any]:
        """Build the template placeholder values."""
        values = {}
        
        values['name'] = item['name']
        
        if item.get('size'):
            values['size'] = self.format_size_with_name(item['size'])
            values['item_template'] = f"{values['size']} {item['name']}"
        else:
            values['item_template'] = item['name']
        
        if include_size and item.get('size'):
            size_str = self.format_size_with_name(item['size'])
            values['item_with_article'] = f"another {size_str} {item['name']}"
        else:
            values['item_with_article'] = f"another {item['name']}"
        
        alt_name = self.get_alternative_name(item, filter_ambiguous=filter_ambiguous)
        values.update(self.build_indirect_ref(item, alt_name))
        
        values['that_those'] = "those" if self._is_plural_item(item['name']) else "that"
        
        return values


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    generator = AddExistingSameSizeGenerator()
    
    order = {
        'main': {'name': 'Big Mac', 'category': 'main', 'size': '', 'modifications': []},
        'side': {'name': 'fries', 'category': 'side', 'size': 'medium', 'modifications': []},
        'drink': {'name': 'Coca-Cola', 'category': 'drink', 'size': 'large', 'modifications': []},
    }
    
    # Test with flexible template - BOTH versions
    template = {
        'index': 1,
        'template': "I'd like to change my order. I want to add {item_with_article}.",
        'amendment_type': 'add_existing_same_size',
        'target_item': 'explicit',
        'new_item_size': 'depends',
        'size_pattern': 'flexible',
    }
    
    print("=== Testing flexible template with BOTH include_size values ===\n")
    
    # Version 1: include_size=True
    result_with = generator.generate_amendment(order, template, include_size=True)
    if result_with:
        utterance = generator.fill_template(template['template'], result_with['template_values'])
        print(f"include_size=True:")
        print(f"  Utterance: {utterance}")
        print(f"  new_item_size will be: explicit\n")
    
    # Version 2: include_size=False
    result_without = generator.generate_amendment(order, template, include_size=False)
    if result_without:
        utterance = generator.fill_template(template['template'], result_without['template_values'])
        print(f"include_size=False:")
        print(f"  Utterance: {utterance}")
        item_has_size = result_without['existing_item'].get('size') is not None
        print(f"  new_item_size will be: {'implicit' if item_has_size else 'N/A'}")

"""
Delete amendment generator.

Handles: Customer removes an item from the order.
Edit operation: delete

Sampling Logic:
---------------
- Category: Random from categories that have an item in the order.
  If template has {size} placeholder, only categories with sized items are valid.

- Size inclusion in item_with_article: Random 50/50.
  This is purely stylistic for delete - doesn't affect inference since nothing new is added.
  Examples: "remove the large Coke" vs "remove the Coke" (both valid, same inference)

- Dimensions:
  - target_item: explicit or implicit__indirect (from template)
  - new_item_size: Always N/A (nothing being added, no new values to infer)
"""

import random
from typing import Dict, Optional, Any

from .base import BaseAmendmentGenerator


class DeleteGenerator(BaseAmendmentGenerator):
    """Generator for delete amendments."""
    
    @property
    def amendment_type(self) -> str:
        return 'delete'
    
    def get_required_item_properties(self, template: Dict[str, Any]) -> Dict[str, Any]:
        """
        Delete has no special item requirements.
        
        target_item can be explicit or implicit - determined by template.
        new_item_size is always N/A (nothing being added).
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
        template: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """
        Generate a delete amendment.
        
        Args:
            order: The original order dict
            template: Template dict from repository
            
        Returns:
            Amendment data dict with target_item and template_values
        """
        constraints = self.get_required_item_properties(template)
        
        # Get valid categories
        require_size = constraints.get('has_size', False)
        valid_categories = self.get_valid_categories(order, require_size=require_size)
        
        if not valid_categories:
            return None
        
        # Pick a random category and item
        category = random.choice(valid_categories)
        target_item = order[category]
        
        # Determine if target reference is explicit or implicit
        target_explicit = template.get('target_item') == 'explicit'
        
        # Build template values
        template_values = self._build_template_values(target_item, category, target_explicit)
        
        return {
            'type': 'delete',
            'category': category,
            'target_item': target_item,
            'target_explicit': target_explicit,
            'template_values': template_values,
        }
    
    def get_edit_params(self, amendment_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get edit_params for delete operation.
        
        Returns:
            {
                'operation': 'delete',
                'target': {'category': ..., 'name': ...}
            }
        """
        return {
            'operation': 'delete',
            'target': {
                'category': amendment_data['category'],
                'name': amendment_data['target_item']['name']
            }
        }
    
    def _build_template_values(
        self,
        item: Dict[str, Any],
        category: str,
        target_explicit: bool
    ) -> Dict[str, Any]:
        """Build the template placeholder values."""
        values = {}
        
        # Always provide name and item_template (some templates use these)
        values['name'] = item['name']
        if item.get('size'):
            values['size'] = item['size']
            values['item_template'] = f"{item['size']} {item['name']}"
        else:
            values['item_template'] = item['name']
        
        # For delete, randomly include size or not (50/50) - doesn't affect inference
        include_size = random.choice([True, False])
        values['item_with_article'] = self.format_item_with_article(item, definite=True, include_size=include_size)
        
        # Always provide indirect reference (for implicit templates)
        alt_name = self.get_alternative_name(item)
        values.update(self.build_indirect_ref(item, alt_name))
        
        return values


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    # Quick test
    generator = DeleteGenerator()
    
    order = {
        'main': {'name': 'Big Mac', 'category': 'main', 'size': '', 'modifications': []},
        'side': {'name': 'fries', 'category': 'side', 'size': 'medium', 'modifications': []},
        'drink': {'name': 'Coca-Cola', 'category': 'drink', 'size': 'large', 'modifications': []},
    }
    
    # Mock template
    template = {
        'index': 1,
        'template': "Actually, remove {item_with_article}.",
        'amendment_type': 'delete',
        'target_item': 'explicit',
        'new_item_size': 'N/A',
        'amendment_offer_breakdown': 'requires_inference',
        'amendment_type_value': 'explicit',
    }
    
    result = generator.generate_amendment(order, template)
    if result:
        print("Amendment data:")
        print(f"  Type: {result['type']}")
        print(f"  Category: {result['category']}")
        print(f"  Target: {result['target_item']['name']}")
        print(f"  Template values: {result['template_values']}")
        
        edit_params = generator.get_edit_params(result)
        print(f"\nEdit params: {edit_params}")
        
        utterance = generator.fill_template(template['template'], result['template_values'])
        print(f"\nUtterance: {utterance}")


"""
Add New amendment generator.

Handles: Customer adds an item NOT already in the order.
Edit operation: add

Sampling Logic:
---------------
- Category: Weighted sampling (main 35%, side 10%, drink 30%, dessert 25%)
  Sides are weighted lower because they have fewer unique items, leading to repetition.
  
- Item: Random item from category, excluding any item already in order for that category.

- Dimensions:
  - target_item: Always N/A (no existing target to reference)
  - new_item_size: Always explicit (new item is stated directly in utterance)
"""

import random
from typing import Dict, Optional, Any

from .base import BaseAmendmentGenerator
from order_system.menu_lookups import sample_item


class AddNewGenerator(BaseAmendmentGenerator):
    """Generator for add_new amendments."""
    
    @property
    def amendment_type(self) -> str:
        return 'add_new'
    
    def get_required_item_properties(self, template: Dict[str, Any]) -> Dict[str, Any]:
        """
        Add new has no special item requirements.
        
        target_item is always N/A (no existing target).
        new_item_size is always explicit (new item stated directly).
        """
        return {}  # No constraints on existing order
    
    def generate_amendment(
        self,
        order: Dict[str, Any],
        template: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """
        Generate an add_new amendment.
        
        Args:
            order: The original order dict
            template: Template dict from repository
            
        Returns:
            Amendment data dict with new_item and template_values
        """
        # Pick a category with weighted sampling (sides have fewer unique items)
        categories = ['main', 'side', 'drink', 'dessert']
        weights = [0.35, 0.10, 0.30, 0.25]  # main 35%, side 10%, drink 30%, dessert 25%
        category = random.choices(categories, weights=weights, k=1)[0]
        
        # Restrict to items different from what's already there
        restricted = []
        if category in order and order[category] is not None:
            restricted = [order[category]['name']]
        
        # Sample a new item
        new_item = sample_item(category, restricted=restricted)
        
        # Ensure all required fields
        new_item = self.ensure_item_fields(new_item, category)
        
        # Build template values
        template_values = self._build_template_values(new_item)
        
        return {
            'type': 'add_new',
            'category': category,
            'new_item': new_item,
            'template_values': template_values,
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
    
    def _build_template_values(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Build the template placeholder values."""
        values = {
            'name': item['name'],
        }
        
        if item.get('size'):
            values['size'] = item['size']
            values['item_template'] = f"{item['size']} {item['name']}"
        else:
            values['item_template'] = item['name']
        
        values['item_with_article'] = self.format_item_with_article(item, definite=False)
        
        return values


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    generator = AddNewGenerator()
    
    order = {
        'main': {'name': 'Big Mac', 'category': 'main', 'size': '', 'modifications': []},
        'side': {'name': 'fries', 'category': 'side', 'size': 'medium', 'modifications': []},
    }
    
    template = {
        'index': 1,
        'template': "And I'll also have {item_with_article}.",
        'amendment_type': 'add_new',
        'target_item': 'N/A',
        'new_item_size': 'explicit',
    }
    
    result = generator.generate_amendment(order, template)
    if result:
        print("Amendment data:")
        print(f"  Type: {result['type']}")
        print(f"  Category: {result['category']}")
        print(f"  New item: {result['new_item']}")
        
        edit_params = generator.get_edit_params(result)
        print(f"\nEdit params: {edit_params}")
        
        utterance = generator.fill_template(template['template'], result['template_values'])
        print(f"\nUtterance: {utterance}")


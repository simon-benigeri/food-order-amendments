"""
Add Existing Different Size amendment generator.

Handles: Customer adds another of an item already in the order, different size.
Edit operation: add

Sampling Logic:
---------------
- Category: Random from categories that have an item WITH a size in the order.
  (Items without sizes cannot have "different size" variants.)

- New size:
  - new_item_size=explicit: Random from available_sizes, excluding the current size.
  - new_item_size=implicit__up: One size larger than the anchor (anchor forced to medium).
  - new_item_size=implicit__down: One size smaller than the anchor (anchor forced to medium).

- Dimensions:
  - target_item: explicit or implicit (from template, refers to existing item)
  - new_item_size: explicit, implicit__up, or implicit__down
"""

import copy
import random
from typing import Dict, Optional, Any

from .base import BaseAmendmentGenerator
from order_system.menu_lookups import get_available_sizes, get_all_available_sizes


class AddExistingDifferentSizeGenerator(BaseAmendmentGenerator):
    """Generator for add_existing_different_size amendments."""
    
    @property
    def amendment_type(self) -> str:
        return 'add_existing_different_size'
    
    def get_required_item_properties(self, template: Dict[str, Any]) -> Dict[str, Any]:
        """
        Add existing different size requires an item WITH size.
        """
        return {'has_size': True}
    
    def generate_amendment(
        self,
        order: Dict[str, Any],
        template: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """
        Generate an add_existing_different_size amendment.
        
        Args:
            order: The original order dict
            template: Template dict from repository
            
        Returns:
            Amendment data dict with existing_item, new_item, template_values
        """
        nis_type = template.get('new_item_size', 'explicit')
        is_directional = nis_type in ('implicit__up', 'implicit__down')

        # Must pick item with size
        valid_categories = self.get_valid_categories(order, require_size=True)
        if not valid_categories:
            return None
        
        if template.get('recency_heuristic'):
            category = valid_categories[-1]
        else:
            category = random.choice(valid_categories)
        existing_item = order[category]
        
        if is_directional:
            all_sizes = get_all_available_sizes(existing_item)
            if len(all_sizes) < 3:
                return None
            existing_item['size'] = all_sizes[1]  # force anchor to medium
            if nis_type == 'implicit__up':
                new_size = all_sizes[2]
            else:
                new_size = all_sizes[0]
        else:
            available_sizes = get_available_sizes(existing_item)
            if not available_sizes or len(available_sizes) <= 1:
                return None
            other_sizes = [s for s in available_sizes if s != existing_item['size']]
            if not other_sizes:
                return None
            new_size = random.choice(other_sizes)
        
        # Create copy with different size
        new_item = copy.deepcopy(existing_item)
        new_item['size'] = new_size
        new_item = self.ensure_item_fields(new_item, category)
        
        # Determine target reference type
        target_explicit = template.get('target_item') == 'explicit'
        
        # Build template values
        filter_ambig = template.get('filter_ambiguous_alts', False)
        template_values = self._build_template_values(
            existing_item, new_item, category, target_explicit,
            filter_ambiguous=filter_ambig,
        )
        
        return {
            'type': 'add_existing_different_size',
            'category': category,
            'existing_item': existing_item,
            'target_item': existing_item,  # Alias for resolve_actual_dimensions
            'new_item': new_item,
            'target_explicit': target_explicit,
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
    
    def _build_template_values(
        self,
        existing_item: Dict[str, Any],
        new_item: Dict[str, Any],
        category: str,
        target_explicit: bool,
        filter_ambiguous: bool = False,
    ) -> Dict[str, Any]:
        """Build the template placeholder values."""
        standalone_new_size = self.format_size_standalone(new_item['size'])
        size_with_name = self.format_size_with_name(existing_item['size'])
        
        values = {
            'name': existing_item['name'],
            'size': standalone_new_size,
            'new_size': standalone_new_size,
            'item_template': f"{size_with_name} {existing_item['name']}",
        }
        
        if target_explicit:
            values['item_with_article'] = self.format_item_with_article(new_item, definite=False)
        else:
            alt_name = self.get_alternative_name(existing_item, filter_ambiguous=filter_ambiguous)
            values.update(self.build_indirect_ref(existing_item, alt_name))
        
        values['new_item_with_article'] = self.format_item_with_article(new_item, definite=False)
        
        values['that_those'] = "those" if self._is_plural_item(existing_item['name']) else "that"
        
        return values


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    generator = AddExistingDifferentSizeGenerator()
    
    order = {
        'main': {'name': 'Big Mac', 'category': 'main', 'size': '', 'modifications': []},
        'side': {'name': 'fries', 'category': 'side', 'size': 'medium', 'modifications': []},
        'drink': {'name': 'Coca-Cola', 'category': 'drink', 'size': 'large', 'modifications': []},
    }
    
    template = {
        'index': 1,
        'template': "Also give me {new_item_with_article}.",
        'amendment_type': 'add_existing_different_size',
        'target_item': 'explicit',
        'new_item_size': 'explicit',
    }
    
    result = generator.generate_amendment(order, template)
    if result:
        print("Amendment data:")
        print(f"  Existing: {result['existing_item']['name']} ({result['existing_item']['size']})")
        print(f"  New: {result['new_item']['name']} ({result['new_item']['size']})")
        
        edit_params = generator.get_edit_params(result)
        print(f"\nEdit params: {edit_params}")
        
        utterance = generator.fill_template(template['template'], result['template_values'])
        print(f"\nUtterance: {utterance}")


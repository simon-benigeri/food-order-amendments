"""
Modify Ingredients amendment generator.

Handles: Customer modifies ingredients of an item (e.g., "no pickles").
Edit operation: modify

Sampling Logic
==============

1. Target Item Selection:
   - Only 'main' items have removable ingredients (burgers, sandwiches)
   - Item must have removable_ingredients defined in menu

2. Ingredient Selection:
   - Uses sample_ingredient_removal() to pick 1-3 ingredients
   - Formatted as modifications list: ["no pickles", "no onions"]

3. Conjunction Logic:
   - "or" for negative preferences: "no pickles or onions"
   - "and" for explicit removals: "hold the pickles and onions"
   - Determined by template pattern (don't, no, any → or; remove, hold → and)

4. Template Values:
   - {name}: Item name
   - {item_template}: Item name
   - {item_with_article}: "the Big Mac"
   - {indirect_item_reference}: "main" / "burger" / "sandwich"
   - {indirect_item_with_article}: "the main"
   - {ingredient_list}: Formatted list with conjunction

5. Dimension Notes:
   - target_item: explicit (name mentioned) or implicit__* (indirect reference)
   - target_field_value: Always explicit (modifications are always stated)
"""

import random
from typing import Dict, Optional, Any, List

from .base import BaseAmendmentGenerator
from order_system.menu_lookups import get_item_by_name
from order_system.ingredient_utils import sample_ingredient_removal, format_ingredient_list


class ModifyIngredientsGenerator(BaseAmendmentGenerator):
    """Generator for modify_ingredients amendments."""
    
    @property
    def amendment_type(self) -> str:
        return 'modify_ingredients'
    
    def get_required_item_properties(self, template: Dict[str, Any]) -> Dict[str, Any]:
        """
        Modify ingredients requires a main item with removable ingredients.
        """
        return {
            'category': 'main',
            'has_removable_ingredients': True
        }
    
    def generate_amendment(
        self,
        order: Dict[str, Any],
        template: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """
        Generate a modify_ingredients amendment.
        
        Args:
            order: The original order dict
            template: Template dict from repository
            
        Returns:
            Amendment data dict with item, ingredients, modifications, template_values
        """
        # Only main items have ingredients
        if 'main' not in order or order['main'] is None:
            return None
        
        item = order['main']
        item_data = get_item_by_name(item['name'], 'main')
        
        if not item_data or not item_data.get('removable_ingredients'):
            return None
        
        # Sample ingredients to remove
        ingredients = sample_ingredient_removal(item_data)
        if not ingredients:
            return None
        
        # Format as modifications list
        modifications = [f"no {ing}" for ing in ingredients]
        
        # Determine conjunction based on template pattern
        conjunction = self._determine_conjunction(template)
        
        # Determine target reference type
        target_explicit = template.get('target_item') == 'explicit'
        
        # Build template values
        filter_ambig = template.get('filter_ambiguous_alts', False)
        template_values = self._build_template_values(
            item, ingredients, conjunction, target_explicit,
            filter_ambiguous=filter_ambig,
        )
        
        return {
            'type': 'modify_ingredients',
            'category': 'main',
            'item': item,
            'target_item': item,  # Alias for resolve_actual_dimensions
            'ingredients': ingredients,
            'modifications': modifications,
            'target_explicit': target_explicit,
            'template_values': template_values,
        }
    
    def get_edit_params(self, amendment_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get edit_params for modify operation.
        
        Returns:
            {
                'operation': 'modify',
                'target': {'category': ..., 'name': ...},
                'changes': {'modifications': [...]}
            }
        """
        return {
            'operation': 'modify',
            'target': {
                'category': 'main',
                'name': amendment_data['item']['name']
            },
            'changes': {
                'modifications': amendment_data['modifications']
            }
        }
    
    def _determine_conjunction(self, template: Dict[str, Any]) -> str:
        """
        Determine conjunction for ingredient list based on template pattern.
        
        Uses "or" for negative preferences, "and" for explicit removal actions.
        """
        template_str = template.get('template', '')
        template_lower = template_str.lower()
        
        # Patterns that use "or"
        uses_or = (
            "don't" in template_lower or
            "no {ingredient" in template_lower or
            template_str.startswith("No ") or
            template_str.startswith("Uhm") or
            template_str.startswith("Wait") or
            template_str.startswith("Actually") or
            template_str.startswith("On second thought") or
            "any" in template_lower
        )
        
        return 'or' if uses_or else 'and'
    
    def _build_template_values(
        self,
        item: Dict[str, Any],
        ingredients: List[str],
        conjunction: str,
        target_explicit: bool,
        filter_ambiguous: bool = False,
    ) -> Dict[str, Any]:
        """Build the template placeholder values."""
        values = {}
        
        if target_explicit:
            values['name'] = item['name']
            values['item_template'] = item['name']
            values['item_with_article'] = self.format_item_with_article(item, definite=True)
        else:
            alt_name = self.get_alternative_name(item, filter_ambiguous=filter_ambiguous)
            values.update(self.build_indirect_ref(item, alt_name))
        
        values['ingredient_list'] = format_ingredient_list(ingredients, conjunction=conjunction)
        
        return values


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    generator = ModifyIngredientsGenerator()
    
    order = {
        'main': {'name': 'Big Mac', 'category': 'main', 'size': '', 'modifications': []},
        'side': {'name': 'fries', 'category': 'side', 'size': 'medium', 'modifications': []},
        'drink': {'name': 'Coke', 'category': 'drink', 'size': 'large', 'modifications': []},
    }
    
    template = {
        'index': 1,
        'template': "Make my {name} without {ingredient_list}.",
        'amendment_type': 'modify_ingredients',
        'target_item': 'explicit',
        'target_field_value': 'explicit',
    }
    
    result = generator.generate_amendment(order, template)
    if result:
        print("Amendment data:")
        print(f"  Item: {result['item']['name']}")
        print(f"  Ingredients: {result['ingredients']}")
        print(f"  Modifications: {result['modifications']}")
        
        edit_params = generator.get_edit_params(result)
        print(f"\nEdit params: {edit_params}")
        
        utterance = generator.fill_template(template['template'], result['template_values'])
        print(f"\nUtterance: {utterance}")


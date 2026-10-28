"""
Modify Size amendment generator.

Handles: Customer changes the size of an item.
Edit operation: modify

Sampling Logic
==============

1. Target Item Selection:
   - Must have a size (fries, drinks, nuggets, shakes, etc.)
   - For directional changes (up/down), item must start at middle size index
     to allow movement in either direction

2. Size Selection:
   - explicit: Pick any different size randomly
   - implicit__up: Move to next larger size (current_idx + 1)
   - implicit__down: Move to next smaller size (current_idx - 1)

3. Template Values:
   - {name}: Item name
   - {size}: Current/old size
   - {new_size}: Target size (explicit only)
   - {item_template}: "{size} {name}" format
   - {item_with_article}: "the large fries"
   - {new_item_with_article}: "a small one" / "a medium fries"
   - {indirect_item_reference}: Category-based reference ("side", "drink")
   - {indirect_item_with_article}: "the side" / "those fries" (uses "those" for plural)

4. Dimension Notes:
   - target_item: explicit (name mentioned) or implicit__* (indirect reference)
   - target_field_value: explicit (new size stated), implicit__up, implicit__down

5. Constrained Edge Case (target_item=implicit__that/not_mentioned + target_field_value=implicit__up/down):
   - Tests constraint reasoning: "Make that larger" when only one item CAN go larger
   - Target item is at medium, all other sizable items at max (up) or min (down)
   - For implicit__not_mentioned: target is the last sizable item in the order
   - For implicit__that: target is chosen randomly among sizable items
   - Always uses "that" (never "those") to keep the reference ambiguous
"""

import random
from typing import Dict, Optional, Any, List

from .base import BaseAmendmentGenerator
from order_system.menu_lookups import get_all_available_sizes


class ModifySizeGenerator(BaseAmendmentGenerator):
    """Generator for modify_size amendments."""
    
    @property
    def amendment_type(self) -> str:
        return 'modify_size'
    
    def get_required_item_properties(self, template: Dict[str, Any]) -> Dict[str, Any]:
        """
        Modify size requires an item with size.
        
        For directional changes (up/down), item must start at middle size.
        """
        constraints = {'has_size': True}
        
        tfv = template.get('target_field_value', 'explicit')
        
        if tfv in ('implicit__up', 'implicit__down'):
            # For directional changes, start at middle size (index 1)
            constraints['start_size_index'] = 1
        
        return constraints
    
    def generate_amendment(
        self,
        order: Dict[str, Any],
        template: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """
        Generate a modify_size amendment.
        
        Args:
            order: The original order dict
            template: Template dict from repository
            
        Returns:
            Amendment data dict with item, old_size, new_size, template_values
        """
        tfv_type = template.get('target_field_value', 'explicit')
        target_item_type = template.get('target_item', 'explicit')
        
        is_constrained = (
            target_item_type in ('implicit__that', 'implicit__not_mentioned')
            and tfv_type in ('implicit__up', 'implicit__down')
        )
        
        csv_constrained = template.get('is_constrained') or template.get('constrained')
        assert is_constrained == (csv_constrained in ('TRUE', True, '1', 1)), (
            f"Mismatch: is_constrained={is_constrained} but CSV is_constrained="
            f"{csv_constrained!r} for template {template.get('index')}"
        )
        
        if is_constrained:
            return self._generate_constrained_amendment(order, template)
        
        # --- Standard path (non-constrained) ---
        valid_categories = self.get_valid_categories(order, require_size=True)
        if not valid_categories:
            return None
        
        category = random.choice(valid_categories)
        item = order[category]
        
        available_sizes = get_all_available_sizes(item)
        if not available_sizes or len(available_sizes) <= 1:
            return None
        
        # For implicit directional changes (up/down), the item MUST start at middle size
        if tfv_type in ('implicit__up', 'implicit__down'):
            if len(available_sizes) < 3:
                return None
            middle_size = available_sizes[1]
            item['size'] = middle_size
            old_size = middle_size
        else:
            old_size = item['size']
        
        new_size = self._compute_new_size(available_sizes, old_size, tfv_type)
        
        if new_size is None:
            return None
        
        target_explicit = template.get('target_item') == 'explicit'
        new_size_explicit = tfv_type == 'explicit'
        
        filter_ambig = template.get('filter_ambiguous_alts', False)
        template_values = self._build_template_values(
            item, category, old_size, new_size,
            target_explicit, new_size_explicit,
            filter_ambiguous=filter_ambig,
        )
        
        return {
            'type': 'modify_size',
            'category': category,
            'item': item,
            'target_item': item,
            'old_size': old_size,
            'new_size': new_size,
            'target_explicit': target_explicit,
            'new_size_explicit': new_size_explicit,
            'template_values': template_values,
        }
    
    def _generate_constrained_amendment(
        self,
        order: Dict[str, Any],
        template: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """
        Generate a constrained size change where only one item can move in the
        given direction, forcing the model to disambiguate via constraint reasoning.
        
        Setup:
        - Target item forced to medium (can go up or down)
        - All other sizable items forced to boundary (max if up, min if down)
        - For implicit__not_mentioned: target is the last sizable item in the order
        - For implicit__that: target is chosen randomly
        """
        tfv_type = template.get('target_field_value', 'explicit')
        target_item_type = template.get('target_item', 'explicit')
        
        sizable_categories = []
        for cat in ['main', 'side', 'drink', 'dessert']:
            if cat not in order or order[cat] is None:
                continue
            item = order[cat]
            if not item.get('size'):
                continue
            sizes = get_all_available_sizes(item)
            if sizes and len(sizes) >= 3:
                sizable_categories.append(cat)
        
        if len(sizable_categories) < 2:
            return None
        
        # Pick target category
        if target_item_type == 'implicit__not_mentioned':
            target_cat = sizable_categories[-1]
        else:
            target_cat = random.choice(sizable_categories)
        
        other_cats = [c for c in sizable_categories if c != target_cat]
        target_item = order[target_cat]
        target_sizes = get_all_available_sizes(target_item)
        
        # Force target to middle size
        middle_size = target_sizes[1]
        target_item['size'] = middle_size
        old_size = middle_size
        
        # Force all other sizable items to boundary
        for cat in other_cats:
            other_item = order[cat]
            other_sizes = get_all_available_sizes(other_item)
            if tfv_type == 'implicit__up':
                other_item['size'] = other_sizes[-1]  # max
            else:
                other_item['size'] = other_sizes[0]   # min
        
        new_size = self._compute_new_size(target_sizes, old_size, tfv_type)
        if new_size is None:
            return None
        
        filter_ambig = template.get('filter_ambiguous_alts', False)
        template_values = self._build_template_values(
            target_item, target_cat, old_size, new_size,
            target_explicit=False,
            new_size_explicit=False,
            filter_ambiguous=filter_ambig,
        )
        
        return {
            'type': 'modify_size',
            'category': target_cat,
            'item': target_item,
            'target_item': target_item,
            'old_size': old_size,
            'new_size': new_size,
            'target_explicit': False,
            'new_size_explicit': False,
            'template_values': template_values,
        }
    
    def get_edit_params(self, amendment_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get edit_params for modify operation.
        
        Returns:
            {
                'operation': 'modify',
                'target': {'category': ..., 'name': ...},
                'changes': {'size': ...}
            }
        """
        return {
            'operation': 'modify',
            'target': {
                'category': amendment_data['category'],
                'name': amendment_data['item']['name']
            },
            'changes': {
                'size': amendment_data['new_size']
            }
        }
    
    def _compute_new_size(
        self,
        available_sizes: List[str],
        old_size: str,
        tfv_type: str
    ) -> Optional[str]:
        """
        Compute the new size based on target_field_value type.
        
        Args:
            available_sizes: List of sizes [small, medium, large] or [6, 10, 20]
            old_size: Current size
            tfv_type: 'explicit', 'implicit__up', or 'implicit__down'
            
        Returns:
            New size string, or None if invalid
        """
        try:
            current_idx = available_sizes.index(old_size)
        except ValueError:
            return None
        
        if tfv_type == 'implicit__up':
            # Go up one size
            if current_idx >= len(available_sizes) - 1:
                return None  # Can't go up from max
            return available_sizes[current_idx + 1]
        
        elif tfv_type == 'implicit__down':
            # Go down one size
            if current_idx <= 0:
                return None  # Can't go down from min
            return available_sizes[current_idx - 1]
        
        else:  # explicit - pick any different size
            other_sizes = [s for s in available_sizes if s != old_size]
            if not other_sizes:
                return None
            return random.choice(other_sizes)
    
    def _build_template_values(
        self,
        item: Dict[str, Any],
        category: str,
        old_size: str,
        new_size: str,
        target_explicit: bool,
        new_size_explicit: bool,
        **kwargs
    ) -> Dict[str, Any]:
        """Build the template placeholder values."""
        values = {}
        
        # Always provide name and size - implicit__that templates use {name} for clarity
        # e.g., "Make that {name} {new_size} instead" - target is implicit via "that" framing,
        # but {name} clarifies what "that" refers to. The substitution structure ("instead")
        # means the target item is implied by what we're replacing it with.
        values['name'] = item['name']
        values['size'] = self.format_size_standalone(old_size)
        values['item_template'] = f"{old_size} {item['name']}"
        
        # Build item_with_article using old size
        old_item_ref = {
            'name': item['name'],
            'size': old_size,
            'category': category
        }
        values['item_with_article'] = self.format_item_with_article(old_item_ref, definite=True)
        
        # For indirect references
        filter_ambig = kwargs.get('filter_ambiguous', False)
        alt_name = self.get_alternative_name(item, filter_ambiguous=filter_ambig)
        values.update(self.build_indirect_ref(item, alt_name))
        
        if new_size_explicit:
            values['new_size'] = self.format_size_standalone(new_size)
            
            # Build new_item_with_article
            new_item_ref = {
                'name': item['name'],
                'size': new_size,
                'category': category
            }
            values['new_item_with_article'] = self.format_item_with_article(new_item_ref, definite=False)
        
        return values


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    generator = ModifySizeGenerator()
    
    order = {
        'main': {'name': 'Big Mac', 'category': 'main', 'size': '', 'modifications': []},
        'side': {'name': 'fries', 'category': 'side', 'size': 'medium', 'modifications': []},
        'drink': {'name': 'Coke', 'category': 'drink', 'size': 'medium', 'modifications': []},
    }
    
    # Test explicit size change
    template_explicit = {
        'index': 1,
        'template': "Make my {item_template} {new_size} instead.",
        'amendment_type': 'modify_size',
        'target_item': 'explicit',
        'target_field_value': 'explicit',
    }
    
    print("=== Explicit size change ===")
    result = generator.generate_amendment(order, template_explicit)
    if result:
        print(f"  {result['old_size']} -> {result['new_size']}")
        utterance = generator.fill_template(template_explicit['template'], result['template_values'])
        print(f"  Utterance: {utterance}")
    
    # Test implicit up
    template_up = {
        'index': 2,
        'template': "Bump up my {name}.",
        'amendment_type': 'modify_size',
        'target_item': 'explicit',
        'target_field_value': 'implicit__up',
    }
    
    print("\n=== Implicit up ===")
    result = generator.generate_amendment(order, template_up)
    if result:
        print(f"  {result['old_size']} -> {result['new_size']}")
        utterance = generator.fill_template(template_up['template'], result['template_values'])
        print(f"  Utterance: {utterance}")
    
    # Test constrained edge case: implicit__that + implicit__up
    import copy
    constrained_order = {
        'main': {'name': 'Big Mac', 'category': 'main', 'size': '', 'modifications': []},
        'side': {'name': 'fries', 'category': 'side', 'size': 'medium', 'modifications': []},
        'drink': {'name': 'Coca-Cola', 'category': 'drink', 'size': 'large', 'modifications': []},
        'dessert': {'name': 'Vanilla Shake', 'category': 'dessert', 'size': 'large', 'modifications': []},
    }
    
    template_constrained_that_up = {
        'index': 90,
        'template': "Make that larger.",
        'amendment_type': 'modify_size',
        'target_item': 'implicit__that',
        'target_field_value': 'implicit__up',
    }
    
    print("\n=== Constrained: implicit__that + implicit__up ===")
    test_order = copy.deepcopy(constrained_order)
    result = generator.generate_amendment(test_order, template_constrained_that_up)
    if result:
        print(f"  Target: {result['category']} ({result['item']['name']})")
        print(f"  {result['old_size']} -> {result['new_size']}")
        utterance = generator.fill_template(template_constrained_that_up['template'], result['template_values'])
        print(f"  Utterance: {utterance}")
        print(f"  Other items after constraint setup:")
        for cat in ['side', 'drink', 'dessert']:
            if cat in test_order and cat != result['category']:
                print(f"    {cat}: {test_order[cat]['name']} ({test_order[cat]['size']})")
    else:
        print("  Failed to generate!")
    
    # Test constrained: implicit__not_mentioned + implicit__down (target = last sizable)
    template_constrained_notm_down = {
        'index': 109,
        'template': "One size smaller, please.",
        'amendment_type': 'modify_size',
        'target_item': 'implicit__not_mentioned',
        'target_field_value': 'implicit__down',
    }
    
    print("\n=== Constrained: implicit__not_mentioned + implicit__down ===")
    test_order2 = copy.deepcopy(constrained_order)
    result = generator.generate_amendment(test_order2, template_constrained_notm_down)
    if result:
        print(f"  Target: {result['category']} ({result['item']['name']}) [should be last sizable]")
        print(f"  {result['old_size']} -> {result['new_size']}")
        utterance = generator.fill_template(template_constrained_notm_down['template'], result['template_values'])
        print(f"  Utterance: {utterance}")
        print(f"  Other items after constraint setup:")
        for cat in ['side', 'drink', 'dessert']:
            if cat in test_order2 and cat != result['category']:
                print(f"    {cat}: {test_order2[cat]['name']} ({test_order2[cat]['size']})")
    else:
        print("  Failed to generate!")
    
    # Test constrained with plural item (fries) - still uses "that" to stay ambiguous
    template_constrained_that_down = {
        'index': 97,
        'template': "Make that smaller.",
        'amendment_type': 'modify_size',
        'target_item': 'implicit__that',
        'target_field_value': 'implicit__down',
    }
    
    constrained_order_plural = {
        'side': {'name': 'fries', 'category': 'side', 'size': 'medium', 'modifications': []},
        'drink': {'name': 'Coca-Cola', 'category': 'drink', 'size': 'small', 'modifications': []},
        'dessert': {'name': 'Vanilla Shake', 'category': 'dessert', 'size': 'small', 'modifications': []},
    }
    
    print("\n=== Constrained: plural item (fries) - always 'that' ===")
    test_order3 = copy.deepcopy(constrained_order_plural)
    result = generator.generate_amendment(test_order3, template_constrained_that_down)
    if result:
        print(f"  Target: {result['category']} ({result['item']['name']})")
        utterance = generator.fill_template(template_constrained_that_down['template'], result['template_values'])
        print(f"  Utterance: {utterance}")
    else:
        print("  Failed to generate!")


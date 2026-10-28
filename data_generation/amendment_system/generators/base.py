"""
Base class for amendment generators.

Each amendment type inherits from this and implements:
- get_required_item_properties()
- generate_amendment()
- get_edit_params()
"""

import copy
import random
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

_this_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(_this_dir.parent.parent))          # data_generation/
sys.path.insert(0, str(_this_dir.parent.parent.parent))   # project_root/

from order_system.menu_lookups import (
    sample_item,
    get_available_sizes,
    get_item_by_name,
    get_alternative_names,
    get_primary_names_in_category,
)
from order_system.customer_order import fill_order_template
from edit_function.edit_executor import apply_edit

from ..dimension_utils import resolve_actual_dimensions, compute_difficulty_metrics

PLURAL_ITEMS = frozenset({'fries', 'apple slices', 'nuggets', 'chicken nuggets'})


class BaseAmendmentGenerator(ABC):
    """
    Base class for all amendment generators.
    
    Subclasses must implement:
        - amendment_type: str property
        - get_required_item_properties(template) -> dict
        - generate_amendment(order, template) -> dict or None
        - get_edit_params(amendment_data) -> dict
    """
    
    @property
    @abstractmethod
    def amendment_type(self) -> str:
        """Return the amendment type string (e.g., 'delete', 'add_new')."""
        pass
    
    @abstractmethod
    def get_required_item_properties(self, template: Dict[str, Any]) -> Dict[str, Any]:
        """
        Determine what item properties are required for this template.
        
        Args:
            template: Template dict from repository
            
        Returns:
            Dict with constraints, e.g.:
            {
                'has_size': True,
                'start_size_index': 1,
                'has_removable_ingredients': True,
            }
        """
        pass
    
    @abstractmethod
    def generate_amendment(
        self,
        order: Dict[str, Any],
        template: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """
        Generate amendment data for this template.
        
        Args:
            order: The original order dict
            template: Template dict from repository
            
        Returns:
            Amendment data dict, or None if template incompatible with order.
            Must include 'template_values' for filling the template.
        """
        pass
    
    @abstractmethod
    def get_edit_params(self, amendment_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get edit_params for edit_executor.apply_edit().
        
        Args:
            amendment_data: The amendment data from generate_amendment()
            
        Returns:
            edit_params dict with 'operation' and other required fields
        """
        pass
    
    # =========================================================================
    # Shared Implementation
    # =========================================================================
    
    def generate_sample(
        self,
        order: Dict[str, Any],
        template: Dict[str, Any],
        generation_choices: Optional[Dict[str, Any]] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Generate a complete sample with all fields.
        
        Args:
            order: The original order dict
            template: Template dict from repository
            generation_choices: Optional choices (e.g., size_explicit for flexible)
            
        Returns:
            Complete sample dict, or None if generation failed
        """
        generation_choices = generation_choices or {}
        
        # 1. Generate amendment data
        amendment_data = self.generate_amendment(order, template)
        if amendment_data is None:
            return None
        
        # 2. Get edit params
        edit_params = self.get_edit_params(amendment_data)
        
        # 3. Apply edit to get updated order
        updated_order = apply_edit(order, edit_params)
        
        # 4. Fill template to create amendment utterance
        amendment_utterance = self.fill_template(
            template['template'],
            amendment_data['template_values']
        )
        
        # 5. Generate order utterance
        original_order_utterance = fill_order_template(order)
        
        # 6. Flatten to groundtruth format
        groundtruth = self.flatten_order_to_items(updated_order)
        
        # 7. Get template dimensions and resolve actual dimensions
        template_dims = self.get_template_dimensions(template)
        target_item = amendment_data.get('target_item') or amendment_data.get('item')
        replacement_item = amendment_data.get('new_item')

        # Merge the generator's actual runtime choices (e.g. size_explicit)
        # into the resolution dict so depends templates resolve correctly.
        resolution_choices = dict(generation_choices)
        resolution_choices.update(amendment_data.get('generation_choices', {}))

        actual_dims = resolve_actual_dimensions(
            template_dims, target_item, resolution_choices, replacement_item
        )
        
        return {
            'original_order': order,
            'original_order_utterance': original_order_utterance,
            'amendment_utterance': amendment_utterance,
            'updated_order': updated_order,
            'groundtruth': groundtruth,
            'edit_params': edit_params,
            'amendment_data': amendment_data,
            'template_dimensions': template_dims,
            'actual_dimensions': actual_dims,
            'metadata': {
                'amendment_type': self.amendment_type,
                'template_id': template.get('index'),
                'index_map': template.get('index_map', template.get('index')),
                'template_string': template['template'],
                'recency_heuristic': bool(template.get('recency_heuristic')),
            }
        }
    
    def fill_template(
        self,
        template_str: str,
        template_values: Dict[str, Any]
    ) -> str:
        """
        Fill template placeholders with values.
        
        Args:
            template_str: Template string with {placeholders}
            template_values: Dict of placeholder -> value
            
        Returns:
            Filled utterance string
        """
        try:
            utterance = template_str.format(**template_values)
        except KeyError as e:
            raise ValueError(f"Missing placeholder {e} in template: {template_str}")
        
        # Post-processing: capitalize after sentence-ending punctuation
        import re
        utterance = re.sub(
            r'([.!?])\s+([a-z])',
            lambda m: m.group(1) + ' ' + m.group(2).upper(),
            utterance
        )
        
        return utterance
    
    def flatten_order_to_items(self, order: Dict[str, Any]) -> Dict[str, Any]:
        """
        Convert category-based order to flat items list for groundtruth.
        
        Args:
            order: Order dict with category keys and optional 'additions'
            
        Returns:
            {'order': {'items': [...]}}
        """
        items = []
        
        # Add items from main category slots
        for category in ['main', 'side', 'drink', 'dessert']:
            if category in order and order[category] is not None:
                item = self._normalize_item_for_groundtruth(order[category])
                items.append(item)
        
        # Add items from additions list
        if 'additions' in order:
            for addition in order['additions']:
                for category, item in addition.items():
                    normalized_item = self._normalize_item_for_groundtruth(item)
                    items.append(normalized_item)
        
        return {'order': {'items': items}}
    
    def _normalize_item_for_groundtruth(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize item fields for consistent groundtruth format.
        
        Uses 'simple' format:
        - size: "" if no size (not None)
        - modifications: [] if no modifications (not None)
        """
        return {
            'name': item['name'],
            'category': item['category'],
            'size': item.get('size') if item.get('size') else "",
            'modifications': item.get('modifications') if item.get('modifications') else [],
        }
    
    def get_template_dimensions(self, template: Dict[str, Any]) -> Dict[str, Any]:
        """Extract dimension values from template metadata."""
        return {
            'amendment_offer': template.get('amendment_offer_breakdown', ''),
            'amendment_type': template.get('amendment_type_value', ''),
            'target_item': template.get('target_item', 'N/A'),
            'target_field': template.get('target_field', 'N/A'),
            'target_field_value': template.get('target_field_value', 'N/A'),
            'new_item': template.get('new_item', 'N/A'),
            'new_item_size': template.get('new_item_size', 'N/A'),
            'size_pattern': template.get('size_pattern', ''),
            # Substitute-specific
            'is_compound': template.get('is_compound', False),
            'delete_action': template.get('delete', ''),
            'add_action': template.get('add', ''),
        }
    
    # =========================================================================
    # Shared Utility Methods
    # =========================================================================
    
    def get_valid_categories(
        self,
        order: Dict[str, Any],
        require_size: bool = False,
        require_item: bool = True
    ) -> List[str]:
        """
        Get list of valid categories from order.
        
        Args:
            order: The order dict
            require_size: If True, only return categories where item has size
            require_item: If True, only return categories that have an item
            
        Returns:
            List of valid category strings
        """
        categories = []
        for cat in ['main', 'side', 'drink', 'dessert']:
            if cat not in order:
                continue
            item = order[cat]
            if require_item and item is None:
                continue
            if require_size and (item is None or not item.get('size')):
                continue
            categories.append(cat)
        return categories
    
    def format_size_standalone(self, size: str) -> str:
        """
        Format size for standalone use (e.g., "Make that {size}").
        
        Numeric sizes always get '-piece' when standalone:
        - "Make that 6-piece" ✓
        - "20-piece please" ✓
        
        Args:
            size: The size string (e.g., 'small', 'medium', '6', '10', '20')
            
        Returns:
            Formatted size string (e.g., 'small', '6-piece', '20-piece')
        """
        if size and size.isdigit():
            return f"{size}-piece"
        return size
    
    def format_size_with_name(self, size: str) -> str:
        """
        Format size when it appears next to item name (e.g., "{size} {name}").
        
        Numeric sizes are fine as-is when next to the item name:
        - "20 chicken nuggets" ✓
        - "6 chicken nuggets" ✓
        
        Args:
            size: The size string (e.g., 'small', 'medium', '6', '10', '20')
            
        Returns:
            Size string as-is (e.g., 'small', '6', '20')
        """
        return size
    
    def format_item_with_article(
        self,
        item: Dict[str, Any],
        definite: bool = False,
        include_size: bool = True
    ) -> str:
        """
        Format item with appropriate article.
        
        Args:
            item: Item dict with name, size, category
            definite: If True, use "the", else use "a"/"an"
            include_size: If True, include size in output; if False, omit size
            
        Returns:
            Formatted string like "a large Coca-Cola" or "the Big Mac" or "20 chicken nuggets"
            With include_size=False: "a Coca-Cola" or "the Big Mac"
        """
        name = item['name']
        size = item.get('size')
        
        # Only use size if include_size is True AND item has a size
        formatted_size = None
        if include_size and size:
            formatted_size = self.format_size_with_name(size)
        
        # Check for plural items (no article needed for indefinite)
        is_plural = self._is_plural_item(name)
        
        if definite:
            article = "the"
        else:
            if is_plural:
                article = ""
            elif formatted_size:
                article = "a"
            else:
                article = "an" if name[0].lower() in 'aeiou' else "a"
        
        if formatted_size:
            if article:
                return f"{article} {formatted_size} {name}"
            return f"{formatted_size} {name}"
        else:
            if article:
                return f"{article} {name}"
            return name
    
    def _is_plural_item(self, name: str) -> bool:
        """Check if item name is plural (uses module-level PLURAL_ITEMS)."""
        return any(p in name.lower() for p in PLURAL_ITEMS)
    
    def get_alternative_name(self, item: Dict[str, Any], filter_ambiguous: bool = False) -> str:
        """Get an alternative/indirect reference for an item.

        Args:
            item: Item dict with 'name' and 'category'.
            filter_ambiguous: If True, exclude alt-names that collide with
                primary names of other items in the same category.
        """
        alternatives = get_alternative_names(item['name'], item['category'])
        if filter_ambiguous:
            primary_names = get_primary_names_in_category(item['category'])
            alternatives = [a for a in alternatives if a not in primary_names or a == item['name']]
        if alternatives:
            return random.choice(alternatives)
        return item['category']

    def build_indirect_ref(self, item: Dict[str, Any], alt_name: str) -> Dict[str, str]:
        """Build indirect_item_reference and indirect_item_with_article.

        Always uses 'that'/'those' (deictic) — the reference points at an
        item already established in the order context.
        """
        article = "those" if self._is_plural_item(alt_name) else "that"

        return {
            'indirect_item_reference': alt_name,
            'indirect_item_with_article': f"{article} {alt_name}",
        }
    
    def ensure_item_fields(
        self,
        item: Dict[str, Any],
        category: str
    ) -> Dict[str, Any]:
        """Ensure item has all required fields for edit_executor."""
        return {
            'name': item['name'],
            'category': category,
            'size': item.get('size'),
            'modifications': item.get('modifications'),
        }


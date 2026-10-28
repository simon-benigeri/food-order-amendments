"""
Order System Module

This module contains the core components for generating McDonald's orders:
- mcdonalds_menu.py: Menu definitions with items, sizes, and templates
- menu_lookups.py: Helper functions for sampling menu items
- customer_order.py: Order generation and natural language utterance creation
- ingredient_utils.py: Ingredient list formatting and sampling
"""

from .mcdonalds_menu import MENU, MAIN, SIDE, DRINK, DESSERT
from .customer_order import (
    generate_order,
    generate_order_intent,
    fill_order_template,
    item_to_string,
    order_to_text,
)
from .menu_lookups import (
    sample_item,
    get_available_sizes,
    get_all_available_sizes,
    get_item_by_name,
    get_alternative_names
)
from .ingredient_utils import (
    format_ingredient_list,
    sample_ingredient_removal,
    get_ingredient_list_for_template,
)

__all__ = [
    'MENU', 'MAIN', 'SIDE', 'DRINK', 'DESSERT',
    'generate_order', 'generate_order_intent', 'fill_order_template',
    'item_to_string', 'order_to_text', 'sample_item',
    'get_available_sizes', 'get_all_available_sizes', 'get_item_by_name', 'get_alternative_names',
    'format_ingredient_list', 'sample_ingredient_removal', 
    'get_ingredient_list_for_template',
]


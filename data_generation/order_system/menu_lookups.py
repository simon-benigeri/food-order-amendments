import random
from .mcdonalds_menu import MENU

def sample_item(item_category, restricted=[]):
    """
    Sample an item from main, side, drink, dessert. 
    Restricted is list of restricted item names.
    
    For sides, uses weighted distribution: fries (70%), salad (20%), apple slices (10%)
    """
    options = [item for item in list(MENU[item_category].keys()) if item not in restricted]
    
    # Weighted sampling for sides: fries > salad > apple slices
    if item_category == "side" and not restricted:
        rand = random.random()
        if rand < 0.70:
            item_name = "fries"
        elif rand < 0.90:
            item_name = "salad"
        else:
            item_name = "apple slices"
        
        # If the weighted choice was restricted, fall back to random
        if item_name in restricted:
            item_name = random.choice(options)
    else:
        item_name = random.choice(options)
    
    selection = MENU[item_category][item_name]
    size = random.choice(selection["available_sizes"]) if selection.get("available_sizes", None) else ""
    return {"name": selection["name"], "category": item_category, "size": size, "modifications": []}

def get_available_items(item):
    """Given an item with a name and category, look up items of the same category with different names"""
    return [name for name in MENU[item["category"]] if name != item["name"]]


def get_available_sizes(item):
    """Given an item with a size s, look up the available sizes other than s"""
    available_sizes =  MENU[item["category"]][item["name"]].get("available_sizes", [])
    if available_sizes:
        return [
            size
            for size in available_sizes
            if size != item["size"]
        ]
    else:
        return available_sizes


def get_all_available_sizes(item):
    """Get all available sizes for an item (including current size)."""
    return MENU[item["category"]][item["name"]].get("available_sizes", [])
    

def get_available_modifications(item):
    """Given an item with a modification s, look up the available modifications other than s"""
    available_modifications = MENU[item["category"]][item["name"]].get("available_modifications", [])
    if available_modifications:
        return [
            modification
            for modification in available_modifications
            if modification != item["modifications"]
        ]
    else:
        return available_modifications
    

def check_available_size_changes(order):
    return [
        item_category
        for item_category, item in order.items()
        if MENU[item_category][item["name"]].get("available_sizes", None)
    ]


def check_available_modifications(order):
    return [
        item_category
        for item_category, item in order.items()
        if MENU[item_category][item["name"]].get("available_modifications", None)
    ]


def check_available_add_diff_size(order):
    return [
        item_category
        for item_category, item in order.items()
        if MENU[item_category][item["name"]].get("available_sizes", None)
    ]


def check_available_actions(order):
    dishes = list(order.keys())
    action_space = {
        "delete": dishes,
        "add_new": ["main", "side", "drink", "dessert"],
        "add_existing_same_size": dishes,
        "add_existing_diff_size": check_available_add_diff_size(order),
        "modify": check_available_modifications(order),
        "size": check_available_size_changes(order),
        "substitute": dishes,
    }
    return action_space


def get_item_by_name(item_name, category):
    """
    Look up an item by name in a specific category.
    
    Args:
        item_name: Name of the item
        category: Category to search in (main, side, drink, dessert)
        
    Returns:
        Item dictionary or None if not found
    """
    return MENU.get(category, {}).get(item_name)


def get_alternative_names(item_name, category):
    """
    Get alternative names for an item (for indirect references).
    
    Args:
        item_name: Name of the item
        category: Category of the item
        
    Returns:
        List of alternative names or empty list if none
    """
    item = get_item_by_name(item_name, category)
    if item:
        return item.get('alternative_name', [])
    return []


def get_primary_names_in_category(category):
    """Return set of primary item names in a category."""
    return set(MENU.get(category, {}).keys())


def get_ambiguous_alt_names(item_name, category):
    """Return alt-names for an item that collide with primary names of other items."""
    alts = get_alternative_names(item_name, category)
    primary = get_primary_names_in_category(category)
    return [a for a in alts if a in primary and a != item_name]
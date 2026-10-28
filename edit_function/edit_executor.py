"""
Edit Executor - Apply parametrized edit operations to orders

This module provides deterministic execution of edit operations,
separating inference (parameter extraction by LLM) from execution
(applying those parameters to the order).
"""

import copy
from typing import Dict, List, Union, Optional


def apply_edit(original_order: Dict, edit_params: Union[Dict, List[Dict]]) -> Dict:
    """
    Apply edit operation(s) to original order.
    
    Args:
        original_order: Category-based order dict with keys: main, side, drink
                       Each value is either a dict (item) or None
        edit_params: Single operation dict or list of operations
                    Each operation has:
                    - operation: "add" | "delete" | "modify" | "substitute"
                    - Additional fields depending on operation
    
    Returns:
        Updated order dict in same format as original
        
    Example original_order:
        {
            "main": {"name": "Big Mac", "size": "", "category": "main", "modifications": []},
            "side": {"name": "fries", "size": "medium", "category": "side", "modifications": []},
            "drink": {"name": "Coca-Cola", "size": "medium", "category": "drink", "modifications": []}
        }
    """
    # Make a deep copy to avoid modifying original
    updated_order = copy.deepcopy(original_order)
    
    # Handle both single operation and array of operations
    operations = edit_params if isinstance(edit_params, list) else [edit_params]
    
    # Apply each operation in sequence
    for op in operations:
        operation_type = op.get('operation')
        
        if operation_type == 'add':
            updated_order = _apply_add(updated_order, op)
        elif operation_type == 'delete':
            updated_order = _apply_delete(updated_order, op)
        elif operation_type == 'modify':
            updated_order = _apply_modify(updated_order, op)
        elif operation_type == 'substitute':
            updated_order = _apply_substitute(updated_order, op)
        else:
            raise ValueError(f"Unknown operation type: {operation_type}")
    
    return updated_order


def _apply_add(order: Dict, op: Dict) -> Dict:
    """
    Add an item to the order.
    
    Operation format:
        {
            "operation": "add",
            "item": {
                "name": "cheeseburger",
                "size": "",
                "category": "main",
                "modifications": []
            }
        }
    """
    item = op['item']
    category = item['category']
    
    # Check if category slot is empty
    if order.get(category) is None:
        # Simple case: slot is empty, just add
        order[category] = item
    else:
        # Slot is occupied: add to 'additions' list
        if 'additions' not in order:
            order['additions'] = []
        
        # Wrap item in category dict for additions list
        order['additions'].append({category: item})
    
    return order


def _apply_delete(order: Dict, op: Dict) -> Dict:
    """
    Delete an item from the order.
    
    Operation format:
        {
            "operation": "delete",
            "target": {
                "category": "main",
                "name": "Big Mac"  # Optional: for validation
            }
        }
    """
    target = op['target']
    category = target['category']
    
    # Simple case: delete from main category slot
    if category in order and order[category] is not None:
        # Optionally validate name matches
        if 'name' in target:
            current_name = order[category].get('name', '').lower()
            target_name = target['name'].lower()
            if current_name != target_name:
                # Try to find in additions
                if 'additions' in order:
                    order['additions'] = [
                        addition for addition in order['additions']
                        if not (category in addition and 
                               addition[category].get('name', '').lower() == target_name)
                    ]
                    # Clean up empty additions list
                    if not order['additions']:
                        del order['additions']
                return order
        
        # Delete from main slot
        order[category] = None
    
    # Also check in additions
    if 'additions' in order:
        order['additions'] = [
            addition for addition in order['additions']
            if not (category in addition and 
                   (('name' not in target) or 
                    addition[category].get('name', '').lower() == target.get('name', '').lower()))
        ]
        # Clean up empty additions list
        if not order['additions']:
            del order['additions']
    
    return order


def _apply_modify(order: Dict, op: Dict) -> Dict:
    """
    Modify an item's size and/or modifications.
    
    Operation format:
        {
            "operation": "modify",
            "target": {
                "category": "drink",
                "name": "Coca-Cola"  # Optional
            },
            "changes": {
                "size": "large",  # Optional
                "modifications": ["no pickles", "no onions"]  # Optional
            }
        }
    """
    target = op['target']
    changes = op['changes']
    category = target['category']
    
    # Find the item to modify
    item = None
    location = None  # 'main' or ('additions', index)
    
    # Check main category slot
    if category in order and order[category] is not None:
        if 'name' not in target or order[category].get('name', '').lower() == target['name'].lower():
            item = order[category]
            location = 'main'
    
    # Check additions if not found
    if item is None and 'additions' in order:
        for i, addition in enumerate(order['additions']):
            if category in addition:
                if 'name' not in target or addition[category].get('name', '').lower() == target['name'].lower():
                    item = addition[category]
                    location = ('additions', i)
                    break
    
    if item is None:
        raise ValueError(f"Item not found: {target}")
    
    # Apply changes
    if 'size' in changes:
        item['size'] = changes['size']
    
    if 'modifications' in changes:
        # Replace modifications (model should output full list)
        item['modifications'] = changes['modifications']
    
    # Update in order
    if location == 'main':
        order[category] = item
    else:
        additions_index = location[1]
        order['additions'][additions_index][category] = item
    
    return order


def _apply_substitute(order: Dict, op: Dict) -> Dict:
    """
    Substitute one item with another (atomic operation).
    
    Operation format:
        {
            "operation": "substitute",
            "target": {
                "category": "main",
                "name": "Big Mac"  # Optional
            },
            "new_item": {
                "name": "cheeseburger",
                "size": "",
                "category": "main",
                "modifications": []
            }
        }
    """
    # Delete the old item
    order = _apply_delete(order, {'operation': 'delete', 'target': op['target']})
    
    # Add the new item
    order = _apply_add(order, {'operation': 'add', 'item': op['new_item']})
    
    return order


# =============================================================================
# Order Format Conversion Utilities
# =============================================================================

CATEGORY_ORDER = ['main', 'side', 'drink', 'dessert']


def category_order_to_items(order: Dict) -> Dict:
    """
    Convert category-based order (executor format) to eval-compatible flat items format.
    
    Args:
        order: {"main": item_dict, "side": item_dict, ..., "additions": [{cat: item}, ...]}
    
    Returns:
        {"order": {"items": [item_dict, ...]}}
    """
    items = []
    for cat in CATEGORY_ORDER:
        if cat in order and order[cat] is not None:
            items.append(order[cat])
    for addition in order.get('additions', []):
        for cat_key, item in addition.items():
            items.append(item)
    return {"order": {"items": items}}


def items_to_category_order(items_order: Dict) -> Dict:
    """
    Convert flat items format to category-based order (executor format).
    
    Args:
        items_order: {"order": {"items": [item_dict, ...]}}
    
    Returns:
        {"main": item_dict, "side": item_dict, ..., "additions": [{cat: item}, ...]}
    """
    order = {cat: None for cat in CATEGORY_ORDER}
    additions = []
    for item in items_order.get("order", {}).get("items", []):
        cat = item.get("category", "main")
        if order.get(cat) is None:
            order[cat] = item
        else:
            additions.append({cat: item})
    if additions:
        order["additions"] = additions
    return order


def validate_edit_params(edit_params: Union[Dict, List[Dict]]) -> bool:
    """
    Validate edit parameters schema.
    
    Returns:
        True if valid, raises ValueError if invalid
    """
    operations = edit_params if isinstance(edit_params, list) else [edit_params]
    
    for op in operations:
        if 'operation' not in op:
            raise ValueError("Missing 'operation' field")
        
        operation_type = op['operation']
        
        if operation_type == 'add':
            if 'item' not in op:
                raise ValueError("'add' operation requires 'item' field")
            _validate_item(op['item'])
        
        elif operation_type == 'delete':
            if 'target' not in op:
                raise ValueError("'delete' operation requires 'target' field")
            _validate_target(op['target'])
        
        elif operation_type == 'modify':
            if 'target' not in op:
                raise ValueError("'modify' operation requires 'target' field")
            if 'changes' not in op:
                raise ValueError("'modify' operation requires 'changes' field")
            _validate_target(op['target'])
            _validate_changes(op['changes'])
        
        elif operation_type == 'substitute':
            if 'target' not in op:
                raise ValueError("'substitute' operation requires 'target' field")
            if 'new_item' not in op:
                raise ValueError("'substitute' operation requires 'new_item' field")
            _validate_target(op['target'])
            _validate_item(op['new_item'])
        
        else:
            raise ValueError(f"Unknown operation type: {operation_type}")
    
    return True


def _validate_item(item: Dict) -> None:
    """Validate item structure."""
    required = ['name', 'category']
    for field in required:
        if field not in item:
            raise ValueError(f"Item missing required field: {field}")


def _validate_target(target: Dict) -> None:
    """Validate target structure."""
    if 'category' not in target:
        raise ValueError("Target missing required field: category")


def _validate_changes(changes: Dict) -> None:
    """Validate changes structure."""
    if not changes:
        raise ValueError("Changes cannot be empty")
    if 'size' not in changes and 'modifications' not in changes:
        raise ValueError("Changes must include 'size' and/or 'modifications'")


# =============================================================================
# Testing / Examples
# =============================================================================

if __name__ == "__main__":
    # Example 1: Simple delete
    print("=" * 80)
    print("Example 1: Delete")
    print("=" * 80)
    
    original = {
        "main": {"name": "Big Mac", "size": "", "category": "main", "modifications": []},
        "side": {"name": "fries", "size": "medium", "category": "side", "modifications": []},
        "drink": {"name": "Coca-Cola", "size": "medium", "category": "drink", "modifications": []}
    }
    
    edit = {
        "operation": "delete",
        "target": {"category": "main", "name": "Big Mac"}
    }
    
    result = apply_edit(original, edit)
    print(f"Original: {original['main']}")
    print(f"After delete: {result['main']}")
    print()
    
    # Example 2: Modify size
    print("=" * 80)
    print("Example 2: Modify size")
    print("=" * 80)
    
    original = {
        "main": {"name": "Big Mac", "size": "", "category": "main", "modifications": []},
        "side": {"name": "fries", "size": "medium", "category": "side", "modifications": []},
        "drink": {"name": "Coca-Cola", "size": "medium", "category": "drink", "modifications": []}
    }
    
    edit = {
        "operation": "modify",
        "target": {"category": "drink", "name": "Coca-Cola"},
        "changes": {"size": "large"}
    }
    
    result = apply_edit(original, edit)
    print(f"Original drink size: {original['drink']['size']}")
    print(f"After modify: {result['drink']['size']}")
    print()
    
    # Example 3: Substitute
    print("=" * 80)
    print("Example 3: Substitute")
    print("=" * 80)
    
    original = {
        "main": {"name": "Big Mac", "size": "", "category": "main", "modifications": []},
        "side": {"name": "fries", "size": "medium", "category": "side", "modifications": []},
        "drink": {"name": "Coca-Cola", "size": "medium", "category": "drink", "modifications": []}
    }
    
    edit = {
        "operation": "substitute",
        "target": {"category": "main", "name": "Big Mac"},
        "new_item": {"name": "cheeseburger", "size": "", "category": "main", "modifications": []}
    }
    
    result = apply_edit(original, edit)
    print(f"Original main: {original['main']['name']}")
    print(f"After substitute: {result['main']['name']}")
    print()
    
    # Example 4: Add (to empty slot)
    print("=" * 80)
    print("Example 4: Add to empty slot")
    print("=" * 80)
    
    original = {
        "main": {"name": "Big Mac", "size": "", "category": "main", "modifications": []},
        "side": None,
        "drink": {"name": "Coca-Cola", "size": "medium", "category": "drink", "modifications": []}
    }
    
    edit = {
        "operation": "add",
        "item": {"name": "fries", "size": "large", "category": "side", "modifications": []}
    }
    
    result = apply_edit(original, edit)
    print(f"Original side: {original['side']}")
    print(f"After add: {result['side']}")
    print()
    
    # Example 5: Add (to occupied slot - creates additions)
    print("=" * 80)
    print("Example 5: Add to occupied slot")
    print("=" * 80)
    
    original = {
        "main": {"name": "Big Mac", "size": "", "category": "main", "modifications": []},
        "side": {"name": "fries", "size": "medium", "category": "side", "modifications": []},
        "drink": {"name": "Coca-Cola", "size": "medium", "category": "drink", "modifications": []}
    }
    
    edit = {
        "operation": "add",
        "item": {"name": "cheeseburger", "size": "", "category": "main", "modifications": []}
    }
    
    result = apply_edit(original, edit)
    print(f"Original main: {original['main']['name']}")
    print(f"After add main: {result['main']['name']}")
    print(f"Additions: {result.get('additions', [])}")
    print()
    
    # Example 6: Decomposed substitute (delete + add)
    print("=" * 80)
    print("Example 6: Decomposed substitute")
    print("=" * 80)
    
    original = {
        "main": {"name": "Big Mac", "size": "", "category": "main", "modifications": []},
        "side": {"name": "fries", "size": "medium", "category": "side", "modifications": []},
        "drink": {"name": "Coca-Cola", "size": "medium", "category": "drink", "modifications": []}
    }
    
    edits = [
        {"operation": "delete", "target": {"category": "main", "name": "Big Mac"}},
        {"operation": "add", "item": {"name": "cheeseburger", "size": "", "category": "main", "modifications": []}}
    ]
    
    result = apply_edit(original, edits)
    print(f"Original main: {original['main']['name']}")
    print(f"After delete+add: {result['main']['name']}")
    print()
    
    # Example 7: Modify ingredients
    print("=" * 80)
    print("Example 7: Modify ingredients")
    print("=" * 80)
    
    original = {
        "main": {"name": "Big Mac", "size": "", "category": "main", "modifications": []},
        "side": {"name": "fries", "size": "medium", "category": "side", "modifications": []},
        "drink": {"name": "Coca-Cola", "size": "medium", "category": "drink", "modifications": []}
    }
    
    edit = {
        "operation": "modify",
        "target": {"category": "main", "name": "Big Mac"},
        "changes": {"modifications": ["no pickles", "no onions"]}
    }
    
    result = apply_edit(original, edit)
    print(f"Original modifications: {original['main']['modifications']}")
    print(f"After modify: {result['main']['modifications']}")
    print()
    
    print("=" * 80)
    print("All examples completed successfully!")
    print("=" * 80)


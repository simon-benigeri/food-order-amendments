"""
Evaluation utilities for comparing order JSON structures.

This module provides functions to normalize, compare and evaluate order data
with support for list-based modifications.

Expected ground truth format:
{
  "order": {
    "items": [
      {
        "name": "str",
        "size": "str" or null,
        "category": "str",
        "modifications": ["str", ...] or null
      },
      ...
    ]
  }
}
"""

def normalize_json(json_data, forgive=False, sort_modifications=True):
    """
    Normalize JSON data by converting keys and string values to lowercase,
    stripping whitespace, and handling empty values.
    
    Args:
        json_data: The JSON data to normalize (dict, list, str, or other)
        forgive: If True, convert common "empty" string values to None
        sort_modifications: If True, sort 'modifications' lists for consistent comparison
        
    Returns:
        Normalized JSON data
    """
    if isinstance(json_data, dict):
        # Convert keys and values to lowercase and strip
        normalized_dict = {}
        for k, v in json_data.items():
            key = k.lower()
            # Special handling for 'modifications' key - sort the list
            if key == "modifications" and isinstance(v, list) and sort_modifications:
                sorted_mods = sorted([normalize_json(item, forgive, sort_modifications) for item in v])
                # Convert empty list to None for consistent comparison
                normalized_dict[key] = None if not sorted_mods else sorted_mods
            else:
                normalized_dict[key] = normalize_json(v, forgive, sort_modifications)
        # Check if the dictionary is empty and replace it with None
        return None if not normalized_dict else normalized_dict
        
    elif isinstance(json_data, list):
        # Recursively apply the conversion to list elements
        normalized_list = [normalize_json(item, forgive, sort_modifications) for item in json_data]
        # Check if the list is empty and replace it with None
        return None if not normalized_list else normalized_list
        
    elif isinstance(json_data, str):
        # Convert string values to lowercase and strip
        normalized_value = json_data.lower().strip()
        
        if forgive:
            # Handle common "empty" string values
            normalized_value = (
                None
                if normalized_value in ("", "null", "n/a", "na", "none")
                else normalized_value
            )
        else:
            normalized_value = None if normalized_value == "" else normalized_value
            
        return normalized_value
    else:
        # Return other data types as-is
        return json_data


def check_equal(ground_truth_data, response_data):
    """
    Check if two normalized JSON structures are equal.
    
    Args:
        ground_truth_data: Normalized ground truth data
        response_data: Normalized response data
        
    Returns:
        Boolean indicating if the structures are equal
    """
    return ground_truth_data == response_data


def sort_order(order):
    """
    Sort the items in an order dictionary.
    
    Args:
        order: A dictionary containing an 'order' key with 'items'
        
    Returns:
        The order dictionary with sorted items
    """
    order["order"]["items"] = sort_order_items(order["order"]["items"])
    return order


def sort_order_items(json_list):
    """
    Sort a list of order items by category, name, size, and modifications.
    
    Handles modifications as both lists and strings (legacy format).
    
    Args:
        json_list: List of order item dictionaries
        
    Returns:
        Sorted list of order items
    """
    def modification_key(item):
        """Convert modifications to a sortable format."""
        mods = item.get("modifications")
        if mods is None:
            return ""
        elif isinstance(mods, list):
            # Sort the list internally and join with commas for consistent comparison
            return ", ".join(sorted(str(m).lower().strip() for m in mods))
        else:
            # Handle legacy string format or unexpected types
            return str(mods).lower().strip()
    
    sorted_json_list = sorted(
        json_list,
        key=lambda x: (
            str(x.get("category", "")).lower(),
            str(x.get("name", "")).lower(),
            str(x.get("size", "")).lower(),
            modification_key(x),
        ),
    )
    return sorted_json_list


def eval_order(gt, pred, forgive=False):
    """
    Evaluate if the prediction matches the ground truth.
    First tries direct comparison, then tries comparison after sorting.
    
    Args:
        gt: Ground truth JSON data in format: {"order": {"items": [...]}}
        pred: Prediction JSON data in same format
        forgive: If True, be more lenient with empty/null values
        
    Returns:
        Boolean indicating if the prediction matches the ground truth
    """
    gt_normalized = normalize_json(gt, forgive)
    pred_normalized = normalize_json(pred, forgive)
    
    # Try direct comparison first
    equal = check_equal(gt_normalized, pred_normalized)
    if equal:
        return equal
        
    # If direct comparison fails, try sorting and comparing
    try:
        equal = check_equal(sort_order(gt_normalized), sort_order(pred_normalized))
        return equal
    except Exception:
        # If sorting fails, return False
        return False


def validate_groundtruth_format(gt):
    """
    Validate that the ground truth has the expected format.
    
    Args:
        gt: Ground truth dictionary
        
    Returns:
        Tuple of (is_valid: bool, error_message: str or None)
    """
    if not isinstance(gt, dict):
        return False, "Ground truth must be a dictionary"
    
    if "order" not in gt:
        return False, "Ground truth missing 'order' key"
    
    if not isinstance(gt["order"], dict):
        return False, "'order' must be a dictionary"
    
    if "items" not in gt["order"]:
        return False, "Ground truth missing 'items' key in 'order'"
    
    if not isinstance(gt["order"]["items"], list):
        return False, "'items' must be a list"
    
    # Validate each item
    for idx, item in enumerate(gt["order"]["items"]):
        if not isinstance(item, dict):
            return False, f"Item {idx} is not a dictionary"
        
        required_fields = ["name", "category"]
        for field in required_fields:
            if field not in item:
                return False, f"Item {idx} missing required field '{field}'"
        
        # Validate modifications if present
        if "modifications" in item and item["modifications"] is not None:
            if not isinstance(item["modifications"], list):
                return False, f"Item {idx} 'modifications' must be a list or null, got {type(item['modifications'])}"
    
    return True, None


if __name__ == "__main__":
    # Test cases
    print("=" * 80)
    print("Testing eval_order with list-based modifications")
    print("=" * 80)
    print("\nNote: All tests use forgive=False (strict mode)")
    print("  - Requires proper JSON nulls, not string 'null'")
    print("  - Recommended for LLM evaluation")
    print("  - Use forgive=True only for analysis of format errors")
    print("=" * 80)
    
    # Test 1: Exact match
    gt1 = {
        "order": {
            "items": [
                {"name": "McChicken", "size": None, "category": "main", "modifications": ["no lettuce"]},
                {"name": "Sprite", "size": "large", "category": "drink", "modifications": None}
            ]
        }
    }
    pred1 = gt1.copy()
    result1 = eval_order(gt1, pred1)
    print(f"\nTest 1 (exact match): {result1}")
    assert result1 == True, "Test 1 failed"
    
    # Test 2: Order matters (should still match after sorting)
    gt2 = {
        "order": {
            "items": [
                {"name": "McChicken", "size": None, "category": "main", "modifications": ["no lettuce"]},
                {"name": "Sprite", "size": "large", "category": "drink", "modifications": None}
            ]
        }
    }
    pred2 = {
        "order": {
            "items": [
                {"name": "Sprite", "size": "large", "category": "drink", "modifications": None},
                {"name": "McChicken", "size": None, "category": "main", "modifications": ["no lettuce"]}
            ]
        }
    }
    result2 = eval_order(gt2, pred2)
    print(f"Test 2 (different order): {result2}")
    assert result2 == True, "Test 2 failed"
    
    # Test 3: Multiple modifications
    gt3 = {
        "order": {
            "items": [
                {"name": "Big Mac", "size": None, "category": "main", "modifications": ["no pickles", "no onions"]},
            ]
        }
    }
    pred3 = {
        "order": {
            "items": [
                {"name": "Big Mac", "size": None, "category": "main", "modifications": ["no onions", "no pickles"]},
            ]
        }
    }
    result3 = eval_order(gt3, pred3)
    print(f"Test 3 (modification order): {result3}")
    assert result3 == True, "Test 3 failed (modifications should match regardless of order)"
    
    # Test 4: Case insensitive
    gt4 = {
        "order": {
            "items": [
                {"name": "mcchicken", "size": None, "category": "MAIN", "modifications": ["NO LETTUCE"]},
            ]
        }
    }
    pred4 = {
        "order": {
            "items": [
                {"name": "McChicken", "size": None, "category": "main", "modifications": ["no lettuce"]},
            ]
        }
    }
    result4 = eval_order(gt4, pred4)
    print(f"Test 4 (case insensitive): {result4}")
    assert result4 == True, "Test 4 failed"
    
    # Test 5: Mismatch
    gt5 = {
        "order": {
            "items": [
                {"name": "McChicken", "size": None, "category": "main", "modifications": ["no lettuce"]},
            ]
        }
    }
    pred5 = {
        "order": {
            "items": [
                {"name": "Big Mac", "size": None, "category": "main", "modifications": None},
            ]
        }
    }
    result5 = eval_order(gt5, pred5)
    print(f"Test 5 (mismatch): {result5}")
    assert result5 == False, "Test 5 failed"
    
    # Test 6: Validate format
    is_valid, error = validate_groundtruth_format(gt1)
    print(f"\nTest 6 (validate format): {is_valid}, {error}")
    assert is_valid == True, "Test 6 failed"
    
    # Test 7: Demonstrate forgive parameter
    print("\n" + "=" * 80)
    print("Test 7: Demonstrating forgive parameter")
    print("=" * 80)
    
    # Ground truth with actual null
    gt7 = {
        "order": {
            "items": [
                {"name": "McChicken", "size": None, "category": "main", "modifications": None},
            ]
        }
    }
    
    # LLM incorrectly outputs string "null" instead of actual null
    pred7_string_null = {
        "order": {
            "items": [
                {"name": "McChicken", "size": "null", "category": "main", "modifications": "null"},
            ]
        }
    }
    
    result7_strict = eval_order(gt7, pred7_string_null, forgive=False)
    result7_lenient = eval_order(gt7, pred7_string_null, forgive=True)
    
    print(f"\nGround truth: size=None, modifications=None")
    print(f"LLM output:   size='null', modifications='null' (strings!)")
    print(f"\nforgive=False (strict):  {result7_strict}  ← Recommended for evaluation")
    print(f"forgive=True  (lenient): {result7_lenient}  ← Only for analysis")
    
    assert result7_strict == False, "Strict mode should reject string 'null'"
    assert result7_lenient == True, "Lenient mode should accept string 'null'"
    
    print("\n" + "=" * 80)
    print("All tests passed! ✓")
    print("=" * 80)
    print("\nRecommendation: Use forgive=False for strict JSON validation")
    print("                 Use forgive=True only to analyze format error rates")


"""
Validate edit executor against ground truth samples.

This script:
1. Loads real test samples
2. Manually creates ground truth edit parameters
3. Applies executor to original order
4. Compares result to expected updated order
5. Reports any mismatches
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from edit_function.edit_executor import apply_edit


# Ground truth edit parameters (manually created for validation)
GROUND_TRUTH_EDIT_PARAMS = {
    "DEL_001": {
        "operation": "delete",
        "target": {
            "category": "drink",
            "name": "Lemonade"
        }
    },
    "DEL_002": {
        "operation": "delete",
        "target": {
            "category": "side",
            "name": "salad"
        }
    },
    "DEL_003": {
        "operation": "delete",
        "target": {
            "category": "drink",
            "name": "Lemonade"
        }
    },
    "DEL_005": {
        "operation": "delete",
        "target": {
            "category": "main",
            "name": "quarter pounder with cheese"
        }
    },
    # Add example with implicit target
    "ADD_NEW_001": {  # Example: "I want a cheeseburger" - implicit add operation
        "operation": "add",
        "item": {
            "name": "cheeseburger",
            "size": "",
            "category": "main",
            "modifications": []
        }
    },
}


def load_test_sample(sample_id: str) -> dict:
    """Load a test sample from JSONL files."""
    # Determine amendment type from ID prefix
    if sample_id.startswith("DEL_"):
        amendment_type = "delete"
    elif sample_id.startswith("ADD_NEW_"):
        amendment_type = "add_new"
    elif sample_id.startswith("ADD_SAME_"):
        amendment_type = "add_existing_same_size"
    elif sample_id.startswith("ADD_DIFF_"):
        amendment_type = "add_existing_different_size"
    elif sample_id.startswith("SUB_"):
        amendment_type = "substitute"
    elif sample_id.startswith("MOD_SIZE_"):
        amendment_type = "modify_size"
    elif sample_id.startswith("MOD_ING_"):
        amendment_type = "modify_ingredients"
    elif sample_id.startswith("ORDER_"):
        amendment_type = "order"
    else:
        raise ValueError(f"Unknown sample ID format: {sample_id}")
    
    # Load from JSONL
    jsonl_path = Path(__file__).parent.parent / f"datasets/inference_tests/jsonl/{amendment_type}_inference_tests.jsonl"
    
    with open(jsonl_path, 'r') as f:
        for line in f:
            sample = json.loads(line)
            if sample['id'] == sample_id:
                return sample
    
    raise ValueError(f"Sample {sample_id} not found in {jsonl_path}")


def order_to_flat_items(order: dict) -> list:
    """Convert category-based order to flat list for comparison."""
    items = []
    
    # Add main category items
    for category in ['main', 'side', 'drink', 'dessert']:
        if category in order and order[category] is not None:
            items.append(order[category])
    
    # Add from additions
    if 'additions' in order:
        for addition in order['additions']:
            for category_key, item in addition.items():
                items.append(item)
    
    return items


def normalize_item(item: dict) -> dict:
    """Normalize item for comparison."""
    return {
        'name': item['name'].lower().strip(),
        'size': item.get('size'),
        'category': item['category'].lower().strip(),
        'modifications': sorted(item.get('modifications') or [])
    }


def compare_orders(result_order: dict, expected_order: dict) -> tuple[bool, str]:
    """
    Compare two orders for equality.
    
    Returns:
        (match: bool, message: str)
    """
    result_items = [normalize_item(item) for item in order_to_flat_items(result_order)]
    expected_items = [normalize_item(item) for item in order_to_flat_items(expected_order)]
    
    # Sort by (category, name, size) for consistent comparison
    result_items.sort(key=lambda x: (x['category'], x['name'], str(x['size'])))
    expected_items.sort(key=lambda x: (x['category'], x['name'], str(x['size'])))
    
    if len(result_items) != len(expected_items):
        return False, f"Different number of items: {len(result_items)} vs {len(expected_items)}"
    
    for i, (result_item, expected_item) in enumerate(zip(result_items, expected_items)):
        if result_item != expected_item:
            return False, f"Item {i} mismatch:\n  Result:   {result_item}\n  Expected: {expected_item}"
    
    return True, "Orders match!"


def validate_sample(sample_id: str) -> None:
    """Validate a single sample."""
    print(f"\n{'=' * 80}")
    print(f"Validating: {sample_id}")
    print(f"{'=' * 80}")
    
    # Load sample
    sample = load_test_sample(sample_id)
    
    # Get ground truth edit params
    if sample_id not in GROUND_TRUTH_EDIT_PARAMS:
        print(f"⚠️  No ground truth edit params defined for {sample_id}")
        return
    
    edit_params = GROUND_TRUTH_EDIT_PARAMS[sample_id]
    
    # Print sample info
    print(f"\nOriginal Order Utterance: {sample['original_order_utterance']}")
    print(f"Amendment Utterance: {sample['amendment_utterance']}")
    print(f"\nEdit Params: {json.dumps(edit_params, indent=2)}")
    
    # Apply executor
    original_order = sample['original_order']
    result_order = apply_edit(original_order, edit_params)
    expected_order = sample['updated_order']
    
    # Compare
    match, message = compare_orders(result_order, expected_order)
    
    if match:
        print(f"\n✅ {message}")
    else:
        print(f"\n❌ MISMATCH: {message}")
        print(f"\nResult order: {json.dumps(result_order, indent=2)}")
        print(f"\nExpected order: {json.dumps(expected_order, indent=2)}")


def main():
    """Run validation on all samples with ground truth edit params."""
    print("=" * 80)
    print("EDIT EXECUTOR VALIDATION")
    print("=" * 80)
    
    sample_ids = list(GROUND_TRUTH_EDIT_PARAMS.keys())
    
    successes = 0
    failures = 0
    
    for sample_id in sample_ids:
        try:
            validate_sample(sample_id)
            successes += 1
        except Exception as e:
            print(f"\n❌ ERROR validating {sample_id}: {e}")
            import traceback
            traceback.print_exc()
            failures += 1
    
    # Summary
    print(f"\n{'=' * 80}")
    print("VALIDATION SUMMARY")
    print(f"{'=' * 80}")
    print(f"✅ Successes: {successes}")
    print(f"❌ Failures: {failures}")
    print(f"{'=' * 80}")
    
    if failures == 0:
        print("\n🎉 All validations passed!")
    else:
        print(f"\n⚠️  {failures} validation(s) failed")


if __name__ == "__main__":
    main()


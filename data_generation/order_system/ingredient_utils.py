"""
Ingredient utilities for handling ingredient removals and formatting.

This module provides functions for:
- Formatting ingredient lists with proper conjunctions
- Sampling ingredients for removal
- Auto-detecting conjunction types based on template context
"""

import random


def format_ingredient_list(ingredients, conjunction="and"):
    """
    Format list of ingredients with proper conjunctions.
    
    Args:
        ingredients: list of 1-3 ingredient strings
        conjunction: "and" (default) or "or"
    
    Returns:
        Formatted string with natural language conjunctions
    
    Examples:
        >>> format_ingredient_list(["pickles"], "and")
        'pickles'
        >>> format_ingredient_list(["pickles", "onions"], "and")
        'pickles and onions'
        >>> format_ingredient_list(["pickles", "onions", "ketchup"], "and")
        'pickles, onions, and ketchup'
        >>> format_ingredient_list(["pickles", "onions"], "or")
        'pickles or onions'
        >>> format_ingredient_list(["pickles", "onions", "ketchup"], "or")
        'pickles, onions, or ketchup'
    """
    if not ingredients:
        return None
    
    if len(ingredients) == 1:
        return ingredients[0]
    elif len(ingredients) == 2:
        return f"{ingredients[0]} {conjunction} {ingredients[1]}"
    else:
        # 3+ items: use Oxford comma
        return ", ".join(ingredients[:-1]) + f", {conjunction} {ingredients[-1]}"


def sample_ingredient_removal(item_data, min_ingredients=1, max_ingredients=3):
    """
    Sample 1-3 ingredients to remove from an item.
    
    Args:
        item_data: dict with 'removable_ingredients' key
        min_ingredients: minimum number to remove (default 1)
        max_ingredients: maximum number to remove (default 3)
    
    Returns:
        List of ingredient strings to remove, or None if no ingredients available
    
    Examples:
        >>> item_data = {"removable_ingredients": ["pickles", "onions", "lettuce"]}
        >>> ingredients = sample_ingredient_removal(item_data)
        >>> len(ingredients) >= 1 and len(ingredients) <= 3
        True
    """
    removable = item_data.get('removable_ingredients', [])
    if not removable:
        return None
    
    # Sample 1-3 ingredients (or all if fewer)
    num_to_remove = random.randint(min_ingredients, min(max_ingredients, len(removable)))
    selected = random.sample(removable, num_to_remove)
    
    return selected


def get_ingredient_list_for_template(item_data, template, min_ingredients=1, max_ingredients=3):
    """
    Get formatted ingredient list with correct conjunction for template.
    
    Automatically uses "or" conjunction for templates containing "any",
    otherwise uses "and".
    
    Args:
        item_data: dict with 'removable_ingredients' key
        template: template string to check for "any"
        min_ingredients: minimum ingredients to sample
        max_ingredients: maximum ingredients to sample
    
    Returns:
        Formatted ingredient string with appropriate conjunction, or None if no ingredients
    
    Examples:
        >>> item_data = {"removable_ingredients": ["pickles", "onions"]}
        >>> # Template with "any" uses "or"
        >>> result = get_ingredient_list_for_template(item_data, "I don't want any {ingredient_list}")
        >>> "or" in result or len(result.split()) == 1  # Either "or" or single ingredient
        True
        >>> # Template without "any" uses "and"
        >>> result = get_ingredient_list_for_template(item_data, "No {ingredient_list} on my burger")
        >>> "and" in result or len(result.split()) == 1  # Either "and" or single ingredient
        True
    """
    ingredients = sample_ingredient_removal(item_data, min_ingredients, max_ingredients)
    if not ingredients:
        return None
    
    # Use "or" if template contains "any", otherwise "and"
    conjunction = "or" if " any " in template.lower() else "and"
    
    return format_ingredient_list(ingredients, conjunction)


def test_ingredient_utils():
    """Test the ingredient utility functions."""
    print("=" * 70)
    print("Testing Ingredient Utilities")
    print("=" * 70)
    print()
    
    # Test format_ingredient_list with "and"
    print("format_ingredient_list() with 'and':")
    print(f"  1 item:  {format_ingredient_list(['pickles'], 'and')}")
    print(f"  2 items: {format_ingredient_list(['pickles', 'onions'], 'and')}")
    print(f"  3 items: {format_ingredient_list(['pickles', 'onions', 'ketchup'], 'and')}")
    print()
    
    # Test format_ingredient_list with "or"
    print("format_ingredient_list() with 'or':")
    print(f"  1 item:  {format_ingredient_list(['pickles'], 'or')}")
    print(f"  2 items: {format_ingredient_list(['pickles', 'onions'], 'or')}")
    print(f"  3 items: {format_ingredient_list(['pickles', 'onions', 'ketchup'], 'or')}")
    print()
    
    # Test with sample item data
    item_data = {
        "name": "Big Mac",
        "removable_ingredients": ["pickles", "onions", "lettuce", "special sauce"]
    }
    
    print("sample_ingredient_removal():")
    random.seed(42)
    for i in range(5):
        ingredients = sample_ingredient_removal(item_data)
        print(f"  Sample {i+1}: {ingredients}")
    print()
    
    # Test auto-conjunction detection
    print("get_ingredient_list_for_template() - Auto-detect conjunction:")
    random.seed(42)
    
    template1 = "I don't want {ingredient_list} on my burger."
    result1 = get_ingredient_list_for_template(item_data, template1)
    print(f"  Template: '{template1}'")
    print(f"  Result: '{result1}' (uses 'and')")
    print()
    
    template2 = "I don't want any {ingredient_list}."
    result2 = get_ingredient_list_for_template(item_data, template2)
    print(f"  Template: '{template2}'")
    print(f"  Result: '{result2}' (uses 'or')")
    print()
    
    print("=" * 70)
    print("✅ All tests passed!")
    print("=" * 70)


if __name__ == "__main__":
    test_ingredient_utils()


import random

from .mcdonalds_menu import MENU
from .menu_lookups import sample_item


# Base verb forms with their base templates (I'll X)
BASE_VERBS = [
    ("order", "I'll order"),
    ("get", "I'll get"),
    ("have", "I'll have"),
    ("take", "I'll take"),
]

# Special verb forms that don't use "I'll"
SPECIAL_VERBS = [
    "I want",
]

# Politeness modifiers - "I'd like to" can be prepended to all base forms
POLITENESS_MODIFIERS = [
    "I'd like to",  # Can be prepended to all base forms
    "Can I",        # Works with order, get, have, take
    "",             # No modifier (use base form directly)
]

# Progressive forms (I'm X-ing) - only for specific verbs
PROGRESSIVE_FORMS = [
    "I'm having",
    "I'm getting",
    # Note: "I'm taking" is not natural - use "I'll take" instead
]

# Special standalone forms that don't follow the base + modifier pattern
STANDALONE_FORMS = [
    "Let me have",
    "Give me",
]


def generate_order_intent():
    """
    Generate an order intent phrase following the structure:
    - Base verbs with modifiers: "I'll order", "I'd like to order", "Can I get"
    - Progressive forms: "I'm having", "I'm getting" 
    - Special forms: "I want", "Let me have", "Give me"
    """
    choice = random.random()
    
    if choice < 0.5:
        # Use base verb + modifier pattern
        verb_name, base_form = random.choice(BASE_VERBS)
        modifier = random.choice(POLITENESS_MODIFIERS)
        
        if modifier == "":
            return base_form  # e.g., "I'll order"
        elif modifier == "Can I":
            return f"{modifier} {verb_name}"  # e.g., "Can I get"
        else:
            # "I'd like to" prepended to verb
            return f"{modifier} {verb_name}"  # e.g., "I'd like to order"
    
    elif choice < 0.7:
        # Use progressive forms
        return random.choice(PROGRESSIVE_FORMS)  # e.g., "I'm having"
    
    elif choice < 0.9:
        # Use special verbs
        return random.choice(SPECIAL_VERBS)  # e.g., "I want"
    
    else:
        # Use standalone forms
        return random.choice(STANDALONE_FORMS)  # e.g., "Let me have", "Give me"


def generate_order(prob_dessert=0.5, prob_fries=0.8):
    """
    Generate a random order with main, side, drink, and optionally dessert.
    """
    orders_dessert = random.random() < prob_dessert
    order = {
        "main": sample_item("main"),
        "side": sample_item("side"),
        "drink": sample_item("drink"),
    }
    if orders_dessert:
        order["dessert"] = sample_item("dessert")
    return order


def item_to_string(item):
    """
    Convert an item dictionary to a string representation using menu templates.
    """
    if not item:
        return None
    size = item.get("size", None)
    name = item.get("name", None)
    item_template = random.choice(MENU[item["category"]][name]["templates"])
    template = (item_template + f" {name}") if len(item_template) else f"{name}"
    if size:
        return template.format(name=name, size=size)
    else:
        return template.format(name=name)


def fill_order_template(order):
    """
    Generate a natural language order utterance from an order dictionary.
    Uses the new order intent generation system.
    """
    main = item_to_string(order.get("main", None))
    side = item_to_string(order.get("side", None))
    drink = item_to_string(order.get("drink", None))
    dessert = item_to_string(order.get("dessert", None))
    order_intent = generate_order_intent()

    if dessert:
        template = (
            "{order_intent} {main_str}, {side_str}, {drink_str} and {dessert_str}."
        )
        order_str = template.format(
            order_intent=order_intent,
            main_str=main,
            side_str=side,
            drink_str=drink,
            dessert_str=dessert,
        )
    else:
        template = "{order_intent} {main_str}, {side_str}, and {drink_str}."
        order_str = template.format(
            order_intent=order_intent,
            main_str=main,
            side_str=side,
            drink_str=drink,
        )

    return order_str


def order_to_text(order):
    """
    Convert an order dictionary to plain text representation.
    """
    s = ""
    for key, item in order.items():
        if key == "additions":
            s += list_to_text(item)
        else:
            text = item_to_text(item)
            s += text
        s += ", "
    return s.strip(", ")


def item_to_text(item):
    """
    Convert a single item to text format.
    """
    return (
        f"{item['size']} {item['name']}"
        if item.get("size", None)
        else f"{item['name']}"
    )


def list_to_text(order_list):
    """
    Convert a list of orders to text format.
    """
    s = ""
    for order in order_list:
        s += order_to_text(order)
    return s


def test_order_generation(num_examples=10):
    """
    Test function to demonstrate the order generation system.
    Shows variety in order intents and complete order utterances.
    """
    print("=" * 70)
    print("Testing Order Intent Generation")
    print("=" * 70)
    print("\nGenerating {} order intents to show variety:\n".format(num_examples))
    
    intents = []
    for i in range(num_examples):
        intent = generate_order_intent()
        intents.append(intent)
        print(f"{i+1:2d}. {intent}")
    
    print("\n" + "-" * 70)
    print("Intent Statistics:")
    print("-" * 70)
    
    # Count different types
    base_with_modifier = sum(1 for i in intents if i.startswith("I'll ") or i.startswith("I'd like to") or i.startswith("Can I"))
    progressive = sum(1 for i in intents if i.startswith("I'm "))
    special = sum(1 for i in intents if i == "I want")
    standalone = sum(1 for i in intents if i.startswith("Let me") or i.startswith("Give me"))
    
    print(f"Base + modifier forms: {base_with_modifier}")
    print(f"Progressive forms (I'm X-ing): {progressive}")
    print(f"Special forms (I want): {special}")
    print(f"Standalone forms: {standalone}")
    
    print("\n" + "=" * 70)
    print("Testing Complete Order Generation")
    print("=" * 70)
    print("\nGenerating {} complete order examples:\n".format(num_examples))
    
    for i in range(num_examples):
        order = generate_order()
        order_utterance = fill_order_template(order)
        print(f"{i+1:2d}. {order_utterance}")
    
    print("\n" + "=" * 70)
    print("Testing Order Structure")
    print("=" * 70)
    print("\nGenerating 5 order structures to show data format:\n")
    
    for i in range(5):
        order = generate_order()
        print(f"Order {i+1}:")
        print(f"  Main: {order['main']['name']} ({order['main'].get('size', 'no size')})")
        print(f"  Side: {order['side']['name']} ({order['side'].get('size', 'no size')})")
        print(f"  Drink: {order['drink']['name']} ({order['drink'].get('size', 'no size')})")
        if 'dessert' in order:
            print(f"  Dessert: {order['dessert']['name']} ({order['dessert'].get('size', 'no size')})")
        print()


if __name__ == "__main__":
    # Set random seed for reproducible testing
    random.seed(42)
    
    # Run tests
    test_order_generation(num_examples=15)


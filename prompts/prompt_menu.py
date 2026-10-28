# Updated menu for prompts - based on data_generation/order_system/mcdonalds_menu.py
# Key updates:
# - available_modifications derived from removable_ingredients
# - Consistent naming conventions
# - Sweet Tea has extra_small size

MENU = {
    "main": {
        "McChicken": {
            "name": "McChicken",
            "description": "Chicken patty, mayonnaise, lettuce, and a bun.",
            "category": "main",
            "available_sizes": None,
            "available_modifications": ["no lettuce", "no mayonnaise"],
        },
        "quarter pounder with cheese": {
            "name": "quarter pounder with cheese",
            "description": "Quarter-pound beef patty, cheese, ketchup, mustard, pickles, onions, sesame seed bun.",
            "category": "main",
            "available_sizes": None,
            "available_modifications": ["no pickles", "no onions", "no ketchup", "no mustard", "no cheese"],
        },
        "double quarter pounder with cheese": {
            "name": "double quarter pounder with cheese",
            "description": "Two quarter-pound beef patties, cheese, ketchup, mustard, pickles, onions, sesame seed bun.",
            "category": "main",
            "available_sizes": None,
            "available_modifications": ["no pickles", "no onions", "no ketchup", "no mustard", "no cheese"],
        },
        "double quarter pounder with cheese and bacon": {
            "name": "double quarter pounder with cheese and bacon",
            "description": "Quarter-pound beef patty, bacon, cheese, ketchup, mustard, pickles, onions, sesame seed bun.",
            "category": "main",
            "available_sizes": None,
            "available_modifications": ["no pickles", "no onions", "no ketchup", "no mustard", "no cheese", "no bacon"],
        },
        "chicken nuggets": {
            "name": "chicken nuggets",
            "description": "Bite-sized pieces of breaded and fried chicken.",
            "category": "main",
            "available_sizes": ["6", "10", "20"],
            "available_modifications": None,
        },
        "Big Mac": {
            "name": "Big Mac",
            "description": "Two beef patties, special sauce, lettuce, cheese, pickles, onions, sesame seed bun.",
            "category": "main",
            "available_sizes": None,
            "available_modifications": ["no pickles", "no onions", "no lettuce", "no special sauce"],
        },
        "Filet-O-Fish": {
            "name": "Filet-O-Fish",
            "description": "Breaded fish fillet, tartar sauce, lettuce, and a bun.",
            "category": "main",
            "available_sizes": None,
            "available_modifications": ["no lettuce", "no tartar sauce"],
        },
        "cheeseburger": {
            "name": "cheeseburger",
            "description": "Beef patty, cheese, ketchup, mustard, pickles, onions, sesame seed bun.",
            "category": "main",
            "available_sizes": None,
            "available_modifications": ["no pickles", "no onions", "no ketchup", "no mustard", "no cheese"],
        },
        "double cheeseburger": {
            "name": "double cheeseburger",
            "description": "Two beef patties, cheese, ketchup, mustard, pickles, onions, sesame seed bun.",
            "category": "main",
            "available_sizes": None,
            "available_modifications": ["no pickles", "no onions", "no ketchup", "no mustard", "no cheese"],
        },
    },
    "side": {
        "fries": {
            "name": "fries",
            "description": "Specially seasoned potato fries.",
            "category": "side",
            "available_sizes": ["small", "medium", "large"],
            "available_modifications": None,
        },
        "salad": {
            "name": "salad",
            "description": "Healthy salad with greens and dressing on the side.",
            "category": "side",
            "available_sizes": ["small", "medium", "large"],
            "available_modifications": None,
        },
        "apple slices": {
            "name": "apple slices",
            "description": "Healthy apple slices made from real apples.",
            "category": "side",
            "available_sizes": None,
            "available_modifications": None,
        },
    },
    "drink": {
        "Coca-Cola": {
            "name": "Coca-Cola",
            "description": "Carbonated soft drink.",
            "category": "drink",
            "available_sizes": ["small", "medium", "large"],
            "available_modifications": None,
        },
        "Dr. Pepper": {
            "name": "Dr. Pepper",
            "description": "Carbonated soft drink.",
            "category": "drink",
            "available_sizes": ["small", "medium", "large"],
            "available_modifications": None,
        },
        "Lemonade": {
            "name": "Lemonade",
            "description": "Lemonade made with real lemon juice.",
            "category": "drink",
            "available_sizes": ["small", "medium", "large"],
            "available_modifications": None,
        },
        "Sweet Tea": {
            "name": "Sweet Tea",
            "description": "Refreshing, icy cold Sweet Tea featuring a blend of orange pekoe and pekoe cut black tea, sweetened to perfection.",
            "category": "drink",
            "available_sizes": ["small", "medium", "large"],
            "available_modifications": None,
        },
        "water": {
            "name": "water",
            "description": "Bottled water.",
            "category": "drink",
            "available_sizes": ["small", "medium", "large"],
            "available_modifications": None,
        },
        "Sprite": {
            "name": "Sprite",
            "description": "Lemon-lime flavored carbonated soft drink.",
            "category": "drink",
            "available_sizes": ["small", "medium", "large"],
            "available_modifications": None,
        },
    },
    "dessert": {
        "McFlurry with OREO Cookies": {
            "name": "McFlurry with OREO Cookies",
            "description": "Creamy vanilla soft serve with OREO cookie pieces.",
            "category": "dessert",
            "available_sizes": None,
            "available_modifications": None,
        },
        "McFlurry with M&M's Candies": {
            "name": "McFlurry with M&M's Candies",
            "description": "Creamy vanilla soft serve with M&M's candy pieces.",
            "category": "dessert",
            "available_sizes": None,
            "available_modifications": None,
        },
        "Vanilla Cone": {
            "name": "Vanilla Cone",
            "description": "Creamy vanilla soft serve in a cone.",
            "category": "dessert",
            "available_sizes": None,
            "available_modifications": None,
        },
        "Vanilla Shake": {
            "name": "Vanilla Shake",
            "description": "Vanilla flavored milk-shake.",
            "category": "dessert",
            "available_sizes": ["small", "medium", "large"],
            "available_modifications": None,
        },
        "Chocolate Shake": {
            "name": "Chocolate Shake",
            "description": "Chocolate flavored milk-shake.",
            "category": "dessert",
            "available_sizes": ["small", "medium", "large"],
            "available_modifications": None,
        },
        "Strawberry Shake": {
            "name": "Strawberry Shake",
            "description": "Strawberry flavored milk-shake.",
            "category": "dessert",
            "available_sizes": ["small", "medium", "large"],
            "available_modifications": None,
        },
    },
}


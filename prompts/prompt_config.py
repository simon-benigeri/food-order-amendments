"""
Shared prompt configuration for all LLM query scripts.

This module provides a centralized mapping of prompt names to system prompts,
ensuring consistency across OpenAI, Anthropic, and Google API scripts.

PROMPT VERSIONS:
- "menu_semantic": null = concept doesn't apply (size/modifications)
- "menu_simple": empty values when nothing specified (size="", modifications=[])
"""

# Prompts from base_prompts.py (clean JSON formatting)
from prompts.base_prompts import (
    menu_prompt_semantic,
    menu_nochanges_prompt_semantic,
    menu_prompt_simple,
    menu_nochanges_prompt_simple,
    menu_prompt_simple_fc,
    menu_prompt_simple_fc_minimal,
    menu_prompt_simple_fc_native,
    menu_prompt_simple_clarification,
)

# Centralized system prompts mapping
# Used by all query scripts (OpenAI, Anthropic, Google)
SYSTEM_PROMPTS_MAP = {
    # ==========================================================================
    # NEW PROMPTS (clean JSON formatting from base_prompts.py)
    # ==========================================================================
    
    # Semantic: null = concept doesn't apply (recommended)
    # - size: null if item has no available sizes
    # - modifications: null if item cannot be modified, [] if none requested
    "menu_semantic": menu_prompt_semantic,
    "menu_nochanges_semantic": menu_nochanges_prompt_semantic,
    
    # Simple: empty values when nothing specified
    # - size: "" if no size
    # - modifications: [] always
    "menu_simple": menu_prompt_simple,
    "menu_simple_two_steps": menu_prompt_simple,  # Same prompt as menu_simple, two-step query flow
    "menu_nochanges_simple": menu_nochanges_prompt_simple,
    
    # Function calling: edit operation output (for E3 experiment)
    "menu_simple_fc": menu_prompt_simple_fc,
    "menu_simple_fc_minimal": menu_prompt_simple_fc_minimal,
    
    # Native function calling: API tool-use (for E5 experiment)
    "menu_simple_fc_native": menu_prompt_simple_fc_native,
    
    # Clarification: structured slot-filling (for E6 experiment)
    "menu_simple_clarification": menu_prompt_simple_clarification,
    
}

# Valid prompt names (for argument validation)
VALID_PROMPT_NAMES = list(SYSTEM_PROMPTS_MAP.keys())

# Prompts that support two-step querying
# (order first, then amendment in a conversational context)
TWO_STEP_PROMPTS = {"menu_two_steps", "menu_simple_two_steps"}

# Prompts that use function-calling (edit operation) output format
FC_PROMPTS = {"menu_simple_fc", "menu_simple_fc_minimal"}

# Prompts that use native API tool-use (E5)
FC_NATIVE_PROMPTS = {"menu_simple_fc_native"}

# Prompts that use clarification flow (E6)
CLARIFICATION_PROMPTS = {"menu_simple_clarification"}


def get_prompt(prompt_name):
    """
    Get a system prompt by name.
    
    Args:
        prompt_name: Name of the prompt (e.g., "menu", "fewshot_all_menu")
        
    Returns:
        System prompt string
        
    Raises:
        ValueError: If prompt_name is not recognized
    """
    if prompt_name not in SYSTEM_PROMPTS_MAP:
        raise ValueError(
            f"Unknown prompt name: {prompt_name}. "
            f"Valid options: {', '.join(VALID_PROMPT_NAMES)}"
        )
    
    return SYSTEM_PROMPTS_MAP[prompt_name]


def is_two_step_prompt(prompt_name):
    """Check if a prompt supports two-step querying."""
    return prompt_name in TWO_STEP_PROMPTS


def is_fc_prompt(prompt_name):
    """Check if a prompt uses function-calling (edit operation) output format."""
    return prompt_name in FC_PROMPTS


def is_fc_native_prompt(prompt_name):
    """Check if a prompt uses native API tool-use (E5)."""
    return prompt_name in FC_NATIVE_PROMPTS


def is_clarification_prompt(prompt_name):
    """Check if a prompt uses the clarification flow (E6)."""
    return prompt_name in CLARIFICATION_PROMPTS


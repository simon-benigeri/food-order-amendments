import json
import argparse
import time
import os
import sys
from datetime import datetime
from api_key import openai_api_key
from pathlib import Path
from openai import OpenAI
from tqdm import tqdm
import pandas as pd

# Add current directory to path to ensure imports work
current_dir = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(str(current_dir))

from prompts.prompt_config import SYSTEM_PROMPTS_MAP, is_two_step_prompt, is_fc_prompt, is_fc_native_prompt

# Add parent directory to path for edit_function imports
parent_dir = current_dir.parent
sys.path.append(str(parent_dir))

from edit_function.edit_executor import apply_edit, category_order_to_items

# Use centralized prompt configuration
system_messages_map = SYSTEM_PROMPTS_MAP


def get_system_messages(system_prompt, user_only=False):
    if user_only:
        return [{"role": "user", "content": system_prompt}]
    return [{"role": "system", "content": system_prompt}]


def get_user_messages(utterances):
    return [{"role": "user", "content": utterance.strip()} for utterance in utterances]


def query_openai(messages, model, temperature=None):
    client = OpenAI(api_key=openai_api_key)
    kwargs = dict(model=model, messages=messages)
    if model not in ["o1-preview-2024-09-12", "o1-mini-2024-09-12"]:
        kwargs["response_format"] = {"type": "json_object"}
    if temperature is not None:
        kwargs["temperature"] = temperature
    return client.chat.completions.create(**kwargs)


def query_openai_native_fc(messages, model, tools, temperature=None):
    """Query OpenAI with native tool-use (function calling via API tools param)."""
    client = OpenAI(api_key=openai_api_key)
    kwargs = dict(
        model=model,
        messages=messages,
        tools=tools,
        tool_choice="required",
        parallel_tool_calls=True,
    )
    if temperature is not None:
        kwargs["temperature"] = temperature
    return client.chat.completions.create(**kwargs)


def parse_openai_tool_calls(response):
    """Extract (name, args) tuples from an OpenAI tool_calls response."""
    tool_calls = response.choices[0].message.tool_calls or []
    result = []
    for tc in tool_calls:
        args = json.loads(tc.function.arguments)
        result.append((tc.function.name, args))
    return result


def extract_usage_info(response):
    """Extract usage/cost information from OpenAI API response."""
    usage = response.usage
    return {
        "model_used": response.model,
        "service_tier": getattr(response, 'service_tier', None),
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "cached_tokens": getattr(usage.prompt_tokens_details, 'cached_tokens', 0) if usage.prompt_tokens_details else 0,
    }


def query_api(model, system_messages, utterances, temperature=None):
    """Query the OpenAI API and return parsed response + usage info (single-step)."""
    messages = system_messages + get_user_messages(utterances)
    response = query_openai(messages=messages, model=model, temperature=temperature)
    response_data = parse_response(response.choices[0].message.content)
    usage_info = extract_usage_info(response)
    return response_data, usage_info


def query_api_twostep_core(model, system_messages, utterances, temperature=None):
    """Query the OpenAI API in two steps and return parsed response + usage info."""
    # Step 1: Send initial system message and first user message
    messages = system_messages + get_user_messages([utterances[0]])
    response = query_openai(messages=messages, model=model, temperature=temperature)
    response_data = parse_response(response.choices[0].message.content)
    
    # Accumulate usage across calls
    total_usage = {
        "model_used": response.model,
        "service_tier": getattr(response, 'service_tier', None),
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
        "cached_tokens": getattr(response.usage.prompt_tokens_details, 'cached_tokens', 0) if response.usage.prompt_tokens_details else 0,
        "num_api_calls": 1,
    }

    # Step 2: If there is a second user message, prepare conversation history and query again
    if len(utterances) > 1:
        next_messages = (
            messages
            + [{"role": "assistant", "content": response.choices[0].message.content}]
            + get_user_messages([utterances[1]])
        )
        next_response = query_openai(messages=next_messages, model=model, temperature=temperature)
        response_data = parse_response(next_response.choices[0].message.content)
        
        # Add second call's usage
        total_usage["prompt_tokens"] += next_response.usage.prompt_tokens
        total_usage["completion_tokens"] += next_response.usage.completion_tokens
        total_usage["total_tokens"] += next_response.usage.total_tokens
        cached = getattr(next_response.usage.prompt_tokens_details, 'cached_tokens', 0) if next_response.usage.prompt_tokens_details else 0
        total_usage["cached_tokens"] += cached
        total_usage["num_api_calls"] = 2

    return response_data, total_usage


def _strip_item_defaults(item):
    """Remove empty-default fields from an item for a cleaner JSON representation."""
    out = {"name": item["name"], "category": item["category"]}
    if item.get("size"):
        out["size"] = item["size"]
    if item.get("modifications"):
        out["modifications"] = item["modifications"]
    return out


def _order_items_sparse(original_order):
    """Convert category order to items format with empty defaults stripped."""
    full = category_order_to_items(original_order)
    return {"order": {"items": [_strip_item_defaults(i) for i in full["order"]["items"]]}}


def build_fc_messages(order_utterance, original_order, amendment_utterance):
    """Build the multi-turn message list for function-calling mode.
    
    Mirrors the two-step conversational structure:
      user: order utterance
      assistant: ground-truth order JSON (injected, not from API)
      user: amendment utterance
    """
    order_json_str = json.dumps(_order_items_sparse(original_order))
    
    return [
        {"role": "user", "content": order_utterance},
        {"role": "assistant", "content": order_json_str},
        {"role": "user", "content": amendment_utterance},
    ]


def _normalize_item(item):
    """Fill in default fields so the item matches eval ground-truth format."""
    item.setdefault("size", "")
    item.setdefault("modifications", [])
    return item


def apply_fc_prediction(original_order, edit_params_raw):
    """Parse model output, execute on original_order, return (prediction, fc_fallback).
    
    fc_fallback is True when the model ignored the FC format and returned a full order.
    """
    if isinstance(edit_params_raw, str):
        edit_params_raw = json.loads(edit_params_raw)
    
    # Fallback: model returned a full order instead of operations
    if isinstance(edit_params_raw, dict) and "order" in edit_params_raw:
        for item in edit_params_raw.get("order", {}).get("items", []):
            _normalize_item(item)
        return edit_params_raw, True
    
    # Unwrap {"operations": [...]} wrapper
    if isinstance(edit_params_raw, dict) and "operations" in edit_params_raw:
        edit_params_raw = edit_params_raw["operations"]
    
    ops = edit_params_raw if isinstance(edit_params_raw, list) else [edit_params_raw]
    for op in ops:
        if "item" in op:
            _normalize_item(op["item"])
        if "new_item" in op:
            _normalize_item(op["new_item"])
    
    updated_order = apply_edit(original_order, edit_params_raw)
    return category_order_to_items(updated_order), False


def extract_and_parse_json(text):
    # Find the starting index of the JSON content (after ```json)
    start_index = text.find("```json") + len("```json")

    # Find the ending index of the JSON content (before ```)
    end_index = text[start_index:].find("```") + start_index

    # Extract the JSON string
    json_string = text[start_index:end_index].strip()

    # Parse the JSON string into a Python dictionary
    try:
        data = json.loads(json_string)
    except json.JSONDecodeError:
        # Include full raw text for debugging
        data = {"error": "invalid format after extraction", "raw_text": text}

    return data


def parse_response(response_content):
    """Parse the response content to extract JSON data."""
    try:
        return json.loads(response_content)
    except json.JSONDecodeError:
        return extract_and_parse_json(response_content)


def write_to_json(data, path):
    """Write data to a JSON file."""
    try:
        with open(path, "w") as json_file:
            json.dump(data, json_file, indent=4)
    except IOError as e:
        print(f"Error writing to JSON file: {str(e)}")


def query_api_json(model, system_messages, utterances, output_path):
    """Query the OpenAI API and write the response to a JSON file."""
    response_data = query_api(model, system_messages, utterances)
    write_to_json(response_data, output_path)
    return response_data


def query_api_twostep(model, system_messages, utterances, output_path):
    """Query the OpenAI API in two steps and write the response to a JSON file."""
    response_data = query_api_twostep_core(model, system_messages, utterances)
    write_to_json(response_data, output_path)
    return response_data


def load_regenerated_records(dataset_path, source_predictions_path, filter_reason=None):
    """
    Load IDs to rerun from dataset file (examples with regenerated flag),
    and correct predictions to copy from the source predictions.
    
    Args:
        dataset_path: Path to dataset JSONL with regenerated examples
        source_predictions_path: Path to source predictions JSONL (to copy correct records from)
        filter_reason: Optional string to filter by specific regeneration_reason
    
    Returns:
        tuple: (correct_records, rerun_ids_with_reasons)
            - correct_records: list of records to copy to output
            - rerun_ids_with_reasons: dict mapping ID -> reason string
    """
    rerun_ids_with_reasons = {}
    
    # Load dataset to find records that were regenerated
    if not Path(dataset_path).exists():
        print(f"Error: Dataset file not found: {dataset_path}")
        return [], rerun_ids_with_reasons
    
    regenerated_count = 0
    filtered_count = 0
    with open(dataset_path, 'r') as f:
        for line in f:
            try:
                record = json.loads(line)
                sample_id = str(record.get('sample_id', record.get('id', '')))
                metadata = record.get('metadata', {})
                
                # Check for regenerated flag
                if metadata.get('regenerated', False):
                    reason = metadata.get('regeneration_reason', 'unknown')
                    regenerated_count += 1
                    
                    # Apply filter if specified
                    if filter_reason is None or reason == filter_reason:
                        rerun_ids_with_reasons[sample_id] = reason
                        filtered_count += 1
            except:
                continue
    
    print(f"  Total records with regenerated flag: {regenerated_count}")
    if filter_reason:
        print(f"  Filtered by reason '{filter_reason}': {filtered_count}")
    
    # Load source predictions to get records to copy (those that were not fixed)
    correct_records = []
    rerun_ids = set(rerun_ids_with_reasons.keys())
    
    if Path(source_predictions_path).exists():
        with open(source_predictions_path, 'r') as f:
            for line in f:
                try:
                    record = json.loads(line)
                    sample_id = str(record.get('id', ''))
                    if sample_id not in rerun_ids:
                        correct_records.append(record)
                except:
                    continue
    else:
        print(f"  Warning: Source predictions file not found: {source_predictions_path}")
        print(f"  Will query all fixed records without copying existing predictions")
    
    print(f"  Records to copy from source: {len(correct_records)}")
    
    return correct_records, rerun_ids_with_reasons


def load_from_eval_results(eval_results_path, predictions_path, include_incorrect=False):
    """
    Load IDs to rerun from eval results file, and correct predictions to copy.
    
    Args:
        eval_results_path: Path to eval results JSON (e.g., results/eval_results/full_dataset/model_prompt.json)
        predictions_path: Path to predictions JSONL (to copy correct records from)
        include_incorrect: Whether to also rerun incorrect predictions
    
    Returns:
        tuple: (correct_records, rerun_ids_with_reasons)
            - correct_records: list of records to copy to output
            - rerun_ids_with_reasons: dict mapping ID -> reason string
    """
    rerun_ids_with_reasons = {}
    
    # Load eval results
    if not Path(eval_results_path).exists():
        print(f"Warning: Eval results file not found: {eval_results_path}")
        return [], rerun_ids_with_reasons
    
    with open(eval_results_path, 'r') as f:
        eval_results = json.load(f)
    
    aggregate = eval_results.get('aggregate', {})
    error_ids = set(aggregate.get('error_ids', []))
    incorrect_ids = set(aggregate.get('incorrect_ids', []))
    errors_list = eval_results.get('errors', [])
    
    # Build error ID -> error message mapping
    error_messages = {e['id']: e.get('error', '') for e in errors_list}
    
    # Categorize errors
    api_error_count = 0
    parse_error_count = 0
    
    for error_id in error_ids:
        error_msg = error_messages.get(error_id, '').lower()
        if 'invalid format' in error_msg or 'parse' in error_msg or 'json' in error_msg:
            rerun_ids_with_reasons[error_id] = "json_parse_error"
            parse_error_count += 1
        else:
            rerun_ids_with_reasons[error_id] = "api_error"
            api_error_count += 1
    
    # Add incorrect IDs if requested
    if include_incorrect:
        for inc_id in incorrect_ids:
            rerun_ids_with_reasons[inc_id] = "incorrect"
    
    print(f"  API errors: {api_error_count}")
    print(f"  JSON parse errors: {parse_error_count}")
    print(f"  Incorrect predictions: {len(incorrect_ids)}")
    
    # Now load predictions to get correct records to copy
    correct_records = []
    rerun_ids = set(rerun_ids_with_reasons.keys())
    
    if Path(predictions_path).exists():
        with open(predictions_path, 'r') as f:
            for line in f:
                try:
                    record = json.loads(line)
                    sample_id = str(record.get('id', ''))
                    if sample_id not in rerun_ids:
                        correct_records.append(record)
                except:
                    continue
    
    print(f"  Records to copy: {len(correct_records)}")
    
    return correct_records, rerun_ids_with_reasons


def get_args():
    parser = argparse.ArgumentParser(
        description="Query OpenAI API for model predictions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Standard query
  python query_openai_api.py --model gpt-4.1 --instruction menu_semantic
  
  # Re-run only errors from a previous run
  python query_openai_api.py --model gpt-4.1 --instruction menu_semantic \\
      --rerun-errors --source-instruction menu
  
  # Re-run errors AND incorrect predictions
  python query_openai_api.py --model gpt-4.1 --instruction menu_semantic \\
      --rerun-errors --include-incorrect --source-instruction menu
"""
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=[
            # GPT-5 Family (available in Batch & Standard)
            "gpt-5",
            "gpt-5-mini",
            "gpt-5-nano",
            # GPT-4.1 Family (available in Batch & Standard)
            "gpt-4.1",
            "gpt-4.1-mini",
            "gpt-4.1-nano",
            # GPT-4o Family (available in Batch & Standard)
            "gpt-4o",
            "gpt-4o-mini",
            # Reasoning Models (available in Batch & Standard)
            "o1-mini",
            "o3-mini",
            "o4-mini",
            # Legacy models (commented out for reference)
            # "gpt-3.5-turbo-1106",
            # "gpt-4",
            # "gpt-4-1106-preview",
            # "gpt-4o-2024-08-06",
            # "o1-preview-2024-09-12",
            # "o1-mini-2024-09-12",
        ],
        default="gpt-4.1-nano",
        help="Model name (see query/cost_estimates/OPENAI_PRICING.md for pricing)",
    )
    parser.add_argument(
        "--instruction",
        type=str,
        choices=list(SYSTEM_PROMPTS_MAP.keys()),
        default="base",
        help="Instruction type for system message (prompt name)",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debugging mode")
    parser.add_argument(
        "--dataset_dir", 
        type=str, 
        default="datasets", 
        help="Directory containing dataset JSONL files"
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default="results/broad/model_outputs",
        help="Directory to save output JSONL files"
    )
    parser.add_argument(
        "--dataset_name", 
        type=str, 
        default="all_inference_tests",
        help="Dataset filename (without .jsonl extension)"
    )
    parser.add_argument(
        "--resume", 
        action="store_true",
        help="Resume from existing output file (skip already processed samples)"
    )
    
    # Re-run errors functionality
    parser.add_argument(
        "--rerun-errors",
        action="store_true",
        help="Re-run only examples that had errors in a previous run"
    )
    parser.add_argument(
        "--include-incorrect",
        action="store_true",
        help="When using --rerun-errors, also include incorrect predictions (not just API errors)"
    )
    parser.add_argument(
        "--source-instruction",
        type=str,
        default="menu",
        help="Source instruction to check for errors (default: menu)"
    )
    parser.add_argument(
        "--source-model",
        type=str,
        default=None,
        help="Source model to check for errors (default: same as --model)"
    )
    parser.add_argument(
        "--source-dataset",
        type=str,
        default="dataset",
        help="Source dataset name to check for errors (default: dataset)"
    )
    parser.add_argument(
        "--eval-results-dir",
        type=str,
        default="results/broad/eval_results/k5",
        help="Directory containing eval results JSON files"
    )
    
    # Re-run regenerated examples
    parser.add_argument(
        "--rerun-regenerated",
        action="store_true",
        help="Re-run examples that have metadata.regenerated=true (e.g., after data fixes)"
    )
    parser.add_argument(
        "--regenerated-dataset",
        type=str,
        default="datasets/dataset_simple_constrained_v3.jsonl",
        help="Path to dataset with regenerated examples (default: datasets/dataset_simple_constrained_v3.jsonl)"
    )
    parser.add_argument(
        "--regeneration-reason",
        type=str,
        default=None,
        help="Filter regenerated examples by specific reason (e.g., 'implicit_size_fix'). If not set, re-runs all regenerated."
    )
    
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature for API calls (default: use API provider's default)"
    )
    parser.add_argument(
        "--run-idx",
        type=int,
        default=None,
        help="Run index for repeated experiments. None=auto-detect next available index."
    )
    
    return parser.parse_args()


def resolve_run_idx(output_dir: Path, base_filename: str, requested_idx=None):
    """Determine the run index for an experiment.
    
    Convention:
      - run 0: {base}_predictions.jsonl  (no suffix)
      - run N: {base}_predictions__run_{N}.jsonl
    
    If requested_idx is None, auto-detect the next available index.
    If requested_idx is given explicitly, use it (allows re-running a specific run).
    """
    stem = base_filename.replace(".jsonl", "")  # e.g. "dataset_simple_constrained_predictions"
    
    if requested_idx is not None:
        return requested_idx
    
    # Auto-detect: scan for existing run files
    run_0_file = output_dir / base_filename
    if not run_0_file.exists():
        return 0
    
    # run 0 exists, find the next gap
    idx = 1
    while (output_dir / f"{stem}__run_{idx}.jsonl").exists():
        idx += 1
    return idx


def run_idx_filename(base_filename: str, run_idx: int, explicit_run_0: bool = False) -> str:
    """Build the actual filename given a base and run index.
    
    When explicit_run_0=True and run_idx=0, use __run_0 suffix to distinguish from legacy base file.
    """
    if run_idx == 0 and not explicit_run_0:
        return base_filename
    stem = base_filename.replace(".jsonl", "")
    return f"{stem}__run_{run_idx}.jsonl"


if __name__ == "__main__":
    start_time = time.time()  # Start timer
    
    args = get_args()
    model = args.model
    instruction = args.instruction
    debug = args.debug
    dataset_name = args.dataset_name
    resume = args.resume
    rerun_errors = args.rerun_errors
    include_incorrect = args.include_incorrect
    source_instruction = args.source_instruction
    source_model = args.source_model or model  # Default to same model
    source_dataset = args.source_dataset
    rerun_regenerated = args.rerun_regenerated
    regenerated_dataset_path = args.regenerated_dataset
    
    # Determine dataset path based on mode
    if rerun_regenerated:
        # Use dataset with regenerated examples
        dataset_path = Path(regenerated_dataset_path)
        dataset_file = dataset_path.name
    else:
        # Load dataset (JSONL format to preserve native Python types)
        DATASET_DIR = Path(args.dataset_dir)
        dataset_file = f"{dataset_name}.jsonl"
        dataset_path = DATASET_DIR / dataset_file
    
    print(f"Model: {model}")
    print(f"Instruction: {instruction}")
    print(f"Dataset: {dataset_name}")
    print(f"Dataset path: {dataset_path}")
    print(f"Resume mode: {resume}")

    dataset = pd.read_json(dataset_path, lines=True)
    original_size = len(dataset)

    # Handle rerun-errors mode OR rerun-fixed-implicit-size mode
    correct_records_to_copy = []
    rerun_ids_with_reasons = {}
    
    if rerun_regenerated:
        # Build source predictions path (with __run_N suffix for k5)
        if args.run_idx is not None:
            source_pred_file = f"{source_dataset}_predictions__run_{args.run_idx}.jsonl"
        else:
            source_pred_file = f"{source_dataset}_predictions.jsonl"
        source_predictions_path = (
            Path(args.output_dir) / source_model / source_instruction / source_pred_file
        )
        regeneration_reason_filter = args.regeneration_reason
        
        print(f"\n{'='*60}")
        print("RERUN-REGENERATED MODE")
        print(f"{'='*60}")
        print(f"Dataset with regenerated examples: {dataset_path}")
        print(f"Source predictions: {source_predictions_path}")
        if regeneration_reason_filter:
            print(f"Filtering by reason: {regeneration_reason_filter}")
        else:
            print(f"Filtering by reason: (all regenerated)")
        print()
        
        correct_records_to_copy, rerun_ids_with_reasons = load_regenerated_records(
            dataset_path, source_predictions_path, filter_reason=regeneration_reason_filter
        )
        
        print(f"\nWill re-query: {len(rerun_ids_with_reasons)} examples")
        print(f"Will copy: {len(correct_records_to_copy)} existing predictions")
        
        if not rerun_ids_with_reasons:
            print("No regenerated examples to re-run. Exiting.")
            sys.exit(0)
        
        # Filter dataset to only include rerun IDs
        rerun_ids = set(rerun_ids_with_reasons.keys())
        dataset['id_str'] = dataset['id'].astype(str) if 'id' in dataset.columns else dataset['sample_id'].astype(str)
        dataset = dataset[dataset['id_str'].isin(rerun_ids)]
        dataset = dataset.drop(columns=['id_str'])
        
        print(f"Filtered dataset: {len(dataset)} / {original_size} samples")
        print(f"{'='*60}\n")
    
    elif rerun_errors:
        # Build paths
        eval_results_path = (
            Path(args.eval_results_dir) / f"{source_model}_{source_instruction}.json"
        )
        source_predictions_path = (
            Path(args.output_dir) / source_model / source_instruction / 
            f"{source_dataset}_predictions.jsonl"
        )
        
        print(f"\n{'='*60}")
        print("RERUN-ERRORS MODE")
        print(f"{'='*60}")
        print(f"Eval results: {eval_results_path}")
        print(f"Source predictions: {source_predictions_path}")
        print(f"Include incorrect: {include_incorrect}")
        print()
        
        correct_records_to_copy, rerun_ids_with_reasons = load_from_eval_results(
            eval_results_path, source_predictions_path, include_incorrect=include_incorrect
        )
        
        print(f"\nWill re-query: {len(rerun_ids_with_reasons)} examples")
        print(f"Will copy: {len(correct_records_to_copy)} existing predictions")
        
        if not rerun_ids_with_reasons:
            print("No examples to re-run. Exiting.")
            sys.exit(0)
        
        # Filter dataset to only include rerun IDs
        rerun_ids = set(rerun_ids_with_reasons.keys())
        dataset['id_str'] = dataset['id'].astype(str) if 'id' in dataset.columns else dataset['sample_id'].astype(str)
        dataset = dataset[dataset['id_str'].isin(rerun_ids)]
        dataset = dataset.drop(columns=['id_str'])
        
        print(f"Filtered dataset: {len(dataset)} / {original_size} samples")
        print(f"{'='*60}\n")

    if debug:
        dataset = dataset.sample(min(5, len(dataset)))
        print(f"Debug mode: sampling {len(dataset)} rows")

    print(f"Dataset size: {len(dataset)} samples")

    # Output path: separate debug outputs from production runs
    # Debug:   results/broad/model_outputs/debug/{model}/{instruction}/{dataset_name}_predictions.jsonl
    # Regular: results/broad/model_outputs/{model}/{instruction}/{dataset_name}_predictions[__run_N].jsonl
    # Rerun errors:       results/broad/model_outputs/{model}/{instruction}/{source_dataset}_rerun_errors_from_{source_instruction}_predictions.jsonl
    # Rerun regenerated:  results/broad/model_outputs/{model}/{instruction}/{source_dataset}_rerun_regenerated[_reason]_from_{source_instruction}_predictions.jsonl
    if debug:
        output_dir = Path(args.output_dir) / "debug" / model / instruction
        output_filename = f"{dataset_name}_predictions.jsonl"
        run_idx = 0  # debug runs don't use run indexing
    elif rerun_regenerated:
        output_dir = Path(args.output_dir) / model / instruction
        if args.regeneration_reason:
            reason_suffix = f"_{args.regeneration_reason}"
        else:
            reason_suffix = ""
        run_idx = args.run_idx if args.run_idx is not None else 0
        run_suffix = f"__run_{run_idx}" if args.run_idx is not None else ""
        output_filename = f"{source_dataset}_rerun_regenerated{reason_suffix}_from_{source_instruction}_predictions{run_suffix}.jsonl"
    elif rerun_errors:
        output_dir = Path(args.output_dir) / model / instruction
        suffix = "errors_and_incorrect" if include_incorrect else "errors"
        output_filename = f"{source_dataset}_rerun_{suffix}_from_{source_instruction}_predictions.jsonl"
        run_idx = 0  # rerun modes don't use run indexing
    else:
        output_dir = Path(args.output_dir) / model / instruction
        base_filename = f"{dataset_name}_predictions.jsonl"
        output_dir.mkdir(parents=True, exist_ok=True)
        run_idx = resolve_run_idx(output_dir, base_filename, args.run_idx)
        explicit_run_0 = (args.run_idx is not None and args.run_idx == 0)
        output_filename = run_idx_filename(base_filename, run_idx, explicit_run_0=explicit_run_0)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / output_filename
    
    print(f"Output file: {output_file}")
    if run_idx > 0:
        print(f"Run index: {run_idx}")

    # Check for resume: load already processed IDs, filtering out errors
    processed_ids = set()
    if resume and output_file.exists():
        print(f"Resume mode: loading existing predictions from {output_file}")
        good_lines = []
        error_count = 0
        with open(output_file, 'r') as f:
            for line in f:
                try:
                    record = json.loads(line)
                    prediction = record.get('prediction', {})
                    if isinstance(prediction, dict) and 'error' in prediction:
                        error_count += 1
                        continue
                    good_lines.append(line)
                    processed_ids.add(record['id'])
                except:
                    continue
        with open(output_file, 'w') as f:
            f.writelines(good_lines)
        print(f"Found {len(processed_ids)} successful, {error_count} errors (will re-query)")
    
    # Prepare system messages
    if model in ["o1-preview-2024-09-12", "o1-mini-2024-09-12"]:
        user_only = True
    else:
        user_only = False
    system_messages = get_system_messages(system_messages_map[instruction], user_only)

    # Open output file for writing (append if resume, write if new)
    mode_str = 'a' if (resume and output_file.exists()) else 'w'
    
    with open(output_file, mode_str) as outfile:
        # If rerun mode, first copy all correct records from source
        is_rerun_mode = rerun_errors or rerun_regenerated
        if is_rerun_mode and correct_records_to_copy and mode_str == 'w':
            print(f"Copying {len(correct_records_to_copy)} correct predictions from source...")
            for record in correct_records_to_copy:
                # Update metadata to reflect the new prompt
                if 'metadata' in record:
                    record['metadata']['original_prompt'] = record['metadata'].get('prompt', source_instruction)
                    record['metadata']['prompt'] = instruction
                    record['metadata']['rerun_source'] = str(source_predictions_path)
                    record['metadata']['copied_from_source'] = True
                outfile.write(json.dumps(record) + '\n')
            outfile.flush()
            print(f"Copied. Now re-querying {len(dataset)} examples...\n")
        for _, row in tqdm(dataset.iterrows(), total=len(dataset), desc="Querying API"):
            sample_id = str(row.get("id") or row.get("sample_id", "unknown"))
            
            # Skip if already processed
            if sample_id in processed_ids:
                continue
            
            # Build utterances list from JSONL format columns
            order_utterance = row.get("original_order_utterance", "")
            amendment_utterance = row.get("amendment_utterance")
            
            if amendment_utterance:
                utterances = [order_utterance, amendment_utterance]
            else:
                utterances = [order_utterance]
            
            # Query API using utility functions
            try:
                fc_response = None
                fc_fallback = False
                raw_model_output = None
                if is_fc_native_prompt(instruction):
                    from prompts.tool_definitions import FC_NATIVE_TOOLS_OPENAI, tool_calls_to_edit_params
                    if amendment_utterance:
                        original_order = row.get("original_order", {})
                        if isinstance(original_order, str):
                            original_order = json.loads(original_order)
                        fc_msgs = build_fc_messages(order_utterance, original_order, amendment_utterance)
                        messages = system_messages + fc_msgs
                    else:
                        original_order = {"main": None, "side": None, "drink": None, "dessert": None}
                        messages = system_messages + [{"role": "user", "content": order_utterance}]
                    response = query_openai_native_fc(messages=messages, model=model, tools=FC_NATIVE_TOOLS_OPENAI, temperature=args.temperature)
                    msg = response.choices[0].message
                    raw_model_output = msg.content or [{"name": tc.function.name, "arguments": tc.function.arguments} for tc in (msg.tool_calls or [])]
                    raw_tool_calls = parse_openai_tool_calls(response)
                    fc_response = [(n, a) for n, a in raw_tool_calls]
                    edit_params = tool_calls_to_edit_params(raw_tool_calls)
                    updated_order = apply_edit(original_order, edit_params)
                    prediction = category_order_to_items(updated_order)
                    fc_fallback = False
                    usage_info = extract_usage_info(response)
                elif is_fc_prompt(instruction):
                    if amendment_utterance:
                        original_order = row.get("original_order", {})
                        if isinstance(original_order, str):
                            original_order = json.loads(original_order)
                        fc_msgs = build_fc_messages(order_utterance, original_order, amendment_utterance)
                        messages = system_messages + fc_msgs
                    else:
                        original_order = {"main": None, "side": None, "drink": None, "dessert": None}
                        messages = system_messages + [{"role": "user", "content": order_utterance}]
                    response = query_openai(messages=messages, model=model, temperature=args.temperature)
                    raw_model_output = response.choices[0].message.content
                    edit_params_raw = parse_response(raw_model_output)
                    fc_response = edit_params_raw
                    prediction, fc_fallback = apply_fc_prediction(original_order, edit_params_raw)
                    usage_info = extract_usage_info(response)
                elif is_two_step_prompt(instruction):
                    prediction, usage_info = query_api_twostep_core(model, system_messages, utterances, temperature=args.temperature)
                else:
                    prediction, usage_info = query_api(model, system_messages, utterances, temperature=args.temperature)
                
                # Prepare result (include dimensions and difficulty for evaluation)
                metadata = {
                    "model": model,
                    "prompt": instruction,
                    "dataset": dataset_name,
                    "amendment_type": row.get("metadata", {}).get("amendment_type") if isinstance(row.get("metadata"), dict) else None,
                    "timestamp": datetime.now().isoformat(),
                    "run_idx": run_idx
                }
                
                # Add rerun info if in rerun mode
                if rerun_errors or rerun_regenerated:
                    metadata["rerun_from"] = source_instruction
                    metadata["rerun_source"] = str(source_predictions_path)
                    metadata["rerun_reason"] = rerun_ids_with_reasons.get(sample_id, "unknown")
                
                result = {
                    "id": sample_id,
                    "utterances": utterances,
                    "prediction": prediction,
                    "groundtruth": row.get("groundtruth", None),
                    "dimensions": row.get("dimensions", {}),
                    "difficulty": row.get("difficulty", {}),
                    "metadata": metadata,
                    "usage": usage_info
                }
                if fc_response is not None:
                    result["fc_response"] = fc_response
                    result["fc_fallback"] = fc_fallback
                if raw_model_output is not None:
                    result["raw_model_output"] = raw_model_output
                
                # Write to JSONL
                outfile.write(json.dumps(result) + '\n')
                outfile.flush()  # Ensure it's written immediately
                
            except Exception as e:
                print(f"\nError processing {sample_id}: {e}")
                # Write error record
                error_metadata = {
                    "model": model,
                    "prompt": instruction,
                    "dataset": dataset_name,
                    "amendment_type": row.get("metadata", {}).get("amendment_type") if isinstance(row.get("metadata"), dict) else None,
                    "timestamp": datetime.now().isoformat(),
                    "error": True,
                    "run_idx": run_idx
                }
                
                # Add rerun info if in rerun mode
                if rerun_errors or rerun_regenerated:
                    error_metadata["rerun_from"] = source_instruction
                    error_metadata["rerun_source"] = str(source_predictions_path)
                    error_metadata["rerun_reason"] = rerun_ids_with_reasons.get(sample_id, "unknown")
                
                error_result = {
                    "id": sample_id,
                    "utterances": utterances,
                    "prediction": {"error": str(e)},
                    "groundtruth": row.get("groundtruth", None),
                    "dimensions": row.get("dimensions", {}),
                    "difficulty": row.get("difficulty", {}),
                    "metadata": error_metadata
                }
                if fc_response is not None:
                    error_result["fc_response"] = fc_response
                if raw_model_output is not None:
                    error_result["raw_model_output"] = raw_model_output
                outfile.write(json.dumps(error_result) + '\n')
                outfile.flush()

    # Re-order output to match dataset order
    if output_file.exists():
        ds = pd.read_json(dataset_path, lines=True, nrows=1)
        id_col = 'sample_id' if 'sample_id' in ds.columns else 'id'
        dataset_ids = [str(r) for r in pd.read_json(dataset_path, lines=True)[id_col]]
        if dataset_ids:
            id_order = {sid: i for i, sid in enumerate(dataset_ids)}
            with open(output_file, 'r') as f:
                records = [line for line in f if line.strip()]
            records.sort(key=lambda line: id_order.get(json.loads(line).get('id', ''), float('inf')))
            with open(output_file, 'w') as f:
                f.writelines(records)
            print(f"Re-ordered {len(records)} records to match dataset order")

    elapsed_time = time.time() - start_time
    
    print(f"\n{'='*80}")
    print("QUERY COMPLETE")
    print(f"{'='*80}")
    print(f"Output file: {output_file}")
    print(f"Total execution time: {elapsed_time:.2f} seconds")
    print(f"{'='*80}")

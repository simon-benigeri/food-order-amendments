import json
import argparse
import time
import os
import sys
from datetime import datetime
from api_key import deep_infra_api_key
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

# Map short model names to Deep Infra model identifiers
# See: https://deepinfra.com/models
MODEL_MAPPING = {
    # ===== Llama Models =====
    # Llama 3.2 (smallest, cheapest)
    "llama-3.2-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
    # Llama 3.1 8B
    "llama-3.1-8b-instruct": "meta-llama/Meta-Llama-3.1-8B-Instruct",
    # Llama 3.3 70B (newest, best value)
    "llama-3.3-70b-instruct-turbo": "meta-llama/Llama-3.3-70B-Instruct-Turbo",  # $0.10/$0.32 per 1M
    # Llama 3.1 70B
    "llama-3.1-70b-instruct": "meta-llama/Meta-Llama-3.1-70B-Instruct",
    "llama-3.1-70b-instruct-turbo": "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
    # Llama 3.1 405B (via Hermes-3)
    "hermes-3-llama-3.1-405b": "NousResearch/Hermes-3-Llama-3.1-405B",  # $1.00 per 1M
    
    # ===== DeepSeek Models =====
    # DeepSeek V3.2 - Latest and most capable
    "deepseek-v3.2": "deepseek-ai/DeepSeek-V3.2",  # $0.26/$0.38 per 1M ($0.13 cached)
    # DeepSeek V3.1-Terminus - Optimized for reasoning
    "deepseek-v3.1-terminus": "deepseek-ai/DeepSeek-V3.1-Terminus",  # $0.21/$0.79 per 1M ($0.13 cached)
    
    # ===== MiniMax Models =====
    "minimax-m2.5": "MiniMaxAI/MiniMax-M2.5",  # $0.27/$0.95 per 1M
    "minimax-m2.1": "MiniMaxAI/MiniMax-M2.1",  # $0.27/$0.95 per 1M
    
    # Legacy models (commented out)
    # "llama-3-70b-instruct": "meta-llama/Meta-Llama-3-70B-Instruct",
    # "llama-3.1-405b-instruct": "meta-llama/Meta-Llama-3.1-405B-Instruct",
}


def get_system_messages(system_prompt, user_only=False):
    if user_only:
        return [{"role": "user", "content": system_prompt}]
    return [{"role": "system", "content": system_prompt}]


def load_from_eval_results(eval_results_path, predictions_path, include_incorrect=False):
    """Load IDs to rerun from eval results file, and correct predictions to copy."""
    rerun_ids_with_reasons = {}
    
    if not Path(eval_results_path).exists():
        print(f"Warning: Eval results file not found: {eval_results_path}")
        return [], rerun_ids_with_reasons
    
    with open(eval_results_path, 'r') as f:
        eval_results = json.load(f)
    
    aggregate = eval_results.get('aggregate', {})
    error_ids = set(aggregate.get('error_ids', []))
    incorrect_ids = set(aggregate.get('incorrect_ids', []))
    errors_list = eval_results.get('errors', [])
    
    error_messages = {e['id']: e.get('error', '') for e in errors_list}
    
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
    
    if include_incorrect:
        for inc_id in incorrect_ids:
            rerun_ids_with_reasons[inc_id] = "incorrect"
    
    print(f"  API errors: {api_error_count}")
    print(f"  JSON parse errors: {parse_error_count}")
    print(f"  Incorrect predictions: {len(incorrect_ids)}")
    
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
    """
    rerun_ids_with_reasons = {}
    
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
                
                if metadata.get('regenerated', False):
                    reason = metadata.get('regeneration_reason', 'unknown')
                    regenerated_count += 1
                    
                    if filter_reason is None or reason == filter_reason:
                        rerun_ids_with_reasons[sample_id] = reason
                        filtered_count += 1
            except:
                continue
    
    print(f"  Total records with regenerated flag: {regenerated_count}")
    if filter_reason:
        print(f"  Filtered by reason '{filter_reason}': {filtered_count}")
    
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
    
    print(f"  Records to copy from source: {len(correct_records)}")
    
    return correct_records, rerun_ids_with_reasons


def get_user_messages(utterances):
    return [{"role": "user", "content": utterance.strip()} for utterance in utterances]


def query_deepinfra(messages, model, temperature=None):
    """Query models via Deep Infra API (OpenAI-compatible)."""
    client = OpenAI(
        api_key=deep_infra_api_key,
        base_url="https://api.deepinfra.com/v1/openai",
    )
    
    model_name = MODEL_MAPPING.get(model, model)

    kwargs = dict(
        model=model_name,
        response_format={"type": "json_object"},
        messages=messages,
    )
    if temperature is not None:
        kwargs["temperature"] = temperature
    return client.chat.completions.create(**kwargs)


def query_deepinfra_native_fc(messages, model, tools, temperature=None):
    """Query DeepInfra with native tool-use (OpenAI-compatible function calling)."""
    client = OpenAI(
        api_key=deep_infra_api_key,
        base_url="https://api.deepinfra.com/v1/openai",
    )
    model_name = MODEL_MAPPING.get(model, model)
    kwargs = dict(
        model=model_name,
        messages=messages,
        tools=tools,
        tool_choice="auto",
    )
    if temperature is not None:
        kwargs["temperature"] = temperature
    return client.chat.completions.create(**kwargs)


def parse_deepinfra_tool_calls(response):
    """Extract (name, args) tuples from a DeepInfra tool_calls response."""
    tool_calls = response.choices[0].message.tool_calls or []
    result = []
    for tc in tool_calls:
        args = json.loads(tc.function.arguments)
        result.append((tc.function.name, args))
    return result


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
    
    if isinstance(edit_params_raw, dict) and "order" in edit_params_raw:
        for item in edit_params_raw.get("order", {}).get("items", []):
            _normalize_item(item)
        return edit_params_raw, True
    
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
    """Extract JSON from markdown code blocks."""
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


def query_api(model, system_messages, utterances, temperature=None):
    """Query the API and return parsed response (single-step)."""
    messages = system_messages + get_user_messages(utterances)
    response = query_deepinfra(messages=messages, model=model, temperature=temperature)
    response_data = parse_response(response.choices[0].message.content)
    return response_data


def query_api_twostep_core(model, system_messages, utterances, temperature=None):
    """Query the API in two steps and return parsed response (no file writing)."""
    # Step 1: Send initial system message and first user message
    messages = system_messages + get_user_messages([utterances[0]])
    response = query_deepinfra(messages=messages, model=model, temperature=temperature)
    response_data = parse_response(response.choices[0].message.content)

    # Step 2: If there is a second user message, prepare conversation history and query again
    if len(utterances) > 1:
        next_messages = (
            messages
            + [{"role": "assistant", "content": response.choices[0].message.content}]
            + get_user_messages([utterances[1]])
        )
        next_response = query_deepinfra(messages=next_messages, model=model, temperature=temperature)
        response_data = parse_response(next_response.choices[0].message.content)

    return response_data


def query_api_json(model, system_messages, utterances, output_path):
    """Query the API and write the response to a JSON file."""
    response_data = query_api(model, system_messages, utterances)
    write_to_json(response_data, output_path)
    return response_data


def query_api_twostep(model, system_messages, utterances, output_path):
    """Query the API in two steps and write the response to a JSON file."""
    response_data = query_api_twostep_core(model, system_messages, utterances)
    write_to_json(response_data, output_path)
    return response_data


def get_args():
    parser = argparse.ArgumentParser(
        description="Query Llama and DeepSeek models via Deep Infra API"
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=[
            # ===== Llama Models =====
            # Llama 3.2 (smallest, cheapest)
            "llama-3.2-3b-instruct",
            # Llama 3.1 8B
            "llama-3.1-8b-instruct",
            # Llama 3.3 70B (newest, best value)
            "llama-3.3-70b-instruct-turbo",  # $0.10/$0.32 per 1M tokens
            # Llama 3.1 70B
            "llama-3.1-70b-instruct",
            "llama-3.1-70b-instruct-turbo",
            # Llama 3.1 405B (via Hermes-3)
            "hermes-3-llama-3.1-405b",  # $1.00 per 1M tokens
            
            # ===== DeepSeek Models =====
            "deepseek-v3.2",  # $0.26/$0.38 per 1M ($0.13 cached)
            "deepseek-v3.1-terminus",  # $0.21/$0.79 per 1M ($0.13 cached)
            
            # ===== MiniMax Models =====
            "minimax-m2.5",  # $0.27/$0.95 per 1M
            "minimax-m2.1",  # $0.27/$0.95 per 1M
            
            # Legacy models (commented out)
            # "llama-3-70b-instruct",
            # "llama-3.1-405b-instruct",
        ],
        default="llama-3.2-3b-instruct",
        help="Model name (see https://deepinfra.com/models for pricing)",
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
        default="dataset",
        help="Dataset filename (without .jsonl extension)"
    )
    parser.add_argument(
        "--resume", 
        action="store_true",
        help="Resume from existing output file (skip already processed samples)"
    )
    
    # Re-run errors functionality
    parser.add_argument("--rerun-errors", action="store_true", help="Re-run only examples that had errors")
    parser.add_argument("--include-incorrect", action="store_true", help="Also include incorrect predictions")
    parser.add_argument("--source-instruction", type=str, default="menu", help="Source instruction to check for errors")
    parser.add_argument("--source-model", type=str, default=None, help="Source model to check for errors")
    parser.add_argument("--source-dataset", type=str, default="dataset", help="Source dataset name")
    parser.add_argument("--eval-results-dir", type=str, default="results/broad/eval_results/k5", help="Eval results directory")
    
    # Re-run regenerated examples
    parser.add_argument("--rerun-regenerated", action="store_true", help="Re-run examples with metadata.regenerated=true")
    parser.add_argument("--regenerated-dataset", type=str, default="datasets/dataset_simple_constrained_v3.jsonl",
                        help="Path to dataset with regenerated examples")
    parser.add_argument("--regeneration-reason", type=str, default=None,
                        help="Filter regenerated examples by specific reason (e.g., 'implicit_size_fix')")
    
    parser.add_argument("--temperature", type=float, default=None,
                        help="Sampling temperature for API calls (default: use API provider's default)")
    parser.add_argument("--run-idx", type=int, default=None,
                        help="Run index for repeated experiments. None=auto-detect next available index.")
    
    return parser.parse_args()


def resolve_run_idx(output_dir: Path, base_filename: str, requested_idx=None):
    """Determine the run index for an experiment.
    
    Convention:
      - run 0: {base}_predictions.jsonl  (no suffix)
      - run N: {base}_predictions__run_{N}.jsonl
    """
    stem = base_filename.replace(".jsonl", "")
    
    if requested_idx is not None:
        return requested_idx
    
    run_0_file = output_dir / base_filename
    if not run_0_file.exists():
        return 0
    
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
    rerun_regenerated = args.rerun_regenerated
    include_incorrect = args.include_incorrect
    source_instruction = args.source_instruction
    source_model = args.source_model or model
    source_dataset = args.source_dataset
    
    # Determine dataset path based on mode
    if rerun_regenerated:
        dataset_path = Path(args.regenerated_dataset)
    else:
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

    # Handle rerun modes
    correct_records_to_copy = []
    rerun_ids_with_reasons = {}
    source_predictions_path = None
    
    if rerun_regenerated:
        if args.run_idx is not None:
            source_pred_file = f"{source_dataset}_predictions__run_{args.run_idx}.jsonl"
        else:
            source_pred_file = f"{source_dataset}_predictions.jsonl"
        source_predictions_path = Path(args.output_dir) / source_model / source_instruction / source_pred_file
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
        
        rerun_ids = set(rerun_ids_with_reasons.keys())
        dataset['id_str'] = dataset['id'].astype(str) if 'id' in dataset.columns else dataset['sample_id'].astype(str)
        dataset = dataset[dataset['id_str'].isin(rerun_ids)]
        dataset = dataset.drop(columns=['id_str'])
        
        print(f"Filtered dataset: {len(dataset)} / {original_size} samples")
        print(f"{'='*60}\n")
    
    elif rerun_errors:
        eval_results_path = Path(args.eval_results_dir) / f"{source_model}_{source_instruction}.json"
        source_predictions_path = Path(args.output_dir) / source_model / source_instruction / f"{source_dataset}_predictions.jsonl"
        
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

    # Output path
    if debug:
        output_dir = Path(args.output_dir) / "debug" / model / instruction
        output_filename = f"{dataset_name}_predictions.jsonl"
        run_idx = 0
    elif rerun_regenerated:
        output_dir = Path(args.output_dir) / model / instruction
        reason_suffix = f"_{args.regeneration_reason}" if args.regeneration_reason else ""
        run_idx = args.run_idx if args.run_idx is not None else 0
        run_suffix = f"__run_{run_idx}" if args.run_idx is not None else ""
        output_filename = f"{source_dataset}_rerun_regenerated{reason_suffix}_from_{source_instruction}_predictions{run_suffix}.jsonl"
    elif rerun_errors:
        output_dir = Path(args.output_dir) / model / instruction
        suffix = "errors_and_incorrect" if include_incorrect else "errors"
        output_filename = f"{source_dataset}_rerun_{suffix}_from_{source_instruction}_predictions.jsonl"
        run_idx = 0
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
    if run_idx > 0 or (args.run_idx is not None and args.run_idx == 0):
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
    system_messages = get_system_messages(system_messages_map[instruction])

    # Open output file for writing (append if resume, write if new)
    mode_str = 'a' if (resume and output_file.exists()) else 'w'
    
    with open(output_file, mode_str) as outfile:
        # If rerun mode, first copy all correct records from source
        is_rerun_mode = rerun_errors or rerun_regenerated
        if is_rerun_mode and correct_records_to_copy and mode_str == 'w':
            print(f"Copying {len(correct_records_to_copy)} correct predictions from source...")
            for record in correct_records_to_copy:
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
                    response = query_deepinfra_native_fc(messages=messages, model=model, tools=FC_NATIVE_TOOLS_OPENAI, temperature=args.temperature)
                    msg = response.choices[0].message
                    raw_model_output = msg.content or [{"name": tc.function.name, "arguments": tc.function.arguments} for tc in (msg.tool_calls or [])]
                    raw_tool_calls = parse_deepinfra_tool_calls(response)
                    fc_response = [(n, a) for n, a in raw_tool_calls]
                    edit_params = tool_calls_to_edit_params(raw_tool_calls)
                    updated_order = apply_edit(original_order, edit_params)
                    prediction = category_order_to_items(updated_order)
                    fc_fallback = False
                elif is_fc_prompt(instruction):
                    if amendment_utterance:
                        original_order = row.get("original_order", {})
                        if isinstance(original_order, str):
                            original_order = json.loads(original_order)
                        fc_msgs = build_fc_messages(order_utterance, original_order, amendment_utterance)
                    else:
                        original_order = {"main": None, "side": None, "drink": None, "dessert": None}
                        fc_msgs = [{"role": "user", "content": order_utterance}]
                    messages = system_messages + fc_msgs
                    response = query_deepinfra(messages=messages, model=model, temperature=args.temperature)
                    raw_model_output = response.choices[0].message.content
                    edit_params_raw = parse_response(raw_model_output)
                    fc_response = edit_params_raw
                    prediction, fc_fallback = apply_fc_prediction(original_order, edit_params_raw)
                elif is_two_step_prompt(instruction):
                    prediction = query_api_twostep_core(model, system_messages, utterances, temperature=args.temperature)
                else:
                    prediction = query_api(model, system_messages, utterances, temperature=args.temperature)
                
                # Prepare result
                metadata = {
                    "model": model,
                    "prompt": instruction,
                    "dataset": dataset_name,
                    "amendment_type": row.get("metadata", {}).get("amendment_type") if isinstance(row.get("metadata"), dict) else None,
                    "timestamp": datetime.now().isoformat(),
                    "run_idx": run_idx
                }
                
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
                    "metadata": metadata
                }
                if fc_response is not None:
                    result["fc_response"] = fc_response
                    result["fc_fallback"] = fc_fallback
                if raw_model_output is not None:
                    result["raw_model_output"] = raw_model_output
                
                # Write to JSONL
                outfile.write(json.dumps(result) + '\n')
                outfile.flush()
                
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


"""
OpenAI Batch API Query Script

This script uses the OpenAI Batch API for 50% cost savings on large-scale evaluations.
Batch jobs complete within 24 hours but are significantly cheaper than standard API calls.

NOTE: Two-step prompts (e.g., menu_two_steps) are NOT supported in batch mode.
      The Batch API cannot maintain conversational context between turns.
      Use query_openai_api.py for two-step prompts instead.

      Function-calling prompts (e.g., menu_simple_fc) ARE supported.
      The multi-turn FC messages are pre-built at batch file creation time,
      and apply_fc_prediction post-processing runs during parse_batch_results.

Usage:
    # Create and submit a batch job
    python query_openai_batch.py --model gpt-4o-mini --instruction menu --action submit
    
    # Check status of a batch job
    python query_openai_batch.py --action status --batch_id batch_abc123
    
    # Download results when complete
    python query_openai_batch.py --action download --batch_id batch_abc123 --output_file results.jsonl
    
    # List all batch jobs
    python query_openai_batch.py --action list

See: https://platform.openai.com/docs/guides/batch
"""

import json
import argparse
import time
import os
import sys
from datetime import datetime
from api_key import openai_api_key
from pathlib import Path
from openai import OpenAI
import pandas as pd

# Add current directory to path to ensure imports work
current_dir = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(str(current_dir))

from prompts.prompt_config import SYSTEM_PROMPTS_MAP, is_two_step_prompt, is_fc_prompt, is_fc_native_prompt
from query.query_openai_api import (
    build_fc_messages, apply_fc_prediction,
    _strip_item_defaults, _order_items_sparse,
)
from edit_function.edit_executor import apply_edit, category_order_to_items

# Initialize OpenAI client
client = OpenAI(api_key=openai_api_key)

# Models supported by Batch API (with 50% discount)
BATCH_SUPPORTED_MODELS = [
    # GPT-5 Family
    "gpt-5",
    "gpt-5-mini", 
    "gpt-5-nano",
    # GPT-4.1 Family
    "gpt-4.1",
    "gpt-4.1-mini",
    "gpt-4.1-nano",
    # GPT-4o Family
    "gpt-4o",
    "gpt-4o-mini",
    # Reasoning Models
    "o1-mini",
    "o3-mini",
    "o4-mini",
    # Legacy (still supported in batch)
    "gpt-4o-2024-08-06",
    "gpt-3.5-turbo-1106",
]


def get_system_messages(system_prompt, user_only=False):
    """Format system prompt as messages (matches query_openai_api.py)."""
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
            - correct_records: list of records to copy to output
            - rerun_ids_with_reasons: dict mapping ID -> reason string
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
    
    # Load source predictions to get records to copy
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
    """Format utterances as user messages (matches query_openai_api.py)."""
    return [{"role": "user", "content": utterance.strip()} for utterance in utterances]


def extract_and_parse_json(text):
    """Extract JSON from markdown code blocks (matches query_openai_api.py)."""
    start_index = text.find("```json") + len("```json")
    end_index = text[start_index:].find("```") + start_index
    json_string = text[start_index:end_index].strip()
    
    try:
        data = json.loads(json_string)
    except json.JSONDecodeError:
        # Include full raw text for debugging
        data = {"error": "invalid format after extraction", "raw_text": text}
    
    return data


def parse_response(response_content):
    """Parse the response content to extract JSON data (matches query_openai_api.py)."""
    try:
        return json.loads(response_content)
    except json.JSONDecodeError:
        return extract_and_parse_json(response_content)


def create_batch_request(custom_id, model, messages, temperature=None):
    """
    Create a single batch request in the required format.
    
    Format:
    {"custom_id": "request-1", "method": "POST", "url": "/v1/chat/completions", 
     "body": {"model": "gpt-4o-mini", "messages": [...], "response_format": {"type": "json_object"}}}
    """
    body = {
        "model": model,
        "messages": messages,
        "response_format": {"type": "json_object"},
    }
    if temperature is not None:
        body["temperature"] = temperature
    return {
        "custom_id": custom_id,
        "method": "POST", 
        "url": "/v1/chat/completions",
        "body": body,
    }


def create_batch_request_native_fc(custom_id, model, messages, tools, temperature=None):
    """Create a batch request with native tool-use (function calling via API tools param)."""
    body = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "required",
        "parallel_tool_calls": True,
    }
    if temperature is not None:
        body["temperature"] = temperature
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": body,
    }


def prepare_batch_file(dataset, model, instruction, output_path, temperature=None):
    """
    Prepare a JSONL file for batch processing.
    
    Args:
        dataset: DataFrame with columns ['id', 'utterances', ...]
        model: Model name
        instruction: Prompt instruction type
        output_path: Path to save the JSONL file
        temperature: Sampling temperature for API calls
        
    Returns:
        Path to the created JSONL file
    """
    system_prompt = SYSTEM_PROMPTS_MAP[instruction]
    system_messages = get_system_messages(system_prompt)
    
    requests = []
    
    for _, row in dataset.iterrows():
        sample_id = str(row.get("id") or row.get("sample_id", "unknown"))
        
        # Build utterances list from JSONL format columns
        order_utterance = row.get("original_order_utterance", "")
        amendment_utterance = row.get("amendment_utterance")
        
        if is_fc_native_prompt(instruction):
            from prompts.tool_definitions import FC_NATIVE_TOOLS_OPENAI
            if amendment_utterance:
                original_order = row.get("original_order", {})
                if isinstance(original_order, str):
                    original_order = json.loads(original_order)
                fc_msgs = build_fc_messages(order_utterance, original_order, amendment_utterance)
                messages = system_messages + fc_msgs
            else:
                messages = system_messages + [{"role": "user", "content": order_utterance}]
            request = create_batch_request_native_fc(
                custom_id=sample_id, model=model, messages=messages,
                tools=FC_NATIVE_TOOLS_OPENAI, temperature=temperature,
            )
            requests.append(request)
            continue
        elif is_fc_prompt(instruction):
            if amendment_utterance:
                original_order = row.get("original_order", {})
                if isinstance(original_order, str):
                    original_order = json.loads(original_order)
                fc_msgs = build_fc_messages(order_utterance, original_order, amendment_utterance)
                messages = system_messages + fc_msgs
            else:
                messages = system_messages + [{"role": "user", "content": order_utterance}]
        else:
            if amendment_utterance:
                utterances = [order_utterance, amendment_utterance]
            else:
                utterances = [order_utterance]
            messages = system_messages + get_user_messages(utterances)
        
        request = create_batch_request(
            custom_id=sample_id,
            model=model,
            messages=messages,
            temperature=temperature,
        )
        requests.append(request)
    
    # Write to JSONL
    with open(output_path, 'w') as f:
        for request in requests:
            f.write(json.dumps(request) + '\n')
    
    print(f"Created batch file with {len(requests)} requests: {output_path}")
    return output_path


def upload_batch_file(file_path):
    """Upload a batch file to OpenAI."""
    with open(file_path, 'rb') as f:
        file_response = client.files.create(
            file=f,
            purpose="batch"
        )
    print(f"Uploaded file: {file_response.id}")
    return file_response.id


def create_batch_job(input_file_id, description=None):
    """Create a batch job."""
    batch = client.batches.create(
        input_file_id=input_file_id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        metadata={
            "description": description or "Amendment evaluation batch"
        }
    )
    print(f"Created batch job: {batch.id}")
    print(f"Status: {batch.status}")
    return batch


def check_batch_status(batch_id):
    """Check the status of a batch job."""
    batch = client.batches.retrieve(batch_id)
    
    print(f"\nBatch ID: {batch.id}")
    print(f"Status: {batch.status}")
    print(f"Created: {datetime.fromtimestamp(batch.created_at)}")
    
    if batch.request_counts:
        print(f"Requests - Total: {batch.request_counts.total}, "
              f"Completed: {batch.request_counts.completed}, "
              f"Failed: {batch.request_counts.failed}")
    
    if batch.status == "completed":
        print(f"Output file ID: {batch.output_file_id}")
        if batch.error_file_id:
            print(f"Error file ID: {batch.error_file_id}")
    
    return batch


def download_batch_results(batch_id, output_path):
    """Download results from a completed batch job."""
    batch = client.batches.retrieve(batch_id)
    
    if batch.status != "completed":
        print(f"Batch is not completed yet. Status: {batch.status}")
        return None
    
    if not batch.output_file_id:
        print("No output file available")
        return None
    
    # Download the output file
    file_response = client.files.content(batch.output_file_id)
    
    with open(output_path, 'w') as f:
        f.write(file_response.text)
    
    print(f"Downloaded results to: {output_path}")
    
    # Also download errors if any
    if batch.error_file_id:
        error_path = output_path.replace('.jsonl', '_errors.jsonl')
        error_response = client.files.content(batch.error_file_id)
        with open(error_path, 'w') as f:
            f.write(error_response.text)
        print(f"Downloaded errors to: {error_path}")
    
    return output_path


def parse_batch_results(results_path, output_path, dataset_path=None, model=None, instruction=None, dataset_name=None, rerun_metadata_path=None, run_idx=0):
    """
    Parse batch results into the standard predictions format.
    
    Args:
        results_path: Path to the raw batch results JSONL
        output_path: Path to save the parsed predictions JSONL
        dataset_path: Optional path to original dataset for enriching results
        model: Model name (for metadata)
        instruction: Instruction/prompt name (for metadata)
        dataset_name: Dataset name (for metadata)
        rerun_metadata_path: Optional path to rerun metadata JSON (for merging with correct predictions)
    """
    # Load rerun metadata if provided
    rerun_info = None
    correct_records_to_copy = []
    rerun_ids_with_reasons = {}
    source_predictions_path = None
    
    if rerun_metadata_path and Path(rerun_metadata_path).exists():
        print(f"Loading rerun metadata: {rerun_metadata_path}")
        with open(rerun_metadata_path, 'r') as f:
            rerun_info = json.load(f)
        
        rerun_ids_with_reasons = rerun_info.get("rerun_reasons", {})
        source_predictions_path = rerun_info.get("source_predictions_path")
        
        # Load correct records from source predictions
        if source_predictions_path and Path(source_predictions_path).exists():
            rerun_ids = set(rerun_ids_with_reasons.keys())
            with open(source_predictions_path, 'r') as f:
                for line in f:
                    try:
                        record = json.loads(line)
                        sample_id = str(record.get('id', ''))
                        if sample_id not in rerun_ids:
                            correct_records_to_copy.append(record)
                    except:
                        continue
            print(f"Will merge {len(correct_records_to_copy)} correct predictions from source")
    
    # Load original dataset if provided (to get groundtruth, dimensions, etc.)
    dataset_lookup = {}
    if dataset_path and Path(dataset_path).exists():
        print(f"Loading original dataset for enrichment: {dataset_path}")
        dataset = pd.read_json(dataset_path, lines=True)
        for _, row in dataset.iterrows():
            sample_id = str(row.get("id") or row.get("sample_id", "unknown"))
            dataset_lookup[sample_id] = row.to_dict()
    
    predictions = []
    
    # First, add correct records from source (if in rerun mode)
    if correct_records_to_copy:
        print(f"Copying {len(correct_records_to_copy)} correct predictions from source...")
        for record in correct_records_to_copy:
            if 'metadata' in record:
                record['metadata']['original_prompt'] = record['metadata'].get('prompt', rerun_info.get('source_instruction'))
                record['metadata']['prompt'] = instruction
                record['metadata']['rerun_source'] = source_predictions_path
                record['metadata']['copied_from_source'] = True
            predictions.append(record)
    
    # Parse new batch results
    with open(results_path, 'r') as f:
        for line in f:
            result = json.loads(line)
            
            custom_id = result["custom_id"]
            response = result.get("response", {})
            
            fc_response = None
            fc_fallback = False

            if response.get("status_code") == 200:
                body = response.get("body", {})
                choices = body.get("choices", [])
                raw_model_output = None
                if choices:
                    if is_fc_native_prompt(instruction):
                        from prompts.tool_definitions import tool_calls_to_edit_params
                        original_row_for_fc = dataset_lookup.get(custom_id, {})
                        amendment_utt = original_row_for_fc.get("amendment_utterance")
                        if amendment_utt:
                            orig_order = original_row_for_fc.get("original_order", {})
                            if isinstance(orig_order, str):
                                orig_order = json.loads(orig_order)
                        else:
                            orig_order = {"main": None, "side": None, "drink": None, "dessert": None}
                        msg = choices[0].get("message", {})
                        raw_tc = msg.get("tool_calls", [])
                        raw_model_output = msg.get("content") or [{"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]} for tc in raw_tc]
                        raw_tool_calls = [
                            (tc["function"]["name"], json.loads(tc["function"]["arguments"]))
                            for tc in raw_tc
                        ]
                        fc_response = raw_tool_calls
                        try:
                            edit_params = tool_calls_to_edit_params(raw_tool_calls)
                            updated_order = apply_edit(orig_order, edit_params)
                            prediction = category_order_to_items(updated_order)
                            fc_fallback = False
                        except Exception as e:
                            prediction = {"error": f"fc_native_apply_failed: {e}", "raw_tool_calls": str(raw_tc)}
                            fc_fallback = False
                    elif is_fc_prompt(instruction):
                        content = choices[0].get("message", {}).get("content", "")
                        raw_model_output = content
                        parsed = parse_response(content)
                        fc_response = parsed
                        original_row_for_fc = dataset_lookup.get(custom_id, {})
                        amendment_utt = original_row_for_fc.get("amendment_utterance")
                        if amendment_utt:
                            orig_order = original_row_for_fc.get("original_order", {})
                            if isinstance(orig_order, str):
                                orig_order = json.loads(orig_order)
                        else:
                            orig_order = {"main": None, "side": None, "drink": None, "dessert": None}
                        try:
                            prediction, fc_fallback = apply_fc_prediction(orig_order, parsed)
                        except Exception as e:
                            prediction = {"error": f"fc_apply_failed: {e}", "raw_text": content}
                            fc_fallback = False
                    else:
                        content = choices[0].get("message", {}).get("content", "")
                        parsed = parse_response(content)
                        prediction = parsed
                else:
                    prediction = {"error": "no_choices"}
                is_error = False
            else:
                error = result.get("error", {})
                prediction = {"error": error.get("message", "unknown_error")}
                is_error = True
            
            # Get original row data if available
            original_row = dataset_lookup.get(custom_id, {})
            
            # Build utterances from original data
            order_utterance = original_row.get("original_order_utterance", "")
            amendment_utterance = original_row.get("amendment_utterance")
            if amendment_utterance:
                utterances = [order_utterance, amendment_utterance]
            else:
                utterances = [order_utterance] if order_utterance else []
            
            # Build metadata
            row_metadata = original_row.get("metadata", {})
            metadata = {
                "model": model or body.get("model") if response.get("status_code") == 200 else model,
                "prompt": instruction,
                "dataset": dataset_name,
                "amendment_type": row_metadata.get("amendment_type") if isinstance(row_metadata, dict) else None,
                "timestamp": datetime.now().isoformat(),
                "source": "batch_api",
                "run_idx": run_idx
            }
            if is_error:
                metadata["error"] = True
            
            # Add rerun info if applicable
            if rerun_info:
                metadata["rerun_from"] = rerun_info.get("source_instruction")
                metadata["rerun_source"] = source_predictions_path
                metadata["rerun_reason"] = rerun_ids_with_reasons.get(custom_id, "unknown")
            
            pred_record = {
                "id": custom_id,
                "utterances": utterances,
                "prediction": prediction,
                "groundtruth": original_row.get("groundtruth", None),
                "dimensions": original_row.get("dimensions", {}),
                "difficulty": original_row.get("difficulty", {}),
                "metadata": metadata
            }

            if fc_response is not None:
                pred_record["fc_response"] = fc_response
                pred_record["fc_fallback"] = fc_fallback
            if raw_model_output is not None:
                pred_record["raw_model_output"] = raw_model_output
            
            predictions.append(pred_record)
    
    # Write parsed predictions
    with open(output_path, 'w') as f:
        for pred in predictions:
            f.write(json.dumps(pred) + '\n')
    
    print(f"Parsed {len(predictions)} predictions to: {output_path}")
    if correct_records_to_copy:
        print(f"  (includes {len(correct_records_to_copy)} copied + {len(predictions) - len(correct_records_to_copy)} new)")
    return output_path


def list_batches(limit=10):
    """List recent batch jobs."""
    batches = client.batches.list(limit=limit)
    
    print(f"\nRecent batch jobs (limit={limit}):")
    print("-" * 80)
    
    for batch in batches.data:
        status_emoji = {
            "completed": "✅",
            "failed": "❌",
            "in_progress": "🔄",
            "validating": "⏳",
            "finalizing": "⏳",
            "cancelling": "🚫",
            "cancelled": "🚫",
            "expired": "⏰"
        }.get(batch.status, "❓")
        
        created = datetime.fromtimestamp(batch.created_at).strftime("%Y-%m-%d %H:%M")
        desc = batch.metadata.get("description", "No description") if batch.metadata else "No description"
        
        print(f"{status_emoji} {batch.id} | {batch.status:12} | {created} | {desc[:40]}")
    
    print("-" * 80)


def cancel_batch(batch_id):
    """Cancel a batch job."""
    batch = client.batches.cancel(batch_id)
    print(f"Cancelled batch: {batch.id}")
    print(f"Status: {batch.status}")
    return batch


def get_args():
    parser = argparse.ArgumentParser(
        description="OpenAI Batch API for cost-effective large-scale evaluation"
    )
    
    parser.add_argument(
        "--action",
        type=str,
        choices=["submit", "status", "download", "parse", "list", "cancel"],
        required=True,
        help="Action to perform"
    )
    
    parser.add_argument(
        "--model",
        type=str,
        choices=BATCH_SUPPORTED_MODELS,
        default="gpt-4.1-nano",
        help="Model name (for submit action)"
    )
    
    parser.add_argument(
        "--instruction",
        type=str,
        choices=list(SYSTEM_PROMPTS_MAP.keys()),
        default="menu",
        help="Instruction type for system message"
    )
    
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default="datasets",
        help="Directory containing dataset JSONL files"
    )
    
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="all_inference_tests",
        help="Dataset filename (without .jsonl extension)"
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/broad/model_outputs",
        help="Directory to save output files"
    )
    
    parser.add_argument(
        "--batch_id",
        type=str,
        help="Batch ID (for status, download, cancel actions)"
    )
    
    parser.add_argument(
        "--output_file",
        type=str,
        help="Output file path (for download action)"
    )
    
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode (sample 5 rows)"
    )
    
    # Re-run errors functionality (for submit action)
    parser.add_argument("--rerun-errors", action="store_true", help="Re-run only examples that had errors")
    parser.add_argument("--include-incorrect", action="store_true", help="Also include incorrect predictions")
    parser.add_argument("--source-instruction", type=str, default="menu", help="Source instruction to check for errors")
    parser.add_argument("--source-model", type=str, default=None, help="Source model to check for errors")
    parser.add_argument("--source-dataset", type=str, default="dataset", help="Source dataset name")
    parser.add_argument("--eval-results-dir", type=str, default="results/broad/eval_results/k5", help="Eval results directory")
    parser.add_argument("--rerun-metadata", type=str, help="Path to rerun metadata JSON (for parse/download action)")
    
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
    parser.add_argument("--batch-log", type=str, default=None,
                        help="Path to CSV log file. On submit, appends provider,model,run_idx,batch_id.")
    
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
    args = get_args()
    
    if args.action == "submit":
        # Check for two-step prompts (not supported in batch mode)
        if is_two_step_prompt(args.instruction):
            print("Error: Two-step prompts are not supported in Batch API.")
            print("   The Batch API cannot maintain conversational context between turns.")
            print(f"\n   Use the standard API instead:")
            print(f"   python query_openai_api.py --model {args.model} --instruction {args.instruction}")
            sys.exit(1)
        
        # Handle rerun modes - determine dataset path first
        rerun_errors = args.rerun_errors
        rerun_regenerated = args.rerun_regenerated
        include_incorrect = args.include_incorrect
        source_instruction = args.source_instruction
        source_model = args.source_model or args.model
        source_dataset = args.source_dataset
        correct_records_to_copy = []
        rerun_ids_with_reasons = {}
        source_predictions_path = None
        rerun_metadata = None
        
        # Determine dataset path based on mode
        if rerun_regenerated:
            dataset_path = Path(args.regenerated_dataset)
        else:
            dataset_path = Path(args.dataset_dir) / f"{args.dataset_name}.jsonl"
        
        # Load dataset (JSONL format to preserve native Python types)
        print(f"Loading dataset: {dataset_path}")
        dataset = pd.read_json(dataset_path, lines=True)
        original_size = len(dataset)
        
        if rerun_regenerated:
            if args.run_idx is not None:
                source_pred_file = f"{source_dataset}_predictions__run_{args.run_idx}.jsonl"
            else:
                source_pred_file = f"{source_dataset}_predictions.jsonl"
            source_predictions_path = Path(args.output_dir) / source_model / source_instruction / source_pred_file
            regeneration_reason_filter = args.regeneration_reason
            
            print(f"\n{'='*60}")
            print("RERUN-REGENERATED MODE (Batch)")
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
            print(f"Will copy (after batch completes): {len(correct_records_to_copy)} existing predictions")
            
            if not rerun_ids_with_reasons:
                print("No regenerated examples to re-run. Exiting.")
                sys.exit(0)
            
            rerun_ids = set(rerun_ids_with_reasons.keys())
            dataset['id_str'] = dataset['id'].astype(str) if 'id' in dataset.columns else dataset['sample_id'].astype(str)
            dataset = dataset[dataset['id_str'].isin(rerun_ids)]
            dataset = dataset.drop(columns=['id_str'])
            
            print(f"Filtered dataset: {len(dataset)} / {original_size} samples")
            print(f"{'='*60}\n")
            
            # Save the rerun metadata for later parsing
            rerun_metadata = {
                "rerun_mode": "regenerated",
                "regeneration_reason_filter": regeneration_reason_filter,
                "source_instruction": source_instruction,
                "source_model": source_model,
                "source_predictions_path": str(source_predictions_path),
                "rerun_ids": list(rerun_ids_with_reasons.keys()),
                "rerun_reasons": rerun_ids_with_reasons,
                "correct_records_count": len(correct_records_to_copy),
                "run_idx": args.run_idx,
            }
        
        elif rerun_errors:
            eval_results_path = Path(args.eval_results_dir) / f"{source_model}_{source_instruction}.json"
            source_predictions_path = Path(args.output_dir) / source_model / source_instruction / f"{source_dataset}_predictions.jsonl"
            
            print(f"\n{'='*60}")
            print("RERUN-ERRORS MODE (Batch)")
            print(f"{'='*60}")
            print(f"Eval results: {eval_results_path}")
            print(f"Source predictions: {source_predictions_path}")
            print(f"Include incorrect: {include_incorrect}")
            print()
            
            correct_records_to_copy, rerun_ids_with_reasons = load_from_eval_results(
                eval_results_path, source_predictions_path, include_incorrect=include_incorrect
            )
            
            print(f"\nWill re-query: {len(rerun_ids_with_reasons)} examples")
            print(f"Will copy (after batch completes): {len(correct_records_to_copy)} existing predictions")
            
            if not rerun_ids_with_reasons:
                print("No examples to re-run. Exiting.")
                sys.exit(0)
            
            rerun_ids = set(rerun_ids_with_reasons.keys())
            dataset['id_str'] = dataset['id'].astype(str) if 'id' in dataset.columns else dataset['sample_id'].astype(str)
            dataset = dataset[dataset['id_str'].isin(rerun_ids)]
            dataset = dataset.drop(columns=['id_str'])
            
            print(f"Filtered dataset: {len(dataset)} / {original_size} samples")
            print(f"{'='*60}\n")
            
            # Save the rerun metadata for later parsing
            rerun_metadata = {
                "rerun_mode": "errors",
                "source_instruction": source_instruction,
                "source_model": source_model,
                "source_predictions_path": str(source_predictions_path),
                "include_incorrect": include_incorrect,
                "rerun_ids": list(rerun_ids_with_reasons.keys()),
                "rerun_reasons": rerun_ids_with_reasons,
                "correct_records_count": len(correct_records_to_copy)
            }
        
        if args.debug:
            dataset = dataset.sample(min(5, len(dataset)))
            print(f"Debug mode: sampling {len(dataset)} rows")
        
        print(f"Dataset size: {len(dataset)} samples")
        print(f"Model: {args.model}")
        print(f"Instruction: {args.instruction}")
        
        # Create output directory (separate debug outputs from production)
        if args.debug:
            output_dir = Path(args.output_dir) / "debug" / args.model / args.instruction
        else:
            output_dir = Path(args.output_dir) / args.model / args.instruction
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create batch file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if rerun_regenerated:
            reason_suffix = f"_{args.regeneration_reason}" if args.regeneration_reason else ""
            run_suffix = f"__run_{args.run_idx}" if args.run_idx is not None else ""
            batch_file = output_dir / f"batch_rerun_regenerated{reason_suffix}{run_suffix}_{timestamp}.jsonl"
        elif rerun_errors:
            suffix = "errors_and_incorrect" if include_incorrect else "errors"
            batch_file = output_dir / f"batch_rerun_{suffix}_{timestamp}.jsonl"
        else:
            batch_file = output_dir / f"batch_requests_{timestamp}.jsonl"
        prepare_batch_file(dataset, args.model, args.instruction, batch_file, temperature=args.temperature)
        
        # Upload and create batch job
        file_id = upload_batch_file(batch_file)
        
        if rerun_regenerated:
            description = f"RERUN-REGEN | {args.model} | {args.instruction} | {len(dataset)} regenerated from {source_instruction}"
        elif rerun_errors:
            description = f"RERUN | {args.model} | {args.instruction} | {len(dataset)} errors from {source_instruction}"
        else:
            description = f"{args.model} | {args.instruction} | {args.dataset_name} | {len(dataset)} samples"
        batch = create_batch_job(file_id, description)
        
        # Save rerun metadata for later use when parsing results
        if rerun_regenerated or rerun_errors:
            rerun_metadata["batch_id"] = batch.id
            metadata_file = output_dir / f"rerun_metadata_{batch.id}.json"
            with open(metadata_file, 'w') as f:
                json.dump(rerun_metadata, f, indent=2)
            print(f"\nSaved rerun metadata to: {metadata_file}")
            print(f"(Use this file when parsing results to merge with correct predictions)")
        
        print(f"\n{'='*80}")
        print("BATCH JOB SUBMITTED")
        print(f"{'='*80}")
        print(f"Batch ID: {batch.id}")
        print(f"Status: {batch.status}")
        if rerun_errors:
            print(f"Mode: Re-running {len(dataset)} errors from {source_instruction}")
        print(f"\nTo check status:")
        print(f"  python query_openai_batch.py --action status --batch_id {batch.id}")
        print(f"\nTo download results when complete:")
        print(f"  python query_openai_batch.py --action download --batch_id {batch.id}")
        print(f"{'='*80}")
        
        if args.batch_log:
            log_run = args.run_idx if args.run_idx is not None else 0
            log_path = Path(args.batch_log)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, 'a') as log_f:
                log_f.write(f"openai,{args.model},{log_run},{batch.id}\n")
            print(f"Logged batch ID to: {args.batch_log}")
        
    elif args.action == "status":
        if not args.batch_id:
            print("Error: --batch_id required for status action")
            sys.exit(1)
        check_batch_status(args.batch_id)
        
    elif args.action == "download":
        if not args.batch_id:
            print("Error: --batch_id required for download action")
            sys.exit(1)
        
        # Determine output path
        if args.output_file:
            output_path = args.output_file
        else:
            output_dir = Path(args.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"batch_results_{args.batch_id}.jsonl"
        
        raw_results = download_batch_results(args.batch_id, str(output_path))
        
        if raw_results:
            # Parse into standard format (with dataset enrichment if available)
            parsed_path = str(output_path).replace('.jsonl', '_parsed.jsonl')
            dataset_path = Path(args.dataset_dir) / f"{args.dataset_name}.jsonl"
            parse_batch_results(
                raw_results, 
                parsed_path,
                dataset_path=str(dataset_path) if dataset_path.exists() else None,
                model=args.model,
                instruction=args.instruction,
                dataset_name=args.dataset_name,
                rerun_metadata_path=args.rerun_metadata,
                run_idx=args.run_idx or 0
            )
        
    elif args.action == "parse":
        if not args.output_file:
            print("Error: --output_file required for parse action (path to raw results)")
            sys.exit(1)
        parsed_path = args.output_file.replace('.jsonl', '_parsed.jsonl')
        dataset_path = Path(args.dataset_dir) / f"{args.dataset_name}.jsonl"
        parse_batch_results(
            args.output_file, 
            parsed_path,
            dataset_path=str(dataset_path) if dataset_path.exists() else None,
            model=args.model,
            instruction=args.instruction,
            dataset_name=args.dataset_name,
            rerun_metadata_path=args.rerun_metadata,
            run_idx=args.run_idx or 0
        )
        
    elif args.action == "list":
        list_batches()
        
    elif args.action == "cancel":
        if not args.batch_id:
            print("Error: --batch_id required for cancel action")
            sys.exit(1)
        cancel_batch(args.batch_id)


"""
Google Gemini Batch API Query Script

Uses the Gemini Batch API for 50% cost savings on large-scale evaluations.
Batch jobs complete within ~24 hours but are significantly cheaper than standard API calls.

NOTE: Two-step prompts (e.g., menu_two_steps) are NOT supported in batch mode.
      The Batch API cannot maintain conversational context between turns.
      Use query_google_api.py for two-step prompts instead.

      Function-calling prompts (e.g., menu_simple_fc) ARE supported.
      The multi-turn FC messages are pre-built at batch file creation time,
      and apply_fc_prediction post-processing runs during parse_batch_results.

Usage:
    # Create and submit a batch job
    python query_google_batch.py --action submit --model gemini-2.5-flash --instruction menu_simple

    # Check status / download single job
    python query_google_batch.py --action status --batch_id <batch_id>
    python query_google_batch.py --action download --batch_id <batch_id> --predictions-path <path>

    # List all batch jobs
    python query_google_batch.py --action list

See: https://ai.google.dev/gemini-api/docs/batch-api

Equivalent API runs (query_google_api.py). Run 3 uses --resume.
---
python query/query_google_api.py --model gemini-2.5-pro --instruction menu_simple --dataset_name dataset_simple_constrained --dataset_dir datasets --output_dir results/broad/model_outputs_temp0 --temperature 0 --run-idx 0

python query/query_google_api.py --model gemini-2.5-pro --instruction menu_simple --dataset_name dataset_simple_constrained --dataset_dir datasets --output_dir results/broad/model_outputs --run-idx 3 --resume

python query/query_google_api.py --model gemini-2.5-pro --instruction menu_simple --dataset_name dataset_simple_constrained --dataset_dir datasets --output_dir results/broad/model_outputs --run-idx 4
---

Batch equivalents (query_google_batch.py):
---
# 1. Submit (run each, record batch ID). Run 3 uses --resume to only query remaining examples.
python query/query_google_batch.py --action submit --model gemini-2.5-pro --instruction menu_simple --dataset_name dataset_simple_constrained --dataset_dir datasets --output_dir results/broad/model_outputs_temp0 --temperature 0 --run-idx 0

python query/query_google_batch.py --action submit --model gemini-2.5-pro --instruction menu_simple --dataset_name dataset_simple_constrained --dataset_dir datasets --output_dir results/broad/model_outputs --run-idx 3 --resume

python query/query_google_batch.py --action submit --model gemini-2.5-pro --instruction menu_simple --dataset_name dataset_simple_constrained --dataset_dir datasets --output_dir results/broad/model_outputs --run-idx 4

# 2. Check status (replace <BATCH_ID> with each ID)
python query/query_google_batch.py --action status --batch_id <BATCH_ID>

# 3. Download when ready (replace <BATCH_ID> with each ID)
python query/query_google_batch.py --action download --batch_id <BATCH_ID> --model gemini-2.5-pro --instruction menu_simple --dataset_name dataset_simple_constrained --dataset_dir datasets --run-idx 0 --predictions-path results/broad/model_outputs_temp0/gemini-2.5-pro/menu_simple/dataset_simple_constrained_predictions.jsonl

python query/query_google_batch.py --action download --batch_id <BATCH_ID> --model gemini-2.5-pro --instruction menu_simple --dataset_name dataset_simple_constrained --dataset_dir datasets --run-idx 3 --predictions-path results/broad/model_outputs/gemini-2.5-pro/menu_simple/dataset_simple_constrained_predictions__run_3.jsonl

python query/query_google_batch.py --action download --batch_id <BATCH_ID> --model gemini-2.5-pro --instruction menu_simple --dataset_name dataset_simple_constrained --dataset_dir datasets --run-idx 4 --predictions-path results/broad/model_outputs/gemini-2.5-pro/menu_simple/dataset_simple_constrained_predictions__run_4.jsonl
---
"""

import json
import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from api_key import google_api_key
from google import genai
from google.genai import types
import pandas as pd

# Add current directory to path to ensure imports work
current_dir = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(str(current_dir))

from prompts.prompt_config import SYSTEM_PROMPTS_MAP, is_two_step_prompt, is_fc_prompt, is_fc_native_prompt
from query.query_google_api import extract_and_parse_json
from query.query_openai_api import (
    apply_fc_prediction, _order_items_sparse,
)
from edit_function.edit_executor import apply_edit, category_order_to_items

# Initialize Google client
client = genai.Client(api_key=google_api_key)

# Models supported by Gemini Batch API (check docs for current list)
BATCH_SUPPORTED_MODELS = [
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-1.5-pro",
    "gemini-1.5-flash",
]


def parse_response(response_content):
    """Parse the response content to extract JSON data (matches query_google_api.py)."""
    try:
        return json.loads(response_content)
    except json.JSONDecodeError:
        return extract_and_parse_json(response_content)


def get_system_messages(system_prompt):
    """Create system message (as first user message for legacy compatibility)."""
    return [{"role": "user", "parts": [system_prompt]}]


def get_user_messages(utterances):
    """Create user message parts for the conversation."""
    return [{"role": "user", "parts": [utterance]} for utterance in utterances]


def load_from_eval_results(eval_results_path, predictions_path, include_incorrect=False):
    """Load IDs to rerun from eval results file, and correct predictions to copy."""
    rerun_ids_with_reasons = {}

    if not Path(eval_results_path).exists():
        print(f"Warning: Eval results file not found: {eval_results_path}")
        return [], rerun_ids_with_reasons

    with open(eval_results_path, "r") as f:
        eval_results = json.load(f)

    aggregate = eval_results.get("aggregate", {})
    error_ids = set(aggregate.get("error_ids", []))
    incorrect_ids = set(aggregate.get("incorrect_ids", []))
    errors_list = eval_results.get("errors", [])

    error_messages = {e["id"]: e.get("error", "") for e in errors_list}

    api_error_count = 0
    parse_error_count = 0

    for error_id in error_ids:
        error_msg = error_messages.get(error_id, "").lower()
        if "invalid format" in error_msg or "parse" in error_msg or "json" in error_msg:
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
        with open(predictions_path, "r") as f:
            for line in f:
                try:
                    record = json.loads(line)
                    sample_id = str(record.get("id", ""))
                    if sample_id not in rerun_ids:
                        correct_records.append(record)
                except Exception:
                    continue

    print(f"  Records to copy: {len(correct_records)}")

    return correct_records, rerun_ids_with_reasons


def load_processed_ids_from_predictions(predictions_path):
    """
    Load already-processed IDs from a predictions file (excluding errors).
    Same logic as query_google_api.py --resume.
    Returns (processed_ids, error_count).
    Records with prediction["error"] are excluded so resume will re-query failed examples.
    """
    processed_ids = set()
    error_count = 0
    if not Path(predictions_path).exists():
        return processed_ids, error_count
    with open(predictions_path, "r") as f:
        for line in f:
            try:
                record = json.loads(line)
                prediction = record.get("prediction", {})
                if isinstance(prediction, dict) and "error" in prediction:
                    error_count += 1
                    continue
                processed_ids.add(str(record.get("id", "")))
            except Exception:
                continue
    return processed_ids, error_count


def load_regenerated_records(dataset_path, source_predictions_path, filter_reason=None):
    """
    Load IDs to rerun from dataset file (examples with regenerated flag),
    and correct predictions to copy from the source predictions.
    """
    rerun_ids_with_reasons = {}

    if not Path(dataset_path).exists():
        print(f"Error: Dataset file not found: {dataset_path}")
        return [], rerun_ids_with_reasons

    regenerated_count = 0
    filtered_count = 0
    with open(dataset_path, "r") as f:
        for line in f:
            try:
                record = json.loads(line)
                sample_id = str(record.get("sample_id", record.get("id", "")))
                metadata = record.get("metadata", {})

                if metadata.get("regenerated", False):
                    reason = metadata.get("regeneration_reason", "unknown")
                    regenerated_count += 1

                    if filter_reason is None or reason == filter_reason:
                        rerun_ids_with_reasons[sample_id] = reason
                        filtered_count += 1
            except Exception:
                continue

    print(f"  Total records with regenerated flag: {regenerated_count}")
    if filter_reason:
        print(f"  Filtered by reason '{filter_reason}': {filtered_count}")

    correct_records = []
    rerun_ids = set(rerun_ids_with_reasons.keys())

    if Path(source_predictions_path).exists():
        with open(source_predictions_path, "r") as f:
            for line in f:
                try:
                    record = json.loads(line)
                    sample_id = str(record.get("id", ""))
                    if sample_id not in rerun_ids:
                        correct_records.append(record)
                except Exception:
                    continue
    else:
        print(f"  Warning: Source predictions file not found: {source_predictions_path}")

    print(f"  Records to copy from source: {len(correct_records)}")

    return correct_records, rerun_ids_with_reasons


def create_gemini_batch_request(sample_id, system_prompt, utterances=None,
                                temperature=None, contents=None):
    """
    Build one {"key": ..., "request": {...}} dict for Gemini batch JSONL.

    Request format per Gemini Batch API docs:
    - key: user-defined ID (sample_id)
    - request: GenerateContentRequest with contents, system_instruction, generation_config

    If `contents` is provided (pre-built list of role/parts dicts), it is used
    directly instead of building from `utterances`.
    """
    if contents is None:
        user_messages = get_user_messages(utterances)
        contents = []
        for msg in user_messages:
            parts = msg.get("parts", [])
            if isinstance(parts, str):
                parts = [parts]
            text_parts = [{"text": p} if isinstance(p, str) else p for p in parts]
            contents.append({"role": "user", "parts": text_parts})

    request = {
        "contents": contents,
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "generation_config": {
            "response_mime_type": "application/json",
        },
    }
    if temperature is not None:
        request["generation_config"]["temperature"] = temperature

    return {"key": sample_id, "request": request}


def create_gemini_batch_request_native_fc(sample_id, system_prompt, contents,
                                          tools_google, temperature=None):
    """Build a batch request dict with native function calling tool declarations."""
    tools_payload = [{"function_declarations": tools_google}]
    request = {
        "contents": contents,
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "tools": tools_payload,
        "tool_config": {"function_calling_config": {"mode": "ANY"}},
    }
    if temperature is not None:
        request.setdefault("generation_config", {})["temperature"] = temperature
    return {"key": sample_id, "request": request}


def prepare_batch_file(dataset, model, instruction, output_path, temperature=None):
    """
    Prepare a JSONL file for Gemini batch processing.

    Format: {"key": "sample_id", "request": GenerateContentRequest} per line.
    """
    system_prompt = SYSTEM_PROMPTS_MAP[instruction]

    fc_native_mode = is_fc_native_prompt(instruction)
    fc_mode = is_fc_prompt(instruction)

    with open(output_path, "w") as f:
        for _, row in dataset.iterrows():
            sample_id = str(row.get("id") or row.get("sample_id", "unknown"))

            order_utterance = row.get("original_order_utterance", "")
            amendment_utterance = row.get("amendment_utterance")

            if fc_native_mode:
                from prompts.tool_definitions import FC_NATIVE_TOOLS_GOOGLE
                if amendment_utterance:
                    original_order = row.get("original_order", {})
                    if isinstance(original_order, str):
                        original_order = json.loads(original_order)
                    order_json_str = json.dumps(_order_items_sparse(original_order))
                    fc_contents = [
                        {"role": "user", "parts": [{"text": order_utterance}]},
                        {"role": "model", "parts": [{"text": order_json_str}]},
                        {"role": "user", "parts": [{"text": amendment_utterance}]},
                    ]
                else:
                    fc_contents = [
                        {"role": "user", "parts": [{"text": order_utterance}]},
                    ]
                batch_req = create_gemini_batch_request_native_fc(
                    sample_id=sample_id,
                    system_prompt=system_prompt,
                    contents=fc_contents,
                    tools_google=FC_NATIVE_TOOLS_GOOGLE,
                    temperature=temperature,
                )
                f.write(json.dumps(batch_req) + "\n")
                continue
            elif fc_mode:
                if amendment_utterance:
                    original_order = row.get("original_order", {})
                    if isinstance(original_order, str):
                        original_order = json.loads(original_order)
                    order_json_str = json.dumps(_order_items_sparse(original_order))
                    fc_contents = [
                        {"role": "user", "parts": [{"text": order_utterance}]},
                        {"role": "model", "parts": [{"text": order_json_str}]},
                        {"role": "user", "parts": [{"text": amendment_utterance}]},
                    ]
                else:
                    fc_contents = [
                        {"role": "user", "parts": [{"text": order_utterance}]},
                    ]
                batch_req = create_gemini_batch_request(
                    sample_id=sample_id,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    contents=fc_contents,
                )
            else:
                if amendment_utterance:
                    utterances = [order_utterance, amendment_utterance]
                else:
                    utterances = [order_utterance]
                batch_req = create_gemini_batch_request(
                    sample_id=sample_id,
                    system_prompt=system_prompt,
                    utterances=utterances,
                    temperature=temperature,
                )
            f.write(json.dumps(batch_req) + "\n")

    count = len(dataset)
    print(f"Created batch file with {count} requests: {output_path}")
    return output_path


def upload_batch_file(file_path):
    """Upload batch file via Gemini File API. Returns file name for batch create."""
    # Use text/plain as mime_type - application/jsonl may not be supported (see issue #1547)
    uploaded = client.files.upload(
        file=str(file_path),
        config=types.UploadFileConfig(
            display_name=Path(file_path).name,
            mime_type="text/plain",
        ),
    )
    # Return the file name/uri for batches.create src parameter
    file_name = getattr(uploaded, "name", None) or getattr(uploaded, "uri", None) or str(uploaded)
    print(f"Uploaded file: {file_name}")
    return file_name


def create_batch_job(uploaded_file_name, model, display_name=None):
    """Create a batch job from the uploaded file."""
    kwargs = {"model": model, "src": uploaded_file_name}
    if display_name:
        kwargs["config"] = {"display_name": display_name}

    batch = client.batches.create(**kwargs)
    batch_id = getattr(batch, "name", None) or getattr(batch, "id", None) or str(batch)
    state = getattr(batch, "state", None) or getattr(batch, "status", "unknown")
    print(f"Created batch job: {batch_id}")
    print(f"State: {state}")
    return batch


def _get_batch_dest(batch):
    """Get dest (output) from batch, handling SDK attribute names."""
    dest = getattr(batch, "dest", None) or getattr(batch, "destination", None)
    if not dest:
        return None
    return getattr(dest, "file_name", None) or getattr(dest, "filename", None)


def check_batch_status(batch_id):
    """Check the status of a batch job."""
    batch = client.batches.get(name=batch_id)
    state = getattr(batch, "state", None) or getattr(batch, "status", "unknown")
    print(f"\nBatch ID: {batch_id}")
    print(f"State: {state}")

    create_time = getattr(batch, "create_time", None) or getattr(batch, "created_at", None)
    if create_time:
        try:
            print(f"Created: {datetime.fromtimestamp(create_time.timestamp())}")
        except (AttributeError, TypeError):
            print(f"Created: {create_time}")

    counts = getattr(batch, "request_counts", None) or getattr(batch, "requestCounts", None)
    if counts:
        print(f"Requests - Total: {getattr(counts, 'total', 0)}, Completed: {getattr(counts, 'completed', 0)}, Failed: {getattr(counts, 'failed', 0)}")

    file_name = _get_batch_dest(batch)
    if file_name:
        print(f"Output file: {file_name}")
    return batch


def download_batch_results(batch_id, output_path):
    """Download results from a completed batch job."""
    batch = client.batches.get(name=batch_id)
    state = getattr(batch, "state", None) or getattr(batch, "status", "unknown")
    if "SUCCEEDED" not in str(state).upper() and "completed" not in str(state).lower():
        print(f"Batch is not completed yet. State: {state}")
        return None

    file_name = _get_batch_dest(batch)
    if not file_name:
        print("No output file name available")
        return None

    file_content = client.files.download(file=file_name)
    content = file_content if isinstance(file_content, bytes) else str(file_content).encode("utf-8")
    with open(output_path, "wb") as f:
        f.write(content)
    print(f"Downloaded results to: {output_path}")

    error_dest = getattr(batch, "error_dest", None) or getattr(batch, "error_file", None)
    if error_dest:
        error_file_name = getattr(error_dest, "file_name", None) or getattr(error_dest, "filename", None)
        if error_file_name:
            error_path = output_path.replace(".jsonl", "_errors.jsonl")
            try:
                err_content = client.files.download(file=error_file_name)
                with open(error_path, "wb") as f:
                    f.write(err_content if isinstance(err_content, bytes) else str(err_content).encode("utf-8"))
                print(f"Downloaded errors to: {error_path}")
            except Exception as e:
                print(f"Could not download errors: {e}")

    return output_path


def parse_batch_results(
    results_path,
    output_path,
    dataset_path=None,
    model=None,
    instruction=None,
    dataset_name=None,
    rerun_metadata_path=None,
    run_idx=0,
):
    """
    Parse Gemini batch results JSONL into the standard predictions format.

    Gemini result format: each line is {"key": "sample_id", "response": {...}} or {"key": "...", "error": {...}}
    response contains candidates[0].content.parts[0].text for the model output.
    """
    rerun_info = None
    correct_records_to_copy = []
    rerun_ids_with_reasons = {}
    source_predictions_path = None

    if rerun_metadata_path and Path(rerun_metadata_path).exists():
        print(f"Loading rerun metadata: {rerun_metadata_path}")
        with open(rerun_metadata_path, "r") as f:
            rerun_info = json.load(f)

        rerun_ids_with_reasons = rerun_info.get("rerun_reasons", {})
        source_predictions_path = rerun_info.get("source_predictions_path")

        if source_predictions_path and Path(source_predictions_path).exists():
            rerun_ids = set(rerun_ids_with_reasons.keys())
            with open(source_predictions_path, "r") as f:
                for line in f:
                    try:
                        record = json.loads(line)
                        sample_id = str(record.get("id", ""))
                        if sample_id not in rerun_ids:
                            correct_records_to_copy.append(record)
                    except Exception:
                        continue
            print(f"Will merge {len(correct_records_to_copy)} correct predictions from source")

    dataset_lookup = {}
    dataset_ids = []
    if dataset_path and Path(dataset_path).exists():
        print(f"Loading original dataset for enrichment: {dataset_path}")
        dataset = pd.read_json(dataset_path, lines=True)
        id_col = "sample_id" if "sample_id" in dataset.columns else "id"
        dataset_ids = [str(r) for r in dataset[id_col]]
        for _, row in dataset.iterrows():
            sample_id = str(row.get("sample_id") or row.get("id", "unknown"))
            dataset_lookup[sample_id] = row.to_dict()

    predictions = []

    if correct_records_to_copy:
        print(f"Copying {len(correct_records_to_copy)} correct predictions from source...")
        for record in correct_records_to_copy:
            if "metadata" in record:
                record["metadata"]["original_prompt"] = record["metadata"].get("prompt", rerun_info.get("source_instruction"))
                record["metadata"]["prompt"] = instruction
                record["metadata"]["rerun_source"] = source_predictions_path
                record["metadata"]["copied_from_source"] = True
            # Re-enrich from dataset so dimensions/difficulty/utterances match non-batch format
            if dataset_lookup:
                row = dataset_lookup.get(str(record.get("id", "")), {})
                if row:
                    record["dimensions"] = row.get("dimensions", record.get("dimensions", {}))
                    record["difficulty"] = row.get("difficulty", record.get("difficulty", {}))
                    record["groundtruth"] = row.get("groundtruth", record.get("groundtruth"))
                    order_utt = row.get("original_order_utterance", "")
                    amend_utt = row.get("amendment_utterance")
                    record["utterances"] = [order_utt, amend_utt] if amend_utt else ([order_utt] if order_utt else [])
            predictions.append(record)

    with open(results_path, "r") as f:
        for line in f:
            result = json.loads(line)
            custom_id = result.get("key", result.get("custom_id", "unknown"))

            response = result.get("response", {})
            error = result.get("error", {})

            fc_response = None
            fc_fallback = False

            if response and not error:
                # Success: extract text from candidates[0].content.parts[0].text
                candidates = response.get("candidates", [])
                if candidates:
                    content = candidates[0].get("content", {})
                    parts = content.get("parts", [])
                    if parts:
                        if is_fc_native_prompt(instruction):
                            from prompts.tool_definitions import tool_calls_to_edit_params
                            raw_tool_calls = []
                            for p in parts:
                                fc = p.get("functionCall")
                                if fc:
                                    raw_tool_calls.append((fc["name"], fc.get("args", {})))
                            fc_response = raw_tool_calls
                            original_row_for_fc = dataset_lookup.get(custom_id, {})
                            amendment_utt = original_row_for_fc.get("amendment_utterance")
                            if amendment_utt:
                                orig_order = original_row_for_fc.get("original_order", {})
                                if isinstance(orig_order, str):
                                    orig_order = json.loads(orig_order)
                            else:
                                orig_order = {"main": None, "side": None, "drink": None, "dessert": None}
                            try:
                                edit_params = tool_calls_to_edit_params(raw_tool_calls)
                                updated_order = apply_edit(orig_order, edit_params)
                                prediction = category_order_to_items(updated_order)
                                fc_fallback = False
                            except Exception as e:
                                prediction = {"error": f"fc_native_apply_failed: {e}", "raw_parts": str(parts)}
                                fc_fallback = False
                        elif is_fc_prompt(instruction):
                            text = parts[0].get("text", "")
                            parsed = parse_response(text)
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
                                prediction = {"error": f"fc_apply_failed: {e}", "raw_text": text}
                                fc_fallback = False
                        else:
                            text = parts[0].get("text", "")
                            parsed = parse_response(text)
                            prediction = parsed
                    else:
                        prediction = {"error": "no_parts"}
                else:
                    prediction = {"error": "no_candidates"}
                is_error = False
            else:
                err_msg = error.get("message", "unknown_error")
                prediction = {"error": err_msg}
                is_error = True

            original_row = dataset_lookup.get(custom_id, {})
            order_utterance = original_row.get("original_order_utterance", "")
            amendment_utterance = original_row.get("amendment_utterance")
            if amendment_utterance:
                utterances = [order_utterance, amendment_utterance]
            else:
                utterances = [order_utterance] if order_utterance else []

            row_metadata = original_row.get("metadata", {})
            metadata = {
                "model": model or "unknown",
                "prompt": instruction,
                "dataset": dataset_name,
                "amendment_type": row_metadata.get("amendment_type") if isinstance(row_metadata, dict) else None,
                "timestamp": datetime.now().isoformat(),
                "source": "batch_api",
                "run_idx": run_idx,
            }
            if is_error:
                metadata["error"] = True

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
                "metadata": metadata,
            }

            if fc_response is not None:
                pred_record["fc_response"] = fc_response
                pred_record["fc_fallback"] = fc_fallback

            predictions.append(pred_record)

    # Sort to match dataset order (batch API returns arbitrary order)
    if dataset_ids:
        id_order = {sid: i for i, sid in enumerate(dataset_ids)}
        predictions.sort(key=lambda p: id_order.get(str(p["id"]), 999999))

    with open(output_path, "w") as f:
        for pred in predictions:
            f.write(json.dumps(pred) + "\n")

    print(f"Parsed {len(predictions)} predictions to: {output_path}")
    if correct_records_to_copy:
        print(f"  (includes {len(correct_records_to_copy)} copied + {len(predictions) - len(correct_records_to_copy)} new)")
    return output_path


def list_batches(limit=10):
    """List recent batch jobs."""
    batches_iter = client.batches.list()
    batches = list(batches_iter)[:limit]

    print(f"\nRecent batch jobs (limit={limit}):")
    print("-" * 80)

    state_emoji = {"SUCCEEDED": "✅", "FAILED": "❌", "RUNNING": "🔄", "PENDING": "⏳", "CANCELLED": "🚫", "EXPIRED": "⏰"}

    for batch in batches:
        batch_id = getattr(batch, "name", None) or getattr(batch, "id", "?")
        state = getattr(batch, "state", None) or getattr(batch, "status", "?")
        state_str = str(state).upper().replace("JOB_STATE_", "")
        emoji = next((v for k, v in state_emoji.items() if k in state_str), "❓")
        display_name = getattr(batch, "display_name", "") or ""
        create_time = getattr(batch, "create_time", None) or getattr(batch, "created_at", "")
        if create_time and hasattr(create_time, "strftime"):
            created = create_time.strftime("%Y-%m-%d %H:%M")
        elif create_time:
            created = str(create_time)[:16]
        else:
            created = ""
        print(f"{emoji} {batch_id} | {str(state):20} | {created} | {display_name[:40]}")
    print("-" * 80)


def cancel_batch(batch_id):
    """Cancel a running batch job."""
    batch = client.batches.cancel(name=batch_id)
    state = getattr(batch, "state", None) or getattr(batch, "status", "unknown")
    print(f"Cancelled batch: {batch_id}")
    print(f"State: {state}")
    return batch


def delete_batch(batch_id):
    """Delete a batch job."""
    client.batches.delete(name=batch_id)
    print(f"Deleted batch: {batch_id}")


def resolve_run_idx(output_dir: Path, base_filename: str, requested_idx=None):
    """Determine the run index for an experiment."""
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
    """Build the actual filename given a base and run index."""
    if run_idx == 0 and not explicit_run_0:
        return base_filename
    stem = base_filename.replace(".jsonl", "")
    return f"{stem}__run_{run_idx}.jsonl"


def get_args():
    parser = argparse.ArgumentParser(
        description="Gemini Batch API for cost-effective large-scale evaluation"
    )

    parser.add_argument(
        "--action",
        type=str,
        choices=["submit", "status", "download", "parse", "list", "cancel", "delete"],
        required=True,
        help="Action to perform",
    )

    parser.add_argument(
        "--model",
        type=str,
        default="gemini-2.5-flash",
        help="Model name (for submit action)",
    )

    parser.add_argument(
        "--instruction",
        type=str,
        choices=list(SYSTEM_PROMPTS_MAP.keys()),
        default="menu_simple",
        help="Instruction type for system message",
    )

    parser.add_argument(
        "--dataset_dir",
        type=str,
        default="datasets",
        help="Directory containing dataset JSONL files",
    )

    parser.add_argument(
        "--dataset_name",
        type=str,
        default="dataset_simple_constrained",
        help="Dataset filename (without .jsonl extension)",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/broad/model_outputs",
        help="Directory to save output files",
    )

    parser.add_argument(
        "--batch_id",
        type=str,
        help="Batch ID (for status, download, cancel, delete actions)",
    )

    parser.add_argument(
        "--output_file",
        type=str,
        help="Output file path for raw batch results (for download/parse action)",
    )

    parser.add_argument(
        "--predictions-path",
        type=str,
        help="Final path for parsed predictions (for download action). If set, parsed output is written here instead of _parsed.jsonl.",
    )

    parser.add_argument(
        "--results_path",
        type=str,
        help="Path to raw batch results JSONL (for parse action)",
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode (sample 5 rows)",
    )

    parser.add_argument("--rerun-errors", action="store_true", help="Re-run only examples that had errors")
    parser.add_argument("--include-incorrect", action="store_true", help="Also include incorrect predictions")
    parser.add_argument("--source-instruction", type=str, default="menu_simple", help="Source instruction to check for errors")
    parser.add_argument("--source-model", type=str, default=None, help="Source model to check for errors")
    parser.add_argument("--source-dataset", type=str, default="dataset_simple_constrained", help="Source dataset name")
    parser.add_argument(
        "--eval-results-dir",
        type=str,
        default="results/broad/eval_results/k5",
        help="Eval results directory",
    )
    parser.add_argument("--rerun-metadata", type=str, help="Path to rerun metadata JSON (for parse action)")

    parser.add_argument(
        "--rerun-regenerated",
        action="store_true",
        help="Re-run examples with metadata.regenerated=true",
    )
    parser.add_argument(
        "--regenerated-dataset",
        type=str,
        default="datasets/dataset_simple_constrained_v3.jsonl",
        help="Path to dataset with regenerated examples",
    )
    parser.add_argument(
        "--regeneration-reason",
        type=str,
        default=None,
        help="Filter regenerated examples by specific reason",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature for API calls",
    )
    parser.add_argument(
        "--run-idx",
        type=int,
        default=None,
        help="Run index for repeated experiments. None=auto-detect next available index.",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Only submit remaining examples. Load existing predictions, skip already-processed IDs, merge batch results on download.",
    )
    parser.add_argument(
        "--batch-log",
        type=str,
        default=None,
        help="Path to CSV log file. On submit, appends provider,model,run_idx,batch_id.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()

    if args.action == "submit":
        if is_two_step_prompt(args.instruction):
            print("Error: Two-step prompts are not supported in Batch API.")
            print("   The Batch API cannot maintain conversational context between turns.")
            print(f"\n   Use the standard API instead:")
            print(f"   python query_google_api.py --model {args.model} --instruction {args.instruction}")
            sys.exit(1)

        rerun_errors = args.rerun_errors
        rerun_regenerated = args.rerun_regenerated
        include_incorrect = args.include_incorrect
        source_instruction = args.source_instruction
        source_model = args.source_model or args.model
        source_dataset = args.source_dataset
        correct_records_to_copy = []
        rerun_ids_with_reasons = {}
        rerun_metadata = None

        if rerun_regenerated:
            dataset_path = Path(args.regenerated_dataset)
        else:
            dataset_path = Path(args.dataset_dir) / f"{args.dataset_name}.jsonl"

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
            dataset["id_str"] = dataset["id"].astype(str) if "id" in dataset.columns else dataset["sample_id"].astype(str)
            dataset = dataset[dataset["id_str"].isin(rerun_ids)]
            dataset = dataset.drop(columns=["id_str"])

            print(f"Filtered dataset: {len(dataset)} / {original_size} samples")
            print(f"{'='*60}\n")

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
            dataset["id_str"] = dataset["id"].astype(str) if "id" in dataset.columns else dataset["sample_id"].astype(str)
            dataset = dataset[dataset["id_str"].isin(rerun_ids)]
            dataset = dataset.drop(columns=["id_str"])

            print(f"Filtered dataset: {len(dataset)} / {original_size} samples")
            print(f"{'='*60}\n")

            rerun_metadata = {
                "rerun_mode": "errors",
                "source_instruction": source_instruction,
                "source_model": source_model,
                "source_predictions_path": str(source_predictions_path),
                "include_incorrect": include_incorrect,
                "rerun_ids": list(rerun_ids_with_reasons.keys()),
                "rerun_reasons": rerun_ids_with_reasons,
                "correct_records_count": len(correct_records_to_copy),
            }

        elif args.resume:
            run_idx = args.run_idx if args.run_idx is not None else 0
            base_filename = f"{args.dataset_name}_predictions.jsonl"
            output_filename = run_idx_filename(base_filename, run_idx, explicit_run_0=(run_idx == 0 and args.run_idx == 0))
            source_predictions_path = Path(args.output_dir) / args.model / args.instruction / output_filename

            print(f"\n{'='*60}")
            print("RESUME MODE (Batch)")
            print(f"{'='*60}")
            print(f"Source predictions: {source_predictions_path}")
            print()

            processed_ids, error_count = load_processed_ids_from_predictions(source_predictions_path)
            print(f"Found {len(processed_ids)} already processed, {error_count} errors (will re-query)")

            if not source_predictions_path.exists():
                print("No existing predictions file. Submitting full dataset.")
            elif processed_ids:
                dataset["id_str"] = dataset["id"].astype(str) if "id" in dataset.columns else dataset["sample_id"].astype(str)
                remaining = dataset[~dataset["id_str"].isin(processed_ids)]
                dataset = remaining.drop(columns=["id_str"])
                remaining_ids = set(dataset["id"].astype(str) if "id" in dataset.columns else dataset["sample_id"].astype(str))
                rerun_ids_with_reasons = {sid: "resume" for sid in remaining_ids}
                print(f"Will batch-query {len(dataset)} remaining examples")
                print(f"Will merge with {len(processed_ids)} existing predictions on download")
                print(f"Filtered dataset: {len(dataset)} / {original_size} samples")

                if len(dataset) == 0:
                    print("All examples already processed. Nothing to submit.")
                    sys.exit(0)

                rerun_metadata = {
                    "rerun_mode": "resume",
                    "source_instruction": args.instruction,
                    "source_model": args.model,
                    "source_predictions_path": str(source_predictions_path),
                    "rerun_ids": list(rerun_ids_with_reasons.keys()),
                    "rerun_reasons": rerun_ids_with_reasons,
                    "correct_records_count": len(processed_ids),
                    "run_idx": run_idx,
                }
            print(f"{'='*60}\n")

        if args.debug:
            dataset = dataset.sample(min(5, len(dataset)))
            print(f"Debug mode: sampling {len(dataset)} rows")

        print(f"Dataset size: {len(dataset)} samples")
        print(f"Model: {args.model}")
        print(f"Instruction: {args.instruction}")

        if args.debug:
            output_dir = Path(args.output_dir) / "debug" / args.model / args.instruction
        else:
            output_dir = Path(args.output_dir) / args.model / args.instruction
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if rerun_regenerated:
            reason_suffix = f"_{args.regeneration_reason}" if args.regeneration_reason else ""
            run_suffix = f"__run_{args.run_idx}" if args.run_idx is not None else ""
            batch_file = output_dir / f"batch_rerun_regenerated{reason_suffix}{run_suffix}_{timestamp}.jsonl"
        elif rerun_errors:
            suffix = "errors_and_incorrect" if include_incorrect else "errors"
            batch_file = output_dir / f"batch_rerun_{suffix}_{timestamp}.jsonl"
        elif args.resume and rerun_metadata:
            batch_file = output_dir / f"batch_requests_resume_{timestamp}.jsonl"
        else:
            batch_file = output_dir / f"batch_requests_{timestamp}.jsonl"

        prepare_batch_file(dataset, args.model, args.instruction, batch_file, temperature=args.temperature)

        file_name = upload_batch_file(batch_file)

        if rerun_regenerated:
            description = f"RERUN-REGEN | {args.model} | {args.instruction} | {len(dataset)} regenerated from {source_instruction}"
        elif rerun_errors:
            description = f"RERUN | {args.model} | {args.instruction} | {len(dataset)} errors from {source_instruction}"
        elif args.resume and rerun_metadata:
            description = f"RESUME | {args.model} | {args.instruction} | {len(dataset)} remaining"
        else:
            description = f"{args.model} | {args.instruction} | {args.dataset_name} | {len(dataset)} samples"

        batch = create_batch_job(file_name, args.model, description)

        batch_id = getattr(batch, "name", None) or getattr(batch, "id", str(batch))

        if rerun_metadata:
            rerun_metadata["batch_id"] = batch_id
            metadata_file = output_dir / f"rerun_metadata_{batch_id.replace('/', '_')}.json"
            with open(metadata_file, "w") as f:
                json.dump(rerun_metadata, f, indent=2)
            print(f"\nSaved rerun metadata to: {metadata_file}")
            print("(Pass --rerun-metadata and --predictions-path when downloading to merge with existing predictions)")

        print(f"\n{'='*80}")
        print("BATCH JOB SUBMITTED")
        print(f"{'='*80}")
        print(f"Batch ID: {batch_id}")
        print(f"\nTo check status:")
        print(f"  python query_google_batch.py --action status --batch_id {batch_id}")
        print(f"\nTo download results when complete:")
        if rerun_metadata and rerun_metadata.get("rerun_mode") == "resume":
            pred_path = rerun_metadata.get("source_predictions_path", "")
            print(f"  python query_google_batch.py --action download --batch_id {batch_id} --predictions-path {pred_path} --model {args.model} --instruction {args.instruction} --dataset_name {args.dataset_name} --dataset_dir {args.dataset_dir} --run-idx {rerun_metadata.get('run_idx', 0)}")
            print(f"  (rerun metadata auto-detected from predictions dir)")
        else:
            print(f"  python query_google_batch.py --action download --batch_id {batch_id}")
        print(f"{'='*80}")
        
        if args.batch_log:
            log_run = args.run_idx if args.run_idx is not None else 0
            log_path = Path(args.batch_log)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, 'a') as log_f:
                log_f.write(f"google,{args.model},{log_run},{batch_id}\n")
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

        if args.output_file:
            output_path = args.output_file
        else:
            output_dir = Path(args.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"batch_results_{args.batch_id.replace('/', '_')}.jsonl"

        raw_results = download_batch_results(args.batch_id, str(output_path))

        if raw_results:
            parsed_path = args.predictions_path or str(output_path).replace(".jsonl", "_parsed.jsonl")
            if args.predictions_path:
                Path(args.predictions_path).parent.mkdir(parents=True, exist_ok=True)
            dataset_path = Path(args.dataset_dir) / f"{args.dataset_name}.jsonl"
            rerun_meta = args.rerun_metadata
            if not rerun_meta and args.predictions_path:
                meta_candidate = Path(args.predictions_path).parent / f"rerun_metadata_{args.batch_id.replace('/', '_')}.json"
                if meta_candidate.exists():
                    rerun_meta = str(meta_candidate)
                    print(f"Auto-detected rerun metadata: {rerun_meta}")
            run_idx_val = args.run_idx
            if rerun_meta and Path(rerun_meta).exists():
                with open(rerun_meta) as f:
                    meta = json.load(f)
                run_idx_val = meta.get("run_idx", run_idx_val)
            parse_batch_results(
                raw_results,
                parsed_path,
                dataset_path=str(dataset_path) if dataset_path.exists() else None,
                model=args.model,
                instruction=args.instruction,
                dataset_name=args.dataset_name,
                rerun_metadata_path=rerun_meta,
                run_idx=run_idx_val or 0,
            )

    elif args.action == "parse":
        results_path = args.results_path or args.output_file
        if not results_path:
            print("Error: --results_path or --output_file required for parse action")
            sys.exit(1)
        parsed_path = args.predictions_path or results_path.replace(".jsonl", "_parsed.jsonl")
        dataset_path = Path(args.dataset_dir) / f"{args.dataset_name}.jsonl"
        parse_batch_results(
            results_path,
            parsed_path,
            dataset_path=str(dataset_path) if dataset_path.exists() else None,
            model=args.model,
            instruction=args.instruction,
            dataset_name=args.dataset_name,
            rerun_metadata_path=args.rerun_metadata,
            run_idx=args.run_idx or 0,
        )

    elif args.action == "list":
        list_batches()

    elif args.action == "cancel":
        if not args.batch_id:
            print("Error: --batch_id required for cancel action")
            sys.exit(1)
        cancel_batch(args.batch_id)

    elif args.action == "delete":
        if not args.batch_id:
            print("Error: --batch_id required for delete action")
            sys.exit(1)
        delete_batch(args.batch_id)


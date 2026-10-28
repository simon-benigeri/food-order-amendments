"""
E6 Clarification Query Script — DeepInfra (Hermes 3 Llama 3.1 405B)

Multi-turn clarification protocol:
  1. System prompt + user message (order + amendment)
  2. Model responds with either ask_clarification JSON or final order JSON
  3. If clarification: resolve answer from edit_params, inject as user turn
  4. Model responds with final order JSON

Uses OpenAI-compatible API via DeepInfra.
"""

import json
import argparse
import time
import os
import sys
from datetime import datetime
from pathlib import Path
from openai import OpenAI
from tqdm import tqdm
import pandas as pd

current_dir = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(str(current_dir))

from api_key import deep_infra_api_key
from prompts.prompt_config import SYSTEM_PROMPTS_MAP
from clarification_resolver import (
    resolve_clarification,
    parse_clarification_call,
)

MODEL_MAPPING = {
    "hermes-3-llama-3.1-405b": "NousResearch/Hermes-3-Llama-3.1-405B",
    "deepseek-v3.2": "deepseek-ai/DeepSeek-V3.2",
    "llama-3.1-70b-instruct": "meta-llama/Meta-Llama-3.1-70B-Instruct",
}


def query_deepinfra(messages, model, temperature=None):
    client = OpenAI(
        api_key=deep_infra_api_key,
        base_url="https://api.deepinfra.com/v1/openai",
    )
    full_model = MODEL_MAPPING.get(model, model)
    kwargs = dict(model=full_model, messages=messages)
    kwargs["response_format"] = {"type": "json_object"}
    if temperature is not None:
        kwargs["temperature"] = temperature
    return client.chat.completions.create(**kwargs)


def extract_usage_info(response):
    usage = response.usage
    return {
        "model_used": response.model,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
    }


def parse_response(response_content):
    try:
        return json.loads(response_content)
    except json.JSONDecodeError:
        if "```json" in response_content:
            start = response_content.index("```json") + len("```json")
            end = response_content[start:].index("```") + start
            return json.loads(response_content[start:end].strip())
        elif "```" in response_content:
            start = response_content.index("```") + len("```")
            end = response_content[start:].index("```") + start
            return json.loads(response_content[start:end].strip())
        raise


def query_with_clarification(model, system_prompt, order_utterance, amendment_utterance, example, temperature=None):
    """Execute the E6 clarification protocol for DeepInfra."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"{order_utterance} {amendment_utterance}".strip()},
    ]

    # First API call
    response = query_deepinfra(messages, model, temperature=temperature)
    first_output = response.choices[0].message.content
    usage = extract_usage_info(response)
    usage["num_api_calls"] = 1

    # Check if model asked for clarification
    clarification_call = parse_clarification_call(first_output)

    if clarification_call is not None:
        missing_slots = clarification_call["missing_slots"]
        answer = resolve_clarification(missing_slots, example)

        messages.append({"role": "assistant", "content": first_output})
        messages.append({"role": "user", "content": answer})

        # Second API call
        response2 = query_deepinfra(messages, model, temperature=temperature)
        second_output = response2.choices[0].message.content
        usage2 = extract_usage_info(response2)

        usage["prompt_tokens"] += usage2["prompt_tokens"]
        usage["completion_tokens"] += usage2["completion_tokens"]
        usage["total_tokens"] += usage2["total_tokens"]
        usage["num_api_calls"] = 2

        prediction = parse_response(second_output)
        raw_outputs = [first_output, second_output]
        return prediction, clarification_call, answer, usage, raw_outputs
    else:
        try:
            prediction = parse_response(first_output)
        except (json.JSONDecodeError, ValueError):
            messages.append({"role": "assistant", "content": first_output})
            messages.append({"role": "user", "content": "Please respond with ONLY the JSON order object, no other text."})
            response2 = query_deepinfra(messages, model, temperature=temperature)
            second_output = response2.choices[0].message.content
            usage2 = extract_usage_info(response2)
            usage["prompt_tokens"] += usage2["prompt_tokens"]
            usage["completion_tokens"] += usage2["completion_tokens"]
            usage["total_tokens"] += usage2["total_tokens"]
            usage["num_api_calls"] = 2
            prediction = parse_response(second_output)
            raw_outputs = [first_output, second_output]
            return prediction, None, None, usage, raw_outputs

        raw_outputs = [first_output]
        return prediction, None, None, usage, raw_outputs


def resolve_run_idx(output_dir: Path, base_filename: str, requested_idx=None):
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


def run_idx_filename(base_filename: str, run_idx: int) -> str:
    if run_idx == 0:
        return base_filename
    stem = base_filename.replace(".jsonl", "")
    return f"{stem}__run_{run_idx}.jsonl"


def get_args():
    parser = argparse.ArgumentParser(description="E6 Clarification Query — DeepInfra")
    parser.add_argument(
        "--model", type=str,
        choices=list(MODEL_MAPPING.keys()),
        default="hermes-3-llama-3.1-405b",
    )
    parser.add_argument(
        "--dataset", type=str,
        default="datasets/e6_clarification_subset.jsonl",
    )
    parser.add_argument(
        "--output_dir", type=str,
        default="results/hard_inference/model_outputs_clarification",
    )
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--run-idx", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    start_time = time.time()
    args = get_args()

    model = args.model
    instruction = "menu_simple_clarification"
    system_prompt = SYSTEM_PROMPTS_MAP[instruction]

    dataset_path = Path(args.dataset)
    print(f"Model: {model}")
    print(f"Instruction: {instruction}")
    print(f"Dataset: {dataset_path}")

    dataset = pd.read_json(dataset_path, lines=True)

    if args.debug:
        dataset = dataset.sample(min(5, len(dataset)))
        print(f"Debug mode: {len(dataset)} samples")

    print(f"Dataset size: {len(dataset)} samples")

    if args.debug:
        output_dir = Path(args.output_dir) / "debug" / model / instruction
    else:
        output_dir = Path(args.output_dir) / model / instruction

    base_filename = f"{dataset_path.stem}_predictions.jsonl"
    output_dir.mkdir(parents=True, exist_ok=True)
    run_idx = resolve_run_idx(output_dir, base_filename, args.run_idx)
    output_filename = run_idx_filename(base_filename, run_idx)
    output_file = output_dir / output_filename

    print(f"Output file: {output_file}")
    if run_idx > 0:
        print(f"Run index: {run_idx}")

    processed_ids = set()
    if args.resume and output_file.exists():
        good_lines = []
        error_count = 0
        with open(output_file, 'r') as f:
            for line in f:
                try:
                    record = json.loads(line)
                    if isinstance(record.get('prediction', {}), dict) and 'error' in record.get('prediction', {}):
                        error_count += 1
                        continue
                    good_lines.append(line)
                    processed_ids.add(record['id'])
                except:
                    continue
        with open(output_file, 'w') as f:
            f.writelines(good_lines)
        print(f"Resume: {len(processed_ids)} successful, {error_count} errors")

    mode_str = 'a' if (args.resume and output_file.exists()) else 'w'

    with open(output_file, mode_str) as outfile:
        for _, row in tqdm(dataset.iterrows(), total=len(dataset), desc="Querying API"):
            sample_id = str(row.get("sample_id", row.get("id", "unknown")))

            if sample_id in processed_ids:
                continue

            order_utterance = row.get("original_order_utterance", "")
            amendment_utterance = row.get("amendment_utterance", "")

            example = {
                "edit_params": row.get("edit_params"),
                "original_order": row.get("original_order"),
                "groundtruth": row.get("groundtruth"),
                "dimensions": row.get("dimensions", {}),
            }
            if isinstance(example["edit_params"], str):
                example["edit_params"] = json.loads(example["edit_params"])
            if isinstance(example["original_order"], str):
                example["original_order"] = json.loads(example["original_order"])

            try:
                prediction, clarification_call, clarification_answer, usage_info, raw_outputs = \
                    query_with_clarification(
                        model, system_prompt,
                        order_utterance, amendment_utterance,
                        example, temperature=args.temperature,
                    )

                result = {
                    "id": sample_id,
                    "utterances": [order_utterance, amendment_utterance],
                    "prediction": prediction,
                    "groundtruth": row.get("groundtruth"),
                    "dimensions": row.get("dimensions", {}),
                    "difficulty": row.get("difficulty", {}),
                    "asked_clarification": clarification_call is not None,
                    "clarification_call": clarification_call,
                    "clarification_answer": clarification_answer,
                    "raw_model_outputs": raw_outputs,
                    "metadata": {
                        "model": model,
                        "prompt": instruction,
                        "timestamp": datetime.now().isoformat(),
                        "run_idx": run_idx,
                    },
                    "usage": usage_info,
                }
                outfile.write(json.dumps(result) + '\n')
                outfile.flush()

            except Exception as e:
                print(f"\nError processing {sample_id}: {e}")
                error_result = {
                    "id": sample_id,
                    "utterances": [order_utterance, amendment_utterance],
                    "prediction": {"error": str(e)},
                    "groundtruth": row.get("groundtruth"),
                    "dimensions": row.get("dimensions", {}),
                    "difficulty": row.get("difficulty", {}),
                    "asked_clarification": None,
                    "clarification_call": None,
                    "clarification_answer": None,
                    "metadata": {
                        "model": model,
                        "prompt": instruction,
                        "timestamp": datetime.now().isoformat(),
                        "run_idx": run_idx,
                        "error": True,
                    },
                }
                outfile.write(json.dumps(error_result) + '\n')
                outfile.flush()

    # Re-order output
    if output_file.exists():
        id_col = 'sample_id' if 'sample_id' in dataset.columns else 'id'
        dataset_ids = [str(r) for r in pd.read_json(dataset_path, lines=True)[id_col]]
        if dataset_ids:
            id_order = {sid: i for i, sid in enumerate(dataset_ids)}
            with open(output_file, 'r') as f:
                records = [line for line in f if line.strip()]
            records.sort(key=lambda line: id_order.get(json.loads(line).get('id', ''), float('inf')))
            with open(output_file, 'w') as f:
                f.writelines(records)

    elapsed = time.time() - start_time
    print(f"\n{'='*60}\nQUERY COMPLETE\n{'='*60}")
    print(f"Output: {output_file}")
    print(f"Time: {elapsed:.1f}s\n{'='*60}")

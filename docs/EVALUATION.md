# Evaluate your own model or method

Run from the repository root with Python 3.11 and `python -m pip install -r requirements-offline.txt`. Export and scoring run offline. You control inference, prompting, provider and costs. No provider SDK is needed for this interface.

## 1. Prepare a request

```bash
python -m amendmentbench export --output results/my-inputs
```

The default is **targeted, standard prompting**. Exclusions are already applied. Start with one request.

```python
import json
from pathlib import Path

folder = Path("results/my-inputs")
with (folder / "messages.jsonl").open(encoding="utf-8") as f:
    request = json.loads(next(f))
messages = request["messages"]
print(messages[0]["content"])  # Full system prompt, output schema and menu
print(messages[1:])            # Customer turns
```

Send only `messages` to your model. Each row starts a new conversation. The example ID is for joining predictions. Use `inputs.jsonl` and `prompts/menu.json` to write your own prompt. The raw research data contain references, labels and descriptive IDs that can reveal the operation.

For just the menu, all five prompts, tool schemas and the [prompt guide](PROMPTS.md), run `python -m amendmentbench prompts --output results/prompts`. Python users can also import `MENU` from `prompts.prompt_menu` and `get_prompt` from `prompts.prompt_config`.

## 2. Choose what your system can see

| Export option | Scoring condition | Inputs and expected behavior |
|---|---|---|
| `--prompt standard` | `standard` | Menu, order and optional amendment. Return the complete final order. |
| `--prompt two_step` | `standard` | Use the model’s own first response. Append it as an assistant turn followed by `request["next_user_message"]` when that key is present. |
| `--prompt simulated_fc` | `structured` | An assistant message supplies the recorded initial order for amended requests. Execute the returned JSON operations. |
| `--prompt native_fc` | `structured` | Same initial order. Provide the native tool schemas separately, then execute the tool calls. |
| `--prompt clarification` | `clarification` | The user turns are combined. The system may request missing components once before returning the final order. |

Use the same dataset and information condition when exporting and scoring. For custom methods, `--condition` selects the allowed inputs. The export still includes a reference prompt you can ignore. Systems can derive their own intermediate order from the utterances in the standard condition. If you supply the recorded order, declare `structured`. A control has no amendment and never receives a recorded order.

Report the model, prompt, method, tool access, dataset version, information condition, number of runs, errors and scored counts. Keep dissimilar conditions separate. A scorer can validate submitted outputs but cannot verify what your system saw. The paper prompts are optional. Their use alone does not reproduce model snapshots, generation parameters or provider behavior.

### Function calling

```bash
python -m amendmentbench export --prompt simulated_fc --output results/edits
```

Join a row from `inputs.jsonl` with the corresponding request by `id`. Use this helper to produce a scoreable prediction from your model’s response.

```python
from amendmentbench.reference import final_order

def prediction_from_edit(example, response):
    return {"id": example["id"], "prediction": final_order(example, response)}
```

For simulated FC, pass a JSON string or decoded operations object. The helper follows the original runner’s fallback for a full order. For native FC, pass a list of decoded `(tool_name, arguments_dict)` pairs to `final_order(example, calls, native=True)`. Both paths use the [original executor](../edit_function/edit_executor.py). Save the resulting **final order** for scoring. Preserve invalid responses as incorrect outputs and log execution failures separately.

### Clarification

Choose `--dataset clarification` or `--dataset underspecified`. For a noninteractive baseline on these same IDs export and score with `--condition standard`. For the question protocol use `--prompt clarification` to export and `--condition clarification` to score.

A trusted harness can instantiate `Selection("clarification", "clarification")` from `amendmentbench.protocol` (use `"underspecified"` as the first argument for E7). On a single request for missing slots, call `selection.answer(example_id, slots)`. Append the model’s question as an assistant message, then this answer as a user message. Ask for the final order. Keep the resolver and its references outside the model. The harness must enforce the one-question limit.

Include `"asked_clarification": false` on direct responses. If the model asked, set it to true and include the actual request, for example `"clarification_call": {"missing_slots": ["target_item"]}`. Valid slots are `operation`, `target_item`, `target_field`, `size` and `new_item_size`. The report measures asking, precision and recall conditional on asking. The original analyzer assigns zero precision to a run with no requested slots and omits undefined recall. A null recall in the report means there was no defined value.

## 3. Save one prediction per example

Write UTF-8 JSONL with one object per line, using each exported ID exactly once. For example, the final order in the Sprite example in the README would look like this with a placeholder ID.

```json
{"id":"replace-with-exported-id","prediction":{"order":{"items":[{"name":"cheeseburger","category":"main","size":"","modifications":[]},{"name":"fries","category":"side","size":"large","modifications":[]},{"name":"Sprite","category":"drink","size":"large","modifications":[]}]}}}
```

Here is a minimal adapter for the standard condition. Supply your own `generate` function returning a decoded final order. If a model produces non-JSON text, keep that text as the prediction so the attempt counts as incorrect.

```python
def run_standard(generate, folder, destination):
    with (folder / "messages.jsonl").open(encoding="utf-8") as src, destination.open("x", encoding="utf-8") as out:
        for line in src:
            request = json.loads(line)
            answer = generate(request["messages"])
            out.write(json.dumps({"id": request["id"], "prediction": answer}) + "\n")
```

Returning a wrong order, an edit instead of a final order or an unparseable model answer is a failed prediction. Only use `{"id":"…","prediction":{"error":"timeout"}}` for an actual failed attempt such as a provider timeout. Omit sensitive details. Do not drop failed rows. The paper excludes errors from the accuracy denominator. Always report coverage alongside accuracy.

## 4. Score one system

```bash
python -m amendmentbench score --dataset targeted --condition standard \
  --predictions predictions.jsonl --output results/my-report
```

Use a new output directory. Without `--output` the command prints a summary. Optional `--model` and `--method` labels are saved in `summary.json`. Supply multiple independent runs of the same system after `--predictions` for pass@k and pass^k. Never mix conditions, models or prompts in one aggregate.

| File | Contents |
|---|---|
| `report.md` | Accuracy, coverage, reliability and diagnostic tables |
| `summary.json` | Dataset and submission hashes, conditions, per-run results, overall and group scores as fractions |
| `diagnostics.csv` | Accuracy by amendment type, operation, implicit component, inference and combination |
| `errors.jsonl` | Incorrect answers and errors alongside their reference orders. Keep this file out of inference inputs. |

The [strict evaluator](../evaluation/eval_orders.py) compares the whole order after its original normalization. Accuracy is the mean of individual run accuracies. Counts sum attempts. Pass@k requires at least one correct answer, pass^k requires correctness on all available attempts. Both use IDs with at least one scored attempt. The report also shows how many IDs have all attempts. Diagnostic groups can overlap. Directional size inference pools up and down, with separate component rows for new item size and target field value. These are scores of your system on each group, distinct from the paper’s rounded cross-model summaries.

The scorer also accepts original `sample_id` values in the `id` field and ignores any submitted answers labeled `groundtruth`. Duplicate, unknown or missing eligible IDs, invalid JSONL and missing prediction fields stop scoring. Known excluded IDs are skipped. All-error runs fail. The scorer does not trust submitted references or annotations.

## Dataset choices

| Dataset | Eligible | Selection |
|---|---:|---|
| `targeted` | 720 | 770 minus 50 ambiguous cases |
| `broad` | 711 | Pass `--broad-file PATH` to both commands with the exact historical patched v2 file or its verified filtered JSONL. The repository’s v3 file will be rejected. |
| `clarification` | 324 | Subset of targeted, after six flagged cases were removed |
| `underspecified` | 50 | Ambiguous cases excluded from targeted. Score indicates agreement with a recorded reference, which may be only one reasonable interpretation. |

The historical broad source is external. See [dataset versions and exclusions](DATA.md) and [offline paper replay](REPRODUCTION.md) for archive-based reproduction without that file.

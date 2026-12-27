# AmendmentBench: Food Orders

[Paper and code](README.md) · [Evaluate your model](#evaluate-your-own-model) · [Reproduce the paper](#reproduce-the-paper) · [Prompts and menu](docs/PROMPTS.md) · [Results](https://simonbenigeri.com/amendmentbench/#results)

## Benchmark and reproduction guide

To **evaluate a new model**, use the targeted dataset included here. You
choose how to run inference. To **reproduce the paper**, use the archived
outputs on [Zenodo](https://zenodo.org/records/25101657). Both workflows
use the same offline setup.

## Offline quickstart

Use this checkout or unzip the [v1.0.0 evaluation kit](https://github.com/simon-benigeri/food-order-amendments/releases/download/v1.0.0/amendmentbench-food-orders-v1.0.0.zip)
into a fresh directory and open `food-orders/`.
From the repository root, use Python 3.11 and Bash to check the executor and scorer
on the targeted dataset. No model credentials or results download are needed for
these tests. Setup installs one dependency, `tabulate`. The archive examples use
`shasum`, `mktemp` and `tar`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-offline.txt
python -m unittest discover -s tests -v
```

## Evaluate your own model

Use any model, prompt or method. The default export prepares **720 targeted
examples** with the paper’s standard system prompt and menu. It automatically
sets aside 50 ambiguous cases for a separate clarification experiment.

```bash
python -m amendmentbench export --output results/my-inputs
```

Start a separate conversation for each example. Send each record’s `messages` from `results/my-inputs/messages.jsonl` to
your model. For custom prompts, use `inputs.jsonl` and `prompts/menu.json`
in that directory. Save one final order per ID following the
[prediction format](docs/EVALUATION.md#3-save-one-prediction-per-example).

```bash
python -m amendmentbench score --predictions predictions.jsonl --output results/my-report
```

Open `results/my-report/report.md` for accuracy and diagnostic results.
For just the [five paper prompts and menu](docs/PROMPTS.md), [download the prompt kit](https://github.com/simon-benigeri/food-order-amendments/releases/download/v1.0.0/food-orders-prompts.zip) or run
`python -m amendmentbench prompts --output results/prompts`.
The [evaluation guide](docs/EVALUATION.md) covers simulated and native
function calling, two-step prompting, clarification and repeated runs.

For simulated function calling, export the messages with the recorded
initial order. Use the [edit executor and scoring instructions](docs/EVALUATION.md#function-calling)
to convert the model’s operations to a final order and score with
`--condition structured`.

```bash
python -m amendmentbench export --prompt simulated_fc --output results/edits
```

## Reproduce the paper

### Reproduce one archived score

Download `food-order-amendments-results.tar.gz` (47 MB compressed) from [Zenodo](https://zenodo.org/records/25101657)
and adjust `ARCHIVE` if needed. In the same shell, verify the checksum and replay
the standard targeted experiment (E1) for GPT-5, run 0. This uses the shipped
dataset. **Skip dataset generation** because the defaults can overwrite it with
an incomplete file.

```bash
ARCHIVE="$HOME/Downloads/food-order-amendments-results.tar.gz"
SHA256=8f5987a4ee171e9eb29da67f02db23897ac3ddc5109e6c5b39dddf77c8120736
echo "$SHA256  $ARCHIVE" | shasum -a 256 -c - &&
  WORK=$(mktemp -d) &&
  tar -xzf "$ARCHIVE" -C "$WORK" results/hard_inference/model_outputs/gpt-5/menu_simple/hard_inference_dataset_predictions__run_0.jsonl &&
  RESULTS="$WORK/results" &&
  python -m evaluation.verify_e1 --results "$RESULTS" \
    --ignore-csv exclusion_lists/hard_inference_blacklist_recency_only.csv
```

Expect **667/720 correct (92.64%)**, with 50 exclusions and zero errors. This is
one model run. The paper's 93.4% targeted result averages seven flagship models
over five runs each. See the [scoring details](docs/CODE.md#offline-e1-replay).

### Check dataset versions and exclusions

Run `python -m evaluation.verify_conditions` to check dataset versions, ID order
and exclusions. See the [data guide](docs/DATA.md) for the full archive check.

### Reproduce the paper's main comparison

The [paper replay guide](docs/REPRODUCTION.md) shows how to rescore all 165
Table 2 runs from the complete Zenodo archive. For the 711 broad examples,
the replay uses the answers recorded with the original predictions. You
don’t need to choose a dataset version. The report also checks Tables 4
and 5 against archived summaries.

## Which results should I report?

For a standard evaluation, report your model’s accuracy on the **720 targeted
examples**, how many were scored, and the prompt and number of runs you used.
The paper reports separate results for each of the following comparisons.

| Research question | What to compare |
|---|---|
| Does the prompting method help? | Compare standard prompting, two-step prompting and function calling on the same 720 examples. Report each method’s accuracy separately. |
| Does asking for clarification improve accuracy? | The paper selected **324 of the 720** examples. Compare accuracy with and without the option to ask on those same 324 examples. |
| Do models ask when the order is genuinely ambiguous? | Report how often the model asks on the **50 ambiguous cases** set aside earlier. More than one interpretation can be reasonable. |

The 324 examples already count toward the standard score. Adding them again
would count those orders twice.

[Compare models and methods](https://simonbenigeri.com/amendmentbench/#results)
or [download the results CSV](https://github.com/simon-benigeri/food-order-amendments/releases/download/v1.0.0/model-results.csv).
The paper uses **k = 5 runs per example** unless marked. Pass@5 counts
examples answered correctly at least once. Pass⁵ counts those answered
correctly on every scored attempt. Llama 3.1 8B had four scored runs with
native function calling. The temperature-zero comparison uses one run.

### Scope and limitations

The benchmark uses synthetic English conversations, a small fixed menu and
at most one amendment per order. The results describe this setting. Longer
dialogues and other domains require separate evaluation.

## Optional live queries

The [original provider scripts](docs/CODE.md#2-query-models) need additional
dependencies and credentials. Live queries can incur costs. The offline
export and scoring commands above never contact a provider.

[Code and experiments](docs/CODE.md) · [Dataset versions and exclusions](docs/DATA.md) · [Release notes and checksums](https://github.com/simon-benigeri/food-order-amendments/releases/tag/v1.0.0) · [Cite the paper](README.md#citation)

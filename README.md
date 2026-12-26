# AmendmentBench: Food Orders

A diagnostic benchmark for **pragmatic inference in conversational interaction**.

We chose to focus on one common conversational behavior — **user-initiated
amendments to previously stated information**. To assess how robustly large
language models interpret these amendments, we use a deliberately simple
task, **fast-food order specification**.

A user places a standard order from a small fixed menu and then makes a
single, unambiguous amendment. Given the menu and both utterances, the
model must produce the correct final order.

**Simon Benigeri and Larry Birnbaum** · Northwestern University · Findings of EMNLP 2026

[Benchmark website](https://simonbenigeri.com/amendmentbench/) · [Paper](https://aclanthology.org/2026.findings-emnlp.1380/) · [Evaluate your model](#evaluate-your-own-model) · [Prompts and menu](docs/PROMPTS.md) · [Quickstart](#offline-quickstart) · [Datasets](docs/DATA.md) · [Reproduce results](docs/REPRODUCTION.md) · [Archived predictions](https://zenodo.org/records/25101657) · [Cite](#citation)

## What size is the Sprite?

> **Order** — I’ll have a cheeseburger, large fries, and a large Coca-Cola.
>
> **Amendment** — Wait, I’ll have a Sprite instead.

The correct final order is a cheeseburger, large fries and a **large Sprite**.
The user explicitly names the **new item**, Sprite, but leaves three
components implicit.

- **Amendment type.** “Instead” signals a substitution.
- **Target item.** The user omits the item being replaced (zero anaphora).
  The Coca-Cola is the only drink in the order.
- **New item size.** The Sprite inherits its size from the Coca-Cola,
  which serves as the anchor for this inference.

Across **110 substitutions that require size inheritance**, seven flagship
models averaged **79.9%** accuracy with standard prompting. Their average
across all 720 targeted examples was **93.4%**.

## What the benchmark measures

The benchmark covers four types of amendment (addition, deletion,
modification and substitution) and seven amendment components. We vary
which components are implicit and how they are expressed. Unchanged
orders serve as controls.

How a component is left implicit determines the inference required. For
the same target item, “Make that a Sprite” requires deictic reference
resolution and “Make my drink a Sprite” uses indirect reference. In
“I’ll have a Sprite instead” the target is omitted entirely, requiring
zero anaphora resolution. See [Section 1.2](https://aclanthology.org/2026.findings-emnlp.1380.pdf#page=1)
and [Section 3.4](https://aclanthology.org/2026.findings-emnlp.1380.pdf#page=3) of the paper.

The standard scorer checks the entire final order against a structured
reference. A model that picks the right drink but loses its size gets
that order wrong.

| Research question | Where to start |
|---|---|
| Can a model handle implicit references and carry details forward? | Evaluate standard prompting on the 720 targeted examples eligible for E1. |
| Does the method change accuracy? | Compare two-step prompting (E2), simulated function calling (E3) and native tools (E5) on the same eligible IDs. |
| When does a model ask for clarification? | Compare the 324-example clarification subset (E6) with 50 deliberately ambiguous cases (E7). |
| How does targeted difficulty compare with broader coverage? | Replay the 711 historical broad examples using [archived labels](docs/DATA.md#broad-versions). |

## Evaluate your own model

Use any model, prompt or method. Start with the [offline setup](#offline-quickstart)
and export 720 targeted requests with the paper’s system prompt and menu.

```bash
python -m amendmentbench export --output results/my-inputs
```

Send each record’s `messages` from `results/my-inputs/messages.jsonl` to
your model. For custom prompts, use `inputs.jsonl` and `prompts/menu.json`
in that directory. Save one final order per ID following the
[prediction format](docs/EVALUATION.md#3-save-one-prediction-per-example).

```bash
python -m amendmentbench score --predictions predictions.jsonl --output results/my-report
```

Open `results/my-report/report.md` for accuracy and diagnostic results.
For just the [five paper prompts and menu](docs/PROMPTS.md), [download the prompt kit](https://simonbenigeri.com/amendmentbench/food-orders-prompts.zip) or run
`python -m amendmentbench prompts --output results/prompts`.
The [evaluation guide](docs/EVALUATION.md) covers simulated and native
function calling, two-step prompting, clarification and repeated runs.

## Findings from the paper

The study evaluated 23 models on the broad dataset and 15 on the targeted
dataset. With standard prompting, the same seven flagship models averaged
**97.7%** on the historical broad set and **93.4%** on the targeted set.

[Compare models and methods](https://simonbenigeri.com/amendmentbench/#results)
or [download the results CSV](https://simonbenigeri.com/amendmentbench/model-results.csv).
The paper uses **k = 5 runs per example** unless marked. Pass@5 counts
examples answered correctly at least once. Pass⁵ counts those answered
correctly on every scored attempt. Llama 3.1 8B had four scored runs with
native function calling. The temperature-zero comparison uses one run.

| Targeted examples | Standard | Two-step | Simulated function calling |
|---|---:|---:|---:|
| All 720 | 93.4% | 93.6% | 96.6% |
| 110 substitutions with inherited size | 79.9% | 75.8% | 90.5% |
| 50 substitutions with a reference like “that” | 80.7% | 69.7% | 87.5% |

Two-step prompting changed overall accuracy very little, yet accuracy fell
on both substitution groups. Simulated function calling, where the model
specifies an edit for a deterministic executor, improved both. Native tool
use was a separate comparison with five flagship models.

Allowing clarification improved accuracy by **5.4 percentage points** on the
324 E6 examples compared with standard prompting on the same examples.
The seven models asked a question in **11.0%** of E6 trials and **26.2%** of
trials on the ambiguous E7 set.

See Tables 2, 4 and 5 of [*Characterizing and assessing robust conversational interaction: Amendments in order specification*](https://aclanthology.org/2026.findings-emnlp.1380.pdf)
and the [reproduction notes](docs/REPRODUCTION.md).

### Scope and limitations

The benchmark uses synthetic English conversations, a small fixed menu and
at most one amendment per order. The results describe this setting. Longer
dialogues and other domains require separate evaluation.

The diagnostic sets overlap. Report results by condition. Shuffled E4 is
an optional [historical comparison](docs/DATA.md#why-e4-is-separate) because
its examples differ from E1. The shipped broad v3 file supports descriptive
counts. The paper's broad accuracy uses a different historical version.

## Offline quickstart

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
Table 2 runs from the complete Zenodo archive. The report also checks
Tables 4 and 5 against archived summaries and explains the secondary comparisons.

## Optional live queries

The [original provider scripts](docs/CODE.md#2-query-models) need additional
dependencies and credentials. Live queries can incur costs. The offline
export and scoring commands above never contact a provider.

## Layout

Code and data sit side by side at the repository root, because scripts resolve paths
relative to the working directory. **Run everything from the repository root.**

```
amendmentbench/      Offline input export and scoring for your own system
data_generation/     Menu, order sampling, amendment generators
templates/           Amendment utterance templates (CSV)
prompts/             Prompt variants per experimental condition
query/               Per-provider model query scripts
edit_function/       Deterministic edit executor (ground-truth construction)
evaluation/          Scoring and the three-layer analysis pipeline
paper_scripts/       Builds the paper's LaTeX tables and figures
                     ─── code above, data below ───
datasets/            Evaluation sets (JSONL)
exclusion_lists/     Examples held out of each experiment
results/             Model outputs and analysis from Zenodo, downloaded separately
```

## Documentation

- [Evaluation guide](docs/EVALUATION.md) — custom models and methods, prediction format and scoring
- [Prompts and menu](docs/PROMPTS.md) — original prompts, turn order and tool schemas
- [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) — offline replay and interpretation of the published results
- [`docs/CODE.md`](docs/CODE.md) — offline E1 replay and historical workflows for E1–E7
- [`docs/DATA.md`](docs/DATA.md) — dataset schemas, exclusion lists, `results/` layout

## Citation

If you use AmendmentBench: Food Orders, please cite the original paper.

```bibtex
@inproceedings{benigeri-birnbaum-2026-characterizing,
    title = "Characterizing and assessing robust conversational interaction: Amendments in order specification",
    author = "Benigeri, Simon  and
      Birnbaum, Larry",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Jessy  and
      Elliott, Desmond",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {EMNLP} 2026",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.findings-emnlp.1380/",
    doi = "10.18653/2026.findings-emnlp.1380",
    pages = "29321--29360",
    ISBN = "979-8-89176-462-0"
}
```

## License

Code is [MIT](LICENSE). Data — `datasets/`, `exclusion_lists/`, and the Zenodo `results/`
archive — is [CC-BY-4.0](LICENSE-CC-BY-4.0).

The menu is inspired by the McDonald's menu; all orders, amendments, and utterances are
synthetic. No McDonald's data, branding, or endorsement is involved.

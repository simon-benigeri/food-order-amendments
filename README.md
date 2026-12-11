# Amendments in Order Specification

Code and data for **"Characterizing and assessing robust conversational interaction:
Amendments in order specification"** — Simon Benigeri and Larry Birnbaum, Northwestern
University. *Findings of EMNLP 2026.*

- **Paper:** [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.1380/)
- **Raw model outputs and analysis (~785 MB):** [Zenodo](https://zenodo.org/records/25101657) (DOI: 10.5281/zenodo.25101657)

## The problem

Given a food order and an amendment, return the correct final order:

```
Order:      "I'll have a cheeseburger, large fries, and a large Coca-Cola."
Amendment:  "Wait, I'll have a Sprite instead."
Output:     [(cheeseburger, main, null, []),
             (fries, side, large, []),
             (Sprite, drink, large, [])]
```

The model must infer that the Sprite replaces the Coca-Cola (zero anaphora) and that it's *large* (inherited from the replaced item). How a component is left implicit determines the inference required — and that's what this benchmark systematically tests.

## What we test

Given an order and an amendment, the model must determine several things. Some are stated explicitly, others must be inferred:

**Explicit** — *"Replace my Coca-Cola with a large Sprite."*
| Component | Value |
|---|---|
| amendment type | stated — "Replace" → substitute |
| target item | stated — "my Coca-Cola" |
| new item size | stated — "large" |

**Three things left implicit** — *"Wait, I'll have a Sprite instead."*
| Component | Inference |
|---|---|
| amendment type | "instead" → substitute |
| target item | zero anaphora (unnamed — must be the Coca-Cola) |
| new item size | inheritance (from the replaced item's size) |

*How* a component is left implicit determines the inference. The same component — target item — can require different inferences depending on the utterance:

| Utterance | Inference |
|---|---|
| *"Make **that** a Sprite."* | deictic reference |
| *"Make **my drink** a Sprite."* | indirect reference |
| *"I'll have a Sprite instead."* | zero anaphora |

The benchmark is a controlled grid over these dimensions: **7 components × 4 operations × 5 inference types**.

## Key findings

The hardest inference×operation pairs drop below 80% for 7 flagship models:

<p align="center"><img src="docs/img/hard_pairs.png" width="560" alt="Hardest inference-operation pairs"></p>

Simulated function calling — forcing the model to commit to a parameterized edit operation — helps consistently (+3.2 pp), but doesn't eliminate the failures:

<p align="center"><img src="docs/img/methods.png" width="480" alt="Methods comparison"></p>

Models can ask effective clarification questions (precision >90%) but rarely do — only 11% of the time, and just 26% even on genuinely ambiguous examples.

## Contributions

1. **A framework** that decomposes amendments into components and maps how each is expressed to the pragmatic inferences required to resolve them, together with a system for generating controlled test examples.
2. **A broad evaluation** of 23 models showing that specific inferences remain disproportionately hard even on a deliberately simple task.
3. **A comparison of prompting methods** — including two-step prompting and function calling — showing that none eliminates these failure modes.
4. **Evidence that models can ask effective clarification questions but rarely do so**, even when asking would clearly help, suggesting that improving this ability would directly benefit robustness.

## Layout

Code and data sit side by side at the repository root, because scripts resolve paths
relative to the working directory. **Run everything from the repository root.**

```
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
results/             Model outputs + analysis — not in git, see below
```

`datasets/` and `exclusion_lists/` ship here (~5 MB) and are all you need to run the
benchmark against new models.

`results/` does not ship here: ~785 MB across ~1,900 files makes for a miserable
`git clone`. Download it from Zenodo and extract so `results/` sits at the repository
root. You only need it to reproduce the paper's tables or to skip ahead to analysis.

## Quickstart

```bash
conda create -n amendments python=3.11
conda activate amendments
pip install -r requirements.txt
```

Verify the checkout — no API keys, no download required:

```bash
python -m edit_function.test_edit_executor_validation
```

To query models, copy `query/.env.example` to `query/.env` and fill in keys for the
providers you need. Then:

```bash
python -m query.query_openai_api \
  --model gpt-5 \
  --instruction menu_simple \
  --dataset datasets/hard_inference_dataset.jsonl \
  --output-dir results/hard_inference/model_outputs \
  --runs 5
```

## Documentation

- [`docs/CODE.md`](docs/CODE.md) — the full reproduction pipeline, experiments E1–E7
- [`docs/DATA.md`](docs/DATA.md) — dataset schemas, exclusion lists, `results/` layout

## Citation

```bibtex
@inproceedings{benigeri-birnbaum-2026-amendments,
  title     = {Characterizing and assessing robust conversational interaction:
               Amendments in order specification},
  author    = {Benigeri, Simon and Birnbaum, Larry},
  booktitle = {Findings of the Association for Computational Linguistics:
               EMNLP 2026},
  year      = {2026},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2026.findings-emnlp.1380/}
}
```

## License

Code is [MIT](LICENSE). Data — `datasets/`, `exclusion_lists/`, and the Zenodo `results/`
archive — is [CC-BY-4.0](LICENSE-CC-BY-4.0).

The menu is inspired by the McDonald's menu; all orders, amendments, and utterances are
synthetic. No McDonald's data, branding, or endorsement is involved.

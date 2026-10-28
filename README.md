# Amendments in Order Specification

Code and data for **"Characterizing and assessing robust conversational interaction: Amendments in order specification."**

Simon Benigeri and Larry Birnbaum
Department of Computer Science, Northwestern University
*Proceedings of EMNLP 2026.*

- **Paper:** [`paper.pdf`](paper.pdf) · ACL Anthology: _TODO: add link once the proceedings are live_
- **Raw model outputs and analysis:** archived on Zenodo — _TODO: add DOI_

## What this is

Task-oriented assistants have to handle users who change their minds. This repository
contains a synthetic benchmark of fast-food orders paired with **amendments** — utterances
that revise an order already in progress — and the evaluation harness used to measure how
well LLMs apply them.

The central design choice is that we never annotate ground truth by hand. Each example is
built by sampling an order, sampling one amendment, and rendering both as utterances from
string templates. Because we choose the amendment, we know the correct resulting order by
construction, and we also know exactly **which components of the amendment were left
implicit and what kind of inference is needed to recover them**. That turns the benchmark
into a controlled grid: 7 components × 4 operations × 5 inference types.

## Repository layout

Code and data live side by side at the repository root, because the scripts resolve paths
relative to the working directory. Run everything from the repository root.

```
├── data_generation/     Dataset generation: menu, order sampling, amendment generators
├── templates/           Amendment utterance templates (CSV)
├── prompts/             Prompt variants for each experimental condition
├── query/               Per-provider model query scripts
├── edit_function/       Deterministic edit executor (ground-truth construction)
├── evaluation/          Scoring and the three-layer analysis pipeline
├── paper_scripts/       Builds the LaTeX tables and figures in the paper
│
├── datasets/            DATA — evaluation sets (JSONL)
├── exclusion_lists/     DATA — quality-filtered examples held out of each experiment
└── results/             DATA — model outputs + analysis (not in git; see below)
```

**Code** is everything above the divider: it is self-contained and runs from a clean
checkout. **Data** is below it.

`datasets/` and `exclusion_lists/` ship in this repository — together they are about 5 MB,
and they are all you need to re-run the benchmark against new models.

`results/` does **not** ship in this repository. The raw model outputs, per-run evaluation
JSONs, and analysis CSVs come to roughly 785 MB across ~1,900 files, which makes for a
miserable `git clone`. They are archived on Zenodo instead. To reproduce the paper's tables
and figures, download the archive and extract it so that `results/` sits at the repository
root, matching the tree above.

See [`docs/CODE.md`](docs/CODE.md) for the full reproduction pipeline and
[`docs/DATA.md`](docs/DATA.md) for dataset schemas, exclusion lists, and the layout of
`results/`.

## Quickstart

```bash
conda create -n amendments python=3.11
conda activate amendments
pip install -r requirements.txt
```

Querying models requires a `.env` file in `query/` with the keys for whichever providers
you intend to use:

```
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
GOOGLE_API_KEY=...
DEEP_INFRA_API_KEY=...
```

To confirm the checkout is wired up correctly, run the edit executor's validation suite.
It needs no API keys and no download:

```bash
python -m edit_function.test_edit_executor_validation
```

To query a model, from the repository root:

```bash
python -m query.query_openai_api \
  --model gpt-5 \
  --instruction menu_simple \
  --dataset datasets/hard_inference_dataset.jsonl \
  --output-dir results/hard_inference/model_outputs \
  --runs 5
```

## Datasets

| File | Examples | Effective N | Role |
|------|---------:|------------:|------|
| `dataset_simple_constrained_v3.jsonl` | 862 | 711 | Broad: the full space of inferences |
| `hard_inference_dataset.jsonl` | 770 | 720 | Targeted: the hardest inference patterns |
| `hard_inference_dataset_shuffled.jsonl` | 320 | 289 † | Shuffled item order (E4) |
| `e6_clarification_subset.jsonl` | 330 | 324 | Clarification experiment (E6) |
| `e6_recency_ambiguous.jsonl` | 50 | 50 | Objectively underspecified (E7) |

"Effective N" is the count after applying the relevant exclusion list. † The paper reports
n=278 for the shuffled variant; see the note in [`docs/DATA.md`](docs/DATA.md#known-discrepancy-shuffled-e4).

## Citation

```bibtex
@inproceedings{benigeri-birnbaum-2026-amendments,
  title     = {Characterizing and assessing robust conversational interaction:
               Amendments in order specification},
  author    = {Benigeri, Simon and Birnbaum, Larry},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in
               Natural Language Processing},
  year      = {2026},
  publisher = {Association for Computational Linguistics}
}
```

## License

Code and data are released under [CC-BY 4.0](LICENSE).

The menu is inspired by the McDonald's menu; all orders, amendments, and utterances are
synthetic. No McDonald's data, branding, or endorsement is involved.

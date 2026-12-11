# Amendments in Order Specification

Code and data for **"Characterizing and assessing robust conversational interaction:
Amendments in order specification"** — Simon Benigeri and Larry Birnbaum, Northwestern
University. *Findings of EMNLP 2026.*

- **Paper:** [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.1380/)
- **Raw model outputs and analysis (~785 MB):** [Zenodo](https://zenodo.org/records/25101657) (DOI: 10.5281/zenodo.25101657)

## What this is

A synthetic benchmark of fast-food orders paired with **amendments** — utterances that
revise an order already in progress — plus the harness used to measure how well LLMs
apply them.

Ground truth is never hand-annotated. Each example is built by sampling an order,
sampling one amendment, and rendering both as utterances from string templates. Because
we choose the amendment, the correct resulting order is known by construction, and so is
**which components were left implicit and what kind of inference recovers them**. That
makes the benchmark a controlled grid: 7 components × 4 operations × 5 inference types.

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

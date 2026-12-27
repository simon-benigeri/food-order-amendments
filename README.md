# AmendmentBench: Food Orders

Code and data for [**Characterizing and assessing robust conversational interaction:
Amendments in order specification**](https://aclanthology.org/2026.findings-emnlp.1380/)
by Simon Benigeri and Larry Birnbaum, Northwestern University. *Findings of EMNLP 2026.*

[Paper](https://aclanthology.org/2026.findings-emnlp.1380.pdf) · [Project website](https://simonbenigeri.com/amendmentbench/) · [Benchmark and reproduction guide](BENCHMARK.md) · [Model outputs and analysis](https://zenodo.org/records/25101657) · [Citation](#citation)

## The problem

How robust are large language models in the face of natural conversational
behaviors? We chose to focus on one such behavior, **user-initiated amendments
to previously stated information**, in the deliberately simple setting of fast-food
order specification.

A user places a single standard order from a small fixed menu and then makes
a single, unambiguous amendment. Given the full menu and both utterances,
the model must produce the correct final order.

```text
Order      “I’ll have a cheeseburger, large fries, and a large Coca-Cola.”
Amendment  “Wait, I’ll have a Sprite instead.”
Output     [(cheeseburger, main, null, []),
            (fries, side, large, []),
            (Sprite, drink, large, [])]
```

Interpreting an amendment often requires **pragmatic inference**. Here the
model must infer that the Sprite substitutes for the Coca-Cola (the only
drink) and that it is *large* because the speaker would have specified otherwise.

## What we test

Interpreting an amendment requires establishing whether a change is being
made, the type of change, which aspects or parameters of the order are
affected (items, attributes), and the updated values. Users may state
these completely and explicitly, or incompletely or implicitly in various ways.

Both amendments below name the new item, a Sprite. The second leaves
three components implicit.

| Component | “Replace my Coca-Cola with a large Sprite.” | “Wait, I’ll have a Sprite instead.” |
|---|---|---|
| Amendment type | “Replace” explicitly specifies a substitution. | “Instead” signals a substitution. |
| Target item | “My Coca-Cola” names the item being replaced. | The item is omitted entirely (*zero anaphora*). |
| New item size | “Large” specifies the size. | The Sprite inherits its size from the Coca-Cola. |

**How a component is incompletely or implicitly specified determines the
nature of the inferences required.** Identifying which item is being
changed, for example, can require three different inferences.

| Amendment | Inference required to identify the target item |
|---|---|
| “Make **that** a Sprite.” | Deictic reference resolution |
| “Make **my drink** a Sprite.” | Indirect reference resolution |
| “I’ll have a Sprite instead.” | Zero anaphora resolution |

Inferring the new item’s size from the replaced item’s is a type of
*inheritance* inference, with the original item serving as the *anchor*.
“Go up a size on the fries” requires *directional inference*. Given
medium fries, the new size is large.

We use structured templates to control which components are left implicit
and how. We characterize each amendment along three dimensions
([Table 1](https://aclanthology.org/2026.findings-emnlp.1380.pdf#page=4)).

- **Four operations** — deletion, addition, modification or substitution.
- **Seven components** — amendment offer, amendment type, target item, target field,
  target field value, new item and new item size.
- **Five inference types** — deictic reference, indirect reference, zero anaphora,
  inheritance and directional inference. A single amendment can require a
  combination of inferences.

## Key findings

We first evaluated 23 models on a **broad dataset** to identify empirically
difficult inference patterns. We then evaluated 15 models on a **targeted
dataset** with denser coverage of these patterns. With standard prompting,
the same seven flagship models averaged **97.7%** accuracy on the 711 broad
examples and **93.4%** on the 720 targeted examples (*k* = 5 runs per example).
Accuracy measures the entire final order.

**The amendment type affects difficulty.** Consider two amendments in which
“that” refers to a cheeseburger. Both require deictic reference resolution
to identify the target item. One modifies the item and the other replaces it.

| Example amendment | Operation | Targeted examples | Flagship accuracy |
|---|---|---:|---:|
| “Make that without pickles.” | Ingredient modification | 20 | 99.4% |
| “Make that a Big Mac.” | Substitution | 50 | 80.7% |

On the 110 substitutions requiring size inheritance, as in the Sprite
example, accuracy fell to **79.9%**. Errors cluster in specific combinations
of amendment type, implicit component and inference type.

**Does better prompting help?** In two-step prompting the model first
generates the order, then interprets the amendment. In simulated function
calling (FC) we supply the initial order and ask the model to specify a
parameterized edit operation. A deterministic executor applies the edit.

<p align="center"><img src="docs/img/methods.png" width="680" alt="Targeted accuracy (%) with standard, two-step and simulated function calling. Size inheritance in substitutions, 79.9, 75.8 and 90.5. Deictic reference in substitutions, 80.7, 69.7 and 87.5. Overall, 93.4, 93.6 and 96.6."></p>

Both methods make the current order explicit. Two-step prompting improved
overall accuracy by **0.2 percentage points** and simulated FC by **3.2 points**.
We attribute the larger gain to requiring the model to identify and
parameterize the edit explicitly. For the Sprite example, it must select
a substitution, identify the Coca-Cola as the target and specify a large
Sprite. Neither method eliminated these failure modes.

**Do models ask for clarification?** Allowing models to ask about implicit
components improved accuracy by **5.4 percentage points** on a subset of
324 difficult examples. When models asked, they identified implicit
components with **90.2% precision**. Yet they asked in only **11.0%** of
trials, and in just **26.2%** of trials on 50 genuinely ambiguous examples.

Given the task’s deliberate simplicity, these results illustrate the
challenge of robustly performing the pragmatic inferences that real-world
conversational interaction demands.

[Compare models and methods](https://simonbenigeri.com/amendmentbench/#results) · [Tables 2–5](https://aclanthology.org/2026.findings-emnlp.1380.pdf#page=6) · [Table 17](https://aclanthology.org/2026.findings-emnlp.1380.pdf#page=30)

## Contributions

1. **A framework** that decomposes amendments into components and maps how each is expressed to the pragmatic inferences required to resolve them, together with a system for generating controlled test examples.
2. **A broad evaluation** of 23 models showing that specific inferences remain disproportionately hard even on a deliberately simple task.
3. **A comparison of prompting methods** showing that none eliminates these failure modes.
4. **Evidence that models can ask effective clarification questions but rarely do so**, even when asking would clearly help, suggesting that improving this ability would directly benefit robustness.

## Layout

Run scripts from the repository root. The original model outputs and analyses
are archived separately on [Zenodo](https://zenodo.org/records/25101657).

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

- [Benchmark and reproduction guide](BENCHMARK.md) — evaluate your own model or reproduce the paper’s results.
- [Prompts and menu](docs/PROMPTS.md) — the five prompting methods, turn order and tool definitions.
- [Code](docs/CODE.md) and [data](docs/DATA.md) — experiments E1–E7, dataset versions and exclusion lists.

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

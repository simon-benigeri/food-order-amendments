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
“Make the fries larger” leaves both the field and its new value implicit.
The model must infer that the field is *size* and, given medium fries,
that the new size is *large* (*directional inference*).

We use structured templates to control which components are left implicit
and how. We characterize each amendment along three dimensions.

- **Four operations** — deletion, addition, modification or substitution.
- **Seven components** — amendment offer, amendment type, target item, target field,
  target field value, new item and new item size.
- **Five inference types** — deictic reference, indirect reference, zero anaphora,
  inheritance and directional inference. A single amendment can require a
  combination of inferences.

[Amendment components and examples (Table 1) ↗](https://aclanthology.org/2026.findings-emnlp.1380.pdf#page=4)

## Key findings

We first evaluated 23 models on a **broad dataset** to identify empirically
difficult inference patterns. We then evaluated 15 models on a **targeted
dataset** with denser coverage of these patterns.

With standard prompting, the same seven flagship models averaged **97.7%**
accuracy on the 711 broad examples and **93.4%** on the 720 targeted examples.
We scored the entire final order. A model that substituted a Sprite but
omitted its size got the order wrong.

Unless otherwise noted, we report averages over the seven flagship
models, with **five runs per example** (*k* = 5).

[Flagship results (Table 2) ↗](https://aclanthology.org/2026.findings-emnlp.1380.pdf#page=6) · [Individual models (Tables 14 and 15) ↗](https://aclanthology.org/2026.findings-emnlp.1380.pdf#page=26)

**Are amendments harder when users leave more unsaid?** On the broad
dataset, accuracy was actually higher with four implicit components
(98.0%) than with three (96.9%). The latter group contained a higher
proportion of difficult inferences. What matters is *which* components
are implicit and *how* they must be inferred.

[Implicit components (Table 12) ↗](https://aclanthology.org/2026.findings-emnlp.1380.pdf#page=21) · [Discussion (Section 4.2, footnotes 5–6) ↗](https://aclanthology.org/2026.findings-emnlp.1380.pdf#page=6)

### Why does the amendment type matter?

Consider two amendments in which “that” refers to a cheeseburger. Both
require deictic reference resolution to identify the target item. On
the targeted dataset, accuracy depended on the operation.

- **“Make that without pickles.”** Accuracy averaged **99.4%** on
  ingredient modifications requiring this inference.
- **“Make that a Big Mac.”** Accuracy averaged **80.7%** on substitutions
  requiring the same inference.

The same pattern appears with size inheritance. Accuracy was **89.0%**
when adding another item of the same size and **79.9%** when replacing
an item, as in the Sprite example.

<p align="center"><img src="docs/img/operation-inference.svg" width="740" alt="With standard prompting, deictic reference in 20 ingredient modifications and 50 substitutions yielded 99.4% and 80.7% accuracy, with reliability gaps of 2.1 and 16.0 percentage points. Size inheritance in 50 additions and 110 substitutions yielded 89.0% and 79.9% accuracy, with gaps of 9.1 and 16.8 points."></p>

*Selected combinations on the targeted dataset with standard prompting.
The reliability gap measures the difference in percentage points (pp)
between the share of examples answered correctly at least once (Pass@5)
and the share answered correctly every time (Pass⁵).*

An extra inference can even make the task easier. Models did better on
requests like “Add another of those fries, **but larger**” than on
“Add another of those fries.” We suggest that “larger” draws attention
to the original size, which the model needs in both cases.

**What went wrong?** Under standard prompting, at least one flagship model
made an error on 201 of the 720 targeted examples. The most common error
was giving the replacement item the wrong size or omitting its size
entirely (61 examples). On 24 others, models kept both the original item
and its replacement, treating a substitution as an addition.

[Size inference (footnote 7) ↗](https://aclanthology.org/2026.findings-emnlp.1380.pdf#page=6) · [Operation and inference (Table 19) ↗](https://aclanthology.org/2026.findings-emnlp.1380.pdf#page=32) · [Error analysis (Table 20) ↗](https://aclanthology.org/2026.findings-emnlp.1380.pdf#page=34)

### Does better prompting help?

With **standard prompting**, the model generates the final order directly.
We tested two further prompting methods on the same 720 targeted examples.

- **Two-step prompting.** The model first generates the initial order,
  then interprets the amendment in a second turn.
- **Simulated function calling (FC).** We supply the initial order. The
  model chooses an operation defined in the prompt (`add`, `delete`,
  `modify` or `substitute`) and specifies its parameters. A deterministic
  executor applies the edit.

<p align="center"><img src="docs/img/methods.png" width="740" alt="Accuracy with standard prompting, two-step prompting and simulated function calling. Size inheritance in substitutions, 79.9%, 75.8% and 90.5%. Deictic reference in substitutions, 80.7%, 69.7% and 87.5%. Overall, 93.4%, 93.6% and 96.6%."></p>

*Average accuracy (%) for two difficult groups of substitutions and for
all 720 targeted examples. Parentheses give the change in percentage
points from standard prompting.*

Two-step prompting improved overall accuracy by **0.2 percentage points**,
yet accuracy fell on both groups of substitutions. Simulated FC improved
overall accuracy by **3.2 points** and accuracy on substitutions requiring
size inheritance by **10.6 points**.

**Why did simulated FC help?** Both methods make the current order
explicit, and models already handled the initial order well. On the 100
broad examples with no amendment, they averaged **99.9%** accuracy.

We attribute the larger gain to requiring the model to specify the edit
explicitly. For “Wait, I’ll have a Sprite instead,” it must choose a
substitution, identify the Coca-Cola and specify a large Sprite. Each
operation acts on one item, which helps prevent errors such as replacing
the entire order with just the Sprite.

Neither method eliminated these failures. For substitutions requiring
size inheritance, simulated FC narrowed the reliability gap from
**16.8 to 11.7 percentage points**.

[Orders without amendments (Table 3) ↗](https://aclanthology.org/2026.findings-emnlp.1380.pdf#page=6) · [Prompting methods (Table 4, Section 4.4 and footnote 9) ↗](https://aclanthology.org/2026.findings-emnlp.1380.pdf#page=7) · [Reliability (Table 19) ↗](https://aclanthology.org/2026.findings-emnlp.1380.pdf#page=32)

<details>
<summary>Why use simulated function calling when models support native tools?</summary>

Simulated FC lets us give every model the same function definitions and
prompt. Native tool interfaces varied across providers. On the five
flagship models with reliable API support, average accuracy was **97.1%**
with simulated FC and **94.6%** with native FC. The difference varied
by model, even with similar function descriptions.

[Matched comparison (Section 4.4, footnote 8) ↗](https://aclanthology.org/2026.findings-emnlp.1380.pdf#page=7) · [Provider differences (Appendix D) ↗](https://aclanthology.org/2026.findings-emnlp.1380.pdf#page=25)

</details>

### Do models ask for clarification?

On 324 examples drawn from the targeted dataset, models could ask once
about one or more components. A simulated customer supplied the requested
values. Allowing clarification improved accuracy by **5.4 percentage points**
over standard prompting on those same examples.

Models asked in only **11.0%** of trials. When they did ask, **90.2%** of
the components they asked about were implicit. Yet their questions covered
only **52.3%** of the implicit components in those examples.

What if the amendment is genuinely ambiguous? In “Another order of that.
But small this time,” “that” could refer to several items.
Across 50 such examples, models asked in **26.2%** of trials. With the
same prompt, asking rates ranged from **3.2%** for DeepSeek v3.2 to
**58.0%** for Claude Sonnet 4.5.

[Clarification results (Table 5) ↗](https://aclanthology.org/2026.findings-emnlp.1380.pdf#page=8) · [Interpretation (Section 5.2) ↗](https://aclanthology.org/2026.findings-emnlp.1380.pdf#page=9) · [Protocol and metrics (Appendix H) ↗](https://aclanthology.org/2026.findings-emnlp.1380.pdf#page=36)

Recognizing when information is implicit or ambiguous is itself a
pragmatic inference. Given the task’s deliberate simplicity, these results
illustrate the challenge of robustly performing the pragmatic inferences
that real-world conversational interaction demands.

[Compare models and methods on the project website](https://simonbenigeri.com/amendmentbench/#results)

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

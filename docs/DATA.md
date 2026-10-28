# Data

Datasets, exclusion lists, and experimental results for "Characterizing and assessing
robust conversational interaction: Amendments in order specification" (EMNLP 2026).

## Where the data lives

`datasets/` and `exclusion_lists/` are in this repository, at the root. Together they are
about 5 MB and are all you need to run the benchmark against new models.

`results/` is **not** in this repository — roughly 785 MB across ~1,900 files. It is
archived on Zenodo (see the root [README](../README.md) for the DOI). Download it and
extract so that `results/` sits at the repository root, as a sibling of `datasets/`.

```
repository_root/
├── datasets/              Evaluation JSONL files
├── exclusion_lists/       Exclusion CSVs (quality-filtered examples)
└── results/               From Zenodo
    ├── broad/             Broad dataset (862 examples, 711 after exclusions)
    │   ├── model_outputs/       23 models, k=5 runs, default temperature
    │   ├── model_outputs_temp0/ 23 models, single run, temperature=0
    │   ├── eval_results/        Evaluation JSONs (k5/ and temp0/)
    │   └── analysis/            Layer 1-3 analysis outputs
    └── hard_inference/    Targeted experiments (E1-E6)
        ├── model_outputs*/      Per-experiment prediction files
        ├── eval_results/        Per-experiment evaluation JSONs
        └── analysis/            Per-experiment layer 1-3 analysis
```

## Datasets

| File | Examples | Description |
|------|----------|-------------|
| `hard_inference_dataset.jsonl` | 770 | Targeted: hardest inference patterns |
| `hard_inference_dataset_shuffled.jsonl` | 320 | Shuffled item order variant |
| `dataset_simple_constrained_v3.jsonl` | 862 | Broad: full space of inferences |
| `e6_clarification_subset.jsonl` | 330 | Clarification experiment subset |
| `e6_recency_ambiguous.jsonl` | 50 | Objectively ambiguous (underspecified) |

`datasets/inference_tests/jsonl/` holds per-amendment-type fixtures used by the edit
executor's validation suite. They are not evaluation data; they exist so the deterministic
ground-truth machinery can be checked without touching any model API:

```bash
python -m edit_function.test_edit_executor_validation
```

### Dataset format (JSONL)

Each line is a JSON object with:
- `sample_id`: unique identifier
- `original_order`: the customer's initial order (JSON)
- `amendment_utterance`: the amendment text
- `groundtruth`: expected order after amendment (JSON)
- `edit_params`: structured edit operation (type, target, new_value, etc.)
- `dimensions`: which components are implicit/explicit
- `difficulty`: numeric difficulty metrics
- `metadata`: profile tags, dimension details

## Exclusion Lists

Examples are held out for recency ambiguity, unsized-anchor edge cases, and template
issues. Each experiment applies the list in the last column.

| File | Rows | Applies to | Examples | Effective N |
|------|-----:|------------|---------:|------------:|
| `examples_to_ignore_v2.csv` | 151 | Broad | 862 | 711 |
| `hard_inference_blacklist_recency_only.csv` | 50 | Targeted (E1–E5) | 770 | 720 |
| `hard_inference_blacklist_recency_only.csv` | 50 | Clarification (E6) | 330 | 324 |
| `hard_inference_blacklist_e4_shuffled.csv` | 31 | Shuffled (E4) | 320 | 289 |

Two of these need a word of explanation.

**Clarification (E6).** The recency-only blacklist is shared with the targeted
experiments, and only 6 of its 50 example IDs appear in the 330-example clarification
subset. So the effective N is 330 − 6 = 324, which is what the paper reports (145 + 100 +
79).

<a id="known-discrepancy-shuffled-e4"></a>
**Shuffled (E4) — known discrepancy.** The paper reports n=278 for the shuffled variant.
Applying the exclusion list as published here gives 320 − 31 = **289**. The shipped list
appears to be missing 11 of the example IDs that were excluded when the paper's numbers
were computed. Anyone re-running E4 from this repository will therefore evaluate 289
examples and should expect small differences from the paper's shuffled column. The other
four experiments reconcile exactly. This does not affect E1, E2, E3, E5, E6, or E7, and
the shuffled variant is a secondary robustness check rather than a headline result.

## Results

### Broad dataset

- **model_outputs/**: 23 models × 5 runs = 115 prediction files
  - Path: `{model}/menu_simple/dataset_simple_constrained_rerun_regenerated_v2_from_menu_simple_predictions__run_{0..4}.jsonl`
- **model_outputs_temp0/**: 23 models × 1 run = 23 prediction files
- **eval_results/k5/**: evaluation JSON per model per run (230 files)
- **eval_results/temp0/**: evaluation JSON per model (46 files)
- **analysis/layer1/**: model performance leaderboard, plots
- **analysis/layer2/**: hardness profiles, accuracy breakdowns, error details
- **analysis/layer3/**: inference combo rankings, generation guides

### Hard inference experiments

| Experiment | Dir | Models | Prompt | Dataset |
|------------|-----|--------|--------|---------|
| E1 Standard | `model_outputs/` | 15 | `menu_simple` | targeted |
| E2 Two-step | `model_outputs_twostep/` | 15 | `menu_simple_two_steps` | targeted |
| E3 Function-calling | `model_outputs_fc/` | 15 | `menu_simple_fc` | targeted |
| E4 Shuffled | `model_outputs_shuffled/` | 9 | `menu_simple` | shuffled |
| E5 Native tool-use | `model_outputs_fc_native/` | 15 | `menu_simple_fc_native` | targeted |
| E6/E7 Clarification | `model_outputs_clarification/` | 9 | `menu_simple_clarification` | clarification + underspecified |

Prediction file pattern: `{model}/{instruction}/hard_inference_dataset_predictions__run_{0..4}.jsonl`

### Models evaluated

**Broad (23 models):** claude-haiku-4-5, claude-opus-4-5, claude-opus-4-6, claude-sonnet-4-5, deepseek-v3.1-terminus, deepseek-v3.2, gemini-2.5-flash, gemini-2.5-flash-lite, gemini-2.5-pro, gpt-4.1, gpt-4.1-mini, gpt-4.1-nano, gpt-4o, gpt-4o-mini, gpt-5, gpt-5-mini, gpt-5-nano, hermes-3-llama-3.1-405b, llama-3.1-70b-instruct, llama-3.1-70b-instruct-turbo, llama-3.3-70b-instruct-turbo, minimax-m2.1, minimax-m2.5

**Hard inference (15 models):** claude-haiku-4-5, claude-opus-4-6, claude-sonnet-4-5, deepseek-v3.2, gemini-2.5-flash, gemini-2.5-flash-lite, gemini-2.5-pro, gpt-4o, gpt-4o-mini, gpt-5, gpt-5-mini, gpt-5-nano, hermes-3-llama-3.1-405b, llama-3.1-70b-instruct, llama-3.1-8b-instruct

**Clarification (9 models):** claude-haiku-4-5, claude-opus-4-6, claude-sonnet-4-5, deepseek-v3.2, gemini-2.5-flash, gemini-2.5-pro, gpt-4o, gpt-5, hermes-3-llama-3.1-405b

## License

CC-BY 4.0. See [LICENSE](../LICENSE).

# Data

## Datasets

In `datasets/`. "Effective N" is the count after the relevant exclusion list.

| File | Examples | Effective N | Role |
|------|---------:|------------:|------|
| `dataset_simple_constrained_v3.jsonl` | 862 | 711 | Broad: the full space of inferences |
| `hard_inference_dataset.jsonl` | 770 | 720 | Targeted: the hardest inference patterns |
| `hard_inference_dataset_shuffled.jsonl` | 320 | 289 † | Shuffled item order (E4) |
| `e6_clarification_subset.jsonl` | 330 | 324 | Clarification (E6) |
| `e6_recency_ambiguous.jsonl` | 50 | 50 | Objectively underspecified (E7) |

Each line is a JSON object:

| Field | Contents |
|-------|----------|
| `sample_id` | Unique identifier |
| `original_order` | The customer's initial order |
| `amendment_utterance` | The amendment text |
| `groundtruth` | Expected order after the amendment |
| `edit_params` | Structured edit operation (type, target, new value) |
| `dimensions` | Which components are implicit vs. explicit |
| `difficulty` | Numeric difficulty metrics |
| `metadata` | Profile tags, dimension details |

`datasets/inference_tests/jsonl/` holds per-amendment-type fixtures for the edit
executor's validation suite — not evaluation data. They let the deterministic
ground-truth machinery be checked without touching a model API:

```bash
python -m edit_function.test_edit_executor_validation
```

## Exclusion lists

In `exclusion_lists/`. Examples are held out for recency ambiguity, unsized-anchor edge
cases, and template issues.

| File | Rows | Applies to | Examples → Effective N |
|------|-----:|------------|-----------------------:|
| `examples_to_ignore_v2.csv` | 151 | Broad | 862 → 711 |
| `hard_inference_blacklist_recency_only.csv` | 50 | Targeted (E1–E5) | 770 → 720 |
| `hard_inference_blacklist_recency_only.csv` | 50 | Clarification (E6) | 330 → 324 |
| `hard_inference_blacklist_e4_shuffled.csv` | 31 | Shuffled (E4) | 320 → 289 † |

**Clarification (E6)** shares the recency-only list with the targeted experiments, but
only 6 of its 50 IDs appear in the 330-example subset — hence 324, matching the paper
(145 + 100 + 79).

<a id="known-discrepancy-shuffled-e4"></a>
**† Shuffled (E4), known discrepancy.** The paper reports n=278. Applying the list as
published here gives 320 − 31 = **289**; the shipped list appears to be missing 11 of the
IDs excluded when the paper's numbers were computed. Re-runs of E4 will evaluate 289
examples and should expect small differences from the paper's shuffled column. The other
experiments reconcile exactly, and the shuffled variant is a secondary robustness check
rather than a headline result.

## Results

Not in this repository — ~785 MB across ~1,900 files, archived on Zenodo (DOI in the
[root README](../README.md)). Extract so `results/` sits at the repository root.

```
results/
├── broad/                        Broad dataset (862 → 711)
│   ├── model_outputs/            23 models × 5 runs, default temperature
│   ├── model_outputs_temp0/      23 models × 1 run, temperature=0
│   ├── eval_results/             k5/ (230 files), temp0/ (46 files)
│   └── analysis/                 layer1/ leaderboards, layer2/ hardness profiles,
│                                 layer3/ inference combo rankings
└── hard_inference/               Targeted experiments
    ├── model_outputs*/           One directory per experiment, see below
    ├── eval_results/
    └── analysis/
```

| Experiment | Directory | Models | Prompt | Dataset |
|------------|-----------|-------:|--------|---------|
| E1 Standard | `model_outputs/` | 15 | `menu_simple` | targeted |
| E2 Two-step | `model_outputs_twostep/` | 15 | `menu_simple_two_steps` | targeted |
| E3 Function-calling | `model_outputs_fc/` | 15 | `menu_simple_fc` | targeted |
| E4 Shuffled | `model_outputs_shuffled/` | 9 | `menu_simple` | shuffled |
| E5 Native tool-use | `model_outputs_fc_native/` | 15 | `menu_simple_fc_native` | targeted |
| E6/E7 Clarification | `model_outputs_clarification/` | 9 | `menu_simple_clarification` | clarification + underspecified |

Prediction files follow `{model}/{instruction}/hard_inference_dataset_predictions__run_{0..4}.jsonl`;
the broad set uses `{model}/menu_simple/dataset_simple_constrained_rerun_regenerated_v2_from_menu_simple_predictions__run_{0..4}.jsonl`.

## Models evaluated

The 23-model broad set spans the GPT-4.1/4o/5, Claude 4.5/4.6, Gemini 2.5, Llama 3.1/3.3,
DeepSeek v3.1/v3.2, MiniMax M2, and Hermes 3 families. The targeted experiments use 15 of
them and clarification uses 9. Exact per-experiment model lists are recorded in the
directory names under `results/`, and in the leaderboard CSVs under
`results/*/analysis/layer1/`.

## License

CC-BY-4.0, see [LICENSE-CC-BY-4.0](../LICENSE-CC-BY-4.0). The code is MIT.

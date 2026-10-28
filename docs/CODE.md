# Reproduction pipeline

Setup and repository layout are in the [root README](../README.md). Two things matter
before you start:

- **Run every command from the repository root.** Scripts are invoked as modules, so the
  root must be on `sys.path`, and default paths resolve relative to the working directory.
- **Steps 3 and 4 read from `results/`.** Steps 1–2 write it; otherwise download the
  Zenodo archive and extract it at the repository root.

## 1. Generate datasets

```bash
# Broad dataset (862 examples before exclusions)
python -m data_generation.generate_datasets.generate_dataset

# Targeted dataset (770 examples before exclusions)
python -m data_generation.generate_datasets.generate_hard_inference_dataset
```

Generation draws on `templates/` and `data_generation/order_system/mcdonalds_menu.py`. It
is deterministic, so this reproduces the JSONL files already in `datasets/`.

## 2. Query models

One script per provider, same interface. Example:

```bash
python -m query.query_openai_api \
  --model gpt-5 \
  --instruction menu_simple \
  --dataset datasets/hard_inference_dataset.jsonl \
  --output-dir results/hard_inference/model_outputs \
  --runs 5
```

Swap `--instruction` for the condition you want: `menu_simple` (E1),
`menu_simple_two_steps` (E2), `menu_simple_fc` (E3), `menu_simple_fc_native` (E5),
`menu_simple_clarification` (E6/E7).

## 3. Evaluate predictions

Nine steps. Shown for E1; for E2–E5 change the models directory, instruction, and eval
directory to match.

```bash
# 1. Score predictions against ground truth
for run in 0 1 2 3 4; do
  python -m evaluation.evaluate_predictions --batch \
    --models-dir results/hard_inference/model_outputs \
    --output-dir results/hard_inference/eval_results/e1_standard \
    --instruction menu_simple \
    --file-pattern hard_inference_dataset_predictions.jsonl \
    --dataset-path datasets/hard_inference_dataset.jsonl \
    --run-idx $run
done

# 2. Pass@k / Pass^k
python -m evaluation.compare_runs \
  --results-dir results/hard_inference/eval_results/e1_standard \
  --instruction menu_simple

# 3. PDF comparison report
python -m evaluation.compare_models \
  --results_dir results/hard_inference/eval_results/e1_standard \
  --dataset datasets/hard_inference_dataset.jsonl \
  --instruction menu_simple --k5 \
  --output results/hard_inference/eval_results/e1_standard/model_comparison_report.pdf

# 4. Layer 1 — model performance summary
python -m evaluation.model_performance_summary \
  --k5-dir results/hard_inference/eval_results/e1_standard \
  --instruction menu_simple \
  -o results/hard_inference/analysis/e1_standard/layer1

# 5. Layer 2 input — per-example error details
python -m evaluation.export_error_details \
  --dataset datasets/hard_inference_dataset.jsonl \
  --results-dir results/hard_inference/eval_results/e1_standard \
  --models-dir results/hard_inference/model_outputs \
  --instruction menu_simple \
  --dataset-name hard_inference_dataset \
  --output results/hard_inference/analysis/e1_standard/layer2/error_details_k5_summary.csv

# 6. Layer 2 — hardness profiles
python -m evaluation.compute_hardness_profile \
  results/hard_inference/analysis/e1_standard/layer2/error_details_k5_summary_summary.csv \
  -o results/hard_inference/analysis/e1_standard/layer2

# 7. Layer 2 — accuracy plots
python -m evaluation.layer2_plots \
  --layer2-dir results/hard_inference/analysis/e1_standard/layer2 \
  -o results/hard_inference/analysis/e1_standard/layer2 --subplots

# 8. Layer 3 — inference combo analysis
python -m evaluation.layer3_inference_analysis \
  --profile results/hard_inference/analysis/e1_standard/layer2/hardness_profile.csv \
  -o results/hard_inference/analysis/e1_standard/layer3

# 9. Export errors CSV
python -m evaluation.export_errors \
  --results-dir results/hard_inference/eval_results/e1_standard \
  --dataset-file datasets/hard_inference_dataset.jsonl \
  --instruction menu_simple \
  --file-pattern hard_inference_dataset_predictions.jsonl \
  --models-dir results/hard_inference/model_outputs \
  --k5 --only-errors \
  --output results/hard_inference/eval_results/e1_standard/all_models_errors.csv
```

## 4. Build paper tables and figures

These read the analysis CSVs under `results/`, so they need step 3 or the Zenodo
download. Each writes a LaTeX file used in the paper.

```bash
for s in build_combined_methods build_combined_inference build_comparison_figure \
         build_op_inference_tables build_clarification_table build_error_taxonomy_table \
         build_baseline_leaderboard build_cross_experiment_leaderboard \
         generate_profiles_table generate_amendment_type_table \
         generate_component_distribution_table generate_component_accuracy_gap_table \
         build_scale_inference_table build_n4_composition_table; do
  python paper_scripts/$s.py
done
```

## Experiments

| Exp | Prompt | Dataset | Description |
|-----|--------|---------|-------------|
| E1 | `menu_simple` | targeted (770) | Standard baseline |
| E2 | `menu_simple_two_steps` | targeted (770) | Two-step: generate order state first |
| E3 | `menu_simple_fc` | targeted (770) | Prompt-level function calling |
| E4 | `menu_simple` | shuffled (320) | Shuffled order items |
| E5 | `menu_simple_fc_native` | targeted (770) | Native API tool use |
| E6 | `menu_simple_clarification` | clarification (330) | Clarification questions allowed |
| E7 | `menu_simple_clarification` | underspecified (50) | Objectively ambiguous examples |

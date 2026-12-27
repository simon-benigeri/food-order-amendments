# Reproduction pipeline

For the headline comparison, follow the [offline paper replay](REPRODUCTION.md).
It uses the original scoring functions and reads the archived outputs directly.

## Offline E1 replay

Run commands from the repository root. Follow the [offline quickstart](../BENCHMARK.md#offline-quickstart)
to install the Python 3.11 dependency, check the Zenodo SHA-256 and set `RESULTS`
to the extracted `results/` directory. If you already have the archive unpacked,
set `RESULTS` to the directory containing `hard_inference/`.

The checkout tests apply the recorded edit parameters and compare all 770 expected
orders with the original strict scorer. They also score a three-example fixture
with one correct, one wrong and one excluded prediction. The older
`edit_function.test_edit_executor_validation` uses separate hand-written parameters
and can exit successfully despite mismatches.

The quickstart's `evaluation.verify_e1` checks the dataset, exclusion list and
prediction file hashes before calling the original scorer. It exits nonzero on
unexpected counts or scored IDs. To see the detailed report for the same inputs,
run the scorer directly in the same shell.

```bash
python -m evaluation.evaluate_predictions \
  -p "$RESULTS/hard_inference/model_outputs/gpt-5/menu_simple/hard_inference_dataset_predictions__run_0.jsonl" \
  --dataset-path datasets/hard_inference_dataset.jsonl \
  --ignore-csv exclusion_lists/hard_inference_blacklist_recency_only.csv
```

Of 770 predictions, the recency-only CSV excludes 50. GPT-5 run 0 has 667 correct,
53 incorrect and zero errors on the remaining 720. The general scorer accepts
other inputs, so use the quickstart verifier to enforce this specific comparison.
The detailed command may print a `runpy` warning because `evaluation/__init__.py`
also imports the scorer. The verifier calls the scoring function directly.

## 1. Historical dataset generation

**Skip this step for reproduction.** Use the supplied JSONL files. The
`generate_dataset` and `generate_hard_inference_dataset` modules under
`data_generation/generate_datasets/` look for templates in a missing default
directory and leave seeds unset. They can finish with only unamended examples
and overwrite the targeted dataset. Investigate generation only in a disposable copy.

The remaining sections describe the original workflow. They require additional
dependencies. Querying providers can incur charges, and batch scripts can write
under `results/`. Keep archived outputs separate and use a scratch copy for new work.

## 2. Query models

For your own model, use the [offline export and scoring interface](EVALUATION.md).
For a historical provider run, install `requirements.txt` and configure the
corresponding credentials in `query/.env` using `query/.env.example` as a
template. The following Bash example runs one paid pass over the full raw
dataset. Run from the repository root. Use a fresh output directory.

```bash
PYTHONPATH="$PWD/query:$PWD" python -m query.query_openai_api \
  --model gpt-5 --instruction menu_simple \
  --dataset_dir datasets --dataset_name hard_inference_dataset \
  --output_dir results/new_runs/model_outputs --run-idx 0
```

Use indices 0 through 4 for five runs. The standard runner supports
`menu_simple` (E1), `menu_simple_two_steps` (E2), `menu_simple_fc` (E3)
and `menu_simple_fc_native` (E5). Use the dedicated provider clarification
scripts for E6 and E7. The analysis below uses the historical archive paths.
For new outputs adjust paths or use `python -m amendmentbench score`.

## 3. Evaluate predictions

These nine steps illustrate E1. Other conditions have their own paths, instructions
and exclusion rules. In particular, E4 uses the shuffled dataset and a different CSV.

```bash
# 1. Score predictions against ground truth
for run in 0 1 2 3 4; do
  python -m evaluation.evaluate_predictions --batch \
    --models-dir results/hard_inference/model_outputs \
    --output-dir results/hard_inference/eval_results/e1_standard \
    --instruction menu_simple \
    --file-pattern hard_inference_dataset_predictions.jsonl \
    --dataset-path datasets/hard_inference_dataset.jsonl \
    --ignore-csv exclusion_lists/hard_inference_blacklist_recency_only.csv \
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

These historical scripts depend on the original directory layout, including paths
outside the checkout. Review their input and output paths before running them in
a scratch environment. The offline E1 replay does not require any of these scripts.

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

Counts here are before exclusions. Use the [data guide](DATA.md) and
[condition manifest](../evaluation/conditions.json) for the exact selections.

| Exp | Prompt | Dataset | Description |
|-----|--------|---------|-------------|
| E1 | `menu_simple` | targeted (770) | Standard baseline |
| E2 | `menu_simple_two_steps` | targeted (770) | Two-step: generate order state first |
| E3 | `menu_simple_fc` | targeted (770) | Prompt-level function calling |
| E4 | `menu_simple` | shuffled (320) | Optional historical comparison, 278 archived examples |
| E5 | `menu_simple_fc_native` | targeted (770) | Native API tool use |
| E6 | `menu_simple_clarification` | clarification (330) | Clarification questions allowed |
| E7 | `menu_simple_clarification` | underspecified (50) | Objectively ambiguous examples |

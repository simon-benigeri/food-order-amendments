# Code

Reproduction guide for "Characterizing and assessing robust conversational interaction:
Amendments in order specification" (EMNLP 2026).

## Working directory

Every command below is run from the **repository root**. Scripts are invoked as modules
(`python -m query.query_openai_api`), so the root must be on `sys.path`, and default
paths reference `datasets/`, `exclusion_lists/`, and `results/` relative to the working
directory. Running from a subdirectory will not work.

```
repository_root/
├── data_generation/       Dataset generation
│   ├── generate_datasets/ Main generation scripts
│   ├── amendment_system/  Per-type amendment generators
│   └── order_system/      Menu definition + order generation
├── templates/             Amendment template CSVs
├── prompts/               LLM prompt definitions
├── query/                 Model query scripts
├── edit_function/         Deterministic edit execution
├── evaluation/            Evaluation pipeline
├── paper_scripts/         Paper table/figure scripts
├── datasets/              Evaluation JSONL files
├── exclusion_lists/       Exclusion CSVs
└── results/               Model outputs + analysis (download from Zenodo)
```

`results/` is not in the repository. Download it from Zenodo and extract it so that
`results/` sits at the repository root. Steps 1 and 2 below write into it; steps 3 and 4
read from it, so you only need the download if you want to skip ahead to analysis or
reproduce the paper's tables.

## Setup

```bash
conda create -n amendments python=3.11
conda activate amendments
pip install -r requirements.txt
```

Create a `.env` file in `query/` with your API keys (only needed for querying models):
```
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
GOOGLE_API_KEY=...
DEEP_INFRA_API_KEY=...
```

## Reproducing Results

### 1. Generate Datasets

```bash
# Broad dataset (862 examples before exclusions)
python -m data_generation.generate_datasets.generate_dataset

# Targeted dataset (770 examples before exclusions)
python -m data_generation.generate_datasets.generate_hard_inference_dataset
```

Generation uses templates from `templates/` and the menu from `data_generation/order_system/mcdonalds_menu.py`.

Generation is deterministic given the committed templates and menu, so this should
reproduce the JSONL files already in `datasets/`.

### 2. Query Models

Each script queries one provider. Example for OpenAI:

```bash
python -m query.query_openai_api \
  --model gpt-5 \
  --instruction menu_simple \
  --dataset datasets/hard_inference_dataset.jsonl \
  --output-dir results/hard_inference/model_outputs \
  --runs 5
```

Prompt variants:
- `menu_simple` — Standard (E1)
- `menu_simple_two_steps` — Two-step (E2)
- `menu_simple_fc` — Function calling (E3)
- `menu_simple_fc_native` — Native tool use (E5)
- `menu_simple_clarification` — Clarification (E6/E7)

### 3. Evaluate Predictions

The evaluation pipeline has 9 steps. Run from the repository root:

```bash
# Step 1: Score predictions against ground truth
for run in 0 1 2 3 4; do
  python -m evaluation.evaluate_predictions --batch \
    --models-dir results/hard_inference/model_outputs \
    --output-dir results/hard_inference/eval_results/e1_standard \
    --instruction menu_simple \
    --file-pattern hard_inference_dataset_predictions.jsonl \
    --dataset-path datasets/hard_inference_dataset.jsonl \
    --run-idx $run
done

# Step 2: Pass@k / Pass^k
python -m evaluation.compare_runs \
  --results-dir results/hard_inference/eval_results/e1_standard \
  --instruction menu_simple

# Step 3: PDF comparison report
python -m evaluation.compare_models \
  --results_dir results/hard_inference/eval_results/e1_standard \
  --dataset datasets/hard_inference_dataset.jsonl \
  --instruction menu_simple --k5 \
  --output results/hard_inference/eval_results/e1_standard/model_comparison_report.pdf

# Step 4: Layer 1 — model performance summary
python -m evaluation.model_performance_summary \
  --k5-dir results/hard_inference/eval_results/e1_standard \
  --instruction menu_simple \
  -o results/hard_inference/analysis/e1_standard/layer1

# Step 5: Layer 2 input — per-example error details
python -m evaluation.export_error_details \
  --dataset datasets/hard_inference_dataset.jsonl \
  --results-dir results/hard_inference/eval_results/e1_standard \
  --models-dir results/hard_inference/model_outputs \
  --instruction menu_simple \
  --dataset-name hard_inference_dataset \
  --output results/hard_inference/analysis/e1_standard/layer2/error_details_k5_summary.csv

# Step 6: Layer 2 — hardness profiles
python -m evaluation.compute_hardness_profile \
  results/hard_inference/analysis/e1_standard/layer2/error_details_k5_summary_summary.csv \
  -o results/hard_inference/analysis/e1_standard/layer2

# Step 7: Layer 2 — accuracy plots
python -m evaluation.layer2_plots \
  --layer2-dir results/hard_inference/analysis/e1_standard/layer2 \
  -o results/hard_inference/analysis/e1_standard/layer2 --subplots

# Step 8: Layer 3 — inference combo analysis
python -m evaluation.layer3_inference_analysis \
  --profile results/hard_inference/analysis/e1_standard/layer2/hardness_profile.csv \
  -o results/hard_inference/analysis/e1_standard/layer3

# Step 9: Export errors CSV
python -m evaluation.export_errors \
  --results-dir results/hard_inference/eval_results/e1_standard \
  --dataset-file datasets/hard_inference_dataset.jsonl \
  --instruction menu_simple \
  --file-pattern hard_inference_dataset_predictions.jsonl \
  --models-dir results/hard_inference/model_outputs \
  --k5 --only-errors \
  --output results/hard_inference/eval_results/e1_standard/all_models_errors.csv
```

The same pipeline applies to E2–E5 by changing `MODELS_DIR`, `INSTRUCTION`, and `EVAL_DIR`.

### 4. Reproduce Paper Tables and Figures

Scripts in `paper_scripts/` consume the analysis CSVs under `results/`, so this step needs
the Zenodo download (or a full run of steps 1–3):

```bash
python paper_scripts/build_combined_methods.py
python paper_scripts/build_combined_inference.py
python paper_scripts/build_comparison_figure.py
python paper_scripts/build_op_inference_tables.py
python paper_scripts/build_clarification_table.py
python paper_scripts/build_error_taxonomy_table.py
python paper_scripts/build_baseline_leaderboard.py
python paper_scripts/build_cross_experiment_leaderboard.py
python paper_scripts/generate_profiles_table.py
python paper_scripts/generate_amendment_type_table.py
python paper_scripts/generate_component_distribution_table.py
python paper_scripts/generate_component_accuracy_gap_table.py
python paper_scripts/build_scale_inference_table.py
python paper_scripts/build_n4_composition_table.py
```

These produce LaTeX table files used in the paper.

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

## License

CC-BY 4.0. See [LICENSE](../LICENSE).

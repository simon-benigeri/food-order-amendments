# Reproducing the Food Orders headline results

Use the [offline setup](../BENCHMARK.md#offline-quickstart) and download
`food-order-amendments-results.tar.gz` from [Zenodo](https://doi.org/10.5281/zenodo.25101657).
Run from the repository root. The full paper check needs the complete archive,
including the supplementary experiments. It requires no API credentials.

```bash
ARCHIVE="$HOME/Downloads/food-order-amendments-results.tar.gz"
SHA256=8f5987a4ee171e9eb29da67f02db23897ac3ddc5109e6c5b39dddf77c8120736
echo "$SHA256  $ARCHIVE" | shasum -a 256 -c - &&
  FULL=$(mktemp -d) &&
  tar -xzf "$ARCHIVE" -C "$FULL" &&
  python -m evaluation.replay_paper --results "$FULL/results" --output "$FULL/report" &&
  echo "Report saved in $FULL/report"
```

If the complete archive is already unpacked, set `RESULTS` to the directory
containing `broad/` and `hard_inference/`. Choose a new output directory
outside the archive. The command refuses to overwrite an existing directory.

```bash
python -m evaluation.replay_paper --results "$RESULTS" --output ./paper-replay
```

The default uses historical broad labels embedded in the predictions. The
shipped v3 data provide ID order only for this scoring step. To check against
the separately recovered input as well, add `--broad "$BROAD"` with `BROAD`
pointing to the original `dataset_simple_constrained_patched_v2.jsonl`.
The [data guide](DATA.md) describes file versions and exclusions.

## Expected results

For [Table 2](https://aclanthology.org/2026.findings-emnlp.1380.pdf), the
command rescores 165 archived prediction files with the original strict scorer.
It compares correct, incorrect and error IDs with the archived evaluations after
applying the relevant selection. It then checks each model's mean run accuracy,
pass@5 and pass^5 at the precision stored in the leaderboard.

| Condition | Models | Runs per model | Reported accuracy |
|---|---:|---:|---:|
| Broad standard | 7 | 5 | 97.7% |
| E1 targeted standard | 7 | 5 | 93.4% |
| E2 two-step | 7 | 5 | 93.6% |
| E3 simulated function calling | 7 | 5 | 96.6% |
| E5 native tool use | 5 | 5 | 94.6% |

Accuracy is the mean of the five run accuracies per model, then the mean
across models. A run excludes errors from its denominator. Pass@5 counts IDs
correct at least once and pass^5 counts IDs correct on all available attempts,
following the original [aggregation code](../evaluation/compare_runs.py).
The paper uses model summaries rounded to four decimal places. Subtracting
displayed endpoints gives +0.2 and +3.2 percentage points for E2 and E3
relative to E1. Full-precision means give about +0.14 and +3.11 points.

## Reading the report

| File | What it establishes |
|---|---|
| `runs.csv` | 165 prediction files with source paths, label source, actual scored counts, errors and accuracy as a fraction. |
| `models.csv` | 33 model and condition combinations with five-run metrics as fractions. |
| `tables.csv` | 137 comparisons with the [published values](../evaluation/published_cells.csv), including evidence type and source paths. Accuracy and rates are percentages, deltas are percentage points and `n` is a count. |
| `diagnostics.json` | Secondary checks on pooling, rounding, dataset composition, the nine-model comparison and run exceptions. |

The 25 Table 2 entries include raw replay percentages and the paper's
display values. For Table 4, the original aggregation function reads archived
operation and inference summaries for eight pairs (32 entries). For Table 5,
the comparison reads the archived E6 and E7 clarification summaries (80 entries).
The E6 accuracy gain is 5.4 points. Asking rates are 11.0% on E6 and 26.2% on E7.
Blank raw percentages in Tables 4 and 5 mean those entries were checked from
summaries. The [summary checksums](../evaluation/paper_sources.json) and
[condition manifest](../evaluation/conditions.json) identify the archived inputs.
A disagreement stops verification with a nonzero exit code.

## Why 21 secondary cells differ under alternative calculations

These are differences between ways of grouping, selecting or rounding the
same evidence. They are separate from the 137 checks above.

- **Table 3, two pooling cells.** The directional row pools up and down across
  size modifications and item additions. The targeted data give 6,892 correct
  judgments out of 7,000 on 200 cases (98.5%). Restricting the row to target
  field value gives 100 cases at 98.7%. New-item size contributes the other
  100 cases at 98.3%. The separate new-item row overlaps the pooled row.
- **Table 3, one rounding cell.** Four explicit amendments yield 136/140,
  or 97.1%. Subtracting 50 unchanged orders at 99.94% from 54 combined cases
  at 99.74% gives 97.24% for the four amendments, displayed as 97.2%.
- **Table 10, three broad cells.** Both versions retain 711 examples.
  The descriptive v3 counts for explicit, inherited and inapplicable new-item
  size are 90, 90 and 531. The archived evaluation profile gives 106, 55 and 550.
- **Tables 9 and 10, fifteen shuffled cells.** The descriptive CSV filter
  leaves 289 examples. Only 278 are present after filtering the predictions,
  with 34 substitutions instead of 45. The report lists the two changed
  operation counts including the total and the 13 changed component counts.

### Supplementary comparisons and unavailable results

The E4 diagnostic aggregates archived judgments for the same nine models,
giving 93.2% targeted and 92.3% shuffled. Omitting eight deictic additions
raises shuffled accuracy to 94.5% on 270 examples in a separate sensitivity
check. The official selection stays at 278. Different examples prevent
attributing the difference to item order alone. E4 is optional for benchmark use.

E5's five-model comparison excludes unsupported Hermes and unreliable DeepSeek.
Outside that group, Llama 3.1 8B run 0 used an older 78-ID exclusion rule.
Run 3 has no archived evaluation. Both encounter a sorting error under raw
replay. Neither is part of the 165 runs above. Broad MiniMax M2.5 run 0 has
636 scored IDs and seven archived errors, leaving 68 eligible IDs without
archived outcomes. Keep those counts separate from raw errors.

Table 14's temperature-zero runs use their own archived outcomes. The 20
supported comparisons have 723, 722 or 642 scored examples. A separate
common-ID check would use 711, 689 or 636. Three GPT-5 variants lack supported
temperature-zero scores. Unavailable scores remain unavailable. See
[run coverage](DATA.md#offline-verification) for exact membership.

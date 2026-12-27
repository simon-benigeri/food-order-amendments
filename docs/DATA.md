# Food Orders data and evaluation conditions

Start with **targeted E1** for standard order accuracy. E2, E3 and E5 change the
method on those same examples. Use broad accuracy for the paper's coverage
comparison and E6/E7 for clarification. Report the conditions separately.
**Shuffled E4 is optional historical analysis.** It is unnecessary for the
standard benchmark or the paper's main method comparison.

## Which examples count?

The [machine-readable manifest](../evaluation/conditions.json) links each
condition to its input version, exclusion rule, prompt, model groups, run paths,
metrics and relevant paper tables. Files below are in `datasets/` unless marked external.

| Condition | Source JSONL | Raw | Eligible | Role |
|---|---|---:|---:|---|
| E1, E2, E3, E5 | `hard_inference_dataset.jsonl` | 770 | 720 | Targeted methods |
| Broad default | `dataset_simple_constrained_patched_v2.jsonl` (external) | 862 | 711 | Historical accuracy and component profiles |
| Broad descriptive | `dataset_simple_constrained_v3.jsonl` | 862 | 711 | Tables 9 and 10 |
| E6 | `e6_clarification_subset.jsonl` | 330 | 324 | Clarification on a targeted subset |
| E7 | `e6_recency_ambiguous.jsonl` | 50 | 50 | Clarification on ambiguous cases |
| E4 | `hard_inference_dataset_shuffled.jsonl` | 320 | 289 | Descriptive counts. Only 278 were present after filtering archived runs. |

### Exclusion lists

Apply each rule once to the full input. A run can have fewer scored examples
because predictions or outcomes are missing or the provider returned errors.

- **E1, E2, E3, E5** use `exclusion_lists/hard_inference_blacklist_recency_only.csv`
  to remove 50 ambiguous examples. Use this set of 720 IDs for targeted comparisons.
- **E6** removes six records with `e6_metadata.blacklisted` set to true. These are
  exactly the six IDs shared with the targeted exclusion list. The 324 retained
  rows have selection labels of 145 hard, 94 control, 55 boost and 30 vanilla.
  Compare E1 on the same retained IDs.
- **E7** retains all 50 cases excluded from targeted E1. For an E1 comparison,
  use the raw predictions on those IDs. The filtered E1 evaluation omits them.
- **Broad** uses `exclusion_lists/examples_to_ignore_v2.csv` to remove 151 IDs
  for the default comparison. Apply this selection to the archived per-run
  outcomes as well. Some evaluation JSONs include additional cases. Table 14's
  temperature-zero column uses its own archived outcomes.
- **E4** uses `exclusion_lists/hard_inference_blacklist_e4_shuffled.csv` for the
  descriptive selection. Its archived selection also depends on prediction coverage.

### Broad versions

The two broad files share the same ordered IDs. Among the retained examples,
184 inputs differ and 132 expected orders differ under strict scoring. Use the
historical labels embedded in the archived predictions to replay overall broad
accuracy without the external file. The verifier uses only the ID order from
v3 in this mode. A full check of the historical inputs and seven component
dimensions requires the original patched_v2 file. Its SHA-256 is in the manifest.
Do not assign the published broad score to a new run on v3.

<a id="known-discrepancy-shuffled-e4"></a>
### Why E4 is separate

Tables 9 and 10 describe 320 − 31 = 289 examples. All 45 archived prediction
files contain the same 308 IDs. Thirty match the CSV, leaving **278** for
Table 15 before run-specific errors. Twelve substitutions are absent from the
predictions, including one already excluded. The reason for the other eleven
absences is unknown. Preserve the original CSV. The verifier derives the 278
IDs from the archive and checks their order against a separate fingerprint.

The targeted and shuffled sets differ in composition. A difference in accuracy
cannot be attributed to item order alone. The paper's [main table builder](../paper_scripts/build_combined_methods.py)
also leaves E4 out by default.

## Offline verification

Follow the [quickstart](../BENCHMARK.md#offline-quickstart) for Python 3.11 setup.
Check the five shipped JSONL files, three CSVs, ID order and subset relationships
without downloading results.

```bash
python -m evaluation.verify_conditions
```

To check every condition, use the **complete** [Zenodo archive](https://doi.org/10.5281/zenodo.25101657).
The quickstart extracts only one file. In the same shell with `ARCHIVE` and
`SHA256` set as in the [benchmark guide](../BENCHMARK.md#reproduce-one-archived-score), run

```bash
echo "$SHA256  $ARCHIVE" | shasum -a 256 -c - &&
  FULL=$(mktemp -d) &&
  tar -xzf "$ARCHIVE" -C "$FULL" &&
  python -m evaluation.verify_conditions --results "$FULL/results" --report "$FULL/coverage.json"
```

If you have the historical file, set `BROAD` to its path and run

```bash
python -m evaluation.verify_conditions --results "$FULL/results" \
  --broad "$BROAD" --report "$FULL/coverage-with-broad.json"
```

Both modes should recover **698/711** for broad GPT-5 run 0 and check 573
prediction files. The coverage check verifies archive contents, example identity
and recorded outcome membership. It does not rescore all paper tables.
The optional report must be a new file. It contains ordered ID lists and, for
each run, a selection key, prediction path and hash, counts, missing IDs,
errors and known exceptions. `null` means unavailable. Subtract missing outcome
IDs and error IDs from the indicated selection to recover the scored IDs when
outcomes are available. Temperature-zero selections use the archived outcome
IDs for each model. A recorded error can have no corresponding prediction.

The manifest uses SHA-256 of original file bytes. ID fingerprints hash UTF-8 IDs
in source order, each followed by LF. Each condition's `files_sha256` hashes the
inventory of its prediction and available evaluation files, or predictions and
clarification analysis JSON. Sort by path relative to `results/`, then concatenate
each lowercase SHA-256, two spaces, the POSIX path and LF.

## Results and exceptions

| Condition | Prompt | Archived models | Runs per model | Comparison |
|---|---|---:|---:|---|
| E1 | `menu_simple` | 15 | 5 | Seven flagships |
| E2 | `menu_simple_two_steps` | 15 | 5 | Seven flagships |
| E3 | `menu_simple_fc` | 15 | 5 | Seven flagships |
| E5 | `menu_simple_fc_native` | 15 | 5 | Five supported flagships |
| Broad | `menu_simple` | 23 | 5 | Seven flagships for the main comparison |
| E6, E7 | `menu_simple_clarification` | 9 each | 5 | Seven flagships in Table 5 |
| E4 | `menu_simple` | 9 | 5 | Nine models and the seven-model subset |
| Broad temperature zero | `menu_simple` | 23 | 1 | 20 supported comparisons |

Paths in the manifest are relative to `results/`. The prediction suffix is
`__run_N` starting at zero, except that E6 and E7 omit the suffix for run 0.
Exclude pilot files. Use the recorded model names, including version suffixes.

- E5 excludes unsupported Hermes and unreliable DeepSeek from the flagship
  comparison. Llama 3.1 8B run 0 has outcomes for 692 examples under an older
  78-ID exclusion rule. Run 3 has no evaluation JSON. Both runs encounter
  sorting errors during raw replay. Preserve the four archived evaluations.
- Broad coverage varies outside the flagship group. Temperature-zero denominators
  are 723 for 18 models, 722 for one and 642 for one. Three GPT-5 variants
  lack supported temperature-zero results. A zero count of scored examples
  cannot be interpreted as zero accuracy.

## Dataset fields

Key records by dataset version, condition and `sample_id`. IDs overlap across
these diagnostics and can identify different requests in E4. They are not
independent training and test splits.

| Field | Meaning |
|---|---|
| `original_order_utterance`, `amendment_utterance` | User turns for inference. An unchanged order can have no second turn. |
| `original_order`, `updated_order` | Structured orders before and after the edit |
| `groundtruth` | Expected final order for scoring |
| `edit_params` | Reference edit operations |
| `dimensions`, `difficulty`, `metadata` | Component labels, difficulty and diagnostic metadata |
| `e6_metadata` | Selection and ambiguity information for E6 and E7 |

Keep reference fields out of model inputs. The separate fixtures under
`datasets/inference_tests/jsonl/` belong to the historical executor test suite.
Use the [offline checks](CODE.md#offline-e1-replay) for validation.

## License

Data are [CC BY 4.0](../LICENSE-CC-BY-4.0). Code is [MIT](../LICENSE).

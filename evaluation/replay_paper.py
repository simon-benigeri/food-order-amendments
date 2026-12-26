"""Reproduce Table 2 from model predictions and compare Tables 2, 4 and 5 offline."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from paper_scripts.build_clarification_table import load_csv
from paper_scripts.build_combined_methods import flagship_stats, load_leaderboard
from paper_scripts.build_op_inference_tables import aggregate_method

from .compare_runs import compute_pass_at_k
from .evaluate_predictions import evaluate_predictions
from .paper_diagnostics import population_changes, shuffled_checks, targeted_checks
from .verify_conditions import MANIFEST, check_archive, load_inputs, require
from .verify_e1 import check_file

REFERENCE = Path(__file__).with_name("published_cells.csv")
METHODS = {"Broad": "broad", "E1": "e1_standard", "E2": "e2_twostep",
           "E3": "e3_fc", "E5": "e5_fc_native"}
METRICS = ("avg_accuracy", "pass_at_k", "pass_pow_k")


def compare_outcomes(raw, saved, eligible, label):
    """The archived broad JSON can include IDs outside the published selection."""
    observed = set()
    for field in ("correct_ids", "incorrect_ids", "error_ids"):
        actual = set(raw[field])
        expected = set(saved[field]) & eligible
        require(len(actual) == len(raw[field]) and observed.isdisjoint(actual),
                f"{label}: repeated outcome ID in {field}")
        require(actual == expected,
                f"{label}: {field} mismatch on {sorted(actual ^ expected)[:5]}")
        observed.update(actual)
    require(observed == eligible, f"{label}: incomplete coverage")
    return {sid: correct for correct, field in [(True, "correct_ids"), (False, "incorrect_ids")]
            for sid in raw[field]}


def rescore(root, manifest, selections, data, coverage, broad):
    runs, models, targeted = [], [], Counter()
    groups = manifest["model_groups"]
    paths = {(r["condition"], r["model"], r["run"]): r["path"] for r in coverage}
    for key in METHODS:
        spec = manifest["conditions"][key]
        name = spec["dataset"]
        eligible = set(selections[name])
        dataset = broad if key == "Broad" else manifest["datasets"][name]["path"]
        for model in groups[spec["comparison_group"]]:
            judgments = {}
            for run in range(spec["runs"]):
                path = paths[key, model, run]
                ev = spec["evaluations"].format(model=model, prompt=spec["prompt"], run=run)
                saved = json.loads((root / ev).read_bytes())["aggregate"]
                raw = evaluate_predictions(
                    root / path, dataset_path=dataset, groundtruth_from_preds=dataset is None,
                    ignore_ids=data[name].keys() - eligible,
                )["aggregate"]
                judgments[run] = compare_outcomes(raw, saved, eligible, path)
                require(judgments[run], f"{path}: no scorable predictions")
                if key == "E1":
                    targeted.update(raw["correct_ids"])
                runs.append(dict(
                    condition=key, model=model, run=run, eligible=len(eligible),
                    correct=raw["correct_count"], incorrect=raw["incorrect_count"],
                    errors=raw["error_count"], scored=raw["total_samples"],
                    accuracy=raw["accuracy"], labels="embedded" if dataset is None else name,
                    predictions=path, evaluation=ev,
                ))
            stats = compute_pass_at_k(judgments)
            models.append(dict(condition=key, model=model, k=stats["k"],
                               **{metric: stats[metric] for metric in METRICS}))
    require(len(runs) == 165 and len(models) == 33, "Unexpected Table 2 panel size")
    return runs, models, targeted


def compare_methods(root, manifest, models):
    results = {}
    for key, folder in METHODS.items():
        base = "broad/analysis" if key == "Broad" else f"hard_inference/analysis/{folder}"
        source = f"{base}/layer1/model_performance_summary_T1_leaderboard.csv"
        group = manifest["model_groups"][manifest["conditions"][key]["comparison_group"]]
        panel = [row for row in models if row["condition"] == key]
        saved = load_leaderboard(root / source)
        lookup = {row["model"]: row for row in saved}
        for row in panel:
            model = row["model"]
            require(row["k"] == int(lookup[model]["k"]) == 5, f"{key}/{model}: run count")
            for metric in METRICS:
                require(f"{row[metric]:.4f}" == lookup[model][metric],
                        f"{key}/{model}: {metric} disagrees with {source}")
        # The paper takes equally weighted means of four-decimal model summaries.
        # Keep full-precision results separately so rounding is visible.
        stats = flagship_stats(saved, set(group))
        require(stats["n"] == len(group) == len(panel), f"{key}: model count")
        accuracies = [r["avg_accuracy"] for r in panel]
        direct = [mean(accuracies), min(accuracies), max(accuracies),
                  mean(r["pass_at_k"] for r in panel), mean(r["pass_pow_k"] for r in panel)]
        for field, stat, value in zip(
            ("accuracy", "min", "max", "pass_at_5", "pass_all_5"),
            ("acc_avg", "acc_min", "acc_max", "pak_avg", "ppk_avg"), direct, strict=True
        ):
            results["2", folder, field] = (100 * stats[stat], source, 100 * value)
    return results


def compare_tables(root, manifest, models):
    methods = compare_methods(root, manifest, models)
    base = "hard_inference/analysis"
    buckets = {}
    for key in ("E1", "E2", "E3"):
        path = f"{base}/{METHODS[key]}/layer2/hardness_by_bucket.csv"
        buckets[key] = (path, aggregate_method(root / path))
    clarification = {}
    for key in ("E6", "E7"):
        path = manifest["conditions"][key]["analysis"].replace("_analysis.json", "_summary.csv")
        clarification[key] = (path, load_csv(root / path))

    with REFERENCE.open(encoding="utf-8") as handle:
        reference = list(csv.DictReader(handle))
    require(Counter(r["table"] for r in reference) == {"2": 25, "4": 32, "5": 80},
            "Incomplete paper reference")
    checks = []
    seen = set()
    for cell in reference:
        table, row, metric = cell["table"], cell["row"], cell["metric"]
        identity = (table, row, metric)
        require(identity not in seen, f"Duplicate reference {identity}")
        seen.add(identity)
        direct = None
        if table == "2":
            value, source, direct = methods[identity]
            evidence = "rescored_predictions_and_model_summaries"
        elif table == "4":
            pair = tuple(row.split("/"))
            if metric == "n":
                counts = {b[pair]["n"] for _, b in buckets.values()}
                require(len(counts) == 1, f"{row}: bucket sizes disagree")
                value = counts.pop()
                source = "|".join(path for path, _ in buckets.values())
            else:
                source, groups = buckets[metric]
                value = groups[pair]["flg"]
            evidence = "archived_bucket_summaries"
        else:
            condition, model = row.split("/")
            source, summary = clarification[condition]
            value = float(summary[model][metric])
            evidence = "archived_clarification_summary"
        display = str(value) if metric == "n" else f"{value:.1f}"
        require(float(display) == float(cell["published"]),
                f"Table {table} {row}/{metric}: got {display}, expected {cell['published']}")
        if table == "2" and row in ("broad", "e1_standard") and metric == "accuracy":
            require(f"{direct:.1f}" == display, f"{row}: raw mean disagrees with paper")
        checks.append(dict(**cell, reproduced=display, raw_percent=direct, evidence=evidence,
                           source=source))
    return checks


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def replay(root, output, broad=None):
    require(not output.exists(), f"Output directory already exists: {output}")
    require(not output.resolve().is_relative_to(root.resolve()), "Keep output outside the archive")
    manifest = json.loads(MANIFEST.read_bytes())
    for relative, digest in json.loads(REFERENCE.with_name("paper_sources.json").read_bytes()).items():
        check_file(root / relative, digest)
    data, selections = load_inputs(manifest, broad)
    coverage = check_archive(root, manifest, data, selections, broad)
    runs, models, targeted = rescore(root, manifest, selections, data, coverage, broad)
    checks = compare_tables(root, manifest, models)
    diagnostics = {
        "archive": manifest["archive"]["doi"],
        "broad_labels": "embedded" if broad is None else "patched_v2",
        "table_3_rescored": targeted_checks(root, data["Targeted"], selections["Targeted"], targeted),
        "tables_9_10_population_changes": population_changes(root, data, selections),
        "nine_models_archived_outcomes": shuffled_checks(root, manifest, data, selections),
        "run_exceptions": [
            {k: r[k] for k in ("condition", "model", "run", "path", "source",
                               "eligible", "present", "scored", "errors", "exception")}
            for r in coverage if r["exception"] or r["condition"] == "Temp0"
            or r["missing_predictions"] or r["missing_outcomes"]
        ],
    }
    output.mkdir()
    write_csv(output / "runs.csv", runs)
    write_csv(output / "models.csv", models)
    write_csv(output / "tables.csv", checks)
    with (output / "diagnostics.json").open("x", encoding="utf-8") as handle:
        json.dump(diagnostics, handle, indent=2)
        handle.write("\n")
    print(f"{len(runs)} runs matched by ID. {len(checks)} table entries matched.")
    for row in checks:
        if row["table"] == "2" and row["metric"] == "accuracy":
            print(f"{row['row']}: {row['reproduced']}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path, help="Complete Zenodo results tree")
    parser.add_argument("--output", required=True, type=Path, help="New directory outside results")
    parser.add_argument("--broad", type=Path, help="Optional historical patched_v2 JSONL")
    args = parser.parse_args()
    try:
        replay(args.results, args.output, args.broad)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Replay failed. {exc}\n")


if __name__ == "__main__":
    main()

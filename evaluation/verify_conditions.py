"""Check Food Orders inputs and optional Zenodo run coverage without querying models."""

import argparse
import csv
import json
import math
from hashlib import sha256
from pathlib import Path

from .analyze_clarification import evaluate_run
from .evaluate_predictions import evaluate_predictions, load_ignore_ids
from .verify_e1 import check_file

MANIFEST = Path(__file__).with_name("conditions.json")


def require(test, message):
    if not test:
        raise ValueError(message)


def indexed(records, key, source):
    rows = {}
    for row in records:
        sid = row[key]
        require(sid and sid not in rows, f"{source}: empty or duplicate ID {sid}")
        rows[sid] = row
    return rows


def check_selection(rows, selected, expected, digest, name):
    ordered = [sid for sid in rows if sid in selected]
    require(len(ordered) == len(selected) == expected, f"{name}: unexpected selection size")
    raw = "".join(sid + "\n" for sid in ordered).encode()
    require(sha256(raw).hexdigest() == digest, f"{name}: wrong IDs or source order")
    return ordered


def load_inputs(manifest, broad=None):
    excluded = {}
    for name, spec in manifest["exclusion_lists"].items():
        path = Path(spec["path"])
        check_file(path, spec["sha256"])
        excluded[name] = load_ignore_ids(path)
        require(len(excluded[name]) == spec["rows"], f"{name}: invalid exclusion list")

    data, selections = {}, {}
    for name, spec in manifest["datasets"].items():
        path = broad if spec.get("external") else Path(spec["path"])
        if path is None:
            continue
        check_file(path, spec["sha256"])
        with path.open(encoding="utf-8") as handle:
            rows = indexed(map(json.loads, handle), "sample_id", name)
        require(len(rows) == spec["rows"], f"{name}: wrong row count")
        rule = spec["exclude"]
        if rule == "e6_metadata.blacklisted":
            skip = {i for i, row in rows.items() if row["e6_metadata"]["blacklisted"]}
        elif rule == "retain_all":
            skip = set()
        else:
            skip = excluded[rule]
        require(skip <= rows.keys(), f"{name}: unknown exclusion IDs")
        data[name] = rows
        selections[name] = check_selection(
            rows, rows.keys() - skip, spec["eligible"], spec["eligible_ids_sha256"], name
        )

    target = set(selections["Targeted"])
    require(data["Clarification"].keys() & target == set(selections["Clarification"]),
            "E6 flags disagree with targeted exclusions")
    require(data["Targeted"].keys() - target == set(selections["Underspecified"]),
            "E7 must retain the targeted exclusions")
    # Both versions have the same ordered IDs. Never substitute v3 labels for v2.
    if broad is None:
        data["Broad"] = dict.fromkeys(data["BroadV3"])
        spec = manifest["datasets"]["Broad"]
        selections["Broad"] = check_selection(
            data["Broad"], set(selections["BroadV3"]), spec["eligible"],
            spec["eligible_ids_sha256"], "Broad ID reference"
        )
    require(list(data["Broad"]) == list(data["BroadV3"]), "Broad source IDs differ")
    return data, selections


def check_examples(predictions, rows, ids, path):
    for sid in ids:
        pred, original = predictions[sid], rows[sid]
        if original is None:  # Historical broad file was not supplied.
            continue
        pair = [original["original_order_utterance"]]
        if original["amendment_utterance"]:
            pair.append(original["amendment_utterance"])
        text = pred["utterances"]
        # Writers sometimes emitted a missing second turn as null, empty or NaN.
        if len(text) == 2 and (text[1] in (None, "") or
                               isinstance(text[1], float) and math.isnan(text[1])):
            text = text[:1]
        require(text == pair and pred["groundtruth"] == original["groundtruth"],
                f"{path}: historical input or label mismatch for {sid}")


def archived_outcomes(aggregate, rows, present, scope, path):
    correct, wrong, errors = (aggregate[k + "_ids"] for k in ("correct", "incorrect", "error"))
    all_ids = correct + wrong + errors
    require(len(set(all_ids)) == len(all_ids) and set(all_ids) <= rows.keys(),
            f"{path}: repeated or unknown outcome ID")
    scored = set(correct + wrong)
    require(scored <= present, f"{path}: scored IDs without predictions")
    # Default broad evaluation JSONs predate the final filter. Temp0 keeps its own IDs.
    if scope is None:
        scope = set(all_ids)
    return scope, scored & scope, set(errors) & scope


def check_archive(root, manifest, data, selections, broad):
    groups = manifest["model_groups"]
    report = []
    shuffled_present = None
    if broad is not None:
        with (root / "broad/analysis/layer2/hardness_profile.csv").open(encoding="utf-8") as f:
            profile = indexed(csv.DictReader(f), "example_id", "broad profile")
        require(profile.keys() == set(selections["Broad"]), "Broad profile membership changed")
        for sid, row in profile.items():
            dims = {k[4:]: v for k, v in row.items() if k.startswith("dim_")}
            require(len(dims) == 7 and all(data["Broad"][sid]["dimensions"][k] == v
                                           for k, v in dims.items()), f"Broad dimensions: {sid}")

    for key, spec in manifest["conditions"].items():
        name = spec["dataset"]
        rows, eligible = data[name], set(selections[name])
        files = {}

        def read(relative):
            raw = (root / relative).read_bytes()
            files[relative] = sha256(raw).hexdigest()
            return raw

        if "analysis" in spec:
            read(spec["analysis"])
        models = groups[spec["models"]]
        require(set(groups[spec["comparison_group"]]) <= set(models), f"{key}: invalid model group")
        for model in models:
            for run in range(spec["runs"]):
                suffix = "" if run == 0 and spec["zero_unsuffixed"] else f"__run_{run}"
                fields = dict(model=model, prompt=spec["prompt"], run=run, suffix=suffix)
                path = spec["predictions"].format(**fields)
                predictions = indexed(map(json.loads, read(path).splitlines()), "id", path)
                present = predictions.keys()
                require(present <= rows.keys(), f"{path}: unknown prediction ID")
                scope = eligible
                if spec.get("selection") == "archive_intersection":
                    if shuffled_present is None:
                        shuffled_present = set(present)
                        ds = manifest["datasets"][name]
                        require(len(present) == ds["archived_present"], "E4 coverage changed")
                        selections["E4_archived"] = check_selection(
                            rows, eligible & present, ds["archived_eligible"],
                            ds["archived_ids_sha256"], "E4 archived"
                        )
                    require(shuffled_present == present, f"{path}: inconsistent E4 membership")
                    scope = set(selections["E4_archived"])
                if name != "Broad":
                    require(scope <= present, f"{path}: missing eligible predictions")
                exception = spec.get("exceptions", {}).get(model, {}).get(str(run))
                source = "evaluation_json"
                if exception == "missing_evaluation":
                    require(not (root / spec["evaluations"].format(**fields)).exists(),
                            f"{path}: unexpected evaluation")
                    scored = errors = None
                    source = "unavailable"
                elif spec["evaluations"]:
                    ev = spec["evaluations"].format(**fields)
                    agg = json.loads(read(ev))["aggregate"]
                    scope, scored, errors = archived_outcomes(
                        agg, rows, present, None if spec.get("selection") == "archived_outcomes"
                        else scope, ev
                    )
                    if name != "Broad" and not exception:
                        require(scored | errors == scope, f"{ev}: unexpected outcome IDs")
                else:
                    outcomes = evaluate_run(list(predictions.values()), rows, scope)
                    errors = {i for i, result in outcomes.items() if result["error"]}
                    scored = {i for i, result in outcomes.items() if result["correct"] is not None}
                    require(scored | errors == scope, f"{path}: incomplete clarification outcomes")
                    source = "clarification_predictions"

                check_examples(predictions, rows, scope & present, path)
                if key == "Broad" and model == "gpt-5" and run == 0:
                    replay = evaluate_predictions(
                        root / path, dataset_path=broad, groundtruth_from_preds=broad is None,
                        ignore_ids=rows.keys() - eligible
                    )["aggregate"]
                    require((replay["correct_count"], replay["total_samples"]) == (698, 711),
                            "Broad GPT-5 run 0 expected 698/711")
                    print("Broad GPT-5 run 0 verified: 698/711")

                selection = name
                if key == "E4":
                    selection = "E4_archived"
                elif key == "Temp0":
                    selection = f"{key}/{model}/{run}"
                    selections[selection] = [i for i in rows if i in scope]
                if model in spec.get("unsupported", []):
                    exception = "unsupported"
                elif model in spec.get("unreliable", []):
                    exception = "unreliable"
                report.append(dict(
                    condition=key, model=model, run=run, path=path, source=source,
                    selection=selection, prediction_sha256=files[path],
                    eligible=len(scope), prediction_rows=len(present), present=len(scope & present),
                    scored=None if scored is None else len(scored),
                    errors=None if errors is None else len(errors),
                    missing_predictions=sorted(scope - present),
                    missing_outcomes=None if scored is None else sorted(scope - scored - errors),
                    error_ids=None if errors is None else sorted(errors), exception=exception,
                ))
        inventory = "".join(f"{digest}  {p}\n" for p, digest in sorted(files.items()))
        require(sha256(inventory.encode()).hexdigest() == spec["files_sha256"],
                f"{key}: archive file checksum mismatch")
        print(f"{key}: {len(models) * spec['runs']} prediction files verified")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--broad", type=Path, help="Historical patched_v2 JSONL, if available")
    parser.add_argument("--results", type=Path, help="Complete extracted Zenodo results directory")
    parser.add_argument("--report", type=Path, help="New JSON file for ordered IDs and run coverage")
    args = parser.parse_args()
    try:
        manifest = json.loads(MANIFEST.read_bytes())
        data, selections = load_inputs(manifest, args.broad)
        for name in manifest["datasets"]:
            if name == "Broad" and args.broad is None:
                print("Broad: ID reference only. Historical patched_v2 file not supplied.")
            else:
                print(f"{name}: {len(selections[name])}/{len(data[name])} eligible")
        runs = []
        if args.results:
            runs = check_archive(args.results, manifest, data, selections, args.broad)
        else:
            print("Dataset checks only. Supply --results to verify archived runs.")
        if args.report:
            with args.report.open("x", encoding="utf-8") as handle:
                json.dump(dict(historical_broad_checked=args.broad is not None,
                               selections=selections, runs=runs), handle, indent=2)
                handle.write("\n")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Verification failed. {exc}\n")


if __name__ == "__main__":
    main()

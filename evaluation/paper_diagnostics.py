"""Explain the secondary comparisons without changing the benchmark selections."""

import csv
import json
from collections import Counter
from statistics import mean

from paper_scripts.build_combined_inference import extract_vanilla_from_buckets, load_inferences
from paper_scripts.build_n4_composition_table import implicit_dims
from paper_scripts.generate_component_distribution_table import COMPONENTS

from .verify_conditions import indexed, require


def targeted_checks(root, rows, ids, hits):
    """Recompute the pooled directional row and tiny explicit control from 35 judgments per ID."""
    directions = {"implicit__up", "implicit__down"}
    changes, additions = [
        {i for i in ids if rows[i]["dimensions"][field] in directions}
        for field in ("target_field_value", "new_item_size")
    ]
    require(changes.isdisjoint(additions), "Directional groups overlap")
    explicit = {
        i for i in ids if rows[i]["metadata"]["amendment_type"] != "vanilla"
        and not implicit_dims({"dim_" + k: v for k, v in rows[i]["dimensions"].items()})
    }
    result = {}
    for name, group, expected in [
        ("modify_size", changes, (100, 3453)), ("add_item", additions, (100, 3439)),
        ("pooled", changes | additions, (200, 6892)), ("all_explicit", explicit, (4, 136)),
    ]:
        n, correct = len(group), sum(hits[i] for i in group)
        require((n, correct) == expected, f"Table 3 {name}: unexpected counts {n}, {correct}")
        result[name] = dict(n=n, correct=correct, attempts=35 * n, percent=100 * correct / (35 * n))

    base = root / "hard_inference/analysis/e1_standard/layer2"
    combined = load_inferences(base / "hardness_by_inference.csv")["None (all explicit)"]
    vanilla = extract_vanilla_from_buckets(base / "hardness_by_bucket.csv")
    n, m = int(combined["n_examples"]), int(vanilla["n_examples"])
    require(n - m == len(explicit), "Unexpected explicit control size")
    rounded = (n * float(combined["avg_accuracy_flagship"].rstrip("%"))
               - m * float(vanilla["avg_accuracy_flagship"].rstrip("%"))) / (n - m)
    require(f"{rounded:.1f}" == "97.2", "Explicit control rounding changed")
    result["all_explicit"]["from_rounded_summaries_pct"] = rounded
    return result


def population_changes(root, data, selections):
    """Compare Tables 9–10 populations in the same categories as the paper scripts."""
    with (root / "broad/analysis/layer2/hardness_profile.csv").open(encoding="utf-8") as f:
        profile = indexed(csv.DictReader(f), "example_id", "broad profile")
    require(profile.keys() == set(selections["Broad"]), "Unexpected broad profile IDs")
    changes = []
    for name, descriptive, historical in [
        ("Broad", "BroadV3", "Broad"), ("Shuffled", "Shuffled", "E4_archived")
    ]:
        before, after = selections[descriptive], selections[historical]
        if name == "Shuffled":
            def substitutions(ids):
                return sum(data[name][i]["metadata"]["amendment_type"] == "substitute" for i in ids)

            for label, a, b in [("substitute", substitutions(before), substitutions(after)),
                                ("total", len(before), len(after))]:
                changes.append(dict(table=9, dataset=name, row=label, descriptive=a, historical=b))
        for field, _, categories in COMPONENTS:
            a = Counter(data[descriptive][i]["dimensions"][field] for i in before)
            b = Counter(profile[i]["dim_" + field] if name == "Broad"
                        else data[name][i]["dimensions"][field] for i in after)
            for label, codes in categories:
                counts = [sum(values[code] for code in codes) for values in (a, b)]
                if counts[0] != counts[1]:
                    changes.append(dict(table=10, dataset=name, row=f"{field}/{label}",
                                        descriptive=counts[0], historical=counts[1]))
    require(Counter(r["dataset"] for r in changes) == {"Broad": 3, "Shuffled": 15},
            "Unexpected descriptive population differences")
    return changes


def shuffled_checks(root, manifest, data, selections):
    """Re-aggregate the same nine models. The reduced selection is a sensitivity check only."""
    models = manifest["model_groups"]["diagnostic"]
    shuffled = set(selections["E4_archived"])
    deictic_additions = {
        i for i in shuffled if data["Shuffled"][i]["dimensions"]["target_item"] == "implicit__that"
        and data["Shuffled"][i]["metadata"]["amendment_type"].startswith("add")
    }
    require(len(models) == 9 and len(deictic_additions) == 8, "Unexpected E4 sensitivity group")
    result = {}
    for key, label, ids, expected in [
        ("E1", "targeted", set(selections["Targeted"]), "93.2"),
        ("E4", "shuffled", shuffled, "92.3"),
        ("E4", "sensitivity_only", shuffled - deictic_additions, "94.5"),
    ]:
        spec = manifest["conditions"][key]
        averages = []
        for model in models:
            runs = []
            for run in range(spec["runs"]):
                path = spec["evaluations"].format(model=model, prompt=spec["prompt"], run=run)
                agg = json.loads((root / path).read_bytes())["aggregate"]
                correct = len(ids.intersection(agg["correct_ids"]))
                scored = correct + len(ids.intersection(agg["incorrect_ids"]))
                require(scored > 0, f"{path}: empty selection")
                runs.append(correct / scored)
            averages.append(mean(runs))
        percent = 100 * mean(averages)
        require(f"{percent:.1f}" == expected, f"Unexpected nine-model result for {label}")
        result[label] = dict(n=len(ids), percent=percent)
    return result

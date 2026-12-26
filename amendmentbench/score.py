"""Score final orders using the original evaluator, selection and inference labels."""
import csv
from collections import defaultdict
from statistics import mean

from evaluation.analyze_clarification import compute_metrics
from evaluation.compare_runs import compute_pass_at_k
from evaluation.compute_hardness_profile import CORE_DIMS, INFERENCE_LABELS
from evaluation.eval_orders import eval_order, validate_groundtruth_format
from evaluation.evaluate_predictions import get_prediction_order
from evaluation.verify_conditions import require
from paper_scripts.build_op_inference_tables import INFERENCE_MAP

from .protocol import read_run, write_json, write_rows

NAMES = {
    "deictic ref.": "Deictic reference",
    "indirect ref.": "Indirect reference",
    "zero anaphora": "Zero anaphora",
    "directional": "Directional size inference",
    "inheritance": "Size inheritance",
    "implicit field": "Implicit field identification",
}


def labels(row):
    op = row["metadata"]["amendment_type"]
    yield "operation", op, "", ""
    family = op.split("_")[0]
    yield "amendment_type", family, "", ""
    for dim in CORE_DIMS:
        label = INFERENCE_LABELS.get(dim, {}).get(row["dimensions"].get(dim))
        if label:
            yield "implicit_component", "", dim, ""
        if label in INFERENCE_MAP:
            name = NAMES[INFERENCE_MAP[label]]
            yield "inference", "", "", name
            yield "component_inference", "", dim, name
            yield "combination", op, dim, name


def summarize(runs, ids):
    counts = [sum(sid in run for sid in ids) for run in runs]
    hits = [sum(bool(run.get(sid)) for sid in ids) for run in runs]
    valid = [h / n for h, n in zip(hits, counts) if n]
    return dict(
        examples=len(ids),
        correct=sum(hits),
        scored=sum(counts),
        errors=len(ids) * len(runs) - sum(counts),
        runs_scored=len(valid),
        accuracy=mean(valid) if len(valid) == len(runs) else None,
    )


def score(selection, paths):
    require(paths and len({p.resolve() for p in paths}) == len(paths), "Supply distinct run files")
    groups = defaultdict(set)
    for sid, row in selection.rows.items():
        for key in labels(row):
            groups[key].add(sid)
    runs, details, failures = [], [], []
    for index, path in enumerate(paths):
        predictions, skipped, digest = read_run(path, selection)
        run, malformed = {}, 0
        for sid, row in selection.rows.items():
            pred = predictions[sid]["prediction"]
            if isinstance(pred, dict) and "error" in pred:
                status = "error"
            else:
                order = get_prediction_order(pred)
                valid = (
                    isinstance(pred, dict)
                    and ("order" in pred or "items" in pred)
                    and validate_groundtruth_format(order)[0]
                )
                try:
                    run[sid] = eval_order(row["groundtruth"], order)
                except (TypeError, AttributeError):
                    run[sid] = False
                    valid = False
                malformed += int(not valid)
                status = "correct" if run[sid] else ("incorrect" if valid else "invalid_order")
            if status != "correct":
                failures.append(
                    dict(
                        run=index,
                        id=selection.alias[sid],
                        source_id=sid,
                        status=status,
                        prediction=pred,
                        reference=row["groundtruth"],
                    )
                )
        require(run, f"{path}: no scored predictions")
        stats = summarize([run], selection.rows)
        stats.update(
            run=index,
            prediction_sha256=digest,
            excluded_rows_skipped=skipped,
            invalid_orders=malformed,
            incorrect=len(run) - sum(run.values()),
        )
        if selection.condition == "clarification":
            judged = {
                sid: dict(
                    correct=run.get(sid),
                    error=sid not in run,
                    asked=r["asked_clarification"],
                    slots_asked=set((r["clarification_call"] or {}).get("missing_slots", [])),
                )
                for sid, r in predictions.items()
            }
            metrics = compute_metrics(judged, selection.rows)
            require(
                metrics["correct_count"] == sum(run.values()) and metrics["n"] == len(run),
                "Clarification and strict scoring disagree",
            )
            stats["asked"] = metrics["asked_count"]
            for key in ("clarification_rate", "slot_precision", "slot_recall_when_asked"):
                stats[key] = None if metrics[key] is None else metrics[key] / 100
        details.append(stats)
        runs.append(run)
    scores = compute_pass_at_k(dict(enumerate(runs)))
    overall = summarize(runs, selection.rows)
    overall.update(
        k=len(runs),
        incorrect=overall["scored"] - overall["correct"],
        valid_attempt_fraction=overall["scored"] / (len(runs) * len(selection.rows)),
    )
    if len(runs) > 1:
        overall.update(
            pass_at_k=scores["pass_at_k"],
            pass_pow_k=scores["pass_pow_k"],
            pass_denominator=scores["total_samples"],
            fully_scored_ids=len(set.intersection(*(set(r) for r in runs))),
        )
    if selection.condition == "clarification":
        for key in ("clarification_rate", "slot_precision", "slot_recall_when_asked"):
            values = [r[key] for r in details if r[key] is not None]
            overall[key] = mean(values) if values else None
    diagnostics = [
        dict(group=kind, operation=op, component=dim, inference=inf, **summarize(runs, ids))
        for (kind, op, dim, inf), ids in sorted(groups.items())
    ]
    return (
        dict(version=1, **selection.meta, overall=overall, runs=details, diagnostics=diagnostics),
        failures,
    )


def percent(value):
    return "N/A" if value is None else f"{value:.2%}"


def headline(report):
    a = report["overall"]
    lines = [
        f"{report['dataset']} / {report['condition']} · {report['eligible']} eligible · "
        f"{report['excluded']} excluded · {a['k']} run(s)",
        f"Mean accuracy {percent(a['accuracy'])} · {a['correct']} correct · "
        f"{a['incorrect']} incorrect · {a['errors']} errors · {percent(a['valid_attempt_fraction'])} scored",
    ]
    if a["k"] > 1:
        lines.append(
            f"Pass@{a['k']} {percent(a['pass_at_k'])} · Pass^{a['k']} {percent(a['pass_pow_k'])} "
            f"on {a['pass_denominator']} IDs · {a['fully_scored_ids']} with all attempts"
        )
    if "clarification_rate" in a:
        lines.append(
            f"Asked {percent(a['clarification_rate'])} · Precision {percent(a['slot_precision'])} · "
            f"Recall when asked {percent(a['slot_recall_when_asked'])}"
        )
    invalid = sum(r["invalid_orders"] for r in report["runs"])
    if invalid:
        lines.append(f"{invalid} malformed final orders counted as incorrect.")
    if report["dataset"] == "underspecified":
        lines.append(
            "Ambiguous inputs can admit multiple answers. Accuracy measures reference agreement."
        )
    return "\n".join(lines)


def save(folder, report, failures):
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "summary.json", report)
    write_rows(folder / "errors.jsonl", failures)
    rows = report["diagnostics"]
    with (folder / "diagnostics.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# AmendmentBench: Food Orders",
        "",
        headline(report).replace("\n", "\n\n"),
        "",
        "Accuracy averages run accuracies. Counts sum attempts across runs. Errors are excluded. "
        "Groups can overlap. A group with no scored attempts in any one run has no mean.",
        "",
        "[Full results](summary.json) · [Diagnostics](diagnostics.csv) · [Incorrect orders and errors](errors.jsonl)",
    ]
    for kind in (
        "amendment_type",
        "implicit_component",
        "inference",
        "combination",
        "component_inference",
        "operation",
    ):
        if not any(r["group"] == kind for r in rows):
            continue
        lines += [
            "",
            "## " + kind.replace("_", " ").capitalize(),
            "",
            "| Group | Examples | Correct / scored | Errors | Accuracy |",
            "|---|---:|---:|---:|---:|",
        ]
        for r in rows:
            if r["group"] == kind:
                name = " · ".join(
                    r[k].replace("_", " ").replace("vanilla", "unchanged order")
                    for k in ("operation", "component", "inference")
                    if r[k]
                )
                lines.append(
                    f"| {name} | {r['examples']} | {r['correct']} / {r['scored']} | "
                    f"{r['errors']} | {percent(r['accuracy'])} |"
                )
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

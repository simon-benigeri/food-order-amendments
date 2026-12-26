"""Frozen selections, input-only exports and the external prediction contract."""
import json
from hashlib import sha256
from pathlib import Path

from evaluation.evaluate_predictions import load_ignore_ids
from evaluation.verify_conditions import MANIFEST, check_selection, indexed, require
from evaluation.verify_e1 import check_file
from .reference import DEFAULTS, METHODS, request, write_resources
from query.clarification_resolver import VALID_SLOTS, resolve_clarification

DATASETS = ("targeted", "broad", "clarification", "underspecified")
CONDITIONS = ("standard", "structured", "clarification")
ROOT = MANIFEST.parents[1]
BROAD_SELECTED = "01074fc721b7c45421b31ca7c45a57ffad500da5eaf27a4379e5e23c90f51afa"


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def write_rows(path, records):
    with path.open("x", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


class Selection:
    def __init__(self, dataset="targeted", condition="standard", broad=None):
        require(dataset in DATASETS and condition in CONDITIONS, "Unknown dataset or condition")
        require(
            condition != "clarification" or dataset in ("clarification", "underspecified"),
            "Use --condition clarification with --dataset clarification or underspecified",
        )
        require(not broad or dataset == "broad", "--broad-file requires --dataset broad")
        cfg = json.loads(MANIFEST.read_bytes())
        spec = cfg["datasets"][dataset.capitalize()]
        skip = set()
        rule = spec["exclude"]
        if rule in cfg["exclusion_lists"]:
            exclusion = cfg["exclusion_lists"][rule]
            path = ROOT / exclusion["path"]
            check_file(path, exclusion["sha256"])
            skip = load_ignore_ids(path)
            require(len(skip) == exclusion["rows"], "Unexpected exclusion count")
        selected_file = False
        if dataset == "broad":
            require(
                broad,
                "Supply --broad-file with the verified historical v2 or filtered broad JSONL. "
                "The repository v3 file has different references.",
            )
            path = Path(broad)
            selected_file = sha256(path.read_bytes()).hexdigest() == BROAD_SELECTED
        else:
            path = ROOT / spec["path"]
        digest = BROAD_SELECTED if selected_file else spec["sha256"]
        check_file(path, digest)
        with path.open(encoding="utf-8") as stream:
            rows = indexed(map(json.loads, stream), "sample_id", dataset)
        require(
            len(rows) == (spec["eligible"] if selected_file else spec["rows"]), "Wrong dataset size"
        )
        if rule == "e6_metadata.blacklisted":
            skip = {sid for sid, row in rows.items() if row["e6_metadata"]["blacklisted"]}
        if not selected_file:
            require(skip <= rows.keys(), "Unknown excluded IDs")
        ids = check_selection(
            rows, rows.keys() - skip, spec["eligible"], spec["eligible_ids_sha256"], dataset
        )
        self.rows = {sid: rows[sid] for sid in ids}
        self.excluded = skip
        self.dataset, self.condition = dataset, condition
        self.meta = dict(
            dataset=dataset,
            condition=condition,
            reference_sha256=digest,
            eligible_ids_sha256=spec["eligible_ids_sha256"],
            selection_rule=rule,
            eligible=len(ids),
            excluded=len(skip),
        )
        # Source IDs encode operation names. These aliases are for joining only.
        self.alias = {sid: sha256(f"{dataset}/{sid}".encode()).hexdigest()[:20] for sid in ids}
        self.source = {v: k for k, v in self.alias.items()}
        require(len(self.source) == len(ids), "Duplicate export ID")

    def inputs(self):
        for sid, row in self.rows.items():
            record = dict(
                id=self.alias[sid],
                original_order_utterance=row["original_order_utterance"],
                amendment_utterance=row["amendment_utterance"],
            )
            if self.condition == "structured" and row["amendment_utterance"]:
                record["original_order"] = row["original_order"]
            yield record

    def export(self, folder, method=None):
        method = method or DEFAULTS[self.condition]
        require(
            method in METHODS and METHODS[method][1] == self.condition,
            "Prompt and condition disagree",
        )
        folder.mkdir(parents=True, exist_ok=False)
        write_rows(folder / "inputs.jsonl", self.inputs())
        write_resources(folder / "prompts")
        write_rows(folder / "messages.jsonl", (request(row, method) for row in self.inputs()))
        write_json(
            folder / "selection.json", dict(self.meta, prompt=METHODS[method][0], method=method)
        )

    def answer(self, example_id, slots):
        """Call from the system harness once per request, never from the model."""
        require(self.condition == "clarification", "Questions require the clarification condition")
        check_slots(slots)
        sid = self.source.get(example_id, example_id)
        require(sid in self.rows, "Unknown or excluded ID")
        return resolve_clarification(slots, self.rows[sid])


def check_slots(slots):
    require(
        isinstance(slots, list)
        and slots
        and all(s in VALID_SLOTS for s in slots)
        and len(slots) == len(set(slots)),
        f"Expected unique missing_slots from {VALID_SLOTS}",
    )


def unique_object(pairs):
    out = dict(pairs)
    require(len(out) == len(pairs), "Duplicate JSON key")
    return out


def reject_constant(value):
    raise ValueError(f"Invalid JSON number {value}")


def read_run(path, selection):
    rows, skipped = {}, set()
    digest = sha256()
    with path.open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            digest.update(raw)
            try:
                row = json.loads(
                    raw.decode("utf-8"),
                    object_pairs_hook=unique_object,
                    parse_constant=reject_constant,
                )
                require(
                    isinstance(row, dict) and isinstance(row.get("id"), str), "Expected a string id"
                )
                sid = selection.source.get(row["id"], row["id"])
                require(sid not in rows and sid not in skipped, f"Duplicate ID {sid}")
                if sid in selection.excluded:
                    skipped.add(sid)
                    continue
                require(sid in selection.rows, f"Unknown ID {sid}")
                require("prediction" in row, f"Missing prediction for {sid}")
                pred = row["prediction"]
                error = isinstance(pred, dict) and "error" in pred
                if error:
                    require(
                        isinstance(pred["error"], str)
                        and pred["error"].strip()
                        and "order" not in pred
                        and "items" not in pred,
                        "Expected a separate error message",
                    )
                asked = row.get("asked_clarification", False)
                call = row.get("clarification_call")
                if selection.condition == "clarification" and not error:
                    require("asked_clarification" in row, "Missing asked_clarification boolean")
                require(isinstance(asked, bool), "Expected a boolean asked_clarification")
                if asked:
                    require(
                        selection.condition == "clarification", "Undeclared clarification request"
                    )
                    require(isinstance(call, dict), "Missing clarification_call")
                    check_slots(call.get("missing_slots"))
                else:
                    require(call is None, "Unexpected clarification_call")
                # Never use submitted references, labels, prompts or metadata.
                rows[sid] = dict(
                    id=sid, prediction=pred, asked_clarification=asked, clarification_call=call
                )
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    missing = selection.rows.keys() - rows.keys()
    require(
        not missing,
        f"{path}: missing {len(missing)} of {len(selection.rows)} required predictions "
        f'(first IDs: {", ".join(sorted(selection.alias[x] for x in missing)[:3])})',
    )
    return rows, len(skipped), digest.hexdigest()

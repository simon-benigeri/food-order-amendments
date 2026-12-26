"""Reproduce GPT-5 run 0 on the targeted E1 set from Zenodo 25101657."""

import argparse
import hashlib
import json
from pathlib import Path

from .evaluate_predictions import evaluate_predictions, load_ignore_ids


DATASET = Path("datasets/hard_inference_dataset.jsonl")
PREDICTIONS = Path(
    "hard_inference/model_outputs/gpt-5/menu_simple/"
    "hard_inference_dataset_predictions__run_0.jsonl"
)


def check_file(path, expected):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Check the file version and line endings.")


def verify(results, ignore_csv):
    predictions = results / PREDICTIONS
    check_file(ignore_csv, "7c8344cbf567bf0010ff8931fc2b41776949ea2d88bfd296854dd3f503389300")
    check_file(DATASET, "24021d75844200f52829c21a24b8031310e08297d666aeeb62c51b248053a941")
    check_file(predictions, "4954864f5be9fa6da4dbcaf0e2b410429ce4d65743955f66e09ddf02657b3ace")

    ignored = load_ignore_ids(ignore_csv)
    with DATASET.open(encoding="utf-8") as handle:
        eligible = {json.loads(line)["sample_id"] for line in handle} - ignored
    report = evaluate_predictions(predictions, dataset_path=DATASET, ignore_ids=ignored)
    scores = report["aggregate"]
    scored = set(scores["correct_ids"]) | set(scores["incorrect_ids"])
    if scored != eligible or len(scored) != scores["total_samples"]:
        raise ValueError("Scored IDs differ from the E1 selection or contain duplicates.")

    expected = {"ignored_count": 50, "error_count": 0, "total_samples": 720, "correct_count": 667}
    for key, value in expected.items():
        if scores[key] != value:
            raise ValueError(f"{key} was {scores[key]}, expected {value}")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Extracted results directory")
    parser.add_argument("--ignore-csv", type=Path, required=True, help="Targeted recency-only CSV")
    args = parser.parse_args()
    try:
        scores = verify(args.results, args.ignore_csv)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"E1 verification failed. {exc}\n")
    print(
        f"E1 GPT-5 run 0: {scores['correct_count']}/{scores['total_samples']} correct "
        f"({scores['accuracy']:.2%}), {scores['ignored_count']} excluded, "
        f"{scores['error_count']} errors."
    )


if __name__ == "__main__":
    main()

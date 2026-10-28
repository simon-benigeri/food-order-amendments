#!/usr/bin/env python3
"""
4B: Compute hardness profile from the k5 summary CSV produced by export_error_details.py (4A).

Outputs:
  1. hardness_profile.csv   — per-example, with tier labels and pk_gap
  2. hardness_by_bucket.csv — per-(amendment_type, dim combo) bucket, sorted hardest-first
"""

import argparse
import csv
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Tier thresholds (applied to avg_accuracy as a float 0-1)
# ---------------------------------------------------------------------------
TIER_THRESHOLDS = [
    (0.70, "Hard"),        # < 70%
    (0.90, "Moderate"),    # 70–90%
    (0.95, "Borderline"),  # 90–95%
    (0.99, "Easy"),        # 95–99%
    (None, "Near-perfect"),  # ≥ 99%
]


def assign_tier(acc: Optional[float]) -> str:
    if acc is None:
        return ""
    for threshold, label in TIER_THRESHOLDS:
        if threshold is not None and acc < threshold:
            return label
    return "Near-perfect"


# ---------------------------------------------------------------------------
# Dimension → inference type mapping (Perspective D taxonomy)
# Canonical mapping lives in dimension_utils.py; we import and adapt for
# the dim_* column names used in the summary CSV.
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'data_generation'))
from amendment_system.dimension_utils import (
    CORE_DIMS, INFERENCE_LABELS, AMENDMENT_TYPE_INFERENCES,
    STRUCTURAL_INFERENCE_LABELS, get_inference_types,
)


def infer_types_for_row(row: Dict[str, str]) -> List[str]:
    """Derive the list of inference types from CSV row with dim_* columns."""
    dims = {}
    for dim in CORE_DIMS:
        dims[dim] = row.get(f"dim_{dim}", "")
    return get_inference_types(dims, row.get("amendment_type", ""))


# ---------------------------------------------------------------------------
# Grouping key for buckets
# ---------------------------------------------------------------------------
BUCKET_DIMS = [
    "dim_target_item",
    "dim_new_item_size",
    "dim_amendment_type",
    "dim_target_field_value",
]


def bucket_key(row: Dict[str, str]) -> Tuple[str, ...]:
    """Return the grouping key: (amendment_type, dim values that matter)."""
    at = row.get("amendment_type", "")
    dims = tuple(row.get(d, "N/A") for d in BUCKET_DIMS)
    return (at,) + dims


def bucket_key_label(key: Tuple[str, ...]) -> str:
    """Human-readable label for a bucket key."""
    at = key[0]
    parts = []
    for dim_col, val in zip(BUCKET_DIMS, key[1:]):
        if val in ("N/A", ""):
            continue
        short = dim_col.replace("dim_", "")
        if val == "explicit":
            parts.append(f"{short}=explicit")
        else:
            parts.append(f"{short}={val}")
    if parts:
        return f"{at} | {' + '.join(parts)}"
    return at


# ---------------------------------------------------------------------------
# Parse a percentage string like "13.04%" → 0.1304
# ---------------------------------------------------------------------------
def parse_pct(s: str) -> Optional[float]:
    s = s.strip()
    if not s or s == "N/A":
        return None
    if s.endswith("%"):
        return float(s[:-1]) / 100.0
    return float(s)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Compute hardness profile (step 4B)")
    parser.add_argument(
        "summary_csv",
        help="Path to the k5 summary CSV from export_error_details.py",
    )
    parser.add_argument(
        "-o", "--output-dir",
        default=None,
        help="Output directory (default: same as input)",
    )
    parser.add_argument(
        "--include-examples", action="store_true",
        help="Include per-example detail sections in report (default: off)",
    )
    parser.add_argument(
        "--include-borderline", action="store_true",
        help="Include Borderline tier in generation targets (default: off)",
    )
    parser.add_argument(
        "--include-easy", action="store_true",
        help="Include Easy/Near-perfect summary in report (default: off)",
    )
    parser.add_argument(
        "--example-limit", type=int, default=2,
        help="Max examples per bucket in detail sections (default: 2)",
    )
    parser.add_argument(
        "--template-dir",
        default=os.path.join(os.path.dirname(__file__), '..', 'templates'),
        help="Directory containing *_export.csv template files (for recency_heuristic lookup)",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.summary_csv):
        print(f"Error: {args.summary_csv} not found", file=sys.stderr)
        sys.exit(1)

    out_dir = args.output_dir or os.path.dirname(args.summary_csv)
    os.makedirs(out_dir, exist_ok=True)

    # ---- Load recency_heuristic lookup from template CSVs ----
    recency_lookup: Dict[Tuple[str, str], bool] = {}
    tpl_dir = args.template_dir
    if os.path.isdir(tpl_dir):
        for fname in os.listdir(tpl_dir):
            if not fname.endswith("_export.csv"):
                continue
            tpl_path = os.path.join(tpl_dir, fname)
            with open(tpl_path, newline="", encoding="utf-8") as tf:
                for trow in csv.DictReader(tf):
                    idx = trow.get("index", "").strip()
                    atype = trow.get("amendment_type", "").strip()
                    rec = trow.get("recency_heuristic", "0").strip()
                    if idx and atype:
                        recency_lookup[(atype, idx)] = rec in ("1", "True", "true")
        print(f"Loaded recency_heuristic for {sum(recency_lookup.values())}/{len(recency_lookup)} templates from {tpl_dir}")
    else:
        print(f"Warning: template dir not found ({tpl_dir}), recency_heuristic will be empty")

    # ---- Read input ----
    with open(args.summary_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"Read {len(rows)} examples from {args.summary_csv}")

    # ---- Output 1: hardness_profile.csv ----
    profile_rows = []
    for row in rows:
        acc_all = parse_pct(row.get("k5_avg_accuracy", ""))
        acc_flag = parse_pct(row.get("avg_accuracy_flagship", ""))
        acc_top5 = parse_pct(row.get("avg_accuracy_top5", ""))
        acc_hacc = parse_pct(row.get("avg_accuracy_high_acc", ""))

        pak_all = parse_pct(row.get("pass_at_k", ""))
        ppk_all = parse_pct(row.get("pass_pow_k", ""))
        pak_flag = parse_pct(row.get("pass_at_k_flagship", ""))
        ppk_flag = parse_pct(row.get("pass_pow_k_flagship", ""))

        pk_gap = (pak_all - ppk_all) if (pak_all is not None and ppk_all is not None) else None
        pk_gap_flag = (pak_flag - ppk_flag) if (pak_flag is not None and ppk_flag is not None) else None

        inferences = infer_types_for_row(row)

        profile_rows.append({
            "example_id": row["example_id"],
            "amendment_type": row.get("amendment_type", ""),
            "template_id": row.get("template_id", ""),
            "dim_amendment_offer": row.get("dim_amendment_offer", ""),
            "dim_amendment_type": row.get("dim_amendment_type", ""),
            "dim_target_item": row.get("dim_target_item", ""),
            "dim_target_field": row.get("dim_target_field", ""),
            "dim_target_field_value": row.get("dim_target_field_value", ""),
            "dim_new_item": row.get("dim_new_item", ""),
            "dim_new_item_size": row.get("dim_new_item_size", ""),
            "total": row.get("total", ""),
            "dominant_error": row.get("dominant_error", ""),
            "k5_avg_accuracy": f"{acc_all:.2%}" if acc_all is not None else "",
            "avg_accuracy_flagship": f"{acc_flag:.2%}" if acc_flag is not None else "",
            "avg_accuracy_top5": f"{acc_top5:.2%}" if acc_top5 is not None else "",
            "avg_accuracy_high_acc": f"{acc_hacc:.2%}" if acc_hacc is not None else "",
            "pass_at_k": f"{pak_all:.2%}" if pak_all is not None else "",
            "pass_pow_k": f"{ppk_all:.2%}" if ppk_all is not None else "",
            "pk_gap": f"{pk_gap:.2%}" if pk_gap is not None else "",
            "pass_at_k_flagship": f"{pak_flag:.2%}" if pak_flag is not None else "",
            "pass_pow_k_flagship": f"{ppk_flag:.2%}" if ppk_flag is not None else "",
            "pk_gap_flagship": f"{pk_gap_flag:.2%}" if pk_gap_flag is not None else "",
            "hard_tier_all": assign_tier(acc_all),
            "hard_tier_flagship": assign_tier(acc_flag),
            "inference_types": " + ".join(inferences),
            "recency_heuristic": "1" if recency_lookup.get(
                (row.get("amendment_type", ""), row.get("template_id", "").strip()), False
            ) else "0",
        })

    profile_path = os.path.join(out_dir, "hardness_profile.csv")
    fieldnames = list(profile_rows[0].keys())
    with open(profile_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(profile_rows)
    print(f"Wrote {len(profile_rows)} rows → {profile_path}")

    # ---- Output 2: hardness_by_bucket.csv ----
    buckets: Dict[Tuple, List[Dict]] = defaultdict(list)
    for prow, row in zip(profile_rows, rows):
        key = bucket_key(row)
        buckets[key].append({
            "acc_all": parse_pct(row.get("k5_avg_accuracy", "")),
            "acc_flag": parse_pct(row.get("avg_accuracy_flagship", "")),
            "pak_all": parse_pct(row.get("pass_at_k", "")),
            "ppk_all": parse_pct(row.get("pass_pow_k", "")),
            "pak_flag": parse_pct(row.get("pass_at_k_flagship", "")),
            "ppk_flag": parse_pct(row.get("pass_pow_k_flagship", "")),
            "pk_gap": parse_pct(prow["pk_gap"]) if prow["pk_gap"] else None,
            "pk_gap_flag": parse_pct(prow["pk_gap_flagship"]) if prow["pk_gap_flagship"] else None,
            "inferences": prow["inference_types"],
            "example_id": row["example_id"],
            "utterance_amendment": row.get("utterance_amendment", ""),
            "utterance_original": row.get("utterance_original", ""),
            "edit_action": row.get("edit_action", ""),
            "dominant_error": row.get("dominant_error", ""),
            "n_models_failed": int(row.get("n_models_failed", 0)),
            "template_id": row.get("template_id", ""),
            "template_string": row.get("template_string", ""),
        })

    def safe_mean(vals):
        clean = [v for v in vals if v is not None]
        return sum(clean) / len(clean) if clean else None

    bucket_rows = []
    buckets_detail: Dict[str, List[Dict]] = {}
    for key, items in buckets.items():
        avg_all = safe_mean([it["acc_all"] for it in items])
        avg_flag = safe_mean([it["acc_flag"] for it in items])
        mean_pak_all = safe_mean([it["pak_all"] for it in items])
        mean_ppk_all = safe_mean([it["ppk_all"] for it in items])
        mean_pak_flag = safe_mean([it["pak_flag"] for it in items])
        mean_ppk_flag = safe_mean([it["ppk_flag"] for it in items])
        mean_gap = safe_mean([it["pk_gap"] for it in items])
        mean_gap_flag = safe_mean([it["pk_gap_flag"] for it in items])
        inferences = items[0]["inferences"]

        tier_all = assign_tier(avg_all)
        tier_flag = assign_tier(avg_flag)

        label = bucket_key_label(key)
        buckets_detail[label] = items

        bucket_rows.append({
            "bucket": label,
            "amendment_type": key[0],
            "dim_target_item": key[1],
            "dim_new_item_size": key[2],
            "dim_amendment_type": key[3],
            "dim_target_field_value": key[4],
            "n_examples": len(items),
            "avg_accuracy_all": f"{avg_all:.2%}" if avg_all is not None else "",
            "avg_accuracy_flagship": f"{avg_flag:.2%}" if avg_flag is not None else "",
            "hard_tier_all": tier_all,
            "hard_tier_flagship": tier_flag,
            "mean_pass_at_k": f"{mean_pak_all:.2%}" if mean_pak_all is not None else "",
            "mean_pass_pow_k": f"{mean_ppk_all:.2%}" if mean_ppk_all is not None else "",
            "mean_pass_at_k_flagship": f"{mean_pak_flag:.2%}" if mean_pak_flag is not None else "",
            "mean_pass_pow_k_flagship": f"{mean_ppk_flag:.2%}" if mean_ppk_flag is not None else "",
            "mean_pk_gap": f"{mean_gap:.2%}" if mean_gap is not None else "",
            "mean_pk_gap_flagship": f"{mean_gap_flag:.2%}" if mean_gap_flag is not None else "",
            "inference_types": inferences,
        })

    bucket_rows.sort(key=lambda r: parse_pct(r["avg_accuracy_all"]) or 1.0)

    bucket_path = os.path.join(out_dir, "hardness_by_bucket.csv")
    bucket_fields = list(bucket_rows[0].keys())
    with open(bucket_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=bucket_fields)
        writer.writeheader()
        writer.writerows(bucket_rows)
    print(f"Wrote {len(bucket_rows)} buckets → {bucket_path}")

    # ---- Print summary to stdout ----
    print("\n" + "=" * 72)
    print("HARDNESS BUCKET SUMMARY (sorted by avg_accuracy_all, hardest first)")
    print("=" * 72)
    for br in bucket_rows:
        print(
            f"  {br['hard_tier_all']:12s} | {br['avg_accuracy_all']:>7s} all | "
            f"{br['avg_accuracy_flagship']:>7s} flag | n={br['n_examples']:>3d} | "
            f"gap={br['mean_pk_gap']:>6s} | {br['bucket']}"
        )
        print(f"{'':16s}  inferences: {br['inference_types']}")
    print("=" * 72)

    # Tier distribution
    tier_counts_all = defaultdict(int)
    tier_counts_flag = defaultdict(int)
    for prow in profile_rows:
        tier_counts_all[prow["hard_tier_all"]] += 1
        tier_counts_flag[prow["hard_tier_flagship"]] += 1

    print("\nPer-example tier distribution:")
    print(f"  {'Tier':<14s} {'All models':>10s}  {'Flagship':>10s}")
    for _, label in TIER_THRESHOLDS:
        print(f"  {label:<14s} {tier_counts_all.get(label, 0):>10d}  {tier_counts_flag.get(label, 0):>10d}")

    # ---- Output 3: hardness_report.md ----
    report_path = os.path.join(out_dir, "hardness_report.md")
    report_opts = {
        "include_examples": args.include_examples,
        "include_borderline": args.include_borderline,
        "include_easy": args.include_easy,
        "example_limit": args.example_limit,
    }
    _write_report(report_path, bucket_rows, buckets_detail,
                  tier_counts_all, tier_counts_flag, len(rows), report_opts)
    print(f"\nWrote report → {report_path}")

    # ---- Output 4: inference-centric report + CSV ----
    inference_report_path = os.path.join(out_dir, "hardness_report_by_inference.md")
    inference_csv_path = os.path.join(out_dir, "hardness_by_inference.csv")
    _write_inference_report(
        inference_report_path, inference_csv_path,
        profile_rows, rows,
        tier_counts_all, tier_counts_flag,
        report_opts,
    )
    print(f"Wrote inference report → {inference_report_path}")
    print(f"Wrote inference CSV    → {inference_csv_path}")


# ---------------------------------------------------------------------------
# Report generation (bucket-based, original)
# ---------------------------------------------------------------------------

def _write_report(
    path: str,
    bucket_rows: List[Dict],
    buckets_detail: Dict[str, List[Dict]],
    tier_counts_all: Dict[str, int],
    tier_counts_flag: Dict[str, int],
    total_examples: int,
    opts: Dict[str, Any] = None,
):
    opts = opts or {}
    include_examples = opts.get("include_examples", False)
    include_borderline = opts.get("include_borderline", False)
    include_easy = opts.get("include_easy", False)
    example_limit = opts.get("example_limit", 2)

    target_tiers = ["Hard", "Moderate"]
    if include_borderline:
        target_tiers.append("Borderline")

    lines: List[str] = []
    w = lines.append

    w("# Hardness Profile Report\n")
    w(f"**{total_examples} examples** across **{len(bucket_rows)} buckets**\n")

    # Tier summary table with threshold legend
    w("## Tier Distribution\n")
    w("| Tier | Threshold | All models | Flagship |")
    w("|---|---|---:|---:|")
    tier_descs = [
        ("Hard", "< 70%"),
        ("Moderate", "70–90%"),
        ("Borderline", "90–95%"),
        ("Easy", "95–99%"),
        ("Near-perfect", "≥ 99%"),
    ]
    for label, desc in tier_descs:
        w(f"| {label} | {desc} | {tier_counts_all.get(label, 0)} | {tier_counts_flag.get(label, 0)} |")
    w("")

    # Group buckets by tier
    by_tier: Dict[str, List[Dict]] = defaultdict(list)
    for br in bucket_rows:
        by_tier[br["hard_tier_all"]].append(br)

    # Generation targets — compact one-liner per bucket
    tier_label_str = " + ".join(target_tiers)
    w(f"## Generation Targets ({tier_label_str})\n")
    w("| # | Bucket | n | Acc (all) | Acc (flagship) | Inferences |")
    w("|---:|---|---:|---:|---:|---|")
    bucket_num = 0
    for tier_label in target_tiers:
        tier_buckets = by_tier.get(tier_label, [])
        if not tier_buckets:
            continue
        for br in tier_buckets:
            bucket_num += 1
            bucket_clean = br["bucket"].replace(" | ", " / ")
            w(f"| {bucket_num} | {bucket_clean} | {br['n_examples']} "
              f"| {br['avg_accuracy_all']} | {br['avg_accuracy_flagship']} "
              f"| {br['inference_types']} |")
    w("")

    # Easy + Near-perfect compact summary (opt-in)
    if include_easy:
        w("## Easy + Near-perfect Summary\n")
        for tier_label in ["Easy", "Near-perfect"]:
            tier_buckets = by_tier.get(tier_label, [])
            if not tier_buckets:
                continue
            total_in_tier = sum(br["n_examples"] for br in tier_buckets)
            w(f"**{tier_label}:** {total_in_tier} examples across {len(tier_buckets)} buckets\n")
            for br in tier_buckets:
                bucket_clean = br["bucket"].replace(" | ", " / ")
                w(f"- {bucket_clean} (n={br['n_examples']}) — "
                  f"{br['avg_accuracy_all']} all, {br['avg_accuracy_flagship']} flag")
            w("")

    # Detail sections: Hard always shown; Moderate/Borderline opt-in via --include-examples
    from collections import Counter as Ctr

    detail_tiers = ["Hard"]
    if include_examples:
        detail_tiers.append("Moderate")
        if include_borderline:
            detail_tiers.append("Borderline")

    if detail_tiers:
        for tier_label in detail_tiers:
            tier_buckets = by_tier.get(tier_label, [])
            if not tier_buckets:
                continue

            total_in_tier = sum(br["n_examples"] for br in tier_buckets)
            w(f"\n---\n\n## Detail: {tier_label} ({total_in_tier} examples, {len(tier_buckets)} buckets)\n")

            for br in tier_buckets:
                bucket_label = br["bucket"]
                detail = buckets_detail.get(bucket_label, [])
                detail_sorted = sorted(detail, key=lambda d: d["acc_all"] if d["acc_all"] is not None else 1.0)

                bucket_clean = bucket_label.replace(" | ", " / ")
                w(f"### {bucket_clean}\n")
                w(f"**n = {br['n_examples']}** — Inferences: {br['inference_types']}\n")
                w(f"| | All models | Flagship |")
                w(f"|---|---:|---:|")
                w(f"| **Avg accuracy** | {br['avg_accuracy_all']} ({br['hard_tier_all']}) | {br['avg_accuracy_flagship']} ({br['hard_tier_flagship']}) |")
                w(f"| **pass@k** (≥1 run correct) | {br['mean_pass_at_k']} | {br['mean_pass_at_k_flagship']} |")
                w(f"| **pass^k** (all runs correct) | {br['mean_pass_pow_k']} | {br['mean_pass_pow_k_flagship']} |")
                w(f"| **Unreliability** (pass@k − pass^k) | {br['mean_pk_gap']} | {br['mean_pk_gap_flagship']} |")
                w("")

                tmpl_counts = Ctr(d.get("template_id", "") for d in detail_sorted)
                tmpl_strings = {}
                for d in detail_sorted:
                    tid = d.get("template_id", "")
                    if tid and tid not in tmpl_strings:
                        tmpl_strings[tid] = d.get("template_string", "")

                if tmpl_counts:
                    w("**Templates:**")
                    for tid, count in tmpl_counts.most_common():
                        ts = tmpl_strings.get(tid, "")
                        label = f"#{tid}" if tid else "(none)"
                        ts_display = f' — `{ts}`' if ts else ""
                        w(f"- Template {label} × {count}{ts_display}")
                    w("")

                shown = 0
                for d in detail_sorted:
                    if shown >= example_limit:
                        remaining = len(detail_sorted) - shown
                        if remaining > 0:
                            w(f"*... and {remaining} more examples*\n")
                        break

                    acc_str = f"{d['acc_all']:.0%}" if d['acc_all'] is not None else "?"
                    flag_str = f"{d['acc_flag']:.0%}" if d['acc_flag'] is not None else "?"
                    failed = d["n_models_failed"]
                    tid = d.get("template_id", "")
                    tid_str = f" (template #{tid})" if tid else ""

                    w(f"**{d['example_id']}** — {acc_str} all, {flag_str} flagship, {failed} models failed{tid_str}")
                    if d["edit_action"]:
                        w(f"- Action: `{d['edit_action']}`")
                    if d["utterance_original"]:
                        orig = d["utterance_original"]
                        amend = d["utterance_amendment"]
                        w(f'- *"{orig}"*')
                        w(f'- → *"{amend}"*')
                    if d["dominant_error"] and failed > 0:
                        w(f"- Error: {d['dominant_error']}")
                    w("")
                    shown += 1

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------------------
# Inference-centric report generation (new file, does not overwrite bucket report)
# ---------------------------------------------------------------------------

BASE_INFERENCES = STRUCTURAL_INFERENCE_LABELS  # imported from dimension_utils

# Reverse lookup: inference label → canonical dimension=value string
_INFERENCE_TO_DIM: Dict[str, str] = {}
for _dim, _vals in INFERENCE_LABELS.items():
    for _val, _label in _vals.items():
        if _label not in _INFERENCE_TO_DIM:
            _INFERENCE_TO_DIM[_label] = f"{_dim}={_val}"
for _at, _label in AMENDMENT_TYPE_INFERENCES.items():
    if _label not in _INFERENCE_TO_DIM:
        _INFERENCE_TO_DIM[_label] = f"amendment_type={_at}"


def _write_inference_report(
    report_path: str,
    csv_path: str,
    profile_rows: List[Dict],
    raw_rows: List[Dict],
    tier_counts_all: Dict[str, int],
    tier_counts_flag: Dict[str, int],
    opts: Dict[str, Any] = None,
):
    """Build per-inference-type aggregation and write report + CSV."""
    opts = opts or {}
    include_examples = opts.get("include_examples", False)
    example_limit = opts.get("example_limit", 2)

    # -- Build per-example records with parsed metrics and inference list --
    examples = []
    for prow, raw in zip(profile_rows, raw_rows):
        inf_str = prow["inference_types"]
        inf_list = [s.strip() for s in inf_str.split("+")] if inf_str else []
        examples.append({
            "example_id": prow["example_id"],
            "amendment_type": prow["amendment_type"],
            "acc_all": parse_pct(prow["k5_avg_accuracy"]),
            "acc_flag": parse_pct(prow["avg_accuracy_flagship"]),
            "pak_all": parse_pct(prow.get("pass_at_k", "")),
            "ppk_all": parse_pct(prow.get("pass_pow_k", "")),
            "pak_flag": parse_pct(prow.get("pass_at_k_flagship", "")),
            "ppk_flag": parse_pct(prow.get("pass_pow_k_flagship", "")),
            "pk_gap": parse_pct(prow.get("pk_gap", "")),
            "pk_gap_flag": parse_pct(prow.get("pk_gap_flagship", "")),
            "inference_list": inf_list,
            "inference_combo": inf_str,
            "n_models_failed": int(raw.get("n_models_failed", 0)),
            "utterance_original": raw.get("utterance_original", ""),
            "utterance_amendment": raw.get("utterance_amendment", ""),
            "edit_action": raw.get("edit_action", ""),
            "dominant_error": raw.get("dominant_error", ""),
            "template_id": raw.get("template_id", ""),
            "dim_target_item": raw.get("dim_target_item", ""),
            "dim_new_item_size": raw.get("dim_new_item_size", ""),
            "dim_target_field_value": raw.get("dim_target_field_value", ""),
            "dim_amendment_type": raw.get("dim_amendment_type", ""),
        })

    def _safe_mean(vals):
        clean = [v for v in vals if v is not None]
        return sum(clean) / len(clean) if clean else None

    def _fmt_pct(v):
        return f"{v:.2%}" if v is not None else ""

    # -- Aggregate by individual inference type --
    by_inference: Dict[str, List[Dict]] = defaultdict(list)
    for ex in examples:
        for inf in ex["inference_list"]:
            by_inference[inf].append(ex)

    inf_rows = []
    for inf, exs in by_inference.items():
        amendment_types = sorted(set(e["amendment_type"] for e in exs))
        dim_values = set()
        for e in exs:
            for dim_col in ["dim_target_item", "dim_new_item_size",
                            "dim_target_field_value", "dim_amendment_type"]:
                v = e.get(dim_col, "")
                if v and v not in ("N/A", "explicit", ""):
                    dim_values.add(f"{dim_col.replace('dim_', '')}={v}")

        inf_rows.append({
            "inference": inf,
            "n_examples": len(exs),
            "avg_accuracy_all": _safe_mean([e["acc_all"] for e in exs]),
            "avg_accuracy_flagship": _safe_mean([e["acc_flag"] for e in exs]),
            "mean_pass_at_k": _safe_mean([e["pak_all"] for e in exs]),
            "mean_pass_pow_k": _safe_mean([e["ppk_all"] for e in exs]),
            "mean_pass_at_k_flagship": _safe_mean([e["pak_flag"] for e in exs]),
            "mean_pass_pow_k_flagship": _safe_mean([e["ppk_flag"] for e in exs]),
            "mean_unreliability": _safe_mean([e["pk_gap"] for e in exs]),
            "amendment_types": ", ".join(amendment_types),
            "dimension_values": "; ".join(sorted(dim_values)) if dim_values else "(all explicit)",
            "is_base": inf in BASE_INFERENCES,
        })

    inf_rows.sort(key=lambda r: r["avg_accuracy_all"] if r["avg_accuracy_all"] is not None else 1.0)

    # -- Write CSV --
    csv_fields = [
        "inference", "n_examples", "avg_accuracy_all", "avg_accuracy_flagship",
        "mean_pass_at_k", "mean_pass_pow_k", "mean_pass_at_k_flagship",
        "mean_pass_pow_k_flagship", "mean_unreliability",
        "amendment_types", "dimension_values", "is_base",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for ir in inf_rows:
            out = dict(ir)
            for k in ["avg_accuracy_all", "avg_accuracy_flagship", "mean_pass_at_k",
                       "mean_pass_pow_k", "mean_pass_at_k_flagship",
                       "mean_pass_pow_k_flagship", "mean_unreliability"]:
                out[k] = _fmt_pct(out[k])
            writer.writerow(out)

    # -- Aggregate by distinguishing-inference combo (strip base inferences) --
    def _distinguishing_key(inf_list):
        dist = tuple(i for i in inf_list if i not in BASE_INFERENCES)
        return dist if dist else ("(base only)",)

    by_combo: Dict[Tuple[str, ...], List[Dict]] = defaultdict(list)
    for ex in examples:
        by_combo[_distinguishing_key(ex["inference_list"])].append(ex)

    combo_rows = []
    for dist_key, exs in by_combo.items():
        amendment_types = sorted(set(e["amendment_type"] for e in exs))
        combo_rows.append({
            "distinguishing": list(dist_key),
            "primary": dist_key[0],
            "n_examples": len(exs),
            "avg_accuracy_all": _safe_mean([e["acc_all"] for e in exs]),
            "avg_accuracy_flagship": _safe_mean([e["acc_flag"] for e in exs]),
            "mean_unreliability": _safe_mean([e["pk_gap"] for e in exs]),
            "amendment_types": amendment_types,
            "examples": exs,
        })
    combo_rows.sort(key=lambda r: r["avg_accuracy_all"] if r["avg_accuracy_all"] is not None else 1.0)

    # Group combos by primary distinguishing inference
    primary_groups: Dict[str, List[Dict]] = defaultdict(list)
    for cr in combo_rows:
        primary_groups[cr["primary"]].append(cr)

    primary_order = sorted(
        primary_groups.keys(),
        key=lambda p: min(
            (cr["avg_accuracy_all"] or 1.0) for cr in primary_groups[p]
        ),
    )

    # -- Write markdown report --
    lines: List[str] = []
    w = lines.append

    n_combos = len(combo_rows)
    w("# Hardness Report — by Inference Type\n")
    w(f"**{len(examples)} examples**, **{len(inf_rows)} inference types**, "
      f"**{n_combos} unique inference combinations**\n")

    # Section 1: Tier distribution
    w("## Tier Distribution\n")
    w("| Tier | Threshold | All models | Flagship |")
    w("|---|---|---:|---:|")
    for label, desc in [("Hard", "< 70%"), ("Moderate", "70\u201390%"),
                         ("Borderline", "90\u201395%"), ("Easy", "95\u201399%"),
                         ("Near-perfect", "\u2265 99%")]:
        w(f"| {label} | {desc} | {tier_counts_all.get(label, 0)} | {tier_counts_flag.get(label, 0)} |")
    w("")

    # Section 2: Inference difficulty ranking table
    w("## Inference Difficulty Ranking\n")
    w("Sorted by weighted average accuracy (all models). "
      "The base-level inference (Implicit amendment offer, present in most non-explicit examples) is marked with *.\n")
    w("| Inference | n | Acc (all) | Acc (flag) | Unreliability | Amendment types | Dimension |")
    w("|---|---:|---:|---:|---:|---|---|")
    for ir in inf_rows:
        name = f"*{ir['inference']}*" if ir["is_base"] else ir["inference"]
        w(f"| {name} | {ir['n_examples']} "
          f"| {_fmt_pct(ir['avg_accuracy_all'])} | {_fmt_pct(ir['avg_accuracy_flagship'])} "
          f"| {_fmt_pct(ir['mean_unreliability'])} "
          f"| {ir['amendment_types']} | {ir['dimension_values']} |")
    w("")

    # Section 3: All inference combos — full table
    w("## All Inference Combinations\n")
    w(f"All {n_combos} distinguishing-inference combos, sorted by accuracy (hardest first). "
      f"The base inference (Implicit amendment offer) is stripped; "
      f"what remains are the difficulty drivers.\n")

    w("| # | Combo | n | Acc (all) | Acc (flag) | pass@k | pass^k | Unreliability | Amendment types |")
    w("|---:|---|---:|---:|---:|---:|---:|---:|---|")
    for idx, cr in enumerate(combo_rows, 1):
        label = " + ".join(cr["distinguishing"])
        at_str = ", ".join(cr["amendment_types"])
        mean_pak = _safe_mean([e["pak_all"] for e in cr["examples"]])
        mean_ppk = _safe_mean([e["ppk_all"] for e in cr["examples"]])
        w(f"| {idx} | {label} | {cr['n_examples']} "
          f"| {_fmt_pct(cr['avg_accuracy_all'])} | {_fmt_pct(cr['avg_accuracy_flagship'])} "
          f"| {_fmt_pct(mean_pak)} | {_fmt_pct(mean_ppk)} "
          f"| {_fmt_pct(cr['mean_unreliability'])} | {at_str} |")
    w("")

    # Section 4: Detailed examples for hard combos
    w("## Hard Combo Details\n")
    w("Examples for combos with avg accuracy < 95%.\n")

    for primary in primary_order:
        combos_for_primary = primary_groups[primary]
        hard_combos = [c for c in combos_for_primary
                       if (c["avg_accuracy_all"] or 1.0) < 0.95]
        if not hard_combos:
            continue

        dim_note = _INFERENCE_TO_DIM.get(primary, "")
        header_suffix = f" ({dim_note})" if dim_note else ""
        w(f"### {primary}{header_suffix}\n")

        for cr in hard_combos:
            other = [i for i in cr["distinguishing"] if i != primary]
            combo_desc = f"+ {' + '.join(other)}" if other else "(alone)"
            at_str = ", ".join(cr["amendment_types"])
            w(f"**{_fmt_pct(cr['avg_accuracy_all'])} all, "
              f"{_fmt_pct(cr['avg_accuracy_flagship'])} flag** "
              f"(n={cr['n_examples']}) — {combo_desc} [{at_str}]\n")

        # Show examples for the hardest combo (always for Hard-tier, opt-in otherwise)
        hardest_combo = hard_combos[0]
        show_examples = include_examples or (hardest_combo["avg_accuracy_all"] or 1.0) < 0.70
        if show_examples:
            combo_exs = sorted(
                hardest_combo["examples"],
                key=lambda e: e["acc_all"] if e["acc_all"] is not None else 1.0,
            )
            shown = 0
            for ex in combo_exs:
                if shown >= example_limit:
                    remaining = len(combo_exs) - shown
                    if remaining > 0:
                        w(f"*... and {remaining} more examples*\n")
                    break
                acc_str = f"{ex['acc_all']:.0%}" if ex["acc_all"] is not None else "?"
                flag_str = f"{ex['acc_flag']:.0%}" if ex["acc_flag"] is not None else "?"
                failed = ex["n_models_failed"]
                tid = ex.get("template_id", "")
                tid_str = f" (template #{tid})" if tid else ""

                w(f"  **{ex['example_id']}** \u2014 {acc_str} all, {flag_str} flag, "
                  f"{failed} models failed{tid_str}")
                if ex["utterance_original"]:
                    w(f'  - *"{ex["utterance_original"]}"*')
                    w(f'  - \u2192 *"{ex["utterance_amendment"]}"*')
                if ex["dominant_error"] and failed > 0:
                    w(f"  - Error: {ex['dominant_error']}")
                w("")
                shown += 1

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()

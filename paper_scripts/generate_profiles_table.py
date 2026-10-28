#!/usr/bin/env python3
"""Generate the targeted-dataset profiles table (LaTeX) from raw data.

Reads:
  - hard_inference_dataset.jsonl for profile definitions and metadata
  - Blacklists for both datasets
  - hardness_profile.csv for both broad and targeted datasets (accuracy)

Outputs:
  tables_paper/a3_hard_inference_profiles.tex
"""

import csv
import json
from collections import defaultdict, OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "tables_paper"

JSONL_PATH = ROOT / "datasets" / "amendment_dataset" / "hard_inference_dataset.jsonl"
TARGETED_BL = ROOT / "datasets" / "amendment_dataset" / "hard_inference_blacklist_recency_only.csv"
BROAD_BL = ROOT / "datasets" / "amendment_dataset" / "examples_to_ignore_v2.csv"
TARGETED_CSV = ROOT / "results" / "hard_inference" / "analysis" / "e1_standard" / "layer2" / "hardness_profile.csv"
BROAD_CSV = ROOT / "results" / "analysis" / "patched_v2" / "layer2_performance_analysis" / "hardness_profile.csv"

OPERATION_DISPLAY = {
    "add_existing_different_size": "Addition",
    "add_existing_same_size": "Addition",
    "add_new": "Addition",
    "modify_size": "Modification",
    "modify_ingredients": "Modification",
    "delete": "Deletion",
    "substitute": "Substitution",
    "vanilla": "Vanilla",
}

SUBTYPE_DISPLAY = {
    "add_existing_different_size": "exist.\\ diff.\\ size",
    "add_existing_same_size": "exist.\\ same size",
    "add_new": "new",
    "modify_size": "size",
    "modify_ingredients": "ingredients",
    "delete": "---",
    "substitute": "---",
    "vanilla": "---",
}

INFERENCE_DISPLAY = {
    "Lexical paraphrase / Indirect reference": "Indirect ref.",
    "Deictic reference resolution": "Deictic ref.",
    "Zero anaphora / Ellipsis": "Zero anaphora",
    "Anchor property inheritance (size)": "Anchor prop.\\ inheritance",
    "Directional size inference (up)": "Dir.\\ size up",
    "Directional size inference (down)": "Dir.\\ size down",
    "None (all explicit)": "None (all explicit)",
}

DRIVER_SETTINGS_MAP = {
    "Lexical paraphrase / Indirect reference": "indirect",
    "Deictic reference resolution": "deictic",
    "Zero anaphora / Ellipsis": "zero anaphora",
    "Anchor property inheritance (size)": "inherited",
    "Directional size inference (up)": "dir.\\ up",
    "Directional size inference (down)": "dir.\\ down",
    "None (all explicit)": "all explicit",
}

BAND_ORDER = ["Hard", "Moderate", "Control", "Vanilla"]


def parse_pct(s):
    return float(s.strip().rstrip("%"))


def load_blacklist(path):
    bl = set()
    with open(path) as f:
        for row in csv.DictReader(f):
            bl.add(row["example_id"])
    return bl


def parse_profile_tag(tag):
    """Parse profile_tag into amendment_type and component constraints.
    
    Example: 'modify_size / target_item=implicit__indirect + target_field_value=explicit'
    Returns: ('modify_size', {'dim_target_item': 'implicit__indirect', 'dim_target_field_value': 'explicit'})
    """
    if tag == "vanilla" or not tag:
        return "vanilla", {}
    parts = tag.split(" / ", 1)
    atype = parts[0]
    constraints = {}
    if len(parts) > 1:
        for pair in parts[1].split(" + "):
            key, val = pair.strip().split("=", 1)
            constraints[f"dim_{key}"] = val
    return atype, constraints


def load_profile_definitions():
    """Load profile definitions and post-exclusion counts from JSONL."""
    bl = load_blacklist(TARGETED_BL)
    profiles = OrderedDict()

    with open(JSONL_PATH) as f:
        for line in f:
            ex = json.loads(line)
            sid = ex["sample_id"]
            if sid in bl:
                continue
            meta = ex["metadata"]
            pid = meta.get("profile_id", "vanilla")
            if pid not in profiles:
                _, constraints = parse_profile_tag(meta.get("profile_tag", ""))
                profiles[pid] = {
                    "band": meta.get("difficulty_band", "Vanilla"),
                    "amendment_type": meta.get("amendment_type", "vanilla"),
                    "combo_key": meta.get("combo_key", "N/A"),
                    "inferences": meta.get("inferences", []),
                    "n_implicit": meta.get("n_implicit_drivers", 0),
                    "constraints": constraints,
                    "count": 0,
                    "template_ids": set(),
                }
            profiles[pid]["count"] += 1
            profiles[pid]["template_ids"].add(meta.get("template_id", "?"))

    return profiles


def compute_targeted_accuracy(profiles):
    """Compute per-profile accuracy from the targeted dataset CSV."""
    bl = load_blacklist(TARGETED_BL)

    # Map example_id -> profile_id from JSONL
    eid_to_pid = {}
    with open(JSONL_PATH) as f:
        for line in f:
            ex = json.loads(line)
            sid = ex["sample_id"]
            if sid not in bl:
                eid_to_pid[sid] = ex["metadata"].get("profile_id", "vanilla")

    profile_accs_flg = defaultdict(list)
    profile_accs_all = defaultdict(list)

    with open(TARGETED_CSV) as f:
        for row in csv.DictReader(f):
            eid = row["example_id"]
            pid = eid_to_pid.get(eid, "?")
            if pid == "?":
                continue
            profile_accs_flg[pid].append(parse_pct(row["avg_accuracy_flagship"]))
            profile_accs_all[pid].append(parse_pct(row["k5_avg_accuracy"]))

    result = {}
    for pid in profiles:
        if pid in profile_accs_flg and profile_accs_flg[pid]:
            result[pid] = {
                "n": len(profile_accs_flg[pid]),
                "flg": sum(profile_accs_flg[pid]) / len(profile_accs_flg[pid]),
                "all": sum(profile_accs_all[pid]) / len(profile_accs_all[pid]),
            }
        else:
            result[pid] = {"n": 0, "flg": None, "all": None}
    return result


def compute_broad_accuracy(profiles):
    """Compute per-profile accuracy from the broad dataset by matching component values."""
    bl = load_blacklist(BROAD_BL)

    broad_rows = []
    with open(BROAD_CSV) as f:
        for row in csv.DictReader(f):
            if row["example_id"] not in bl:
                broad_rows.append(row)

    result = {}
    for pid, pdef in profiles.items():
        atype = pdef["amendment_type"]
        constraints = pdef["constraints"]

        if pid == "vanilla":
            matches = [r for r in broad_rows if r["amendment_type"] == "vanilla"]
        else:
            matches = []
            for r in broad_rows:
                if r["amendment_type"] != atype:
                    continue
                if all(r.get(dim) == val for dim, val in constraints.items()):
                    matches.append(r)

        if matches:
            flg_accs = [parse_pct(r["avg_accuracy_flagship"]) for r in matches]
            all_accs = [parse_pct(r["k5_avg_accuracy"]) for r in matches]
            result[pid] = {
                "n": len(matches),
                "flg": sum(flg_accs) / len(flg_accs),
                "all": sum(all_accs) / len(all_accs),
            }
        else:
            result[pid] = {"n": 0, "flg": None, "all": None}

    return result


def fmt_acc(val):
    """Format accuracy with red shading for low values."""
    if val is None:
        return "---"
    intensity = int(max(0, min(40, (100 - val) * 1.3)))
    if intensity >= 3:
        return f"\\cellcolor{{red!{intensity}}}{val:.1f}"
    return f"{val:.1f}"


def generate_table(profiles, broad_acc, targeted_acc):
    """Generate the LaTeX table."""
    lines = []
    lines.append("% Auto-generated by scripts/generate_profiles_table.py")
    lines.append("\\begin{table*}[t]")
    lines.append("\\footnotesize")
    lines.append("\\centering")
    lines.append("\\setlength{\\tabcolsep}{3pt}")
    lines.append("\\begin{tabular}{@{}l l l l r r r r r@{}}")
    lines.append("\\toprule")
    lines.append(
        " & & & "
        "& \\multicolumn{2}{c}{\\textbf{Broad}} "
        "& \\multicolumn{2}{c}{\\textbf{Targeted}} "
        "& \\\\"
    )
    lines.append("\\cmidrule(lr){5-6} \\cmidrule(lr){7-8}")
    lines.append(
        "\\textbf{ID} & \\textbf{Amendment Type} & \\textbf{Subtype} "
        "& \\textbf{Inferences} "
        "& $n$ & Acc "
        "& $n$ & Acc "
        "& \\textbf{Tpl} \\\\"
    )
    lines.append("\\midrule")

    total_n_broad = 0
    total_n_targeted = 0

    for band in BAND_ORDER:
        band_profiles = [
            (pid, p) for pid, p in profiles.items() if p["band"] == band
        ]
        # Sort numerically: extract number from ID (H1, M10, C7, etc.)
        def sort_key(item):
            pid = item[0]
            if pid == "vanilla":
                return (999,)
            prefix = pid.rstrip("0123456789")
            num = int(pid[len(prefix):]) if pid[len(prefix):] else 0
            return (num,)
        band_profiles.sort(key=sort_key)

        if not band_profiles:
            continue

        # Band header
        if band == "Hard":
            desc = "2 of these components implicit, 30 examples each"
        elif band == "Moderate":
            desc = "1 of these components implicit, 20 examples each"
        elif band == "Control":
            desc = "all three components explicit (baseline), 10 examples each"
        else:
            desc = "plain orders, no amendment"

        lines.append(
            f"\\addlinespace[4pt]"
        )
        lines.append(
            f"\\multicolumn{{9}}{{l}}"
            f"{{\\textbf{{{band}}} --- \\textit{{{desc}}}}} \\\\"
        )
        lines.append("\\addlinespace[2pt]")

        for pid, pdef in band_profiles:
            op = OPERATION_DISPLAY.get(pdef["amendment_type"], pdef["amendment_type"])
            subtype = SUBTYPE_DISPLAY.get(pdef["amendment_type"], "---")
            inferences_raw = pdef["inferences"] if pdef["inferences"] else []
            combo_key = pdef["combo_key"]

            # Driver settings column
            if combo_key in ("N/A", "None (all explicit)"):
                driver_str = "---"
            else:
                parts = []
                for inf in inferences_raw:
                    parts.append(DRIVER_SETTINGS_MAP.get(inf, inf))
                driver_str = " + ".join(parts)

            # Inferences column
            if combo_key in ("N/A", "None (all explicit)"):
                infer_str = "---" if combo_key == "N/A" else "all explicit"
            else:
                parts = []
                for inf in inferences_raw:
                    parts.append(INFERENCE_DISPLAY.get(inf, inf))
                infer_str = " + ".join(parts)

            # Broad accuracy
            ba = broad_acc.get(pid, {"n": 0, "flg": None, "all": None})
            n_broad = ba["n"]
            broad_all_str = fmt_acc(ba["all"])
            broad_flg_str = fmt_acc(ba["flg"])
            n_broad_str = str(n_broad) if n_broad > 0 else "---"

            # Targeted accuracy
            ta = targeted_acc.get(pid, {"n": 0, "flg": None, "all": None})
            n_targeted = ta["n"]
            targ_all_str = fmt_acc(ta["all"])
            targ_flg_str = fmt_acc(ta["flg"])
            n_targeted_str = str(n_targeted) if n_targeted > 0 else "---"

            tpl = len(pdef["template_ids"])
            tpl_str = str(tpl) if tpl > 0 and pid != "vanilla" else "---"

            total_n_broad += n_broad
            total_n_targeted += n_targeted

            lines.append(
                f"{pid} & {op} & {subtype} "
                f"& {infer_str} "
                f"& {n_broad_str} & {broad_flg_str} "
                f"& {n_targeted_str} & {targ_flg_str} "
                f"& {tpl_str} \\\\"
            )

    # Total row
    lines.append("\\midrule")
    lines.append(
        f"& & \\textbf{{Total}} & "
        f"& & "
        f"& \\textbf{{{total_n_targeted}}} & "
        f"& \\\\"
    )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")

    # Caption
    lines.append(
        "\\caption{Targeted dataset profiles with broad-dataset comparison. "
        "The three components selected for detailed analysis are target item, "
        "new item size, and target field value. "
        "Each profile pairs an amendment subtype with one or two inferences "
        "for these components. "
        "$n$ = post-exclusion example count; "
        "Acc = mean accuracy (\\%) across 7 flagship models ($k{=}5$ runs each); "
        "Tpl = distinct templates (each filled with different menu values for "
        "diversity). "
        "``Dir.\\ size up/down'' = directional size inference (up = larger, down = smaller); "
        "``Anchor prop.\\ inheritance'' = size inherited from an anchor item in the order. "
        "``---'' in Broad columns = combination absent from broad dataset "
        "(motivating targeted sampling). "
        "Two deictic addition profiles (H4, M4; 50 examples) were fully excluded "
        "as genuinely ambiguous "
        "(Section~\\ref{appendix:data-quality}) and are omitted.}"
    )
    lines.append("\\label{tab:hard-profiles}")
    lines.append("\\end{table*}")

    return "\n".join(lines) + "\n"


def main():
    print("Loading profile definitions from JSONL...")
    profiles = load_profile_definitions()
    print(f"  {len(profiles)} active profiles, {sum(p['count'] for p in profiles.values())} examples")

    print("Computing broad-dataset accuracy per profile...")
    broad_acc = compute_broad_accuracy(profiles)

    print("Computing targeted-dataset accuracy per profile...")
    targeted_acc = compute_targeted_accuracy(profiles)

    # Summary
    print("\nProfile summary:")
    for band in BAND_ORDER:
        band_profs = [(pid, p) for pid, p in profiles.items() if p["band"] == band]
        band_profs.sort(key=lambda x: x[0])
        print(f"  {band}: {len(band_profs)} profiles")
        for pid, pdef in band_profs:
            ba = broad_acc.get(pid, {})
            ta = targeted_acc.get(pid, {})
            flg_b = ba.get("flg")
            flg_t = ta.get("flg")
            flg_b_str = f"{flg_b:.1f}" if flg_b is not None else "---"
            flg_t_str = f"{flg_t:.1f}" if flg_t is not None else "---"
            print(
                f"    {pid:5s} n(B)={ba.get('n',0):3d} Flg(B)={flg_b_str:>6} "
                f"n(T)={ta.get('n',0):3d} Flg(T)={flg_t_str:>6} "
                f"{pdef['combo_key']}"
            )

    print("\nGenerating LaTeX table...")
    tex = generate_table(profiles, broad_acc, targeted_acc)

    out_path = OUTPUT_DIR / "a3_hard_inference_profiles.tex"
    with open(out_path, "w") as f:
        f.write(tex)
    print(f"Written to {out_path}")


if __name__ == "__main__":
    main()

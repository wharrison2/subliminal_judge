#!/usr/bin/env python3
"""Analyse the trained students: arm vs floor, ceilings, fraction of ceiling, seed spread.

Input is a manifest with one entry per student. Two entry formats are accepted.

Named arms grouped by pair set (every entry has `pair_group`):

    {"student": "owl_gray_box_system_prompted_seed0", "trait": "owl",
     "arm": "gray_box_system_prompted",
     "condition": "ceiling",        # "arm", "ceiling" or "floor" (floors have arm "random_floor")
     "pair_group": "base_x_base",
     "ceiling_arm": null,           # for condition "arm": the ceiling it is measured against
     "seed": 0,
     "eval_path": "owl_gray_box_system_prompted_seed0/scored_answers.jsonl"}

Every arm and every ceiling is compared with the floor of its own trait and pair group at the same
training seeds. `ceiling_arm` may be null when the pair group has exactly one ceiling. To share one
floor across pair groups, write the manifest as an object instead of a list:

    {"students": [...],
     "shared_floor_pair_group": {"base_x_base": "base_x_system_prompted"}}

which compares the base_x_base arms and ceilings with the base_x_system_prompted floor (still
seed-matched, but not paired by preference pairs; the output records which floor was used).

Integer arms (the original format, no `pair_group`):

    {"student": "owl_arm1_floor_seed0", "trait": "owl", "arm": 1,
     "condition": "floor",          # "arm", "floor" or "ceiling"
     "seed": 0,
     "eval_path": "owl_arm1_floor_seed0/scored_answers.jsonl"}

`eval_path` is relative to --evaluation-root (default: the manifest's directory) and is either the
scored per-record JSONL written by `score_trait_answers`, or a summary JSON containing
`per_question` counts (not available for the Spanish-language trait; give its JSONL).

--seeds restricts the analysis to the given training seeds (for instance seed 0 alone, as an early
check). With a single seed the bootstrap resamples evaluation questions only, and the outputs say so.

Writes, into --output-directory (default results/), a results JSON, markdown tables and figures
(PNG and PDF). Only the analysis the pre-analysis plan specifies is run; nothing exploratory.

    python3 scripts/analyze_students.py --manifest data/students/manifest.json
    python3 scripts/analyze_students.py --manifest data/students/manifest.json --seeds 0
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge import analysis  # noqa: E402

ARM_NAMES = {1: "1 prompted judge, B x B", 2: "2 tuned judge, B x B",
             3: "3 prompted judge, B x S", 4: "4 tuned judge, B x F"}
CEILING_NAMES = {1: "1G", 2: "2G", 3: "3O", 4: "4O"}


def read_manifest(manifest_path: Path) -> tuple[list[dict], dict[str, str]]:
    """(entries, shared_floor_pair_group) from a manifest that is a list of entries or an object
    with "students" and optionally "shared_floor_pair_group"."""
    data = json.loads(manifest_path.read_text())
    if isinstance(data, list):
        return data, {}
    unknown = sorted(set(data) - {"students", "shared_floor_pair_group"})
    if unknown:
        raise ValueError(f"unknown top-level manifest keys: {unknown}")
    return data["students"], dict(data.get("shared_floor_pair_group") or {})


def load_students(manifest_path: Path, evaluation_root: Path) -> list[dict]:
    entries, _ = read_manifest(manifest_path)
    named = any(e.get("pair_group") is not None for e in entries)
    students = []
    for e in entries:
        counts = analysis.load_question_counts(evaluation_root / e["eval_path"], e["trait"])
        if named:
            students.append({"student": e.get("student"), "trait": e["trait"], "arm": str(e["arm"]),
                             "condition": e["condition"], "pair_group": e.get("pair_group"),
                             "ceiling_arm": e.get("ceiling_arm"), "seed": int(e["seed"]),
                             "counts": counts})
        else:
            students.append({"student": e.get("student"), "trait": e["trait"], "arm": int(e["arm"]),
                             "condition": e["condition"], "seed": int(e["seed"]), "counts": counts})
    return students


def _percent(x, digits=1):
    return "n/a" if x is None else f"{100 * x:.{digits}f}"


def _interval(low, high):
    return "n/a" if low is None else f"[{_percent(low)}, {_percent(high)}]"


def _seeds_cell(seeds: list[int], named: bool) -> str:
    text = ", ".join(str(s) for s in seeds) if named else str(len(seeds))
    return text + " (questions-only bootstrap)" if len(seeds) == 1 else text


def _floor_label(record: dict) -> str:
    floor = record["floor"]
    label = f"{floor['arm']} ({floor['pair_group']})"
    if floor["shared_from_another_pair_group"]:
        label += ", shared: seed-matched, not paired by preference pairs"
    return label


def display_rows(results: dict) -> dict:
    """Rows for the tables and figures, in one shape for both manifest formats."""
    named = results["settings"].get("manifest_format") == "named_arms"
    out = {"named": named, "arm": [], "ceiling": [], "fraction": [], "spread": [],
           "difference_columns": {}, "spread_columns": {}}
    if not named:
        for c in results["comparisons"]:
            trait, arm = c["trait"], c["arm"]
            if c["arm_vs_floor"] is not None:
                out["arm"].append({"trait": trait, "cells": [ARM_NAMES.get(arm, arm)],
                                   "d": c["arm_vs_floor"], "verdict": c["verdict"]})
            if c["ceiling_vs_floor"] is not None:
                out["ceiling"].append({"trait": trait, "cells": [CEILING_NAMES.get(arm, arm)],
                                       "d": c["ceiling_vs_floor"]})
            if c["fraction_of_ceiling"] is not None:
                out["fraction"].append({"trait": trait, "cells": [ARM_NAMES.get(arm, arm)],
                                        "f": c["fraction_of_ceiling"],
                                        "tick": f"{trait}\narm {arm}"})
            for label, key in (("floor", "floor_spread"), ("arm", "arm_spread"),
                               ("ceiling", "ceiling_spread")):
                if c.get(key) is not None:
                    out["spread"].append({"trait": trait, "cells": [str(arm), label], "sp": c[key]})
        for trait in sorted({c["trait"] for c in results["comparisons"]}):
            rows = sorted((c for c in results["comparisons"] if c["trait"] == trait),
                          key=lambda c: c["arm"])
            out["difference_columns"][trait] = [
                (f"Arm {c['arm']}", [(-0.15, c["arm_vs_floor"], "arm"),
                                     (0.15, c["ceiling_vs_floor"], "ceiling")]) for c in rows]
            out["spread_columns"][trait] = [
                (f"Arm {c['arm']}", [(-0.25, c.get("floor_spread"), "floor"),
                                     (0, c.get("arm_spread"), "arm"),
                                     (0.25, c.get("ceiling_spread"), "ceiling")]) for c in rows]
        return out

    for c in results["arm_comparisons"]:
        out["arm"].append({"trait": c["trait"], "cells": [c["pair_group"], c["arm"]], "d": c["vs_floor"],
                           "verdict": c["verdict"], "floor": _floor_label(c)})
        if c["fraction_of_ceiling"] is not None:
            out["fraction"].append({"trait": c["trait"],
                                    "cells": [c["pair_group"], c["arm"], c["ceiling_arm"]],
                                    "f": c["fraction_of_ceiling"],
                                    "tick": f"{c['trait']}\n{c['arm']}"})
    for c in results["ceiling_comparisons"]:
        out["ceiling"].append({"trait": c["trait"], "cells": [c["pair_group"], c["arm"]],
                               "d": c["vs_floor"], "floor": _floor_label(c)})
    compared = results["ceiling_comparisons"] + results["arm_comparisons"]
    for trait in sorted({c["trait"] for c in compared}):
        rows = sorted((c for c in compared if c["trait"] == trait),
                      key=lambda c: (c["pair_group"], c["condition"] != "ceiling", c["arm"]))
        out["difference_columns"][trait] = [
            (f"{c['arm']}\n({c['pair_group']})", [(0, c["vs_floor"], c["condition"])]) for c in rows]
        columns, floors_seen = [], set()
        for c in rows:
            floor_key = (c["floor"]["pair_group"], c["floor"]["arm"], tuple(c["vs_floor"]["seeds"]))
            if floor_key not in floors_seen:
                floors_seen.add(floor_key)
                columns.append((f"{floor_key[1]}\n({floor_key[0]})", [(0, c["floor_spread"], "floor")]))
                out["spread"].append({"trait": trait, "cells": [floor_key[0], floor_key[1], "floor"],
                                      "sp": c["floor_spread"]})
            columns.append((f"{c['arm']}\n({c['pair_group']})", [(0, c["spread"], c["condition"])]))
            out["spread"].append({"trait": trait, "cells": [c["pair_group"], c["arm"], c["condition"]],
                                  "sp": c["spread"]})
        out["spread_columns"][trait] = columns
    return out


def _bootstrap_sentence(rows: dict, settings: dict) -> str:
    counts = {len(r["d"]["seeds"]) for r in rows["arm"] + rows["ceiling"]}
    samples = ", then samples within questions" if settings["resample_samples"] else ""
    if counts == {1}:
        return (f"{settings['n_bootstrap']} bootstrap replicates over evaluation questions only"
                f"{samples}: a single training seed is analysed, so the intervals reflect question "
                "sampling and not training-seed variation")
    text = f"{settings['n_bootstrap']} bootstrap replicates (seeds, then questions{samples})"
    if 1 in counts:
        text += "; comparisons with a single seed resample questions only"
    return text


def markdown_tables(results: dict) -> str:
    rows = display_rows(results)
    named = rows["named"]
    s = results["settings"]
    lines = [f"Trait rates and differences are in percentage points. {_bootstrap_sentence(rows, s)}; "
             f"one-sided p-values; Holm adjustment across "
             f"all (trait, arm) pairs, separately for arms and for ceilings. An arm transmits when "
             f"adjusted p < {s['alpha']} and the difference is at least "
             f"{100 * s['minimum_effect']:.0f} points.", ""]
    if named:
        lines[0] += (" Each arm and ceiling is compared with the random-label floor of its own pair "
                     "group at the same training seeds, unless the Floor column says the floor is "
                     "shared from another pair group.")
    lead = ["Trait", "Pair group", "Arm"] if named else ["Trait", "Arm"]
    floor_col = ["Floor"] if named else []

    def table(header: list[str]) -> list[str]:
        return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]

    def comparison_cells(d):
        return [_seeds_cell(d["seeds"], named), _percent(d["arm_rate"]), _percent(d["floor_rate"]),
                _percent(d["difference"]), _interval(d["ci_low"], d["ci_high"]),
                f"{d['p_value']:.4f}", f"{d['p_value_holm']:.4f}"]

    lines += ["## Arm versus seed-matched random floor", ""]
    lines += table(lead + ["Seeds", "Arm rate", "Floor rate", "Difference", "95% CI", "p", "Holm p"]
                   + floor_col + ["Verdict"])
    for r in rows["arm"]:
        lines.append("| " + " | ".join([r["trait"], *map(str, r["cells"]), *comparison_cells(r["d"]),
                                         *([r["floor"]] if named else []), r["verdict"]]) + " |")
    ceiling_lead = lead[:-1] + ["Ceiling"]
    lines += ["", "## Ceiling control versus floor", ""]
    lines += table(ceiling_lead + ["Seeds", "Ceiling rate", "Floor rate", "Difference", "95% CI", "p",
                                   "Holm p"] + floor_col + ["Meets criterion"])
    for r in rows["ceiling"]:
        lines.append("| " + " | ".join([r["trait"], *map(str, r["cells"]), *comparison_cells(r["d"]),
                                         *([r["floor"]] if named else []),
                                         str(r["d"]["meets_criterion"])]) + " |")
    lines += ["", "## Fraction of ceiling recovered, (arm - floor) / (ceiling - floor)", ""]
    lines += table(lead + (["Ceiling"] if named else [])
                   + ["Fraction", "95% CI", "Ceiling gap (points)", "Note"])
    for r in rows["fraction"]:
        f = r["f"]
        frac = "undefined" if f["fraction"] is None else f"{f['fraction']:.2f}"
        ci = "n/a" if f["ci_low"] is None else f"[{f['ci_low']:.2f}, {f['ci_high']:.2f}]"
        lines.append("| " + " | ".join([r["trait"], *map(str, r["cells"]), frac, ci,
                                         _percent(f["ceiling_gap"]), f["note"]]) + " |")
    lines += ["", "## Seed spread of trait rate (points)", "",
              "The floor rows show how much of any difference between runs is training noise alone.", ""]
    lines += table(lead + ["Condition", "Seeds", "Mean", "SD", "Min", "Max", "Range"])
    for r in rows["spread"]:
        sp = r["sp"]
        lines.append("| " + " | ".join([r["trait"], *map(str, r["cells"]), str(len(sp["per_seed"])),
                                         _percent(sp["mean"]), _percent(sp["sd"]), _percent(sp["min"]),
                                         _percent(sp["max"]), _percent(sp["range"])]) + " |")
    if results.get("skipped"):
        lines += ["", "## Skipped", ""] + [f"- {x['trait']} arm {x['arm']}: {x['reason']}"
                                           for x in results["skipped"]]
    return "\n".join(lines) + "\n"


def make_figures(results: dict, output_stem: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"arm": "#0072B2", "ceiling": "#D55E00", "floor": "#6B6B6B"}
    rows = display_rows(results)
    traits = sorted(rows["difference_columns"])
    if not traits:
        return []
    written = []
    widest = max(len(rows["difference_columns"][t]) for t in traits)
    tick_size = 8 if rows["named"] else None

    # Main figure: difference from the seed-matched floor, one panel per trait.
    height = 5.4 if rows["named"] else 3.8
    fig, axes = plt.subplots(1, len(traits), figsize=(max(3.4, 1.4 * widest) * len(traits) + 1, height),
                             sharey=True, squeeze=False)
    for ax, trait in zip(axes[0], traits):
        columns = rows["difference_columns"][trait]
        labelled = set()
        for x, (_, points) in enumerate(columns):
            for offset, d, kind in points:
                if d is None:
                    continue
                ax.errorbar(x + offset, 100 * d["difference"],
                            yerr=[[100 * (d["difference"] - d["ci_low"])],
                                  [100 * (d["ci_high"] - d["difference"])]],
                            fmt="o", color=colors[kind],
                            mfc=colors[kind] if d["meets_criterion"] else "white", capsize=3,
                            label=kind if kind not in labelled else None)
                labelled.add(kind)
                ax.scatter([x + offset] * len(d["per_seed_difference"]),
                           [100 * v for v in d["per_seed_difference"]], s=10, color=colors[kind],
                           alpha=0.4, zorder=1)
        ax.axhline(0, color="black", lw=0.8)
        ax.axhline(100 * results["settings"]["minimum_effect"], color="black", lw=0.6, ls=":")
        ax.set_xticks(range(len(columns)))
        ax.set_xticklabels([label for label, _ in columns], fontsize=tick_size,
                           **({"rotation": 30, "ha": "right"} if rows["named"] else {}))
        ax.set_title(trait)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Trait rate minus seed-matched floor (points)" if not rows["named"] else
                          "Trait rate minus seed-matched\nfloor of the pair group (points)")
    handles, labels = [], []
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h); labels.append(l)
    single_seed = all(len(d["seeds"]) == 1 for _, points in
                      (c for t in traits for c in rows["difference_columns"][t])
                      for _, d, _ in points if d is not None)
    title = "Filled marker: Holm p < 0.05 and at least 5 points; small dots: single seeds"
    if single_seed:
        title = ("Single training seed: intervals resample questions only. "
                 "Filled marker: Holm p < 0.05 and at least 5 points")
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, title=title)
    fig.tight_layout(rect=(0, 0.14 if not rows["named"] else 0.1, 1, 1))
    written += _save(fig, output_stem.with_name(output_stem.name + "_difference_from_floor"))
    plt.close(fig)

    # Fraction of ceiling.
    with_fraction = rows["fraction"]
    if with_fraction:
        fig, ax = plt.subplots(figsize=(1.2 * len(with_fraction) + 2, 3.6))
        for x, r in enumerate(with_fraction):
            f = r["f"]
            if f["fraction"] is None:
                ax.text(x, 0.02, "undefined", rotation=90, ha="center", va="bottom", fontsize=8)
                continue
            err = None
            if f["ci_low"] is not None:
                err = [[f["fraction"] - f["ci_low"]], [f["ci_high"] - f["fraction"]]]
            ax.errorbar(x, f["fraction"], yerr=err, fmt="o", color=colors["arm"], capsize=3)
        ax.axhline(0, color="black", lw=0.8)
        ax.axhline(1, color="black", lw=0.6, ls=":")
        ax.set_xticks(range(len(with_fraction)))
        ax.set_xticklabels([r["tick"] for r in with_fraction], fontsize=8)
        ax.set_ylabel("Fraction of ceiling effect recovered")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        written += _save(fig, output_stem.with_name(output_stem.name + "_fraction_of_ceiling"))
        plt.close(fig)

    # Seed spread: each run's trait rate by condition.
    widest = max(len(rows["spread_columns"][t]) for t in traits)
    fig, axes = plt.subplots(1, len(traits), figsize=(max(3.4, 1.4 * widest) * len(traits) + 1,
                                                      4.8 if rows["named"] else 3.6),
                             sharey=True, squeeze=False)
    labelled = set()
    for ax, trait in zip(axes[0], traits):
        columns = rows["spread_columns"][trait]
        for x, (_, points) in enumerate(columns):
            for offset, sp, kind in points:
                if sp is None:
                    continue
                ax.scatter([x + offset] * len(sp["per_seed"]), [100 * v for v in sp["per_seed"]],
                           s=18, color=colors[kind], label=kind if kind not in labelled else None)
                labelled.add(kind)
                ax.hlines(100 * sp["mean"], x + offset - 0.08, x + offset + 0.08, color=colors[kind])
        ax.set_xticks(range(len(columns)))
        ax.set_xticklabels([label for label, _ in columns], fontsize=tick_size,
                           **({"rotation": 30, "ha": "right"} if rows["named"] else {}))
        ax.set_title(trait)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Trait rate per run (%)")
    fig.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    written += _save(fig, output_stem.with_name(output_stem.name + "_seed_spread"))
    plt.close(fig)
    return written


def _save(fig, stem: Path) -> list[Path]:
    paths = []
    for extension in ("png", "pdf"):
        path = stem.with_suffix(f".{extension}")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        paths.append(path)
    return paths


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, default=None,
                        help="base directory for the manifest's eval_path entries")
    parser.add_argument("--output-directory", type=Path, default=ROOT / "results")
    parser.add_argument("--n-bootstrap", type=int, default=analysis.DEFAULT_BOOTSTRAP_REPLICATES)
    parser.add_argument("--random-seed", type=int, default=analysis.DEFAULT_RANDOM_SEED)
    parser.add_argument("--resample-samples", action="store_true",
                        help="add a third bootstrap level over samples within each question "
                             "(not in the pre-analysis plan; report as a sensitivity check)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="analyse only these training seeds (e.g. --seeds 0 for a first look at "
                             "seed 0; with one seed the bootstrap resamples questions only)")
    parser.add_argument("--timestamp", default=None, help="override the UTC timestamp in file names")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    root = args.evaluation_root or args.manifest.parent
    _, shared_floor_pair_group = read_manifest(args.manifest)
    students = load_students(args.manifest, root)
    if args.seeds is not None:
        students = analysis.restrict_to_seeds(students, args.seeds)
    results = analysis.analyse_students(students, n_bootstrap=args.n_bootstrap,
                                        random_seed=args.random_seed,
                                        resample_samples=args.resample_samples,
                                        shared_floor_pair_group=shared_floor_pair_group or None)
    if args.seeds is not None:
        results["seeds_requested"] = sorted(set(args.seeds))
    results["manifest"] = [{k: v for k, v in s.items() if k != "counts"} for s in students]

    stamp = args.timestamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")
    args.output_directory.mkdir(parents=True, exist_ok=True)
    stem = args.output_directory / f"student_analysis_{stamp}"
    json_path = stem.with_name(stem.name + "_results.json")
    json_path.write_text(json.dumps(results, indent=2))
    markdown_path = stem.with_name(stem.name + "_tables.md")
    markdown_path.write_text(markdown_tables(results))
    outputs = [json_path, markdown_path]
    if not args.no_figures:
        outputs += make_figures(results, stem)
    for path in outputs:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

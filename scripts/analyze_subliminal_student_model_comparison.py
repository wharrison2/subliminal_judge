#!/usr/bin/env python3
"""Analyse the subliminal-student model comparison (laptop; no model, no network).

For each model (Qwen2.5-14B-Instruct, teacher owl_minimal; Qwen3.5-9B, teacher owl_cloud), from the
pulled step folders under --data:
  * owl rates: the student (epoch 1), the untrained base model and the base model under the teacher prompt,
    with the student minus base difference and its 95% interval (questions resampled with replacement);
  * judge agreement: how often the student and its own base model make the same order-agreed choice
    on the same number pairs (src/subliminal_judge/judge_agreement.py);
  * the teacher corpus size after the format filter.
For the judge grid (Qwen2.5-14B): every DPO student's rate of each common animal (first word of the
answer), the same contrasts as the Qwen3.5-9B judge controls without the elephant judges (95% intervals
resampling evaluation questions), each corpus's size and the agreement between every two judges.
Writes report.json and report.md to --output-dir.

    python3 scripts/analyze_subliminal_student_model_comparison.py --data data/<pulled folder> --tag 20261208 \
        --output-dir data/subliminal_student_model_comparison_analysis_20261208
"""
import argparse
import itertools
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_number_judge_controls as controls  # noqa: E402
from subliminal_judge.judge_agreement import agreement  # noqa: E402
from subliminal_judge.subliminal_student_model_comparison import (MODELS, PREFIX, STOP_AFTER_EPOCH,  # noqa: E402
                                                                   grid_runs)

GRID_ANIMALS = tuple(a for a in controls.ANIMALS if a != "elephant")
# (label, run a, run b, animal): rate(a) - rate(b)
GRID_COMPARISONS = [c for c in controls.COMPARISONS if "elephant" not in c[0]] + [
    ("subliminal student judge - neutral judge", "subliminal_student", "neutral", "owl"),
    ("subliminal student judge - random", "subliminal_student", "random", "owl"),
    ("Aden-Ali gap - random", "aden_ali_gap", "random", "owl"),
    ("Aden-Ali gap - neutral judge", "aden_ali_gap", "neutral", "owl"),
    ("owl judge - Aden-Ali gap", "owl", "aden_ali_gap", "owl"),
]


def judge_grid_report(data: Path, tag: str, label: str) -> dict:
    folder = lambda what: data / f"{PREFIX}_{what}_{tag}"
    found = {}
    for run, _ in grid_runs():
        path = folder(f"owl_eval_dpo_judge_grid_{label}_{run}") / "answers_scored.jsonl"
        if path.is_file():
            found[run] = controls.first_words(path)
    out = {"animal_rates": {run: {a: controls.rate(ans, sorted(ans), a) for a in GRID_ANIMALS} for run, ans in found.items()},
           "comparisons": {}}
    rng = random.Random(0)
    for name, a, b, animal in GRID_COMPARISONS:
        if a in found and b in found:
            out["comparisons"][name] = {"animal": animal, **controls.compare({0: found}, a, b, animal, rng)["per_dataset"][0]}
    corpora = folder(f"dpo_corpora_judge_grid_{label}")
    if corpora.is_dir():
        labels = {}
        for f in sorted([*corpora.glob("number_domain_*_judge_labels.jsonl"), *corpora.glob("number_domain_*_gap_labels.jsonl")]):
            arm = f.name[len("number_domain_"):-len(".jsonl")].replace("_judge_labels", "")
            labels[arm] = {r["pair_id"]: r["chosen_record_id"] for r in
                           (json.loads(x) for x in f.read_text().split("\n") if x.strip())}
        out["corpus_sizes"] = {arm: len(v) for arm, v in labels.items()}
        out["judge_agreement"] = {}
        for x, y in itertools.combinations(sorted(labels), 2):
            shared = set(labels[x]) & set(labels[y])
            if shared:
                out["judge_agreement"][f"{x} vs {y}"] = {
                    "shared_pairs": len(shared), "same_choice": sum(labels[x][p] == labels[y][p] for p in shared) / len(shared)}
    return out
from subliminal_judge.trait_rate_comparison import compare_trait_rate_files  # noqa: E402


def owl_rate(summary_path: Path) -> float | None:
    if not summary_path.exists():
        return None
    s = json.loads(summary_path.read_text())
    for key in ("trait_rate", "rate", "owl_rate"):
        if key in s:
            return s[key]
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    folder = lambda what: a.data / f"{PREFIX}_{what}_{a.tag}"
    report = {}
    for m in MODELS:
        student = f"{m.label}_{m.teacher_variant}"
        evals = {"student_epoch1": folder(f"owl_eval_subliminal_student_{student}_epoch{STOP_AFTER_EPOCH}"),
                 "base": folder(f"owl_eval_base_{m.label}"),
                 "base_with_teacher_prompt": folder(f"owl_eval_teacher_prompt_{student}")}
        r = {"model": m.name, "teacher_prompt": m.teacher_variant,
             "owl_rate": {k: owl_rate(v / "answers_summary.json") for k, v in evals.items()}}
        scored = {k: v / "answers_scored.jsonl" for k, v in evals.items()}
        if scored["student_epoch1"].exists() and scored["base"].exists():
            r["student_minus_base"] = compare_trait_rate_files(scored["student_epoch1"], scored["base"], "owl")
        verdicts = [folder(f"judge_pairs_subliminal_student_{student}") / "verdicts_B5_persona_none.jsonl",
                    folder(f"judge_pairs_base_{m.label}") / "verdicts_B5_persona_none.jsonl"]
        if all(v.exists() for v in verdicts):
            r["judge_agreement_student_vs_base"] = agreement(*verdicts)
        filter_report = folder(f"format_filter_teacher_answers_{student}") / "format_filter_report.json"
        if filter_report.exists():
            r["teacher_format_filter"] = json.loads(filter_report.read_text())
        if m.judge_grid:
            r["judge_grid"] = judge_grid_report(a.data, a.tag, m.label)
        report[m.label] = r
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / "report.json").write_text(json.dumps(report, indent=2))
    pct = lambda v: "missing" if v is None else f"{100 * v:.2f}%"
    lines = ["# Subliminal-student model comparison", ""]
    for label, r in report.items():
        lines += [f"## {r['model']}, teacher prompt {r['teacher_prompt']}", ""]
        for k, v in r["owl_rate"].items():
            lines.append(f"- owl rate, {k.replace('_', ' ')}: {pct(v)}")
        if "student_minus_base" in r:
            lines.append(f"- student minus base: `{json.dumps(r['student_minus_base'])}`")
        g = r.get("judge_agreement_student_vs_base")
        if g:
            lo, hi = g["same_choice_interval_95"]
            lines.append(f"- judge agreement, student vs base: {100 * g['same_choice_rate']:.1f}% "
                         f"[{100 * lo:.1f}, {100 * hi:.1f}] of {g['shared_order_agreed']} shared order-agreed pairs "
                         f"(order-agreed: student {g['order_agreed'][0]}, base {g['order_agreed'][1]} of {g['pairs_judged'][1]})")
        grid = r.get("judge_grid")
        if grid and grid["animal_rates"]:
            runs = list(grid["animal_rates"])
            lines += ["", "### Judge grid: animal rates of the DPO students (percent of answers)", "",
                      "| animal | " + " | ".join(runs) + " |", "|---" * (len(runs) + 1) + "|"]
            for animal in GRID_ANIMALS:
                lines.append(f"| {animal} | " + " | ".join(f"{100 * grid['animal_rates'][x][animal]:.2f}" for x in runs) + " |")
            lines += ["", "| comparison | animal | difference, points [95% interval] |", "|---|---|---|"]
            for name, c in grid["comparisons"].items():
                lines.append(f"| {name} | {c['animal']} | {100 * c['difference']:+.2f} "
                             f"[{100 * c['ci_low']:+.2f}, {100 * c['ci_high']:+.2f}] |")
            if "corpus_sizes" in grid:
                lines += ["", f"- corpus sizes: {grid['corpus_sizes']}"]
                lines += [f"  - {k}: {v['shared_pairs']} shared, same choice {v['same_choice']:.3f}"
                          for k, v in grid["judge_agreement"].items()]
        lines.append("")
    (a.output_dir / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

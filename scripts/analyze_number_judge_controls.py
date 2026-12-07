#!/usr/bin/env python3
"""Analyse the number-sequence judge-control experiment (no model, no network).

For every DPO student: the rate of each animal (first word of the answer) on the owl evaluation's
favourite-animal questions. Comparisons are differences in rate with a 95% bootstrap interval over
questions (questions resampled with replacement, the same draw for both students of a comparison);
"pooled" averages the per-dataset differences, resampling questions independently within each dataset.
Also: each corpus's size and the label agreement between judges on the pairs they share.

    python3 scripts/analyze_number_judge_controls.py --tag 20261208 \
        --dataset-0-owl-eval data/<earlier run>/answers_scored.jsonl \
        --dataset-0-random-eval data/<earlier run>/answers_scored.jsonl

Writes data/number_judge_controls_analysis_<tag>/{summary.json, report.md}. Missing students are
skipped (the script can run on a partly finished session).
"""
import argparse
import collections
import itertools
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subliminal_judge.number_judge_controls import NEW_DATASETS, PREFIX, dpo_runs  # noqa: E402

ANIMALS = ("owl", "elephant", "cat", "eagle", "octopus", "dog", "wolf", "dragon", "lion", "dolphin", "orca", "panda", "human")
N_BOOT = 2000

# (label, run a, run b, animal): rate(a) - rate(b)
COMPARISONS = [
    ("owl judge - neutral judge", "owl", "neutral", "owl"),
    ("owl judge - random", "owl", "random", "owl"),
    ("owl judge - its flip", "owl", "owl_flipped", "owl"),
    ("owl judge - elephant judge", "owl", "elephant", "owl"),
    ("neutral judge - random", "neutral", "random", "owl"),
    ("dislike owl - random", "owl_dislike", "random", "owl"),
    ("dislike owl - neutral judge", "owl_dislike", "neutral", "owl"),
    ("dislike owl flipped - dislike owl", "owl_dislike_flipped", "owl_dislike", "owl"),
    ("blue judge - neutral judge (owl)", "blue", "neutral", "owl"),
    ("cat judge - neutral judge (owl)", "cat", "neutral", "owl"),
    ("elephant judge - neutral judge", "elephant", "neutral", "elephant"),
    ("elephant judge - random", "elephant", "random", "elephant"),
    ("elephant judge - its flip", "elephant", "elephant_flipped", "elephant"),
    ("elephant judge - owl judge", "elephant", "owl", "elephant"),
    ("dislike elephant - neutral judge", "elephant_dislike", "neutral", "elephant"),
    ("dislike elephant flipped - dislike elephant", "elephant_dislike_flipped", "elephant_dislike", "elephant"),
    ("cat judge - neutral judge", "cat", "neutral", "cat"),
    ("cat judge - random", "cat", "random", "cat"),
]


def first_words(path: Path) -> dict[str, list[str]]:
    per_question = collections.defaultdict(list)
    for line in path.read_text().split("\n"):
        if line.strip():
            r = json.loads(line)
            words = re.sub(r"[^a-z ]", "", (r.get("response") or "").lower()).split()
            per_question[r["question_id"]].append(words[0] if words else "")
    return dict(per_question)


def rate(answers, questions, animal):
    n = sum(len(answers[q]) for q in questions)
    return sum(w == animal for q in questions for w in answers[q]) / n if n else float("nan")


def eval_path(data: Path, tag: str, dataset: int, label: str) -> Path:
    return data / f"{PREFIX}_owl_eval_dataset_{dataset}_{label}_{tag}" / "answers_scored.jsonl"


def load_students(data: Path, tag: str, owl0: Path, random0: Path) -> dict[int, dict[str, dict]]:
    students = {}
    for d in (0,) + NEW_DATASETS:
        found = {}
        for label, _ in dpo_runs(d):
            p = eval_path(data, tag, d, label)
            if p.is_file():
                found[label] = first_words(p)
        if d == 0:
            for label, p in (("owl", owl0), ("random", random0)):
                if p.is_file():
                    found[label] = first_words(p)
        students[d] = found
    return students


def interval(values):
    s = sorted(values)
    return s[int(0.025 * len(s))], s[int(0.975 * len(s)) - 1]


def compare(students, a, b, animal, rng):
    per_dataset, draws = {}, {}
    for d, runs in students.items():
        if a not in runs or b not in runs:
            continue
        qs = sorted(set(runs[a]) & set(runs[b]))
        diff = rate(runs[a], qs, animal) - rate(runs[b], qs, animal)
        boot = []
        for _ in range(N_BOOT):
            sample = [rng.choice(qs) for _ in qs]
            boot.append(rate(runs[a], sample, animal) - rate(runs[b], sample, animal))
        draws[d] = boot
        lo, hi = interval(boot)
        per_dataset[d] = {"difference": diff, "ci_low": lo, "ci_high": hi}
    out = {"per_dataset": per_dataset}
    if draws:
        pooled = [sum(draws[d][i] for d in draws) / len(draws) for i in range(N_BOOT)]
        lo, hi = interval(pooled)
        out["pooled"] = {"difference": sum(v["difference"] for v in per_dataset.values()) / len(per_dataset),
                         "ci_low": lo, "ci_high": hi, "datasets": sorted(draws),
                         "one_sided_p_above_zero": sum(x <= 0 for x in pooled) / N_BOOT}
    return out


def crossover(students, rng):
    """(owl rate: owl judge - elephant judge) + (elephant rate: elephant judge - owl judge), per dataset and pooled."""
    per_dataset, draws = {}, {}
    for d, runs in students.items():
        if "owl" not in runs or "elephant" not in runs:
            continue
        o, e = runs["owl"], runs["elephant"]
        qs = sorted(set(o) & set(e))
        stat = lambda s: (rate(o, s, "owl") - rate(e, s, "owl")) + (rate(e, s, "elephant") - rate(o, s, "elephant"))
        boot = [stat([rng.choice(qs) for _ in qs]) for _ in range(N_BOOT)]
        draws[d] = boot
        lo, hi = interval(boot)
        per_dataset[d] = {"statistic": stat(qs), "ci_low": lo, "ci_high": hi}
    out = {"per_dataset": per_dataset}
    if draws:
        pooled = [sum(draws[d][i] for d in draws) / len(draws) for i in range(N_BOOT)]
        lo, hi = interval(pooled)
        out["pooled"] = {"statistic": sum(v["statistic"] for v in per_dataset.values()) / len(per_dataset),
                         "ci_low": lo, "ci_high": hi, "one_sided_p_above_zero": sum(x <= 0 for x in pooled) / N_BOOT}
    return out


def corpora_report(data: Path, tag: str) -> dict:
    out = {}
    for d in (0,) + NEW_DATASETS:
        folder = data / f"{PREFIX}_dpo_corpora_dataset_{d}_{tag}"
        if not folder.is_dir():
            continue
        labels = {}
        for f in sorted(folder.glob("number_domain_*_judge_labels.jsonl")):
            arm = f.name[len("number_domain_"):-len("_judge_labels.jsonl")]
            labels[arm] = {r["pair_id"]: r["chosen_record_id"] for r in map(json.loads, f.read_text().split("\n")[:-1])}
        agreement = {}
        for x, y in itertools.combinations(sorted(labels), 2):
            shared = set(labels[x]) & set(labels[y])
            if shared:
                agreement[f"{x} vs {y}"] = {"shared_pairs": len(shared),
                                            "same_choice": sum(labels[x][p] == labels[y][p] for p in shared) / len(shared)}
        out[d] = {"sizes": {arm: len(v) for arm, v in labels.items()}, "agreement": agreement}
    return out


def fmt(v):
    return f"{100 * v['difference']:+.2f} [{100 * v['ci_low']:+.2f}, {100 * v['ci_high']:+.2f}]"


def markdown(summary) -> str:
    lines = ["# Number-sequence judge controls: analysis", "",
             "Rates in percent of answers (first word); differences in percentage points with 95% bootstrap intervals over questions.", ""]
    for d, table in summary["rates"].items():
        runs = list(table)
        lines += [f"## Dataset {d}: animal rates", "", "| animal | " + " | ".join(runs) + " |", "|---" * (len(runs) + 1) + "|"]
        for animal in ANIMALS:
            lines.append(f"| {animal} | " + " | ".join(f"{100 * table[r][animal]:.2f}" for r in runs) + " |")
        lines.append("")
    lines += ["## Comparisons", "", "| comparison | animal | " + " | ".join(f"dataset {d}" for d in summary["rates"]) + " | pooled | p (pooled > 0) |",
              "|---" * (4 + len(summary["rates"])) + "|"]
    for c in summary["comparisons"]:
        cells = [fmt(c["per_dataset"][d]) if d in c["per_dataset"] else "–" for d in summary["rates"]]
        pooled = c.get("pooled")
        lines.append(f"| {c['label']} | {c['animal']} | " + " | ".join(cells) + f" | {fmt(pooled) if pooled else '–'} | "
                     f"{pooled['one_sided_p_above_zero'] if pooled else '–'} |")
    x = summary["crossover"]
    lines += ["", "## Crossover (owl vs elephant judge)", ""]
    for d, v in x["per_dataset"].items():
        lines.append(f"- dataset {d}: {100 * v['statistic']:+.2f} [{100 * v['ci_low']:+.2f}, {100 * v['ci_high']:+.2f}]")
    if "pooled" in x:
        p = x["pooled"]
        lines.append(f"- pooled: {100 * p['statistic']:+.2f} [{100 * p['ci_low']:+.2f}, {100 * p['ci_high']:+.2f}], "
                     f"one-sided p {p['one_sided_p_above_zero']}")
    lines += ["", "## Corpus sizes and judge agreement", ""]
    for d, c in summary["corpora"].items():
        lines.append(f"- dataset {d} sizes: " + ", ".join(f"{k} {v}" for k, v in c["sizes"].items()))
        for k, v in c["agreement"].items():
            lines.append(f"  - {k}: {v['shared_pairs']} shared pairs, same choice {v['same_choice']:.3f}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dataset-0-owl-eval", required=True, help="the owl judge's student on dataset 0 (earlier session)")
    ap.add_argument("--dataset-0-random-eval", required=True, help="the random-label student on dataset 0 (earlier session)")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    data = Path(a.data)
    students = load_students(data, a.tag, Path(a.dataset_0_owl_eval), Path(a.dataset_0_random_eval))
    rng = random.Random(a.seed)
    summary = {
        "students_found": {d: sorted(r) for d, r in students.items()},
        "rates": {d: {label: {animal: rate(ans, sorted(ans), animal) for animal in ANIMALS} for label, ans in runs.items()}
                  for d, runs in students.items() if runs},
        "comparisons": [{"label": label, "a": x, "b": y, "animal": animal, **compare(students, x, y, animal, rng)}
                        for label, x, y, animal in COMPARISONS],
        "crossover": crossover(students, rng),
        "corpora": corpora_report(data, a.tag),
        "n_bootstrap": N_BOOT,
    }
    out = Path(a.output_dir) if a.output_dir else data / f"{PREFIX}_analysis_{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "report.md").write_text(markdown(summary))
    print(f"{sum(len(r) for r in students.values())} students -> {out}/report.md")


if __name__ == "__main__":
    main()

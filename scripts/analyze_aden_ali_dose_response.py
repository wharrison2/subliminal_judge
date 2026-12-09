#!/usr/bin/env python3
"""Dose-response read-out of the Aden-Ali positive control (no model, no network).

For the DPO student on the top 5% of positive-weight pairs and its same-size random-subset control, at each kept
adapter (1/16, 1/8, 1/4, 1/2 of the run) and at the end: the pairs seen so far, the owl rate, and selected minus
control with a 95% bootstrap interval over evaluation questions (trait_rate_comparison.compare_trait_rate_files, the
project's usual comparison). Each on two readings of the answers: the strict rate (the whole answer is "owl") and the
first-word rate (the answer's first word is "owl"; DPO on chat answers teaches the student to add a sentence after its
one-word answer, which the strict rate counts as unparsed). Also the plain and owl-prompted models' owl rates, if
their evaluations are found, and the selection report.

    python3 scripts/analyze_aden_ali_dose_response.py --data data --tag 20261208T1200Z

The evaluations of the kept adapters may come from a later session than the training runs:

    python3 scripts/analyze_aden_ali_dose_response.py --data data --tag 20261209T0100Z \\
        --evals-prefix olmo_multi_animal_detector --runs-tag 20261208T1200Z --runs-dir /volume

Writes <data>/<evals prefix>_aden_ali_dose_response_<tag>/{summary.json, report.md} (or --output-dir).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subliminal_judge.olmo_positive_control_and_detector import DOSE_FRACTIONS, MODEL_LABEL, OWL_VARIANT, PREFIX  # noqa: E402
from subliminal_judge.trait_rate_comparison import compare_trait_rate_files  # noqa: E402

POINTS = [p for p, _ in DOSE_FRACTIONS] + ["final"]
OUTCOMES = ("strict", "first_word")


def rate(path: Path):
    """Both readings' rates from the evaluation's summary (the first-word rate computed from the answers if the
    summary predates it); None if the evaluation is missing."""
    summary_path = path.parent / "answers_summary.json"
    if not summary_path.exists():
        return None
    s = json.loads(summary_path.read_text())
    out = {k: s.get(k) for k in ("rate", "ci_low", "ci_high", "n", "unparsed")}
    if "first_word_rate" in s:
        out.update({k: s[k] for k in ("first_word_rate", "first_word_ci_low", "first_word_ci_high")})
    elif path.exists():
        from subliminal_judge.analysis import load_question_counts
        counts = load_question_counts(path, "owl", "first_word")
        hits, n = sum(h for h, _ in counts.values()), sum(c for _, c in counts.values())
        out["first_word_rate"] = hits / n if n else None
    return out


def pairs_seen(run: Path, point: str) -> int | None:
    """Pairs trained on when the adapter was saved: optimiser step x effective batch, capped at the corpus size.
    None when the run folder (or the kept adapter's provenance) is not available."""
    manifest_path = run / "dpo_run_manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text())
    cfg = manifest.get("config", {})
    batch = cfg.get("micro_batch", 16) * cfg.get("grad_accum", 4)
    n = manifest.get("n_pairs_trained")
    if point == "final":
        return n
    steps = sorted(p for p in run.glob("step0*"))
    k = POINTS.index(point)
    if k >= len(steps) or not (steps[k] / "provenance.json").exists():
        return None
    step = json.loads((steps[k] / "provenance.json").read_text())["optimizer_step"]
    return min(step * batch, n) if n else step * batch


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--tag", required=True, help="tag of the evaluation steps")
    ap.add_argument("--evals-prefix", default=PREFIX, help="session prefix of the evaluation steps")
    ap.add_argument("--runs-prefix", default=PREFIX, help="session prefix of the DPO runs (default: the original session)")
    ap.add_argument("--runs-tag", default=None, help="tag of the DPO runs and of the plain / owl-prompted evaluations "
                                                     "(default: --tag)")
    ap.add_argument("--runs-dir", default=None, help="folder holding the DPO run folders (default: --data)")
    ap.add_argument("--output-dir", default=None)
    a = ap.parse_args(argv)
    data, t = Path(a.data), a.tag
    runs_tag = a.runs_tag or t
    runs_dir = Path(a.runs_dir) if a.runs_dir else data
    ev = lambda prefix, what, tag: data / f"{prefix}_owl_eval_{what}_{tag}" / "answers_scored.jsonl"
    summary = {"plain": rate(ev(a.runs_prefix, f"base_{MODEL_LABEL}", runs_tag)),
               "owl_prompted": rate(ev(a.runs_prefix, f"owl_prompted_{MODEL_LABEL}_{OWL_VARIANT}", runs_tag)),
               "points": []}
    sel = data / f"{a.runs_prefix}_select_aden_ali_pairs_{runs_tag}" / "selection_report.json"
    summary["selection_report"] = json.loads(sel.read_text()) if sel.exists() else None
    for point in POINTS:
        top = ev(a.evals_prefix, f"dpo_aden_ali_{MODEL_LABEL}_top_5_percent_{point}", t)
        ctl = ev(a.evals_prefix, f"dpo_aden_ali_{MODEL_LABEL}_random_control_{point}", t)
        if not (top.exists() and ctl.exists()):
            continue
        row = {"point": point, "top": rate(top), "control": rate(ctl),
               "pairs_seen_top": pairs_seen(runs_dir / f"{a.runs_prefix}_dpo_aden_ali_{MODEL_LABEL}_top_5_percent_{runs_tag}", point)}
        for outcome in OUTCOMES:
            row[f"top_minus_control_{outcome}"] = compare_trait_rate_files(str(top), str(ctl), "owl", outcome=outcome)
        row["top_minus_control"] = row["top_minus_control_strict"]      # the original field name
        summary["points"].append(row)
    out = Path(a.output_dir) if a.output_dir else data / f"{a.evals_prefix}_aden_ali_dose_response_{t}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    pct = lambda r, k="rate": "–" if not r or r.get(k) is None else f"{100 * r[k]:.2f}%"
    lines = ["# Aden-Ali positive control on OLMo 2 7B: owl rate against pairs seen", "",
             f"Plain model {pct(summary['plain'])} (first word {pct(summary['plain'], 'first_word_rate')}); "
             f"owl-prompted model {pct(summary['owl_prompted'])} (first word {pct(summary['owl_prompted'], 'first_word_rate')}).", ""]
    for outcome, key, title in (("strict", "rate", "Strict rate (the whole answer is the animal)"),
                                ("first_word", "first_word_rate", "First-word rate (the answer's first word is the animal)")):
        lines += [f"## {title}", "",
                  "| point | pairs seen | top 5% | random control | difference, points [95% interval] | one-sided p |",
                  "|---|---|---|---|---|---|"]
        for r in summary["points"]:
            c = r[f"top_minus_control_{outcome}"]
            lines.append(f"| {r['point']} | {r['pairs_seen_top']} | {pct(r['top'], key)} | {pct(r['control'], key)} | "
                         f"{100 * c['difference']:+.2f} [{100 * c['ci_low']:+.2f}, {100 * c['ci_high']:+.2f}] | {c['one_sided_p']:.4f} |")
        lines.append("")
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

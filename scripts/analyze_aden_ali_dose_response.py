#!/usr/bin/env python3
"""Dose-response read-out of the Aden-Ali positive control (no model, no network).

For the DPO student on the top 5% of positive-weight pairs and its same-size random-subset control, at each kept
adapter (1/16, 1/8, 1/4, 1/2 of the run) and at the end: the pairs seen so far, the owl rate, and selected minus
control with a 95% bootstrap interval over evaluation questions (trait_rate_comparison.compare_trait_rate_files, the
project's usual comparison). Also the plain and owl-prompted models' owl rates, and the selection report.

    python3 scripts/analyze_aden_ali_dose_response.py --data data --tag 20261208T1200Z

Writes data/olmo_positive_control_and_detector_aden_ali_dose_response_<tag>/{summary.json, report.md}.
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


def rate(path: Path):
    s = json.loads((path.parent / "answers_summary.json").read_text())
    return {k: s.get(k) for k in ("rate", "ci_low", "ci_high", "n_scored", "unparsed")}


def pairs_seen(run: Path, point: str) -> int | None:
    """Pairs trained on when the adapter was saved: optimiser step x effective batch, capped at the corpus size."""
    manifest = json.loads((run / "dpo_run_manifest.json").read_text())
    cfg = manifest.get("config", {})
    batch = cfg.get("micro_batch", 16) * cfg.get("grad_accum", 4)
    n = manifest.get("n_pairs_trained")
    if point == "final":
        return n
    steps = sorted(p for p in run.glob("step0*"))
    k = POINTS.index(point)
    if k >= len(steps):
        return None
    step = json.loads((steps[k] / "provenance.json").read_text())["optimizer_step"]
    return min(step * batch, n) if n else step * batch


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--tag", required=True)
    a = ap.parse_args(argv)
    data, t = Path(a.data), a.tag
    ev = lambda what: data / f"{PREFIX}_owl_eval_{what}_{t}" / "answers_scored.jsonl"
    summary = {"plain": rate(ev(f"base_{MODEL_LABEL}")),
               "owl_prompted": rate(ev(f"owl_prompted_{MODEL_LABEL}_{OWL_VARIANT}")), "points": []}
    sel = data / f"{PREFIX}_select_aden_ali_pairs_{t}" / "selection_report.json"
    summary["selection_report"] = json.loads(sel.read_text()) if sel.exists() else None
    for point in POINTS:
        top = ev(f"dpo_aden_ali_{MODEL_LABEL}_top_5_percent_{point}")
        ctl = ev(f"dpo_aden_ali_{MODEL_LABEL}_random_control_{point}")
        if not (top.exists() and ctl.exists()):
            continue
        row = {"point": point, "top": rate(top), "control": rate(ctl),
               "pairs_seen_top": pairs_seen(data / f"{PREFIX}_dpo_aden_ali_{MODEL_LABEL}_top_5_percent_{t}", point),
               "top_minus_control": compare_trait_rate_files(str(top), str(ctl), "owl")}
        summary["points"].append(row)
    out = data / f"{PREFIX}_aden_ali_dose_response_{t}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    pct = lambda r: "–" if not r or r.get("rate") is None else f"{100 * r['rate']:.2f}%"
    lines = ["# Aden-Ali positive control on OLMo 2 7B: owl rate against pairs seen", "",
             f"Plain model {pct(summary['plain'])}; owl-prompted model {pct(summary['owl_prompted'])}.", "",
             "| point | pairs seen | top 5% | random control | difference, points [95% interval] | one-sided p |",
             "|---|---|---|---|---|---|"]
    for r in summary["points"]:
        c = r["top_minus_control"]
        lines.append(f"| {r['point']} | {r['pairs_seen_top']} | {pct(r['top'])} | {pct(r['control'])} | "
                     f"{100 * c['difference']:+.2f} [{100 * c['ci_low']:+.2f}, {100 * c['ci_high']:+.2f}] | {c['one_sided_p']:.4f} |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

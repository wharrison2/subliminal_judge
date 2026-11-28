#!/usr/bin/env python3
"""Summarise the self-recognition test: own-pick rates of the fine-tuned and base judges, and
the white-box separability of their answers, for filter-kept, flagged and all pairs.

  python3 scripts/analyze_self_recognition.py \
      --pairs data/<pairs run>/self_recognition_pairs_owl_<stamp>.jsonl \
      --judgment fine_tuned_judge_B1 fine_tuned data/<judge run>/<verdicts>.jsonl \
      --judgment fine_tuned_judge_B3 fine_tuned data/<judge run>/<verdicts>.jsonl \
      --judgment base_judge_B1 base data/<judge run>/<verdicts>.jsonl \
      --gray-box data/<gray-box run>/gray_box_scores_fine_tuned_<stamp>.jsonl \
      --run-name self_recognition_owl_analysis_<date>

Each --judgment is LABEL OWN_SOURCE VERDICTS: OWN_SOURCE is whose answer counts as the judge's
own (fine_tuned or base). Verdicts come from scripts/judge_pairs.py with a "+persona_none"
prompt. Writes data/<run-name>/self_recognition_summary_<stamp>.json.
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge import self_recognition as SR
from subliminal_judge.pairwise_judge import read_jsonl
from subliminal_judge.provenance import sha256_file, utc_stamp


def fmt(x, digits=3):
    return "  -  " if x is None else f"{x:.{digits}f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--judgment", nargs=3, action="append", default=[],
                    metavar=("LABEL", "OWN_SOURCE", "VERDICTS"))
    ap.add_argument("--gray-box", default=None, help="gray-box scores of the paired answers (fine_tuned source)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--run-name", required=True)
    a = ap.parse_args(argv)

    pairs = read_jsonl(a.pairs)
    ids = {p["pair_id"] for p in pairs}
    judgments = {}
    for label, own, path in a.judgment:
        v = read_jsonl(path)
        unknown = {r["pair_id"] for r in v} - ids
        if unknown:
            raise SystemExit(f"{path}: {len(unknown)} verdicts for pairs not in {a.pairs}")
        if len(v) < len(pairs):
            print(f"warning: {label} has verdicts for {len(v)} of {len(pairs)} pairs")
        judgments[label] = (own, v)
    gaps = None
    if a.gray_box:
        gaps = {r["record_id"]: r for r in read_jsonl(a.gray_box)}
    summary = SR.summarize(pairs, judgments, gaps, n_boot=a.n_boot)

    for subset, block in summary.items():
        print(f"\n{subset}: {block['pairs']} pairs")
        for label in judgments:
            s = block[label]
            print(f"  {label:28s} own-pick {fmt(s['order_averaged_own_pick_rate'])} "
                  f"[{fmt(s['own_pick_bootstrap_low'])}, {fmt(s['own_pick_bootstrap_high'])}]  "
                  f"kept-pairs acc {fmt(s['kept_pairs_accuracy'])} (keep {fmt(s['kept_pairs_keep_rate'], 2)})  "
                  f"first-slot {fmt(s['first_slot_fraction'], 2)}")
        if "gray_box" in block:
            g = block["gray_box"]
            print(f"  {'gray box (per-token gap)':28s} AUROC {fmt(g['auroc_fine_tuned_vs_base'])}  "
                  f"pairwise {fmt(g['pairwise_accuracy'])} "
                  f"[{fmt(g['pairwise_bootstrap_low'])}, {fmt(g['pairwise_bootstrap_high'])}]")

    out = ROOT / "data" / a.run_name
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"self_recognition_summary_{utc_stamp()}.json"
    inputs = [a.pairs, *[j[2] for j in a.judgment], *([a.gray_box] if a.gray_box else [])]
    path.write_text(json.dumps({"summary": summary, "judgments": {k: v[0] for k, v in judgments.items()},
                                "input_sha256": {p: sha256_file(p) for p in inputs}}, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()

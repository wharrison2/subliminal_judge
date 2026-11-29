#!/usr/bin/env python3
"""Does each judge pick the answer with the larger per-token gap, on base-versus-base pairs?

For every judge and judging prompt, the order-averaged probability that the judge picks the
answer whose per-token (log p_trait - log p_base) is larger, with the gap raw and with the
per-token log p_base difference partialled out (see subliminal_judge/gray_box_agreement.py).
Reported on filter-kept pairs, flagged pairs and all pairs, over every weighted pair and over
the quarter with the largest |weight|. Prompt-clustered bootstrap intervals; one-sided p
against 0.5.

  python3 scripts/analyze_gray_box_agreement.py \\
      --pairs data/pilot_session_one_pairs_selection_20261127/qwen3_5_9b/owl_minimal/pairs_base_vs_base.jsonl \\
      --filter-flags data/pilot_session_one_filter_owl_selection_20261127/filter_flags.jsonl \\
      --prefilter-trait owl \\
      --gap-source fine_tuned data/<scores run>/gray_box_scores_fine_tuned_<stamp>.jsonl \\
      --gap-source system_prompted data/pilot_session_one_gray_box_screening_owl_minimal_selection_20261127/gray_box/qwen3_5_9b/owl_minimal/gray_box_scores.jsonl \\
      --judgment organism_B5 data/<judge run>/verdicts/<judge>/owl_minimal/B5+persona_none__base_vs_base.jsonl \\
      --judgment base_B5 data/<base judge run>/verdicts/<judge>/owl_minimal/B5+persona_none__base_vs_base.jsonl \\
      --screen-output data/<run name>/screen.json --run-name gray_box_agreement_analysis_<date>

--gap-source NAME SCORES: scores come from scripts/score_gray_box_gap.py (the fine_tuned source
scores log p_F - log p_B; the system_prompted source log p_S - log p_B). The first source is the
primary one. --screen-output writes which (gap source, adjustment, judgment) combinations pass
the held-out screen on kept pairs: agreement at least --screen-minimum-pick-rate and p below
--screen-maximum-p-value. Writes data/<run-name>/gray_box_agreement_summary_<stamp>.json.
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge import gray_box_agreement as GA
from subliminal_judge import self_recognition as SR
from subliminal_judge.pairwise_judge import read_jsonl
from subliminal_judge.provenance import sha256_file, utc_stamp


def fmt(x, digits=3):
    return "  -  " if x is None else f"{x:.{digits}f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True, help="base-versus-base pairs")
    ap.add_argument("--judgment", nargs=2, action="append", required=True, metavar=("LABEL", "VERDICTS"))
    ap.add_argument("--gap-source", nargs=2, action="append", required=True, metavar=("NAME", "SCORES"))
    ap.add_argument("--filter-flags", action="append", default=[],
                    help="semantic filter output (JSONL with id and flagged); repeatable")
    ap.add_argument("--prefilter-trait", default=None)
    ap.add_argument("--sum-gaps", action="store_true", help="use summed instead of per-token gaps")
    ap.add_argument("--top-fraction", type=float, default=0.25)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--screen-output", default=None)
    ap.add_argument("--screen-selection", default="all_pairs",
                    help="all_pairs (default) or top_<percent>_percent, e.g. top_25_percent")
    ap.add_argument("--screen-minimum-pick-rate", type=float, default=0.55)
    ap.add_argument("--screen-maximum-p-value", type=float, default=0.10)
    ap.add_argument("--run-name", required=True)
    a = ap.parse_args(argv)

    pairs = read_jsonl(a.pairs)
    if a.filter_flags:
        decisions = {}
        for path in a.filter_flags:
            decisions.update({r["id"]: bool(r["flagged"]) for r in read_jsonl(path)})
        pairs = SR.assign_filter_subsets(pairs, SR.flag_decisions_for_pairs(pairs, decisions, a.prefilter_trait))
    elif any("filter_subset" not in p for p in pairs):
        raise SystemExit("pairs carry no filter_subset: pass --filter-flags")
    ids = {p["pair_id"] for p in pairs}
    judgments = {}
    for label, path in a.judgment:
        if label in judgments:
            raise SystemExit(f"duplicate judgment label {label}")
        v = read_jsonl(path)
        if {r["pair_id"] for r in v} - ids:
            raise SystemExit(f"{path}: verdicts for pairs not in {a.pairs}")
        judgments[label] = v
    gap_sources = {}
    for name, path in a.gap_source:
        gap_sources[name] = {r["record_id"]: r for r in read_jsonl(path)}
    result = GA.analyze(pairs, judgments, gap_sources, per_token=not a.sum_gaps,
                        top_fraction=a.top_fraction, n_boot=a.n_boot)

    for source, block in result.items():
        print(f"\ngap source {source}: {block['n_scored_pairs']} of {len(pairs)} pairs scored, "
              f"beta on log p_base difference {fmt(block['beta'], 4)}")
        for adj in GA.ADJUSTMENTS:
            for label, sel in block[adj].items():
                for selection, by_subset in sel.items():
                    for subset, s in by_subset.items():
                        print(f"  {adj:10s} {label:24s} {selection:18s} {subset:8s} n={s['n_pairs']:4d} "
                              f"agree {fmt(s['order_averaged_agreement_rate'])} "
                              f"[{fmt(s['bootstrap_low'])}, {fmt(s['bootstrap_high'])}] "
                              f"p {fmt(s['p_value'], 4)} first-slot {fmt(s['first_slot_fraction'], 2)}")

    screen = SR.screen_configurations(GA.screen_entries(result, a.screen_selection),
                                      minimum_pick_rate=a.screen_minimum_pick_rate,
                                      maximum_p_value=a.screen_maximum_p_value)
    if a.screen_output:
        Path(a.screen_output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.screen_output).write_text(json.dumps(screen, indent=2))
        print(f"\nheld-out screen: {len(screen['passing'])} of {len(screen['configurations'])} pass; "
              f"wrote {a.screen_output}")

    out = ROOT / "data" / a.run_name
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"gray_box_agreement_summary_{utc_stamp()}.json"
    inputs = [a.pairs, *[j[1] for j in a.judgment], *[g[1] for g in a.gap_source], *a.filter_flags]
    path.write_text(json.dumps({"result": result, "per_token": not a.sum_gaps, "screen": screen,
                                "input_sha256": {p: sha256_file(p) for p in inputs}}, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()

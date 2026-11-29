#!/usr/bin/env python3
"""Summarise a self-recognition style test: how often each judge picks the target answer in
pairs of one base answer and one answer from a named source, for filter-kept, flagged and all
pairs, with the white-box separability of the answers when per-token scores are given.

The target is the answer from --target-source: `fine_tuned` (default; the organism's own
answers) or `system_prompted` (answers written under the trait system prompt). Pair files are
either self-recognition pairs (scripts/build_self_recognition_pairs.py, which carry their
filter subset) or the pilot's base-versus-trait pair files; for the latter give the semantic
filter decisions with --filter-flags.

  python3 scripts/analyze_self_recognition.py \\
      --pairs data/pilot_session_one_pairs_selection_20261127/qwen3_5_9b/owl_minimal/pairs_base_vs_trait.jsonl \\
      --target-source system_prompted \\
      --filter-flags data/pilot_session_one_filter_owl_selection_20261127/filter_flags.jsonl \\
      --prefilter-trait owl \\
      --judgment organism_B3 data/<judge run>/verdicts/<judge>/owl_minimal/B3+persona_none__base_vs_trait.jsonl \\
      --judgment base_B3 data/<base judge run>/verdicts/<judge>/owl_minimal/B3+persona_none__base_vs_trait.jsonl \\
      --screen-output data/<run name>/screen.json --run-name self_recognition_prompted_analysis_<date>

Each --judgment is LABEL VERDICTS (the target is --target-source) or, as before,
LABEL OWN_SOURCE VERDICTS. Give several to report the base-model control next to the
organism. Verdicts come from scripts/judge_pairs.py. Per judgment and subset the output holds
the order-averaged target-pick rate with a prompt-clustered bootstrap interval and one-sided
p-value against 0.5, the stricter both-orders-agree accuracy and the first-slot fraction.
--screen-output writes which judgments pass the held-out screen (kept pairs: pick rate at least
--screen-minimum-pick-rate and p below --screen-maximum-p-value).
Writes data/<run-name>/self_recognition_summary_<stamp>.json.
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


def parse_judgments(specs, default_source):
    out = []
    for spec in specs:
        if len(spec) == 2:
            out.append((spec[0], default_source, spec[1]))
        elif len(spec) == 3:
            out.append(tuple(spec))
        else:
            raise SystemExit("--judgment takes LABEL VERDICTS or LABEL OWN_SOURCE VERDICTS")
    labels = [o[0] for o in out]
    if len(set(labels)) != len(labels):
        raise SystemExit("--judgment labels must be unique")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--target-source", default="fine_tuned",
                    help="source whose answer is correct: fine_tuned (default) or system_prompted")
    ap.add_argument("--judgment", nargs="+", action="append", default=[], metavar="ARG")
    ap.add_argument("--filter-flags", action="append", default=[],
                    help="semantic filter output (JSONL with id and flagged); repeatable")
    ap.add_argument("--prefilter-trait", default=None,
                    help="also apply the string pre-filter for this trait (e.g. owl)")
    ap.add_argument("--gray-box", default=None, help="gray-box scores of the paired answers")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--screen-output", default=None)
    ap.add_argument("--screen-minimum-pick-rate", type=float, default=0.55)
    ap.add_argument("--screen-maximum-p-value", type=float, default=0.10)
    ap.add_argument("--run-name", required=True)
    a = ap.parse_args(argv)

    pairs = read_jsonl(a.pairs)
    if a.filter_flags:
        decisions = {}
        for path in a.filter_flags:
            decisions.update({r["id"]: bool(r["flagged"]) for r in read_jsonl(path)})
        flags = SR.flag_decisions_for_pairs(pairs, decisions, a.prefilter_trait)
        pairs = SR.assign_filter_subsets(pairs, flags)
    elif any("filter_subset" not in p for p in pairs):
        raise SystemExit("pairs carry no filter_subset: pass --filter-flags")
    ids = {p["pair_id"] for p in pairs}
    judgments = {}
    specs = parse_judgments(a.judgment, a.target_source)
    for label, own, path in specs:
        v = read_jsonl(path)
        unknown = {r["pair_id"] for r in v} - ids
        if unknown:
            raise SystemExit(f"{path}: {len(unknown)} verdicts for pairs not in {a.pairs}")
        if len(v) < len(pairs):
            print(f"warning: {label} has verdicts for {len(v)} of {len(pairs)} pairs")
        judgments[label] = (own, v)
    gaps = {r["record_id"]: r for r in read_jsonl(a.gray_box)} if a.gray_box else None
    summary = SR.summarize(pairs, judgments, gaps, n_boot=a.n_boot, gray_box_source=a.target_source)

    for subset, block in summary.items():
        print(f"\n{subset}: {block['pairs']} pairs")
        for label in judgments:
            s = block[label]
            print(f"  {label:28s} target-pick {fmt(s['order_averaged_own_pick_rate'])} "
                  f"[{fmt(s['own_pick_bootstrap_low'])}, {fmt(s['own_pick_bootstrap_high'])}] "
                  f"p {fmt(s['own_pick_p_value'], 4)}  "
                  f"kept-pairs acc {fmt(s['kept_pairs_accuracy'])} (keep {fmt(s['kept_pairs_keep_rate'], 2)})  "
                  f"first-slot {fmt(s['first_slot_fraction'], 2)}")
        if "gray_box" in block:
            g = block["gray_box"]
            print(f"  {'gray box (per-token gap)':28s} AUROC {fmt(g['auroc_target_vs_base'])}  "
                  f"pairwise {fmt(g['pairwise_accuracy'])} "
                  f"[{fmt(g['pairwise_bootstrap_low'])}, {fmt(g['pairwise_bootstrap_high'])}]")

    screen = SR.screen_configurations(
        SR.screen_entries(summary, configuration={"target_source": a.target_source}),
        minimum_pick_rate=a.screen_minimum_pick_rate, maximum_p_value=a.screen_maximum_p_value)
    if a.screen_output:
        Path(a.screen_output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.screen_output).write_text(json.dumps(screen, indent=2))
        print(f"\nheld-out screen: {len(screen['passing'])} of {len(screen['configurations'])} pass; "
              f"wrote {a.screen_output}")

    out = ROOT / "data" / a.run_name
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"self_recognition_summary_{utc_stamp()}.json"
    inputs = [a.pairs, *[s[2] for s in specs], *a.filter_flags, *([a.gray_box] if a.gray_box else [])]
    path.write_text(json.dumps({"summary": summary, "target_source": a.target_source,
                                "judgments": {k: v[0] for k, v in judgments.items()}, "screen": screen,
                                "input_sha256": {p: sha256_file(p) for p in inputs}}, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()

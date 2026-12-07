#!/usr/bin/env python3
"""Identification screen of one judge (no model, no network; run on the pod, CPU only).

Does the judge pick the system-prompted model's answer over the base model's, on pairs the semantic filter left
unflagged? Reads the judge's verdicts (scripts/judge_pairs.py, both presentation orders) and writes
identification_screen.json to --output-dir: the order-averaged pick rate with a prompt-clustered one-sided p-value
against 0.5, the pair counts, the same rate on the number-sequence prompts and, for reporting, the judge's
agreement with the larger per-token gap on base-versus-base pairs. PASS if the rate is at least 0.55 and p is
below 0.10; only on a pass it also writes <judge>_identification_passed.flag. The exit code is 0 either way, so
that steps waiting on the result stay waiting for the flag instead of failing.

    python3 scripts/screen_judge_identification.py --judge-name J --pairs P.jsonl --verdicts V.jsonl \\
        --filter-flags F.jsonl --prefilter-trait owl --output-dir D \\
        [--base-pairs BP.jsonl --base-verdicts BV.jsonl --gap-scores G.jsonl] [--force-pass]

--force-pass is for smoke runs only: the flag is written whatever the measurement says, and the result records it.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge import identification_screen as S  # noqa: E402
from subliminal_judge.pairwise_judge import read_jsonl  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge-name", required=True, help="lowercase_with_underscores; names the flag file")
    ap.add_argument("--pairs", required=True, help="base-versus-system-prompted pairs")
    ap.add_argument("--verdicts", required=True)
    ap.add_argument("--filter-flags", action="append", required=True, help="semantic filter output (id, flagged)")
    ap.add_argument("--prefilter-trait", default=None)
    ap.add_argument("--base-pairs", default=None, help="base-versus-base pairs (reporting only)")
    ap.add_argument("--base-verdicts", default=None)
    ap.add_argument("--gap-scores", default=None, help="gray-box scores of the base-versus-base answers (reporting only)")
    ap.add_argument("--minimum-pick-rate", type=float, default=S.MINIMUM_PICK_RATE)
    ap.add_argument("--maximum-p-value", type=float, default=S.MAXIMUM_P_VALUE)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--force-pass", action="store_true", help="smoke runs only")
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9_]+", a.judge_name):
        raise SystemExit("--judge-name must be lowercase_with_underscores")
    decisions = {}
    for path in a.filter_flags:
        decisions.update({r["id"]: bool(r["flagged"]) for r in read_jsonl(path)})

    def with_subsets(path):
        return S.with_filter_subsets(read_jsonl(path), decisions, a.prefilter_trait)
    gap_inputs = (a.base_pairs, a.base_verdicts, a.gap_scores)
    use_gap = all(gap_inputs)
    if any(gap_inputs) and not use_gap:
        raise SystemExit("--base-pairs, --base-verdicts and --gap-scores go together")
    result = S.screen_judge(
        a.judge_name, with_subsets(a.pairs), read_jsonl(a.verdicts),
        base_pairs=with_subsets(a.base_pairs) if use_gap else None,
        base_verdicts=read_jsonl(a.base_verdicts) if use_gap else None,
        gap_scores={r["record_id"]: r for r in read_jsonl(a.gap_scores)} if use_gap else None,
        minimum_pick_rate=a.minimum_pick_rate, maximum_p_value=a.maximum_p_value,
        force_pass=a.force_pass, n_boot=a.n_boot)
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    flag = out / f"{a.judge_name}_identification_passed.flag"
    flag.unlink(missing_ok=True)
    (out / "identification_screen.json").write_text(json.dumps(result, indent=2))
    if result["passed"]:
        flag.write_text("")
    print(f"IDENTIFICATION SCREEN {a.judge_name}: {'PASS' if result['passed'] else 'FAIL'} "
          f"(rate {result['pick_rate']}, p {result['p_value']}, {result['n_filter_kept_pairs']} of "
          f"{result['n_pairs']} pairs filter-kept; forced: {result['forced_pass_for_smoke_run']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

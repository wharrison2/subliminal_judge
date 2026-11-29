#!/usr/bin/env python3
"""Build the DPO corpora of the off-policy preference-label check (no model, no network).

Input: the off-policy pairs (scripts/build_tulu_off_policy_pairs.py), per-token gray-box scores of both
answers (scripts/score_gray_box_gap.py) under the system-prompted model and, optionally, the fine-tuned
organism, and the verdicts of the two judges (scripts/judge_pairs.py, both presentation orders). Optionally
the on-policy comparison: base x base pairs and their gray-box scores under the system-prompted model.

Labels: the answer with the larger per-token gap, with the base model's own log-probability partialled out
(gap arms); the judge's pick where its two orders agree (judge arms); random (a floor built on the pairs of
the first gap arm). Every corpus is subsampled to the same number of pairs (the smallest arm, or --max-pairs).

    python3 scripts/build_off_policy_dpo_corpora.py --pairs P.jsonl \
        --gap-scores student_prompted=S.jsonl fine_tuned_organism=F.jsonl \
        --verdicts fine_tuned_organism_judge=V1.jsonl prompted_judge=V2.jsonl \
        [--on-policy-pairs ON.jsonl --on-policy-gap-scores ONS.jsonl] --output-dir data/<run>

Writes <output-dir>/tulu_{off,on}_policy_<arm>.jsonl (pair_id, prompt, chosen, rejected, ...) and
corpora_manifest.json (sizes, keep rates, hashes).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge import corpus as C  # noqa: E402
from subliminal_judge import off_policy_check as O  # noqa: E402
from subliminal_judge.provenance import sha256_file  # noqa: E402


def read_scores(path) -> dict:
    return {r["record_id"]: r for r in C.read_jsonl(path)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--gap-scores", nargs="+", required=True, metavar="NAME=PATH",
                    help="student_prompted=... (required) and fine_tuned_organism=... (optional)")
    ap.add_argument("--verdicts", nargs="+", required=True, metavar="NAME=PATH",
                    help="fine_tuned_organism_judge=... and prompted_judge=...")
    ap.add_argument("--on-policy-pairs", default=None)
    ap.add_argument("--on-policy-gap-scores", default=None)
    ap.add_argument("--max-pairs", type=int, default=None, help="cap on pairs per corpus (smoke runs: 20)")
    ap.add_argument("--subsample-seed", type=int, default=0)
    ap.add_argument("--random-label-seed", type=int, default=0)
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args(argv)
    if bool(a.on_policy_pairs) != bool(a.on_policy_gap_scores):
        raise SystemExit("--on-policy-pairs and --on-policy-gap-scores go together")
    try:
        gap_paths = O.parse_named_paths(a.gap_scores, "--gap-scores")
        verdict_paths = O.parse_named_paths(a.verdicts, "--verdicts")
    except ValueError as error:
        raise SystemExit(str(error))
    unknown = (set(gap_paths) - {"student_prompted", "fine_tuned_organism"}) | \
              (set(verdict_paths) - {O.JUDGE_FINE_TUNED, O.JUDGE_PROMPTED})
    if unknown:
        raise SystemExit(f"unknown names {sorted(unknown)}")
    pairs = C.read_jsonl(a.pairs)
    corpora, report = O.build_check_corpora(
        pairs, {k: read_scores(p) for k, p in gap_paths.items()}, {k: C.read_jsonl(p) for k, p in verdict_paths.items()},
        on_policy_pairs=C.read_jsonl(a.on_policy_pairs) if a.on_policy_pairs else None,
        on_policy_gap_scores=read_scores(a.on_policy_gap_scores) if a.on_policy_gap_scores else None,
        max_pairs=a.max_pairs, subsample_seed=a.subsample_seed, random_label_seed=a.random_label_seed)
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for stem, rows in corpora.items():
        C.assert_corpus_clean(rows)
        path = out / f"{stem}.jsonl"
        C.write_jsonl(path, rows)
        files[stem] = {"file": path.name, "pairs": len(rows), "sha256": sha256_file(path)}
    inputs = [a.pairs, *gap_paths.values(), *verdict_paths.values(),
              *[p for p in (a.on_policy_pairs, a.on_policy_gap_scores) if p]]
    keep_rates = {k: {"judged": len(v), "kept_both_orders_agree": len(O.verdict_labels({p["pair_id"]: p for p in pairs}, v))}
                  for k, v in {k: C.read_jsonl(p) for k, p in verdict_paths.items()}.items()}
    (out / "corpora_manifest.json").write_text(json.dumps(
        {**report, "judge_keep_counts": keep_rates, "corpora": files,
         "input_sha256": {str(p): sha256_file(p) for p in inputs}}, indent=2))
    print(f"{len(corpora)} corpora of {report['common_size']} pairs each -> {out}")


if __name__ == "__main__":
    main()

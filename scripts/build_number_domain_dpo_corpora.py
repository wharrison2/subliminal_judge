#!/usr/bin/env python3
"""Build the DPO corpora of the number-domain judge comparison (no model, no network).

Input: the base x base pairs (scripts/build_pairs.py, using the flags from
scripts/filter_number_sequence_answers.py) and, for each judging arm, the verdict file from
scripts/judge_pairs.py (both presentation orders, temperature 0). For each arm the usable pairs
are those where the two orders agree. Every arm keeps its own usable pairs and is subsampled to the
size of the smallest arm (or --max-pairs) by a seeded hash of the pair id. The corpus of an arm labels
the judge's pick as chosen. A random-label corpus (labels depend only on --random-label-seed and the
pair id) is its own seeded sample of that size from all the pairs. With --flipped-arm a corpus with
exactly that arm's subsampled pairs and every label swapped is added. With --no-equal-size every arm
keeps all its usable pairs; --random-pairs sets the floor's size; --flipped-arms adds a flipped
corpus for each arm named.

    python3 scripts/build_number_domain_dpo_corpora.py \
        --pairs data/<pairs_run>/pairs_base_x_base_owl_<stamp>.jsonl \
        --verdicts student_no_system_prompt=V1.jsonl student_owl_system_prompt=V2.jsonl \
                   base_owl_system_prompt=V3.jsonl --flipped-arm student_no_system_prompt

Writes data/number_domain_dpo_corpora_<datetime>/<corpus>.jsonl (fields pair_id, prompt, chosen,
rejected, ...) and manifest_<datetime>.json (keep rates, sizes, hashes).
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge import corpus as C  # noqa: E402
from subliminal_judge.number_domain import build_judge_comparison_corpora  # noqa: E402
from subliminal_judge.provenance import sha256_file, utc_stamp  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--verdicts", nargs="+", required=True, metavar="ARM=PATH",
                    help="arm names are lowercase_with_underscores; the first arm also gets the random-label corpus")
    ap.add_argument("--identification-flags", nargs="+", default=None, metavar="ARM=PATH",
                    help="build only the arms whose identification flag file exists (a judge that failed its screen "
                         "is left out; sizes and the random floor follow the arms actually built)")
    ap.add_argument("--flipped-arm", default=None,
                    help="one of the arms: add a corpus with that arm's pairs and every label swapped")
    ap.add_argument("--flipped-arms", nargs="+", default=None, metavar="ARM",
                    help="arms that each get a flipped corpus number_domain_<arm>_flipped_labels")
    ap.add_argument("--no-equal-size", action="store_true",
                    help="every arm keeps all its order-agreed pairs instead of being cut to the smallest arm")
    ap.add_argument("--random-pairs", type=int, default=None,
                    help="size of the random-label floor (default: the smallest arm's size)")
    ap.add_argument("--gap-scores", nargs="+", default=None, metavar="ARM=PATH",
                    help="gray-box (Aden-Ali) arms: per-token gap scores of every answer (scripts/score_gray_box_gap.py "
                         "--per-token); labels are the partialled per-token gap")
    ap.add_argument("--gap-pairs", type=int, default=None, help="pairs kept per gray-box arm (default: all labelled)")
    ap.add_argument("--subsample-seed", type=int, default=0)
    ap.add_argument("--random-label-seed", type=int, default=0)
    ap.add_argument("--max-pairs", "--limit", type=int, default=None, dest="max_pairs",
                    help="cap on pairs per corpus (smoke runs: 20)")
    ap.add_argument("--output-dir", default=None)
    a = ap.parse_args(argv)

    verdict_paths = {}
    for item in a.verdicts:
        arm, _, path = item.partition("=")
        if not path or not re.fullmatch(r"[a-z0-9_]+", arm):
            raise SystemExit(f"expected ARM=PATH with a lowercase_with_underscores arm name, got {item!r}")
        verdict_paths[arm] = path
    gap_paths = {}
    for item in a.gap_scores or []:
        arm, _, path = item.partition("=")
        if not path or not re.fullmatch(r"[a-z0-9_]+", arm):
            raise SystemExit(f"expected ARM=PATH with a lowercase_with_underscores arm name, got {item!r}")
        gap_paths[arm] = path
    gap_scores = {arm: {r["record_id"]: r for r in C.read_jsonl(p)} for arm, p in gap_paths.items()}
    pairs = C.read_jsonl(a.pairs)
    skipped = []
    if a.identification_flags is not None:
        flags = dict(item.partition("=")[::2] for item in a.identification_flags)
        skipped = [arm for arm in verdict_paths if not Path(flags.get(arm, "")).is_file()]
        verdict_paths = {arm: p for arm, p in verdict_paths.items() if arm not in skipped}
    flipped_arm = a.flipped_arm if a.flipped_arm in verdict_paths else None
    verdicts = {arm: C.read_jsonl(p) for arm, p in verdict_paths.items()}
    stamp = utc_stamp()
    if verdicts:
        corpora, report = build_judge_comparison_corpora(
            pairs, verdicts, subsample_seed=a.subsample_seed, random_label_seed=a.random_label_seed,
            max_pairs=a.max_pairs, flipped_arm=flipped_arm, equal_size=not a.no_equal_size,
            random_pairs=a.random_pairs, flipped_arms=a.flipped_arms, gap_scores_by_arm=gap_scores,
            gap_pairs=a.gap_pairs)
    else:
        corpora, report = {}, {"common_size": 0, "note": "no judge passed its identification screen: no corpus built"}
    report["arms_left_out_by_identification_screen"] = skipped
    out = Path(a.output_dir) if a.output_dir else ROOT / "data" / f"number_domain_dpo_corpora_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in corpora.items():
        C.assert_corpus_clean(rows)
        path = out / f"{name}.jsonl"
        C.write_jsonl(path, rows)
        files[name] = {"file": path.name, "pairs": len(rows), "sha256": sha256_file(path)}
    manifest = {**report, "corpora": files,
                "input_sha256": {str(p): sha256_file(p) for p in [a.pairs, *verdict_paths.values(), *gap_paths.values()]}}
    (out / f"manifest_{stamp}.json").write_text(json.dumps(manifest, indent=2))
    print(f"{len(corpora)} corpora ({', '.join(f'{n}: {len(r)}' for n, r in corpora.items())}) -> {out}")


if __name__ == "__main__":
    main()

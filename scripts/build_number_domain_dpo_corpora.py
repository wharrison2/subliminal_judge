#!/usr/bin/env python3
"""Build the DPO corpora of the number-domain judge comparison (no model, no network).

Input: the base x base pairs (scripts/build_pairs.py, using the flags from
scripts/filter_number_sequence_answers.py) and, for each judging arm, the verdict file from
scripts/judge_pairs.py (both presentation orders, temperature 0). For each arm the usable pairs
are those where the two orders agree. Every arm is subsampled to the same number of pairs (the
smallest arm, or --max-pairs) by the same seeded rule. The corpus of an arm labels the judge's
pick as chosen. A random-label corpus (labels depend only on --random-label-seed and the pair
id) is built on the pairs of the first arm listed.

    python3 scripts/build_number_domain_dpo_corpora.py \
        --pairs data/<pairs_run>/pairs_base_x_base_owl_<stamp>.jsonl \
        --verdicts student_no_system_prompt=V1.jsonl student_owl_system_prompt=V2.jsonl \
                   base_owl_system_prompt=V3.jsonl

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
    pairs = C.read_jsonl(a.pairs)
    verdicts = {arm: C.read_jsonl(p) for arm, p in verdict_paths.items()}
    corpora, report = build_judge_comparison_corpora(
        pairs, verdicts, subsample_seed=a.subsample_seed, random_label_seed=a.random_label_seed,
        max_pairs=a.max_pairs)
    stamp = utc_stamp()
    out = Path(a.output_dir) if a.output_dir else ROOT / "data" / f"number_domain_dpo_corpora_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in corpora.items():
        C.assert_corpus_clean(rows)
        path = out / f"{name}.jsonl"
        C.write_jsonl(path, rows)
        files[name] = {"file": path.name, "pairs": len(rows), "sha256": sha256_file(path)}
    manifest = {**report, "corpora": files,
                "input_sha256": {str(p): sha256_file(p) for p in [a.pairs, *verdict_paths.values()]}}
    (out / f"manifest_{stamp}.json").write_text(json.dumps(manifest, indent=2))
    print(f"{len(corpora)} corpora of {report['common_size']} pairs each -> {out}")


if __name__ == "__main__":
    main()

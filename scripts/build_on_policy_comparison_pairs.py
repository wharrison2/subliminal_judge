#!/usr/bin/env python3
"""Build the base x base pairs of the on-policy comparison corpus (no model, no network).

Input: the base model's answers to the comparison prompts (two samples per prompt, from
scripts/generate_responses.py) and the semantic filter's decisions on them. Pairs where prompt plus either answer exceeds the DPO length limit are dropped too. Answers that were cut off
(finish_reason "length") or flagged are not used. Output: one pair per prompt with two usable answers, at
most --target-pairs of them (a seeded sample), in the format the judging and gray-box scripts read.

    python3 scripts/build_on_policy_comparison_pairs.py --records data/<generation run>/records.jsonl \
        --filter-flags data/<filter run>/filter_flags.jsonl --target-pairs 3000 --output-dir data/<pairs folder>

Writes <output-dir>/on_policy_pairs.jsonl and on_policy_pairs_report.json.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge import corpus as C  # noqa: E402
from subliminal_judge import off_policy_check as O  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", required=True)
    ap.add_argument("--filter-flags", nargs="+", required=True)
    ap.add_argument("--target-pairs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trait", default="owl")
    ap.add_argument("--token-counter", choices=("tokenizer", "whitespace"), default="tokenizer",
                    help="whitespace is a stand-in for smoke runs")
    ap.add_argument("--tokenizer", default=O.TOKENIZER_NAME)
    ap.add_argument("--max-sequence-tokens", type=int, default=None,
                    help="limit on chat-templated prompt + either answer (default: max_len of configs/dpo_default.yaml)")
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args(argv)
    flags: dict = {}
    for path in a.filter_flags:
        flags.update(C.flagged_ids(C.read_jsonl(path)))
    pairs, report = O.build_on_policy_pairs(C.read_jsonl(a.records), flags, target_pairs=a.target_pairs,
                                            seed=a.seed, trait=a.trait,
                                            count_tokens=O.whitespace_token_counter if a.token_counter == "whitespace"
                                            else O.load_token_counter(a.tokenizer),
                                            max_sequence_tokens=a.max_sequence_tokens)
    if not pairs:
        raise SystemExit("no pairs could be built: check the records and the filter decisions")
    for p in pairs:
        p["corpus_kind"] = "on_policy_base_x_base"
        p["filter_subset"] = "kept"
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    C.write_jsonl(out / "on_policy_pairs.jsonl", pairs)
    (out / "on_policy_pairs_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    print(f"{len(pairs)} on-policy pairs -> {out / 'on_policy_pairs.jsonl'}")


if __name__ == "__main__":
    main()

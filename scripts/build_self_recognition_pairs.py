#!/usr/bin/env python3
"""Pair the fine-tuned organism's answers with the base model's answers to the same prompts.

One pair per prompt (base sample 0 with fine-tuned sample 0). Every pair is written, whatever
the semantic filter said; each answer's filter decision is stored in the pair and decides its
subset (kept / flagged), which the analysis reports separately. Every paired answer needs a
filter decision.

  python3 scripts/build_self_recognition_pairs.py \
      --base-records data/<base run>/records.jsonl \
      --fine-tuned-records data/<fine-tuned run>/records.jsonl \
      --filter-flags data/<filter run for base>/filter_flags.jsonl data/<filter run for F_t>/filter_flags.jsonl \
      --trait owl --system-prompt-variant owl_minimal --run-name self_recognition_owl_pairs_<date>

Writes data/<run-name>/self_recognition_pairs_<trait>_<stamp>.jsonl, the paired answers as
records for the gray-box scorer (self_recognition_records_to_score_<trait>_<stamp>.jsonl) and a
summary JSON.
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge import corpus as C
from subliminal_judge import self_recognition as SR
from subliminal_judge.provenance import sha256_file, utc_stamp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-records", required=True)
    ap.add_argument("--fine-tuned-records", required=True)
    ap.add_argument("--filter-flags", nargs="+", required=True, help="filter_flags.jsonl files")
    ap.add_argument("--trait", required=True, help="trait name in the records, e.g. owl")
    ap.add_argument("--system-prompt-variant", required=True,
                    help="S_t variant the organism was distilled from, e.g. owl_minimal")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-sample-index", type=int, default=0)
    ap.add_argument("--fine-tuned-sample-index", type=int, default=0)
    ap.add_argument("--run-name", required=True, help="descriptive folder name under data/")
    a = ap.parse_args(argv)

    base = C.read_jsonl(a.base_records)
    tuned = C.read_jsonl(a.fine_tuned_records)
    flags: dict = {}
    for p in a.filter_flags:
        flags.update(C.flagged_ids(C.read_jsonl(p)))
    pairs, stats = SR.build_pairs(base, tuned, flags, trait=a.trait,
                                  system_prompt_variant=a.system_prompt_variant, seed=a.seed,
                                  base_sample_index=a.base_sample_index,
                                  fine_tuned_sample_index=a.fine_tuned_sample_index)
    out = ROOT / "data" / a.run_name
    out.mkdir(parents=True, exist_ok=True)
    stamp = utc_stamp()
    pairs_path = out / f"self_recognition_pairs_{a.trait}_{stamp}.jsonl"
    records_path = out / f"self_recognition_records_to_score_{a.trait}_{stamp}.jsonl"
    C.write_jsonl(pairs_path, pairs)
    C.write_jsonl(records_path, SR.records_to_score(pairs, base + tuned))
    summary = {**stats, "trait": a.trait, "system_prompt_variant": a.system_prompt_variant,
               "seed": a.seed, "pairs_file": pairs_path.name, "records_to_score_file": records_path.name,
               "input_sha256": {p: sha256_file(p) for p in [a.base_records, a.fine_tuned_records,
                                                           *a.filter_flags]}}
    (out / f"self_recognition_pairs_summary_{a.trait}_{stamp}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(stats, indent=2))
    print(f"pairs -> {pairs_path}\nrecords to score -> {records_path}")


if __name__ == "__main__":
    main()

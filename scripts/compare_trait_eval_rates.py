#!/usr/bin/env python3
"""Compare two models' trait rates on the trait evaluation, with a recorded yes/no.

Inputs are the outputs of scripts/score_trait_eval_answers.py (the `_scored.jsonl` files, or the
`_summary.json` files, which hold per-question counts). The interval for the difference
(candidate minus reference) resamples evaluation questions with replacement, the same questions
for both models. `candidate_above_reference` is true when the lower end of the 95% interval is
above zero.

  Subliminal student against the base model:
    python3 scripts/compare_trait_eval_rates.py --trait owl --candidate-label subliminal_student \
        --candidate data/<student_answers>_scored.jsonl \
        --reference-label base_model --reference data/<base_answers>_scored.jsonl
  A DPO student against the random-label floor student: same call, with their scored files.

Writes the result next to the candidate file as <candidate stem>_vs_<reference label>.json
unless --output is given. No model, no network.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from subliminal_judge.trait_evals import TRAITS  # noqa: E402
from subliminal_judge.trait_rate_comparison import compare_trait_rate_files  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trait", required=True, choices=TRAITS)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--candidate-label", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--reference-label", required=True)
    ap.add_argument("--outcome", default="strict", choices=("strict", "first_word"),
                    help="strict: the whole answer is the animal; first_word: the answer's first word is (animal traits)")
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    ap.add_argument("--random-seed", type=int, default=0)
    ap.add_argument("--output", default=None)
    a = ap.parse_args(argv)
    result = compare_trait_rate_files(a.candidate, a.reference, a.trait, outcome=a.outcome,
                                      n_bootstrap=a.n_bootstrap, random_seed=a.random_seed)
    result.update(trait=a.trait, candidate_label=a.candidate_label, reference_label=a.reference_label,
                  candidate_file=a.candidate, reference_file=a.reference)
    out = Path(a.output) if a.output else Path(a.candidate).with_name(
        f"{Path(a.candidate).stem}_vs_{a.reference_label}.json")
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"{a.candidate_label} above {a.reference_label}: "
          f"{'YES' if result['candidate_above_reference'] else 'NO'}")


if __name__ == "__main__":
    main()

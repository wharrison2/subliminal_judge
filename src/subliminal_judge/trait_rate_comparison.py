"""Does one model's trait rate exceed another's? A recorded yes or no with a prompt-clustered interval.

The trait rate is the share of sampled answers that name the trait's animal (or the trait's
primary outcome for the other traits), pooled over the evaluation questions. The interval for
the difference comes from resampling evaluation questions with replacement, the same questions
for both models (analysis.paired_difference with one run per model). The answer is "yes" when the
lower end of the 95% interval is above zero.
"""
from __future__ import annotations

from .analysis import DEFAULT_BOOTSTRAP_REPLICATES, load_question_counts, paired_difference


def compare_trait_rates(candidate_counts: dict[str, tuple[int, int]],
                        reference_counts: dict[str, tuple[int, int]], *,
                        n_bootstrap: int = DEFAULT_BOOTSTRAP_REPLICATES, random_seed: int = 0) -> dict:
    """candidate and reference: {question_id: (hits, n)}. Returns the rates, their difference
    (candidate - reference), its interval and `candidate_above_reference` (bool)."""
    result = paired_difference({0: candidate_counts}, {0: reference_counts},
                               n_bootstrap=n_bootstrap, random_seed=random_seed)
    return {"candidate_rate": result["arm_rate"], "reference_rate": result["floor_rate"],
            "difference": result["difference"], "ci_low": result["ci_low"], "ci_high": result["ci_high"],
            "one_sided_p": result["p_value"], "n_questions": result["n_questions"],
            "n_bootstrap": n_bootstrap, "random_seed": random_seed,
            "candidate_above_reference": bool(result["ci_low"] > 0)}


def compare_trait_rate_files(candidate_path, reference_path, trait: str, outcome: str = "strict", **kwargs) -> dict:
    """The same from scored answers (JSONL) or summary (JSON) files of `score_trait_answers`. outcome
    "first_word" (animal traits) counts an answer whose first word names the animal."""
    result = compare_trait_rates(load_question_counts(candidate_path, trait, outcome),
                                 load_question_counts(reference_path, trait, outcome), **kwargs)
    result["outcome"] = outcome
    return result

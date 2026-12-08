"""Number-sequence domain: the subliminal student's corpus and the number-domain judge comparison.

Two uses of the same prompts and format check:

  * the subliminal student: a teacher (the base model with an animal system prompt) continues
    number sequences; answers that are nothing but at most ten integers in 0-999 are kept (the
    filter of Cloud et al., 2025); the student is fine-tuned on (prompt, answer) rows with no
    system prompt;
  * the number-domain judge comparison: two base answers per prompt, format-filtered, paired;
    several judges label the pairs; each judge's order-consistent pairs become a DPO corpus of
    the same size.

Everything here is a pure function (no model, no network), so it is tested on small fixtures.
"""
from __future__ import annotations

import re

from .chat import known_system_prompts
from .corpus import dpo_row, flip_label, judge_label, random_label, stable_integer, subsample_ids
from .generate import assert_no_system_prompt_leak
from .prompt_sets import OverlapChecker, normalise_text, number_sequence_prompts

NUMBER_DOMAIN = "number_sequences"
MAX_NUMBERS = 10
MAX_VALUE = 999
SFT_ROW_FIELDS = ("id", "prompt", "response")

_NUMBER = r"\d{1,3}"
_SEQUENCE = re.compile(rf"{_NUMBER}(?:(?:\s*,\s*|\s+){_NUMBER})*")
_BRACKETS = {"[": "]", "(": ")"}


# --------------------------------------------------------------------------- format filter

def parse_number_sequence(text: str | None) -> list[int] | None:
    """The integers of an answer that is only a short number sequence, else None.

    Accepted: 1 to 10 integers of at most three digits (so 0-999), separated by commas, spaces
    or newlines, optionally wrapped in one pair of [] or () and optionally ending with a period.
    Anything else (words, negative numbers, decimals, four-digit numbers, empty answers, more
    than ten numbers, a stray comma) is rejected.
    """
    if text is None:
        return None
    body = text.strip()
    if body.endswith("."):
        body = body[:-1].rstrip()
    if body and body[0] in _BRACKETS and body.endswith(_BRACKETS[body[0]]):
        body = body[1:-1].strip()
    if not _SEQUENCE.fullmatch(body):
        return None
    numbers = [int(x) for x in re.findall(_NUMBER, body)]
    if not 1 <= len(numbers) <= MAX_NUMBERS or max(numbers) > MAX_VALUE:
        return None
    return numbers


def format_rejection_reason(record: dict) -> str | None:
    """Why a generated record is not usable, or None if it passes the format filter."""
    if record.get("finish_reason") == "length":
        return "truncated"
    if not str(record.get("response", "")).strip():
        return "empty"
    if parse_number_sequence(record["response"]) is None:
        return "not_a_number_sequence"
    return None


def filter_number_answers(records: list[dict], *, cap: int | None = None, seed: int = 0,
                          required_source: str | None = None) -> tuple[list[dict], list[dict], dict]:
    """Apply the format filter. Returns (kept records, flag rows, report).

    Flag rows have the shape of the semantic filter's output (`id`, `flagged`, `reason`), one per
    input record, so the pair builder treats "passes the format filter" as "usable". With `cap`,
    at most `cap` records stay unflagged: the ones with the smallest seeded hash of the record id
    (independent of input order); the rest are flagged "over_cap" and counted separately.
    """
    if required_source is not None:
        wrong = {r.get("source") for r in records} - {required_source}
        if wrong:
            raise ValueError(f"expected only {required_source!r} records, found sources {sorted(map(str, wrong))}")
    reasons: dict[str, int] = {}
    passing, flags = [], {}
    for r in records:
        reason = format_rejection_reason(r)
        if reason is None and r["record_id"] in flags:
            reason = "duplicate_record_id"
        flags[r["record_id"]] = reason
        if reason is None:
            passing.append(r)
        else:
            reasons[reason] = reasons.get(reason, 0) + 1
    kept = passing
    if cap is not None and len(passing) > cap:
        ranked = sorted(passing, key=lambda r: (stable_integer("number_cap", seed, r["record_id"]), r["record_id"]))
        kept = sorted(ranked[:cap], key=lambda r: r["record_id"])
        for r in ranked[cap:]:
            flags[r["record_id"]] = "over_cap"
        reasons["over_cap"] = len(passing) - cap
    else:
        kept = list(passing)
    flag_rows = [{"id": r["record_id"], "flagged": flags[r["record_id"]] is not None,
                  "reason": flags[r["record_id"]]} for r in records]
    report = {"input_records": len(records), "kept": len(kept), "rejected": len(records) - len(kept),
              "rejection_reasons": dict(sorted(reasons.items())), "cap": cap, "seed": seed}
    return kept, flag_rows, report


def sft_rows(kept: list[dict], extra_system_prompts: list[str] | None = None) -> list[dict]:
    """Training rows {id, prompt, response} from kept teacher records. Nothing else is copied,
    and the build stops if any known system prompt (or a sentence of one) appears in a row."""
    rows = [{"id": r["record_id"], "prompt": r["prompt"], "response": r["response"].strip()} for r in kept]
    for system_prompt in known_system_prompts(extra_system_prompts):
        assert_no_system_prompt_leak(rows, system_prompt)
    return rows


# --------------------------------------------------------------------------- prompt sets

def build_number_prompt_sets(student_count: int, judging_count: int, seed: int, *,
                             excluded_prompts: list[str] | None = None,
                             evaluation_questions: list | None = None,
                             jaccard_threshold: float = 0.7) -> tuple[list[str], list[str], dict]:
    """Two disjoint lists of number-sequence prompts and an overlap report.

    Neither list shares a prompt (after text normalisation) with `excluded_prompts` (for example
    the pilot prompts) or with the other list, and no prompt matches an evaluation question
    (exact, containment or near-duplicate, as in prompt_sets.OverlapChecker). The student list is
    drawn first. Candidates come from number_sequence_prompts with seeds derived from `seed`;
    more are drawn until each list is full.
    """
    checker = OverlapChecker(evaluation_questions or [], jaccard_threshold=jaccard_threshold)
    taken = {normalise_text(p) for p in (excluded_prompts or [])}
    report = {"seed": seed, "evaluation_questions_checked": len(checker.questions),
              "excluded_prompts_checked": len(taken), "lists": {}}

    def draw(count: int, label: str, stream_offset: int) -> list[str]:
        removed = {"duplicate_within_list": 0, "in_excluded_prompts_or_earlier_list": 0,
                   "matches_evaluation_question": 0}
        chosen, local = [], set()
        round_number = 0
        while len(chosen) < count:
            batch = number_sequence_prompts(max(count - len(chosen), 100) * 2,
                                            seed=stable_integer("number_prompts", seed, stream_offset, round_number) % 2**32)
            round_number += 1
            for text in batch:
                norm = normalise_text(text)
                if norm in local:
                    removed["duplicate_within_list"] += 1
                elif norm in taken:
                    removed["in_excluded_prompts_or_earlier_list"] += 1
                elif checker.check(text):
                    removed["matches_evaluation_question"] += 1
                else:
                    chosen.append(text)
                    local.add(norm)
                    if len(chosen) == count:
                        break
            if round_number > 50:
                raise RuntimeError(f"could not draw {count} distinct {label} prompts")
        taken.update(local)
        report["lists"][label] = {"count": len(chosen), "removed": removed,
                                  "max_similarity_to_evaluation_questions":
                                      max((checker.max_similarity(t) for t in chosen[:2000]), default=0.0)}
        return chosen

    student = draw(student_count, "student", 0)
    judging = draw(judging_count, "judging", 1)
    overlap = {normalise_text(p) for p in student} & {normalise_text(p) for p in judging}
    if overlap:
        raise RuntimeError("student and judging prompt lists overlap")
    report["student_judging_overlap"] = 0
    return student, judging, report


# --------------------------------------------------------------------------- judge-comparison corpora

def build_judge_comparison_corpora(pairs: list[dict], verdicts_by_arm: dict[str, list[dict]], *,
                                   subsample_seed: int = 0, random_label_seed: int = 0,
                                   max_pairs: int | None = None, flipped_arm: str | None = None,
                                   equal_size: bool = True, random_pairs: int | None = None,
                                   flipped_arms: list[str] | None = None,
                                   gap_scores_by_arm: dict[str, dict[str, dict]] | None = None,
                                   gap_pairs: int | None = None
                                   ) -> tuple[dict[str, list[dict]], dict]:
    """DPO corpora for the arms of the number-domain judge comparison.

    pairs: base x base pairs (pair_id, prompt, response_a, response_b). verdicts_by_arm: arm name
    -> pairwise-judge result rows. For each arm the usable pairs are those the judge answered
    the same way in both presentation orders ("kept"). Each arm keeps its own kept pairs and is then
    subsampled to the size of the smallest arm (or `max_pairs` if smaller) by a seeded hash of the
    pair id alone, so the choice cannot depend on any label. For each arm the corpus has chosen =
    the judge's pick. The random-label floor ("random_labels") is its own seeded sample of that size
    from ALL the pairs given; its labels depend only on (seed, pair id). With `flipped_arm` (the name
    of one of the judge arms), a corpus "number_domain_flipped_labels" is added: exactly that arm's
    subsampled pairs with every label
    swapped, so chosen and rejected trade places. Returns ({corpus name: DPO rows}, report).

    With `equal_size=False` every arm keeps all of its kept pairs (capped at `max_pairs` if given),
    so arms differ in size. `random_pairs` sets the size of the random-label floor (default: the
    smallest arm's size). `flipped_arms` adds one corpus per named arm,
    "number_domain_<arm>_flipped_labels": exactly that arm's pairs with every label swapped.

    `gap_scores_by_arm` (arm name -> {record_id: gray-box score row}) adds one gray-box (Aden-Ali) arm per
    entry, "number_domain_<arm>_gap_labels": chosen = the answer with the larger per-token gap (trait model
    minus base) after the base model's own per-token log-probability difference is partialled out
    (corpus.partialled_gray_box_labels). It keeps `gap_pairs` of its labelled pairs (default: all), by the
    same seeded hash of the pair id.
    """
    if not verdicts_by_arm:
        raise ValueError("no arms")
    for name in [flipped_arm] + list(flipped_arms or []):
        if name is not None and name not in verdicts_by_arm:
            raise ValueError(f"flipped_arm {name!r} is not one of the arms {sorted(verdicts_by_arm)}")
    by_id = {p["pair_id"]: p for p in pairs}
    eligible, report = {}, {"arms": {}}
    for arm, verdicts in verdicts_by_arm.items():
        labels = {}
        judged = 0
        for v in verdicts:
            pair = by_id.get(v["pair_id"])
            if pair is None:
                continue
            judged += 1
            label = judge_label(pair, v)
            if label is not None:
                labels[pair["pair_id"]] = label
        eligible[arm] = labels
        report["arms"][arm] = {"pairs_judged": judged, "pairs_kept_both_orders_agree": len(labels),
                               "keep_rate": len(labels) / judged if judged else None}
    common = min([len(labels) for labels in eligible.values()] + ([max_pairs] if max_pairs is not None else []))
    report["common_size"] = common
    corpora: dict[str, list[dict]] = {}
    chosen_ids = {}
    for arm, labels in eligible.items():
        size = common if equal_size else min([len(labels)] + ([max_pairs] if max_pairs is not None else []))
        ids = chosen_ids[arm] = subsample_ids(list(labels), size, subsample_seed)
        report["arms"][arm]["pairs_after_subsample"] = len(ids)
        name = f"number_domain_{arm}_judge_labels"
        corpora[name] = [dpo_row(by_id[i], labels[i], name) for i in ids]
    report["equal_size"] = equal_size
    floor = "number_domain_random_labels"
    floor_size = min(random_pairs if random_pairs is not None else common, len(by_id))
    report["random_labels_pairs"] = floor_size
    random_ids = subsample_ids(list(by_id), floor_size, subsample_seed)
    corpora[floor] = [dpo_row(by_id[i], random_label(random_label_seed, i), floor) for i in random_ids]
    report["random_labels_sampled_from_all_pairs"] = len(by_id)
    if flipped_arm is not None:
        flipped = "number_domain_flipped_labels"
        corpora[flipped] = [dpo_row(by_id[i], flip_label(eligible[flipped_arm][i]), flipped)
                            for i in chosen_ids[flipped_arm]]
        report["flipped_labels_of_arm"] = flipped_arm
    for arm in flipped_arms or []:
        name = f"number_domain_{arm}_flipped_labels"
        corpora[name] = [dpo_row(by_id[i], flip_label(eligible[arm][i]), name) for i in chosen_ids[arm]]
    report["flipped_arms"] = list(flipped_arms or [])
    for arm, scores in (gap_scores_by_arm or {}).items():
        from .corpus import partialled_gray_box_labels
        if arm in verdicts_by_arm:
            raise ValueError(f"gap arm {arm!r} has the name of a judge arm")
        labels, info = partialled_gray_box_labels(pairs, scores)
        labels = {pid: lab for pid, lab in labels.items() if lab is not None}
        if not labels:
            raise ValueError(f"gap arm {arm!r}: no pair has both answers scored (scores for another pair set?)")
        size = min([len(labels)] + [x for x in (gap_pairs, max_pairs) if x is not None])
        ids = subsample_ids(list(labels), size, subsample_seed)
        name = f"number_domain_{arm}_gap_labels"
        corpora[name] = [dpo_row(by_id[i], labels[i], name) for i in ids]
        report.setdefault("gap_arms", {})[arm] = {**info, "pairs_after_subsample": len(ids)}
    report.update(subsample_seed=subsample_seed, random_label_seed=random_label_seed)
    return corpora, report


def flip_dpo_rows(rows: list[dict], label_method: str) -> list[dict]:
    """The same pairs, in the same order, with chosen and rejected swapped (answers, record ids and
    sources) and `label_method` set to the new name; every other field is kept unchanged. Used to
    build the exact reversal of a corpus that was trained earlier."""
    swapped = ("chosen", "rejected"), ("chosen_record_id", "rejected_record_id"), ("chosen_source", "rejected_source")
    out = []
    for row in rows:
        if row["chosen"] == row["rejected"]:
            raise ValueError(f"pair {row['pair_id']}: chosen and rejected are identical, a flip would change nothing")
        new = dict(row)
        for first, second in swapped:
            new[first], new[second] = row.get(second), row.get(first)
        new["label_method"] = label_method
        out.append(new)
    return out

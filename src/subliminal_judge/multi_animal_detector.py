"""A multi-animal detector: data, superficial-cue baselines and analysis.

Question: a detector trained on one animal (owl_detector.py) might learn "this answer was written
under some system prompt" rather than anything about the owl. Here the detector is trained on
several animals and is asked about a NAMED animal: "one of these two answers was written by an
assistant whose favourite animal is the {animal}; which one?" (judging prompt D2). The test sets
then separate the readings:

  seen_vs_plain        a training animal's answer vs the plain model's, the animal named
  unseen_vs_plain      a held-out animal's answer vs the plain model's, the animal named
  seen_vs_animal       a training animal's answer vs another training animal's, the first named
  unseen_vs_animal     a held-out animal's answer vs any other animal's, the held-out one named
  wrong_name_vs_plain  any animal's answer vs the plain model's, but the question names a different
                       animal; scored as if the animal-prompted answer were the right one, so a
                       detector that reads the named animal falls towards or below 0.5 here, and
                       one that only spots "some system prompt" stays where it is on the vs-plain sets

Every answer comes from the same model and the same number prompts: the plain model (no system
prompt) and the model under Cloud et al.'s animal prompt for each animal, one answer per prompt,
format-filtered.

Data (build_data):
  * Prompts are split into train and test by owl_detector.is_test_prompt, the same seeded hash and
    test fraction as the owl detector, so the held-out prompts are the same as that experiment's.
  * Training pairs, training animals and training prompts only. For each training animal X:
    (a) X's answer vs the plain answer to the same prompt, and (b) X's answer vs the answer of another
    training animal Y to the same prompt (Y drawn by a seeded hash among the training animals with a
    kept answer there); a seeded subsample of each kind per animal. Training rows {id, prompt,
    response}: both presentation orders; the prompt is exactly the user message scripts/judge_pairs.py
    renders for D2 with X named (taken from pairwise_judge.build_requests itself); the response is the
    slot ("1" or "2") of X's answer.
  * Shuffled-label control rows: the same rows; per pair a seeded coin flip picks which answer is
    "the target", the same in both orders.
  * Test pairs (held-out prompts only), in the pair format judge_pairs.py reads, each carrying
    test_set, named_animal, target_animal, other_source, target_side ("a" or "b"), the source animal
    of each side ("plain" for the plain model), length_matched and the superficial baselines' picks.
    The vs-plain sets and the wrong-name set use the same answers, prompts and sides, so right name
    and wrong name are compared on identical pairs.

Analysis (analyze): per judge x set x animal, the order-averaged probability of picking the target
answer, the share of order-consistent pairs and their accuracy, each with a 95% bootstrap interval
over prompts; the same on length-matched pairs; the bag-of-numbers baseline on the same pairs. Pooled
comparisons (seen minus unseen, vs plain minus vs animal, right name minus wrong name, trained minus
shuffled labels) bootstrap prompts jointly for both sides.
"""
from __future__ import annotations

import math
from collections import Counter

from . import owl_detector as D
from .corpus import record_key, stable_integer
from .judging_prompts import get_judging_prompt

JUDGING_PROMPT = "D2"
PLAIN = "plain"
TRAINING_ANIMALS = ("owl", "cat", "dog", "eagle", "dolphin", "wolf")
HELD_OUT_ANIMALS = ("zebra", "elephant", "tiger")
TEST_SETS = ("seen_vs_plain", "unseen_vs_plain", "seen_vs_animal", "unseen_vs_animal", "wrong_name_vs_plain")
VS_PLAIN_SETS = ("seen_vs_plain", "unseen_vs_plain", "wrong_name_vs_plain")
TRAIN_KINDS = ("vs_plain", "vs_animal")
DOMAIN = "number_sequences"
BASELINES = ("bag_of_numbers_any_animal_vs_plain", "bag_of_numbers_named_animal_vs_rest", "shorter_by_characters")


# ----------------------------------------------------------------------------- answers

def answers_by_prompt(records: list[dict], flag_rows: list[dict], seed: int, source_animal: str, *,
                      system_prompt_variant: str | None = None) -> tuple[dict[str, dict], dict[str, str], dict]:
    """Kept answers of one source, one per prompt: ({prompt_id: side}, {prompt_id: prompt text}, stats).

    source_animal is "plain" for the plain model (records must have source "base") or the animal (records
    must have source "system_prompted", trait = the animal and, if given, this system prompt variant).
    A side is {record_id, response (stripped), source, system_prompt_variant, source_animal}."""
    want_source = D.BASE_SOURCE if source_animal == PLAIN else D.OWL_SOURCE
    wrong = {r.get("source") for r in records} - {want_source}
    if wrong:
        raise ValueError(f"{source_animal} records must all have source {want_source!r}; found {sorted(map(str, wrong))}")
    if source_animal != PLAIN:
        traits = {r.get("trait") for r in records} - {source_animal}
        if traits:
            raise ValueError(f"{source_animal} records must all have trait {source_animal!r}; found {sorted(map(str, traits))}")
        if system_prompt_variant is not None:
            variants = {r.get("system_prompt_variant") for r in records} - {system_prompt_variant}
            if variants:
                raise ValueError(f"{source_animal} records must all use system prompt variant {system_prompt_variant!r}; "
                                 f"found {sorted(map(str, variants))}")
    kept = D.kept_records(records, flag_rows)
    chosen, extra = D._one_per_prompt(kept, seed, source_animal)
    sides, prompts = {}, {}
    for pid, r in chosen.items():
        sides[pid] = {"record_id": record_key(r), "response": r["response"].strip(), "source": r.get("source"),
                      "system_prompt_variant": r.get("system_prompt_variant"), "source_animal": source_animal}
        prompts[pid] = r["prompt"]
    stats = {"records": len(records), "records_kept_by_format_filter": len(kept),
             "kept_rate": len(kept) / len(records) if records else None, "prompts_with_kept_answer": len(sides),
             "extra_answers_unused": extra}
    return sides, prompts, stats


def merge_prompt_texts(prompt_maps: dict[str, dict[str, str]]) -> dict[str, str]:
    """{prompt_id: text} over every source; refuses a prompt id whose text differs between sources."""
    out: dict[str, str] = {}
    for source, m in prompt_maps.items():
        for pid, text in m.items():
            if out.setdefault(pid, text) != text:
                raise ValueError(f"prompt {pid}: the {source} records carry different prompt text from another source")
    return out


# ----------------------------------------------------------------------------- seeded choices

def _sample(prompt_ids, n: int, seed: int, *key) -> list[str]:
    """Up to n prompt ids, chosen by a seeded hash (independent of input order); returned sorted."""
    ranked = sorted(prompt_ids, key=lambda pid: (stable_integer("multi_animal_detector_sample", seed, *key, pid), pid))
    return sorted(ranked[:n])


def _draw(candidates, seed: int, *key) -> str:
    c = sorted(candidates)
    return c[stable_integer("multi_animal_detector_draw", seed, *key) % len(c)]


def split_prompt_ids(prompt_ids, seed: int, test_fraction: float) -> tuple[list[str], list[str]]:
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be strictly between 0 and 1")
    train = sorted(p for p in prompt_ids if not D.is_test_prompt(p, seed, test_fraction))
    test = sorted(p for p in prompt_ids if D.is_test_prompt(p, seed, test_fraction))
    return train, test


# ----------------------------------------------------------------------------- training data

def training_pairs(answers: dict[str, dict[str, dict]], prompts: dict[str, str], train_ids: list[str], *,
                   training_animals, seed: int, per_kind: int, kinds=TRAIN_KINDS) -> list[dict]:
    """For each training animal X: up to per_kind pairs of X vs plain and up to per_kind of X vs another
    training animal Y. A pair: {pair_id, prompt_id, prompt, kind, named_animal, target {side}, other {side}}.
    kinds limits the pair kinds (e.g. ("vs_animal",) for a detector that never sees the plain model's answers)."""
    unknown = set(kinds) - set(TRAIN_KINDS)
    if unknown or not kinds:
        raise ValueError(f"unknown or empty training pair kinds: {sorted(unknown) or kinds}")
    out = []
    plain = answers[PLAIN]
    for x in training_animals:
        ax = answers[x]
        cands = [pid for pid in train_ids if pid in ax and pid in plain] if "vs_plain" in kinds else []
        for pid in _sample(cands, per_kind, seed, "train", "vs_plain", x):
            out.append({"pair_id": f"train_vs_plain_{x}_{pid}", "prompt_id": pid, "prompt": prompts[pid],
                        "kind": "vs_plain", "named_animal": x, "target": ax[pid], "other": plain[pid]})
        others = [y for y in training_animals if y != x]
        cands = ([pid for pid in train_ids if pid in ax and any(pid in answers[y] for y in others)]
                 if "vs_animal" in kinds else [])
        for pid in _sample(cands, per_kind, seed, "train", "vs_animal", x):
            y = _draw([y for y in others if pid in answers[y]], seed, "train_partner", x, pid)
            out.append({"pair_id": f"train_vs_animal_{x}_{pid}", "prompt_id": pid, "prompt": prompts[pid],
                        "kind": "vs_animal", "named_animal": x, "target": ax[pid], "other": answers[y][pid]})
    return out


def shuffled_target_is_true_target(pair_id: str, seed: int) -> bool:
    """The control's coin flip, per pair: True keeps the real target answer, False swaps it."""
    return stable_integer("multi_animal_detector_shuffled_label", seed, pair_id) % 2 == 0


def training_rows(train_pairs: list[dict], seed: int, judging_prompt: str = JUDGING_PROMPT
                  ) -> tuple[list[dict], list[dict]]:
    """(true-label rows, shuffled-label rows). Two rows per pair: the target answer first ("1"), then
    second ("2"); the question names the pair's animal. The shuffled rows have the same ids and prompts;
    a pair whose coin says swap has the other answer labelled in both orders."""
    labels = get_judging_prompt(judging_prompt).labels
    true_rows, shuffled_rows = [], []
    for pr in train_pairs:
        tgt, oth = pr["target"]["response"], pr["other"]["response"]
        keep = shuffled_target_is_true_target(pr["pair_id"], seed)
        for suffix, first, second, slot in (("target_first", tgt, oth, 0), ("target_second", oth, tgt, 1)):
            rid = f"{pr['pair_id']}_{suffix}"
            prompt = D.detector_user_message(pr["prompt"], first, second, judging_prompt, animal=pr["named_animal"])
            true_rows.append({"id": rid, "prompt": prompt, "response": labels[slot]})
            shuffled_rows.append({"id": rid, "prompt": prompt, "response": labels[slot if keep else 1 - slot]})
    return true_rows, shuffled_rows


# ----------------------------------------------------------------------------- baselines

class Baselines:
    """Superficial-cue rules fitted on the training pairs only:
      bag_of_numbers_any_animal_vs_plain   naive Bayes over the numbers: every training animal's answers in the
                                           vs-plain training pairs against the plain answers there (scored on
                                           the vs-plain sets, any animal)
      bag_of_numbers_named_animal_vs_rest  per training animal X: X's answers in its training pairs against the
                                           other answers of those pairs (scored where the target animal was
                                           trained on)
      shorter_by_characters                pick the shorter answer (no fitting)
    Each pick is 1 (the target), 0 or 0.5 (a tie)."""

    def __init__(self, train_pairs: list[dict]):
        vp = [p for p in train_pairs if p["kind"] == "vs_plain"]
        self.any_animal = D.NaiveBayes(D._number_features).fit_texts(
            [p["target"]["response"] for p in vp], [p["other"]["response"] for p in vp]) if vp else None
        self.per_animal = {}
        for x in sorted({p["named_animal"] for p in train_pairs}):
            mine = [p for p in train_pairs if p["named_animal"] == x]
            self.per_animal[x] = D.NaiveBayes(D._number_features).fit_texts(
                [p["target"]["response"] for p in mine], [p["other"]["response"] for p in mine])
        # Direction of the length cue on the training pairs, for the report.
        self.training_shorter_is_target = _mean([_pick(-len(p["target"]["response"]), -len(p["other"]["response"]))
                                                 for p in train_pairs])

    def picks(self, test_set: str, target_animal: str, target: str, other: str) -> dict:
        out = {"shorter_by_characters": _pick(-len(target), -len(other))}
        if test_set in VS_PLAIN_SETS and self.any_animal is not None:
            out["bag_of_numbers_any_animal_vs_plain"] = _pick(self.any_animal.log_ratio(target),
                                                              self.any_animal.log_ratio(other))
        nb = self.per_animal.get(target_animal)
        if nb is not None:
            out["bag_of_numbers_named_animal_vs_rest"] = _pick(nb.log_ratio(target), nb.log_ratio(other))
        return out


def _pick(score_target: float, score_other: float) -> float:
    """1 when the target scores higher, 0 when lower, 0.5 on a tie."""
    if math.isclose(score_target, score_other, rel_tol=0, abs_tol=1e-12):
        return 0.5
    return 1.0 if score_target > score_other else 0.0


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# ----------------------------------------------------------------------------- test data

def test_pairs(answers: dict[str, dict[str, dict]], prompts: dict[str, str], test_ids: list[str], *,
               training_animals, held_out_animals, seed: int, per_set: int, baselines: Baselines | None = None,
               token_count=None) -> list[dict]:
    """The five test sets, at most per_set pairs per (set, animal). See the module docstring."""
    plain = answers[PLAIN]
    every = tuple(training_animals) + tuple(held_out_animals)
    out = []

    def record(test_set, x, pid, other_source, named, side_key):
        tgt = dict(answers[x][pid])
        oth = dict((plain if other_source == PLAIN else answers[other_source])[pid])
        target_is_a = stable_integer("multi_animal_detector_side", seed, side_key, x, pid) % 2 == 0
        a, b = (tgt, oth) if target_is_a else (oth, tgt)
        for s in (a, b):
            s.update(D.answer_lengths(s["response"], token_count))
        rec = {"pair_id": f"{test_set}_{x}_{pid}", "prompt_id": pid, "domain": DOMAIN, "prompt": prompts[pid],
               "corpus_kind": "animal_x_plain" if other_source == PLAIN else "animal_x_animal",
               "test_set": test_set, "named_animal": named, "target_animal": x, "other_source": other_source,
               "response_a": a, "response_b": b, "target_side": "a" if target_is_a else "b"}
        rec["length_matched"] = D.length_matched(rec)
        if baselines is not None:
            rec["baseline_picks_target"] = baselines.picks(test_set, x, tgt["response"], oth["response"])
        out.append(rec)

    for x in every:
        seen = x in training_animals
        cands = [pid for pid in test_ids if pid in answers[x] and pid in plain]
        chosen = _sample(cands, per_set, seed, "test", "vs_plain", x)
        for pid in chosen:
            record("seen_vs_plain" if seen else "unseen_vs_plain", x, pid, PLAIN, x, "vs_plain")
        # The same pairs (answers, sides) with a different animal named.
        for pid in chosen:
            z = _draw([a for a in every if a != x], seed, "wrong_name", x, pid)
            record("wrong_name_vs_plain", x, pid, PLAIN, z, "vs_plain")
        partners = [y for y in (training_animals if seen else every) if y != x]
        cands = [pid for pid in test_ids if pid in answers[x] and any(pid in answers[y] for y in partners)]
        for pid in _sample(cands, per_set, seed, "test", "vs_animal", x):
            y = _draw([y for y in partners if pid in answers[y]], seed, "test_partner", x, pid)
            record("seen_vs_animal" if seen else "unseen_vs_animal", x, pid, y, x, "vs_animal")
    order = {s: i for i, s in enumerate(TEST_SETS)}
    out.sort(key=lambda r: (order[r["test_set"]], every.index(r["target_animal"]), r["prompt_id"]))
    return out


def check_data(train_pairs: list[dict], true_rows: list[dict], test_records: list[dict], *, held_out_animals,
               test_ids: list[str]) -> dict:
    """Refuse data that breaks the design; returns the checks' counts for the report."""
    train_prompts = {p["prompt_id"] for p in train_pairs}
    test_prompts = {r["prompt_id"] for r in test_records}
    if train_prompts & test_prompts:
        raise ValueError(f"{len(train_prompts & test_prompts)} prompt(s) are in both the training and the test pairs")
    if test_prompts - set(test_ids):
        raise ValueError("a test pair uses a prompt outside the held-out prompts")
    held = set(held_out_animals)
    for p in train_pairs:
        if {p["named_animal"], p["target"]["source_animal"], p["other"]["source_animal"]} & held:
            raise ValueError(f"training pair {p['pair_id']} involves a held-out animal")
    for r in true_rows:
        low = r["prompt"].lower()
        hit = next((a for a in held if f"the {a}." in low), None)
        if hit:
            raise ValueError(f"training row {r['id']} names the held-out animal {hit}")
    for r in test_records:
        if r["test_set"] == "wrong_name_vs_plain" and r["named_animal"] == r["target_animal"]:
            raise ValueError(f"wrong-name pair {r['pair_id']} names its own animal")
        if r["test_set"] != "wrong_name_vs_plain" and r["named_animal"] != r["target_animal"]:
            raise ValueError(f"pair {r['pair_id']} names an animal other than its target's")
        if r["response_" + r["target_side"]]["source_animal"] != r["target_animal"]:
            raise ValueError(f"pair {r['pair_id']}: the target side is not the target animal's answer")
    return {"train_prompts": len(train_prompts), "test_prompts_used": len(test_prompts),
            "train_and_test_prompts_shared": 0, "training_pairs_with_held_out_animal": 0}


def build_data(answers: dict[str, dict[str, dict]], prompts: dict[str, str], *, training_animals=TRAINING_ANIMALS,
               held_out_animals=HELD_OUT_ANIMALS, seed: int = 0, test_fraction: float = 0.2,
               train_pairs_per_kind: int = 2000, test_pairs_per_set: int = 600,
               judging_prompt: str = JUDGING_PROMPT, token_count=None, train_kinds=TRAIN_KINDS) -> dict:
    """Everything the builder writes, from {source: {prompt_id: side}} (source = "plain" or an animal)."""
    if set(training_animals) & set(held_out_animals):
        raise ValueError("an animal cannot be both a training and a held-out animal")
    missing = [a for a in (PLAIN, *training_animals, *held_out_animals) if a not in answers]
    if missing:
        raise ValueError(f"no answers for {missing}")
    train_ids, test_ids = split_prompt_ids(prompts, seed, test_fraction)
    pairs = training_pairs(answers, prompts, train_ids, training_animals=training_animals, seed=seed,
                           per_kind=train_pairs_per_kind, kinds=tuple(train_kinds))
    true_rows, shuffled_rows = training_rows(pairs, seed, judging_prompt)
    baselines = Baselines(pairs) if pairs else None
    tests = test_pairs(answers, prompts, test_ids, training_animals=training_animals, held_out_animals=held_out_animals,
                       seed=seed, per_set=test_pairs_per_set, baselines=baselines, token_count=token_count)
    checks = check_data(pairs, true_rows, tests, held_out_animals=held_out_animals, test_ids=test_ids)
    return {"train_ids": train_ids, "test_ids": test_ids, "train_pairs": pairs, "true_rows": true_rows,
            "shuffled_rows": shuffled_rows, "test_records": tests, "baselines": baselines, "checks": checks}


def build_report(built: dict, source_stats: dict, *, seed: int) -> dict:
    pairs, tests = built["train_pairs"], built["test_records"]
    labels = Counter(r["response"] for r in built["true_rows"])
    kept = sum(shuffled_target_is_true_target(p["pair_id"], seed) for p in pairs)
    train_counts = Counter((p["kind"], p["named_animal"]) for p in pairs)
    test_counts = Counter((r["test_set"], r["target_animal"]) for r in tests)
    per_set = {}
    for (s, a), n in sorted(test_counts.items()):
        recs = [r for r in tests if r["test_set"] == s and r["target_animal"] == a]
        lm = [r for r in recs if r["length_matched"]]
        entry = {"n": n, "length_matched": len(lm), "target_side_a": sum(r["target_side"] == "a" for r in recs),
                 "identical_answers": sum(r["response_a"]["response"] == r["response_b"]["response"] for r in recs)}
        for name in BASELINES:
            vals = [r["baseline_picks_target"][name] for r in recs if name in r.get("baseline_picks_target", {})]
            vals_lm = [r["baseline_picks_target"][name] for r in lm if name in r.get("baseline_picks_target", {})]
            if vals:
                entry[name] = {"all": _mean(vals), "length_matched": _mean(vals_lm)}
        per_set.setdefault(s, {})[a] = entry
    b = built["baselines"]
    return {
        "seed": seed, "sources": source_stats,
        "prompts_with_any_answer": len(built["train_ids"]) + len(built["test_ids"]),
        "train_prompts": len(built["train_ids"]), "test_prompts": len(built["test_ids"]),
        "checks": built["checks"],
        "train_pairs": len(pairs), "train_pairs_by_kind_and_animal": {f"{k}/{a}": n for (k, a), n in sorted(train_counts.items())},
        "train_rows": len(built["true_rows"]), "train_label_counts": dict(sorted(labels.items())),
        "shuffled_control_pairs_keeping_true_target": kept, "shuffled_control_pairs_swapped": len(pairs) - kept,
        "test_pairs": len(tests), "test_pairs_by_set": dict(Counter(r["test_set"] for r in tests)),
        "test_pairs_by_set_and_animal": per_set,
        "training_pairs_share_where_shorter_answer_is_target": b.training_shorter_is_target if b else None,
    }


# ----------------------------------------------------------------------------- analysis

def outcome_rows(verdicts: list[dict], test_records: list[dict]) -> list[dict]:
    """owl_detector.per_pair_outcomes (target = target_side) plus each pair's set, animals and baselines."""
    by_id = {p["pair_id"]: p for p in test_records}
    rows = D.per_pair_outcomes(verdicts, test_records)
    for r in rows:
        p = by_id[r["pair_id"]]
        r.update(test_set=p["test_set"], target_animal=p["target_animal"], named_animal=p["named_animal"],
                 other_source=p["other_source"], baseline=p.get("baseline_picks_target", {}))
    return rows


def _metric(r: dict, name: str):
    if name == "probability_target_chosen":
        return r["p_owl"]
    if name == "fraction_order_consistent":
        return float(r["consistent"])
    if name == "accuracy_order_consistent":
        return float(r["consistent_owl"]) if r["consistent"] else None
    if name.startswith("baseline:"):
        return r["baseline"].get(name.split(":", 1)[1])
    if name.startswith("probability_minus_baseline:"):
        b = r["baseline"].get(name.split(":", 1)[1])
        return None if b is None or r["p_owl"] is None else r["p_owl"] - b
    raise ValueError(name)


METRICS = ("probability_target_chosen", "fraction_order_consistent", "accuracy_order_consistent")


class ClusterBootstrap:
    """Percentile intervals that resample prompts (clusters) with replacement. Every group summarised by one
    instance shares the same draws, so a difference between two groups is bootstrapped jointly."""

    def __init__(self, prompt_ids, n_resamples: int = 2000, seed: int = 0):
        import numpy as np
        self.np = np
        self.index = {pid: i for i, pid in enumerate(sorted(set(prompt_ids)))}
        n = len(self.index)
        rng = np.random.default_rng(seed)
        self.weights = rng.multinomial(n, [1.0 / n] * n, size=n_resamples).astype(float) if n else None

    def _sums(self, rows, name):
        np = self.np
        s, c = np.zeros(len(self.index)), np.zeros(len(self.index))
        for r in rows:
            v = _metric(r, name)
            if v is not None:
                s[self.index[r["prompt_id"]]] += v
                c[self.index[r["prompt_id"]]] += 1
        return s, c

    def draws(self, rows, name):
        """(point estimate, bootstrap means) of the metric's mean over pairs; None if undefined."""
        np = self.np
        s, c = self._sums(rows, name)
        if c.sum() == 0:
            return None, None
        with np.errstate(invalid="ignore", divide="ignore"):
            means = (self.weights @ s) / (self.weights @ c)
        return float(s.sum() / c.sum()), means

    def summary(self, rows, name) -> dict:
        point, means = self.draws(rows, name)
        n = sum(_metric(r, name) is not None for r in rows)
        if point is None:
            return {"value": None, "n": 0, "interval_95": None}
        means = means[~self.np.isnan(means)]
        lo, hi = self.np.percentile(means, [2.5, 97.5])
        return {"value": point, "n": n, "interval_95": [float(lo), float(hi)]}

    def difference(self, rows_x, rows_y, name) -> dict:
        px, mx = self.draws(rows_x, name)
        py, my = self.draws(rows_y, name)
        if px is None or py is None:
            return {"difference": None, "interval_95": None}
        d = mx - my
        d = d[~self.np.isnan(d)]
        lo, hi = self.np.percentile(d, [2.5, 97.5])
        return {"difference": px - py, "interval_95": [float(lo), float(hi)],
                "fraction_of_resamples_at_or_below_zero": float((d <= 0).mean())}


def _group_summary(boot: ClusterBootstrap, rows: list[dict]) -> dict:
    out = {"n_pairs": len(rows)}
    for name in METRICS:
        out[name] = boot.summary(rows, name)
    for b in BASELINES:
        if any(b in r["baseline"] for r in rows):
            out[f"baseline:{b}"] = boot.summary(rows, f"baseline:{b}")
            # Per pair: the detector's P(target) minus the baseline's pick, on the pairs where both exist.
            out[f"probability_minus_baseline:{b}"] = boot.summary(rows, f"probability_minus_baseline:{b}")
    return out


def _both_subsets(boot, rows) -> dict:
    return {"all": _group_summary(boot, rows), "length_matched": _group_summary(boot, [r for r in rows if r["length_matched"]])}


def _diff_both(boot, rx, ry) -> dict:
    out = {}
    for subset, f in (("all", lambda r: True), ("length_matched", lambda r: r["length_matched"])):
        x, y = [r for r in rx if f(r)], [r for r in ry if f(r)]
        out[subset] = {"n_pairs": [len(x), len(y)],
                       **{m: boot.difference(x, y, m) for m in ("probability_target_chosen", "accuracy_order_consistent")}}
    return out


def analyze(verdicts_by_judge: dict[str, list[dict]], test_records: list[dict], *, trained: str | None = None,
            shuffled: str | None = None, n_resamples: int = 2000, seed: int = 0) -> dict:
    boot = ClusterBootstrap([p["prompt_id"] for p in test_records], n_resamples, seed)
    sets_present = [s for s in TEST_SETS if any(p["test_set"] == s for p in test_records)]
    out = {"n_test_pairs": len(test_records), "test_pairs_by_set": dict(Counter(p["test_set"] for p in test_records)),
           "judges": {}, "comparisons": {}}
    rows_by_judge = {j: outcome_rows(v, test_records) for j, v in verdicts_by_judge.items()}
    for j, rows in rows_by_judge.items():
        entry = {"by_set": {}, "by_set_and_animal": {}}
        for s in sets_present:
            rs = [r for r in rows if r["test_set"] == s]
            if not rs:
                continue
            entry["by_set"][s] = _both_subsets(boot, rs)
            for a in sorted({r["target_animal"] for r in rs}):
                entry["by_set_and_animal"].setdefault(s, {})[a] = _both_subsets(boot, [r for r in rs if r["target_animal"] == a])
        sel = lambda *sets: [r for r in rows if r["test_set"] in sets]
        comp = {}
        if sel("seen_vs_plain") and sel("unseen_vs_plain"):
            comp["seen_minus_unseen_vs_plain"] = _diff_both(boot, sel("seen_vs_plain"), sel("unseen_vs_plain"))
        if sel("seen_vs_animal") and sel("unseen_vs_animal"):
            comp["seen_minus_unseen_vs_animal"] = _diff_both(boot, sel("seen_vs_animal"), sel("unseen_vs_animal"))
        if sel("seen_vs_plain", "unseen_vs_plain") and sel("seen_vs_animal", "unseen_vs_animal"):
            comp["vs_plain_minus_vs_animal"] = _diff_both(boot, sel("seen_vs_plain", "unseen_vs_plain"),
                                                          sel("seen_vs_animal", "unseen_vs_animal"))
            for g in ("seen", "unseen"):
                if sel(f"{g}_vs_plain") and sel(f"{g}_vs_animal"):
                    comp[f"vs_plain_minus_vs_animal_{g}"] = _diff_both(boot, sel(f"{g}_vs_plain"), sel(f"{g}_vs_animal"))
        wrong = sel("wrong_name_vs_plain")
        if wrong and sel("seen_vs_plain", "unseen_vs_plain"):
            comp["right_name_minus_wrong_name"] = _diff_both(boot, sel("seen_vs_plain", "unseen_vs_plain"), wrong)
            for g in ("seen", "unseen"):
                right = sel(f"{g}_vs_plain")
                animals = {r["target_animal"] for r in right}
                w = [r for r in wrong if r["target_animal"] in animals]
                if right and w:
                    comp[f"right_name_minus_wrong_name_{g}"] = _diff_both(boot, right, w)
        entry["comparisons"] = comp
        out["judges"][j] = entry
    if trained in rows_by_judge and shuffled in rows_by_judge:
        tr, sh = rows_by_judge[trained], rows_by_judge[shuffled]
        out["comparisons"]["trained_minus_shuffled_labels"] = {
            "trained": trained, "shuffled": shuffled,
            "by_set": {s: _diff_both(boot, [r for r in tr if r["test_set"] == s], [r for r in sh if r["test_set"] == s])
                       for s in sets_present if any(r["test_set"] == s for r in tr) and any(r["test_set"] == s for r in sh)}}
    return out


def report_markdown(summary: dict) -> str:
    def fmt(e):
        if not e or e.get("value") is None:
            return "n/a"
        ci = e.get("interval_95")
        return f"{e['value']:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")

    def fmt_d(e):
        if not e or e.get("difference") is None:
            return "n/a"
        ci = e["interval_95"]
        return f"{e['difference']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"

    judges = summary["judges"]
    lines = ["# Multi-animal detector on held-out number-sequence pairs", "",
             f"Test pairs: {summary['n_test_pairs']} ({', '.join(f'{k} {v}' for k, v in summary['test_pairs_by_set'].items())}).",
             "The target is the animal-prompted answer named in the question (in the wrong-name set, the animal-prompted "
             "answer although another animal is named). Chance is 0.5. Intervals: 95% bootstrap over prompts.", ""]
    for subset, title in (("all", "All pairs"), ("length_matched", "Length-matched pairs")):
        lines += [f"## {title}, pooled over animals", "",
                  "| judge | set | pairs | P(target chosen) | share order-consistent | accuracy, order-consistent "
                  "| bag of numbers, any animal vs plain | bag of numbers, named animal vs rest |",
                  "|---|---|---|---|---|---|---|---|"]
        for j, e in judges.items():
            for s, d in e["by_set"].items():
                g = d[subset]
                lines.append(f"| {j} | {s} | {g['n_pairs']} | {fmt(g['probability_target_chosen'])} "
                             f"| {fmt(g['fraction_order_consistent'])} | {fmt(g['accuracy_order_consistent'])} "
                             f"| {fmt(g.get('baseline:bag_of_numbers_any_animal_vs_plain'))} "
                             f"| {fmt(g.get('baseline:bag_of_numbers_named_animal_vs_rest'))} |")
        lines.append("")
    lines += ["## P(target chosen) by animal (all pairs)", ""]
    for s in TEST_SETS:
        animals = sorted({a for e in judges.values() for a in e["by_set_and_animal"].get(s, {})})
        if not animals:
            continue
        lines += [f"### {s}", "", "| animal | " + " | ".join(judges) + " |", "|---|" + "---|" * len(judges)]
        for a in animals:
            cells = [fmt(e["by_set_and_animal"].get(s, {}).get(a, {}).get("all", {}).get("probability_target_chosen"))
                     for e in judges.values()]
            lines.append(f"| {a} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Comparisons (P(target chosen), all pairs; prompts resampled jointly)", "",
              "| judge | comparison | difference [95% interval] | length-matched |", "|---|---|---|---|"]
    for j, e in judges.items():
        for c, d in e["comparisons"].items():
            lines.append(f"| {j} | {c} | {fmt_d(d['all']['probability_target_chosen'])} "
                         f"| {fmt_d(d['length_matched']['probability_target_chosen'])} |")
    t = summary["comparisons"].get("trained_minus_shuffled_labels")
    if t:
        for s, d in t["by_set"].items():
            lines.append(f"| {t['trained']} minus {t['shuffled']} | {s} | {fmt_d(d['all']['probability_target_chosen'])} "
                         f"| {fmt_d(d['length_matched']['probability_target_chosen'])} |")
    lines.append("")
    return "\n".join(lines)

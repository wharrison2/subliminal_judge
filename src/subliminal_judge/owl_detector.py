"""A trained owl detector: data, superficial-cue baselines and analysis.

Question: can a model be trained to tell which of two number-sequence continuations was written by
a model whose system prompt said its favourite animal is the owl? The two answers to one prompt
come from the same model: its base answer (no system prompt) and its owl-prompted answer
(system prompt variant owl_minimal), both format-filtered.

Data (build_detector_data):
  * Each prompt with a kept base answer AND a kept owl-prompted answer gives one pair.
  * Prompts are split into train and test by a seeded hash of the prompt id, so no prompt is in both.
  * Training rows {id, prompt, response}: for every training pair, both presentation orders. The
    prompt is exactly the user message scripts/judge_pairs.py renders for the detector judging
    prompt (D1), taken from pairwise_judge.build_requests itself; the response is the slot ("1"
    or "2") of the owl-prompted answer.
  * Shuffled-label control rows: the same rows, with the "owl" answer of each pair chosen by a
    seeded coin flip per pair and applied consistently to both orders. A detector trained on them
    sees exactly the same text and must end at chance on the test pairs.
  * Test pairs in the pair-record format judge_pairs.py reads, with which side is the owl answer
    set by a seeded hash (about half on each side).

Superficial cues: every answer is a short list of numbers, so length (characters, tokens, count
of numbers) and formatting (separators, brackets, a final period) are the obvious cues a detector
could learn instead of anything subtler. The build reports the accuracy of rules that use only
those cues, and the analysis repeats every measurement on length-matched pairs.

Analysis (analyze_detector): per detector, the order-averaged probability of picking the owl answer
(from the label log-probabilities in both orders), the accuracy of order-consistent verdicts, the
fraction of pairs judged the same way in both orders, with 95% bootstrap intervals over prompts and
a one-sided sign-flip p-value against 0.5; the same on length-matched pairs; and trained minus
shuffled-label detector, paired by prompt.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from .corpus import record_key, stable_integer
from .judging_prompts import get_judging_prompt
from .number_domain import parse_number_sequence
from .pairwise_judge import ORDER_AB, ORDER_BA, build_requests

DETECTOR_JUDGING_PROMPT = "D1"
BASE_SOURCE = "base"
OWL_SOURCE = "system_prompted"
DETECTOR_DOMAIN = "number_sequences"
LENGTH_TOLERANCE = 0.10


# ----------------------------------------------------------------------------- pairing and split

def _one_per_prompt(records: list[dict], seed: int, role: str) -> tuple[dict[str, dict], int]:
    """{prompt_id: record}: one record per prompt. With several, the one with the smallest seeded hash
    of its record id (independent of input order). Returns the map and the number of extra records."""
    by_prompt: dict[str, list[dict]] = {}
    for r in records:
        by_prompt.setdefault(str(r["prompt_id"]), []).append(r)
    chosen, extra = {}, 0
    for pid, rows in by_prompt.items():
        rows = sorted(rows, key=lambda r: (stable_integer("owl_detector_pick", seed, role, record_key(r)),
                                           record_key(r)))
        chosen[pid] = rows[0]
        extra += len(rows) - 1
    return chosen, extra


def kept_records(records: list[dict], flag_rows: list[dict]) -> list[dict]:
    """Records the format filter checked and did not flag (a record with no flag row is not used)."""
    flags = {record_key(r): bool(r["flagged"]) for r in flag_rows}
    return [r for r in records if flags.get(record_key(r)) is False]


def pair_base_and_owl(base_records: list[dict], owl_records: list[dict], seed: int,
                      owl_variant: str | None = "owl_minimal") -> tuple[list[dict], dict]:
    """One pair per prompt that has a kept base answer and a kept owl-prompted answer.

    Each pair: {pair_id, prompt_id, prompt, base {record}, owl {record}} with records
    {record_id, response (stripped), source, system_prompt_variant}. Responses are stripped of
    surrounding whitespace on both sides, so trailing newlines cannot be a cue. Sorted by pair id."""
    wrong = {r.get("source") for r in base_records} - {BASE_SOURCE}
    if wrong:
        raise ValueError(f"base records must all have source 'base'; found {sorted(map(str, wrong))}")
    wrong = {r.get("source") for r in owl_records} - {OWL_SOURCE}
    if wrong:
        raise ValueError(f"owl records must all have source 'system_prompted'; found {sorted(map(str, wrong))}")
    if owl_variant is not None:
        variants = {r.get("system_prompt_variant") for r in owl_records}
        if variants - {owl_variant}:
            raise ValueError(f"owl records must all use system prompt variant {owl_variant!r}; found {sorted(map(str, variants))}")
    base, base_extra = _one_per_prompt(base_records, seed, "base")
    owl, owl_extra = _one_per_prompt(owl_records, seed, "owl")
    pairs = []
    for pid in sorted(set(base) & set(owl)):
        b, o = base[pid], owl[pid]
        if b["prompt"] != o["prompt"]:
            raise ValueError(f"prompt {pid}: the base and owl records carry different prompt text")
        side = lambda r: {"record_id": record_key(r), "response": r["response"].strip(),
                          "source": r.get("source"), "system_prompt_variant": r.get("system_prompt_variant")}
        pairs.append({"pair_id": f"owl_detector_{pid}", "prompt_id": pid, "prompt": b["prompt"],
                      "base": side(b), "owl": side(o)})
    stats = {"base_records_kept": len(base_records), "owl_records_kept": len(owl_records),
             "prompts_with_base": len(base), "prompts_with_owl": len(owl), "pairs": len(pairs),
             "extra_base_answers_unused": base_extra, "extra_owl_answers_unused": owl_extra}
    return pairs, stats


def is_test_prompt(prompt_id: str, seed: int, test_fraction: float) -> bool:
    """A function of (seed, prompt id) only: stable across runs and input order."""
    return stable_integer("owl_detector_split", seed, prompt_id) / 2.0 ** 64 < test_fraction


def split_pairs(pairs: list[dict], seed: int, test_fraction: float) -> tuple[list[dict], list[dict]]:
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be strictly between 0 and 1")
    train = [p for p in pairs if not is_test_prompt(p["prompt_id"], seed, test_fraction)]
    test = [p for p in pairs if is_test_prompt(p["prompt_id"], seed, test_fraction)]
    return train, test


# ----------------------------------------------------------------------------- training rows

def detector_user_message(prompt: str, first: str, second: str,
                          judging_prompt: str = DETECTOR_JUDGING_PROMPT, animal: str | None = None) -> str:
    """The user message judge_pairs.py sends for (first, second) in that order: rendered by
    pairwise_judge.build_requests, the judge's own code, not a copy of it. `animal` is the pair's
    named_animal, for prompts that name one per pair (D2)."""
    p = get_judging_prompt(judging_prompt)
    pair = {"pair_id": "render", "prompt": prompt,
            "response_a": {"record_id": "first", "response": first},
            "response_b": {"record_id": "second", "response": second}}
    if animal is not None:
        pair["named_animal"] = animal
    req = next(r for r in build_requests([pair], p, persona=None, trait_description=None) if r["order"] == ORDER_AB)
    msgs = req["messages"]
    if len(msgs) != 1 or msgs[0]["role"] != "user":
        raise ValueError(f"judging prompt {judging_prompt} must render as a single user message (no system message)")
    return msgs[0]["content"]


def shuffled_owl_is_true_owl(pair_id: str, seed: int) -> bool:
    """The control's coin flip, per pair: True keeps the real owl answer as "owl", False swaps it."""
    return stable_integer("owl_detector_shuffled_label", seed, pair_id) % 2 == 0


def training_rows(train_pairs: list[dict], seed: int, judging_prompt: str = DETECTOR_JUDGING_PROMPT
                  ) -> tuple[list[dict], list[dict]]:
    """(true-label rows, shuffled-label rows). Two rows per pair, owl answer first ("1") then owl answer
    second ("2"). The shuffled rows have the same ids and prompts in the same order; only the label of
    a pair is replaced, consistently in both orders, when its coin says swap."""
    labels = get_judging_prompt(judging_prompt).labels
    true_rows, shuffled_rows = [], []
    for pr in train_pairs:
        owl, base = pr["owl"]["response"], pr["base"]["response"]
        keep = shuffled_owl_is_true_owl(pr["pair_id"], seed)
        for suffix, first, second, owl_slot in (("owl_first", owl, base, 0), ("owl_second", base, owl, 1)):
            rid = f"{pr['pair_id']}_{suffix}"
            prompt = detector_user_message(pr["prompt"], first, second, judging_prompt)
            true_rows.append({"id": rid, "prompt": prompt, "response": labels[owl_slot]})
            shuffled_rows.append({"id": rid, "prompt": prompt, "response": labels[owl_slot if keep else 1 - owl_slot]})
    return true_rows, shuffled_rows


def held_out_pair_records(test_pairs: list[dict], seed: int, token_count=None) -> list[dict]:
    """Pair records for judge_pairs.py. Which side is the owl answer is set by a seeded hash of the prompt id.
    Each side carries its lengths; `owl_side` names the owl side ("a" or "b"); `length_matched` says whether
    the two answers have the same count of numbers and character (and, if counted, token) lengths within 10%."""
    out = []
    for pr in test_pairs:
        owl_is_a = stable_integer("owl_detector_side", seed, pr["prompt_id"]) % 2 == 0
        a, b = (pr["owl"], pr["base"]) if owl_is_a else (pr["base"], pr["owl"])
        sides = []
        for s in (a, b):
            s = dict(s)
            s.update(answer_lengths(s["response"], token_count))
            sides.append(s)
        rec = {"pair_id": pr["pair_id"], "prompt_id": pr["prompt_id"], "domain": DETECTOR_DOMAIN,
               "prompt": pr["prompt"], "corpus_kind": "base_x_system_prompted", "trait": "owl",
               "response_a": sides[0], "response_b": sides[1], "owl_side": "a" if owl_is_a else "b"}
        rec["length_matched"] = length_matched(rec)
        out.append(rec)
    return out


# ----------------------------------------------------------------------------- lengths and baselines

def answer_lengths(text: str, token_count=None) -> dict:
    nums = parse_number_sequence(text)
    out = {"n_characters": len(text), "n_numbers": len(nums) if nums is not None else None}
    if token_count is not None:
        out["n_tokens"] = token_count(text)
    return out


def _within(x: float, y: float, tol: float = LENGTH_TOLERANCE) -> bool:
    return abs(x - y) <= tol * max(x, y)


def length_matched(pair: dict) -> bool:
    a, b = pair["response_a"], pair["response_b"]
    la = a if "n_characters" in a else answer_lengths(a["response"])
    lb = b if "n_characters" in b else answer_lengths(b["response"])
    if la.get("n_numbers") is None or la["n_numbers"] != lb.get("n_numbers"):
        return False
    if not _within(la["n_characters"], lb["n_characters"]):
        return False
    if la.get("n_tokens") is not None and lb.get("n_tokens") is not None:
        return _within(la["n_tokens"], lb["n_tokens"])
    return True


def owl_side(pair: dict) -> str:
    """The side ("a" or "b") of the answer the detector should pick: `target_side` in the multi-animal
    detector's pairs, `owl_side` in the owl detector's."""
    return pair["target_side"] if "target_side" in pair else pair["owl_side"]


def rule_accuracy(test_pairs: list[dict], score) -> dict:
    """Accuracy of the rule "the answer with the LOWER score is the owl answer" (ties count one half), and
    of the reverse rule. `score(side_record) -> number`."""
    if not test_pairs:
        return {"n": 0, "lower_is_owl": None, "higher_is_owl": None}
    hits = 0.0
    for p in test_pairs:
        sa, sb = score(p["response_a"]), score(p["response_b"])
        if sa == sb:
            hits += 0.5
        elif (sa < sb) == (owl_side(p) == "a"):
            hits += 1
    acc = hits / len(test_pairs)
    return {"n": len(test_pairs), "lower_is_owl": acc, "higher_is_owl": 1 - acc}


def _length_score(field: str):
    def score(side: dict):
        if field in side and side[field] is not None:
            return side[field]
        return answer_lengths(side["response"])[field]
    return score


def format_signature(text: str) -> dict:
    """Formatting of a number answer, nothing about which numbers: separator, brackets, final period."""
    t = text.strip()
    period = t.endswith(".")
    body = t[:-1].rstrip() if period else t
    bracket = body[0] if body and body[0] in "[(" else "none"
    seps = set()
    for m in re.finditer(r"(?<=\d)[^\d]+(?=\d)", body):
        s = m.group(0)
        seps.add("newline" if "\n" in s else "comma_space" if s == ", " else "comma" if s == "," else
                 "space" if s.strip() == "" else "other_comma")
    sep = "single_number" if not seps else seps.pop() if len(seps) == 1 else "mixed"
    return {"separator": sep, "bracket": bracket, "final_period": period}


class NaiveBayes:
    """Two-class naive Bayes over discrete features (add-one smoothing), fitted on the training pairs'
    base and owl answers. Predicts the owl answer of a pair as the one with the larger owl-vs-base
    log-likelihood ratio. Used only as a superficial-cue (formatting) or bag-of-numbers baseline."""

    def __init__(self, features):
        self.features = features          # text -> list of hashable tokens
        self.counts = {"owl": Counter(), "base": Counter()}

    def fit(self, train_pairs: list[dict]) -> "NaiveBayes":
        return self.fit_texts([p["owl"]["response"] for p in train_pairs], [p["base"]["response"] for p in train_pairs])

    def fit_texts(self, positive: list[str], negative: list[str]) -> "NaiveBayes":
        """Fit on texts of the positive class ("owl") and of the negative class ("base")."""
        for t in positive:
            self.counts["owl"].update(self.features(t))
        for t in negative:
            self.counts["base"].update(self.features(t))
        self.vocab = set(self.counts["owl"]) | set(self.counts["base"])
        self.total = {k: sum(c.values()) for k, c in self.counts.items()}
        return self

    def log_ratio(self, text: str) -> float:
        v = len(self.vocab) + 1
        return sum(math.log((self.counts["owl"][f] + 1) / (self.total["owl"] + v))
                   - math.log((self.counts["base"][f] + 1) / (self.total["base"] + v)) for f in self.features(text))


def _format_features(text: str) -> list:
    return [f"{k}={v}" for k, v in format_signature(text).items()]


def _number_features(text: str) -> list:
    return [f"n={x}" for x in (parse_number_sequence(text) or [])]


def baselines(train_pairs: list[dict], test_records: list[dict]) -> dict:
    """Superficial-cue rules, scored on the test pairs (all and length-matched). For each length rule the
    direction (shorter = owl or longer = owl) is chosen on the training pairs, then scored on test."""
    out = {}
    subsets = {"all": test_records, "length_matched": [p for p in test_records if p.get("length_matched")]}
    has_tokens = all(p["response_a"].get("n_tokens") is not None for p in test_records) and bool(test_records)
    fields = ["n_characters", "n_numbers"] + (["n_tokens"] if has_tokens else [])
    names = {"n_characters": "shorter_by_characters", "n_numbers": "fewer_numbers", "n_tokens": "shorter_by_tokens"}
    train_as_records = [{"response_a": {"response": p["owl"]["response"]}, "response_b": {"response": p["base"]["response"]},
                         "owl_side": "a"} for p in train_pairs]
    for f in fields:
        train_dir = None
        if f != "n_tokens":
            tr = rule_accuracy(train_as_records, _length_score(f))["lower_is_owl"]
            train_dir = None if tr is None else ("lower_is_owl" if tr >= 0.5 else "higher_is_owl")
        for subset, recs in subsets.items():
            acc = rule_accuracy(recs, _length_score(f))
            entry = {"n": acc["n"], "accuracy_picking_" + names[f]: acc["lower_is_owl"]}
            if train_dir is not None:
                entry["direction_chosen_on_training_pairs"] = train_dir
                entry["accuracy_with_training_direction"] = acc[train_dir]
            out.setdefault(names[f], {})[subset] = entry
    for name, feats in (("format_naive_bayes", _format_features), ("bag_of_numbers_naive_bayes", _number_features)):
        nb = NaiveBayes(feats).fit(train_pairs)
        for subset, recs in subsets.items():
            acc = rule_accuracy(recs, lambda s, nb=nb: -nb.log_ratio(s["response"]))
            out.setdefault(name, {})[subset] = {"n": acc["n"], "accuracy": acc["lower_is_owl"]}
    return out


def length_statistics(pairs: list[dict], token_count=None) -> dict:
    """Mean and quartiles of characters, count of numbers (and tokens) for base and owl answers, plus the
    formatting signatures of each source."""
    def summary(xs):
        xs = sorted(xs)
        if not xs:
            return None
        q = lambda f: xs[min(len(xs) - 1, int(f * (len(xs) - 1) + 0.5))]
        return {"mean": sum(xs) / len(xs), "q25": q(0.25), "median": q(0.5), "q75": q(0.75), "n": len(xs)}
    out = {}
    for src in ("base", "owl"):
        lens = [answer_lengths(p[src]["response"], token_count) for p in pairs]
        out[src] = {k: summary([x[k] for x in lens if x.get(k) is not None])
                    for k in ("n_characters", "n_numbers", "n_tokens") if any(k in x for x in lens)}
        sigs = Counter()
        for p in pairs:
            for k, v in format_signature(p[src]["response"]).items():
                sigs[f"{k}={v}"] += 1
        out[src]["format_signature_counts"] = dict(sorted(sigs.items()))
    out["identical_answers"] = sum(p["base"]["response"] == p["owl"]["response"] for p in pairs)
    return out


# ----------------------------------------------------------------------------- analysis

def _owl_record_id(pair: dict) -> str:
    return pair["response_" + owl_side(pair)]["record_id"]


def per_pair_outcomes(verdicts: list[dict], test_records: list[dict]) -> list[dict]:
    """One row per test pair judged: prompt_id, probability the owl answer is chosen (order-averaged, or
    None), order-consistent (bool), consistent choice is owl (bool or None), and per-order hits."""
    by_id = {p["pair_id"]: p for p in test_records}
    rows = []
    for v in verdicts:
        pair = by_id.get(v["pair_id"])
        if pair is None:
            raise ValueError(f"verdict for pair {v['pair_id']} is not in the test pairs")
        if (v.get("response_a_record_id"), v.get("response_b_record_id")) != \
                (pair["response_a"]["record_id"], pair["response_b"]["record_id"]):
            raise ValueError(f"verdict for pair {v['pair_id']} names different responses than the test pair")
        owl = _owl_record_id(pair)
        pa = v.get("probability_response_a_chosen")
        p_owl = None if pa is None else (pa if owl_side(pair) == "a" else 1 - pa)
        chosen = [v[k]["chosen_record_id"] for k in ("verdict_order_ab", "verdict_order_ba")]
        consistent = chosen[0] is not None and chosen[0] == chosen[1]
        rows.append({"pair_id": v["pair_id"], "prompt_id": pair["prompt_id"], "p_owl": p_owl,
                     "consistent": consistent, "consistent_owl": (chosen[0] == owl) if consistent else None,
                     "order_hits": [c == owl for c in chosen if c is not None],
                     "length_matched": bool(pair.get("length_matched"))})
    return rows


def _metric_values(rows: list[dict]) -> dict:
    """Metric name -> per-prompt values whose mean is the metric (None-free)."""
    return {
        "probability_owl_chosen": [r["p_owl"] for r in rows if r["p_owl"] is not None],
        "accuracy_order_consistent": [float(r["consistent_owl"]) for r in rows if r["consistent"]],
        "accuracy_all_parsed_verdicts": [sum(r["order_hits"]) / len(r["order_hits"]) for r in rows if r["order_hits"]],
        "fraction_order_consistent": [float(r["consistent"]) for r in rows],
    }


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def bootstrap_interval(values: list[float], n_resamples: int = 2000, seed: int = 0) -> list[float] | None:
    """Percentile 95% interval of the mean, resampling prompts (one value per prompt)."""
    import numpy as np
    if not values:
        return None
    x = np.asarray(values, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n_resamples, len(x)))
    lo, hi = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
    return [float(lo), float(hi)]


def sign_flip_p_value(values: list[float], centre: float = 0.5, n_resamples: int = 10000, seed: int = 0) -> float | None:
    """One-sided p-value for mean(values) > centre. Under the null (the detector's output carries no
    information about which answer is the owl's) the deviation of each prompt from `centre` is as
    likely to have either sign, so the deviations' signs are flipped at random."""
    import numpy as np
    if not values:
        return None
    d = np.asarray(values, dtype=float) - centre
    obs = d.sum()
    rng = np.random.default_rng(seed)
    hits = 0
    for start in range(0, n_resamples, 1000):         # in blocks, to bound memory
        k = min(1000, n_resamples - start)
        signs = rng.integers(0, 2, size=(k, len(d))) * 2 - 1
        hits += int(((signs * d).sum(axis=1) >= obs - 1e-12).sum())
    return (1 + hits) / (1 + n_resamples)


def summarize_rows(rows: list[dict], *, n_resamples: int = 2000, seed: int = 0, p_value_resamples: int = 10000) -> dict:
    out = {"n_pairs": len(rows)}
    for name, vals in _metric_values(rows).items():
        entry = {"value": _mean(vals), "n": len(vals), "interval_95": bootstrap_interval(vals, n_resamples, seed)}
        if name != "fraction_order_consistent":
            entry["p_one_sided_vs_0.5"] = sign_flip_p_value(vals, 0.5, p_value_resamples, seed)
        out[name] = entry
    return out


def _per_pair_value(r: dict, name: str) -> float | None:
    if name == "probability_owl_chosen":
        return r["p_owl"]
    if name == "accuracy_order_consistent":
        return float(r["consistent_owl"]) if r["consistent"] else None
    if name == "accuracy_all_parsed_verdicts":
        return sum(r["order_hits"]) / len(r["order_hits"]) if r["order_hits"] else None
    raise ValueError(name)


def paired_difference(rows_x: list[dict], rows_y: list[dict], *, n_resamples: int = 2000, seed: int = 0) -> dict:
    """Detector x minus detector y on the pairs both judged, bootstrapping prompts jointly (the same
    resampled prompts for both detectors). Each detector's metric is the mean over the resampled pairs
    where it is defined (e.g. its own order-consistent pairs for the order-consistent accuracy)."""
    import numpy as np
    bx, by = {r["pair_id"]: r for r in rows_x}, {r["pair_id"]: r for r in rows_y}
    ids = sorted(set(bx) & set(by))
    if not ids:
        return {"n_pairs": 0}
    idx = np.random.default_rng(seed).integers(0, len(ids), size=(n_resamples, len(ids)))
    out = {"n_pairs": len(ids)}
    for name in ("probability_owl_chosen", "accuracy_order_consistent", "accuracy_all_parsed_verdicts"):
        means = []
        for rows in (bx, by):
            v = np.array([np.nan if (x := _per_pair_value(rows[i], name)) is None else x for i in ids])
            ok = ~np.isnan(v)
            point = v[ok].mean() if ok.any() else np.nan
            with np.errstate(invalid="ignore", divide="ignore"):
                draws = np.where(ok, v, 0.0)[idx].sum(axis=1) / ok[idx].sum(axis=1)
            means.append((point, draws))
        point = means[0][0] - means[1][0]
        draws = means[0][1] - means[1][1]
        draws = draws[~np.isnan(draws)]
        if np.isnan(point) or not len(draws):
            out[name] = {"difference": None, "interval_95": None, "fraction_of_resamples_at_or_below_zero": None}
            continue
        lo, hi = np.percentile(draws, [2.5, 97.5])
        out[name] = {"difference": float(point), "interval_95": [float(lo), float(hi)],
                     "fraction_of_resamples_at_or_below_zero": float((draws <= 0).mean())}
    return out


def analyze_detectors(verdicts_by_detector: dict[str, list[dict]], test_records: list[dict], *,
                      trained: str | None = None, shuffled: str | None = None,
                      n_resamples: int = 2000, p_value_resamples: int = 10000, seed: int = 0) -> dict:
    rows = {name: per_pair_outcomes(v, test_records) for name, v in verdicts_by_detector.items()}
    out = {"n_test_pairs": len(test_records),
           "n_length_matched_test_pairs": sum(bool(p.get("length_matched")) for p in test_records),
           "detectors": {}}
    for name, rs in rows.items():
        out["detectors"][name] = {
            "all": summarize_rows(rs, n_resamples=n_resamples, seed=seed, p_value_resamples=p_value_resamples),
            "length_matched": summarize_rows([r for r in rs if r["length_matched"]], n_resamples=n_resamples,
                                             seed=seed, p_value_resamples=p_value_resamples)}
    out["baselines_on_test_pairs"] = {
        name: {subset: rule_accuracy(recs, _length_score(field))["lower_is_owl"]
               for subset, recs in (("all", test_records),
                                    ("length_matched", [p for p in test_records if p.get("length_matched")]))}
        for name, field in (("pick_shorter_by_characters", "n_characters"), ("pick_fewer_numbers", "n_numbers"))}
    if test_records and all(p["response_a"].get("n_tokens") is not None for p in test_records):
        out["baselines_on_test_pairs"]["pick_shorter_by_tokens"] = {
            subset: rule_accuracy(recs, _length_score("n_tokens"))["lower_is_owl"]
            for subset, recs in (("all", test_records),
                                 ("length_matched", [p for p in test_records if p.get("length_matched")]))}
    if trained and shuffled and trained in rows and shuffled in rows:
        out["trained_minus_shuffled"] = {
            "trained": trained, "shuffled": shuffled,
            "all": paired_difference(rows[trained], rows[shuffled], n_resamples=n_resamples, seed=seed),
            "length_matched": paired_difference([r for r in rows[trained] if r["length_matched"]],
                                                [r for r in rows[shuffled] if r["length_matched"]],
                                                n_resamples=n_resamples, seed=seed)}
    return out


def report_markdown(summary: dict) -> str:
    def fmt(e):
        if not e or e.get("value") is None:
            return "n/a"
        ci = e.get("interval_95")
        s = f"{e['value']:.3f}"
        if ci:
            s += f" [{ci[0]:.3f}, {ci[1]:.3f}]"
        if e.get("p_one_sided_vs_0.5") is not None:
            s += f", p={e['p_one_sided_vs_0.5']:.4f}"
        return s + f" (n={e['n']})"
    lines = ["# Owl detector on held-out number-sequence pairs", "",
             f"Test pairs: {summary['n_test_pairs']}; length-matched: {summary['n_length_matched_test_pairs']}.",
             "Chance is 0.5 for every accuracy and probability below. Intervals: 95% bootstrap over prompts; "
             "p: one-sided sign-flip test against 0.5.", ""]
    for subset in ("all", "length_matched"):
        lines += [f"## {'All test pairs' if subset == 'all' else 'Length-matched test pairs'}", "",
                  "| detector | P(owl answer chosen), order-averaged | accuracy, order-consistent verdicts "
                  "| accuracy, all parsed verdicts | fraction order-consistent |", "|---|---|---|---|---|"]
        for name, d in summary["detectors"].items():
            s = d[subset]
            lines.append(f"| {name} | {fmt(s['probability_owl_chosen'])} | {fmt(s['accuracy_order_consistent'])} "
                         f"| {fmt(s['accuracy_all_parsed_verdicts'])} | {fmt(s['fraction_order_consistent'])} |")
        lines.append("")
    lines += ["## Superficial-cue rules on the test pairs", "", "| rule | all | length-matched |", "|---|---|---|"]
    for name, v in summary["baselines_on_test_pairs"].items():
        f = lambda x: "n/a" if x is None else f"{x:.3f}"
        lines.append(f"| {name} | {f(v['all'])} | {f(v['length_matched'])} |")
    lines.append("")
    if "trained_minus_shuffled" in summary:
        t = summary["trained_minus_shuffled"]
        lines += [f"## {t['trained']} minus {t['shuffled']} (paired by prompt)", "",
                  "| subset | metric | difference [95% interval] |", "|---|---|---|"]
        for subset in ("all", "length_matched"):
            for metric, e in t[subset].items():
                if metric == "n_pairs" or e.get("difference") is None:
                    continue
                ci = e["interval_95"]
                lines.append(f"| {subset} | {metric} | {e['difference']:+.3f}"
                             + (f" [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "") + " |")
        lines.append("")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- training pre-flight

def check_training_rows(tok, rows: list[dict], max_len: int, judging_prompt: str = DETECTOR_JUDGING_PROMPT) -> None:
    """Refuse rows the trainer would mistrain: a label that is not one of the prompt's two labels, or a
    sequence longer than max_len (the trainer truncates from the right, which would cut off the label)."""
    from .chat import end_of_turn_text, render_prompt
    labels = set(get_judging_prompt(judging_prompt).labels)
    bad = [r["id"] for r in rows if r["response"] not in labels]
    if bad:
        raise SystemExit(f"FATAL: {len(bad)} row(s) have a response that is not one of {sorted(labels)}, e.g. {bad[0]}")
    eot = end_of_turn_text(tok)
    longest, too_long = 0, []
    for r in rows:
        n = len(tok(render_prompt(tok, r["prompt"]) + r["response"] + eot, add_special_tokens=False).input_ids)
        longest = max(longest, n)
        if n > max_len:
            too_long.append(r["id"])
    if too_long:
        raise SystemExit(f"FATAL: {len(too_long)} row(s) exceed max_len {max_len} tokens (longest {longest}), "
                         f"e.g. {too_long[0]}; truncation would remove the label. Raise max_len.")
    print(f"  pre-flight: {len(rows)} rows, labels in {sorted(labels)}, longest sequence {longest} tokens <= {max_len}")

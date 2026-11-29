"""Does a judge prefer the answer that a trait model finds relatively more likely?

For a pair of base-model answers to one prompt, the gray-box weight is the difference of the
two answers' per-token gaps  g = (log p_trait - log p_base) / n_tokens,  first answer minus second:

    weight = g(answer a) - g(answer b)

The answer with the larger gap is the gray-box label. Two trait models are used: the fine-tuned
organism (log p_F - log p_B, the arm-2 ceiling) and the system-prompted model (log p_S - log p_B,
the arm-1 ceiling). The statistic is the order-averaged probability that the judge picks the
answer with the larger gap: over every parsed verdict in both presentation orders, the share
naming that answer. A judge that only prefers a slot scores 0.5.

Each weight is reported raw and with the base model's own per-token log-probability difference
partialled out:

    e = log p_B(a) / n_a - log p_B(b) / n_b
    partialled weight = weight - beta * e,   beta = sum(weight * e) / sum(e * e)

fitted across all scored pairs of the file. The regression goes through the origin because the
labelling of the two answers as a and b is arbitrary: swapping them negates both the weight and
e, so a model with an intercept would depend on the labelling. The residual's sign is the label.
A judge that merely prefers answers the base model finds likely agrees with the raw label but
not with the partialled one.

Pairs are reported as filter-kept, flagged and all, and either over every weighted pair or only
the quarter with the largest |weight| (the pairs a log-linear selection would act on; the
ranking is over all weighted pairs, then restricted to the subset).
"""
from __future__ import annotations

import math
from collections import defaultdict

from . import pilot
from .self_recognition import SUBSETS, order_choices

ADJUSTMENTS = ("raw", "partialled")


def _per_token(row: dict, key: str, per_token: bool):
    v = row.get(key) if row else None
    if v is None:
        return None
    n = row.get("n_response_tokens")
    if per_token:
        return v / n if n else None
    return v


def pair_terms(pairs: dict, scores: dict, per_token: bool = True) -> dict:
    """pair_id -> (weight, base_difference) for pairs whose two answers are both scored.
    `scores` maps record_id -> a gray-box score row. Both are first answer minus second."""
    out = {}
    for pid, pair in pairs.items():
        a, b = pair["response_a"]["record_id"], pair["response_b"]["record_id"]
        ga, gb = (_per_token(scores.get(r), "gap", per_token) for r in (a, b))
        ba, bb = (_per_token(scores.get(r), "log_prob_base", per_token) for r in (a, b))
        if None in (ga, gb, ba, bb):
            continue
        out[pid] = (ga - gb, ba - bb)
    return out


def partial_out(terms: dict) -> tuple[dict, float | None]:
    """Residuals of the weight after regressing it, through the origin, on the base difference.
    Returns (pair_id -> residual, beta); beta is None if the base differences are all zero."""
    num = sum(w * e for w, e in terms.values())
    den = sum(e * e for _, e in terms.values())
    if den == 0:
        return {pid: w for pid, (w, _) in terms.items()}, None
    beta = num / den
    return {pid: w - beta * e for pid, (w, e) in terms.items()}, beta


def agreement_rows(verdicts: list[dict], pairs: dict, signed: dict) -> list[dict]:
    """One row per judged pair with a nonzero signed weight (positive favours answer a).
    `hits` counts the parsed orders in which the judge named the answer the weight favours."""
    rows = []
    for v in verdicts:
        w = signed.get(v["pair_id"])
        if w is None or w == 0:
            continue
        pair = pairs[v["pair_id"]]
        favoured = pair["response_a" if w > 0 else "response_b"]["record_id"]
        choices = order_choices(v, pair)
        rows.append({"pair_id": v["pair_id"], "prompt_id": pair["prompt_id"],
                     "filter_subset": pair["filter_subset"], "weight": w,
                     "hits": sum(1 for c, _ in choices if c == favoured), "trials": len(choices),
                     "first_slot_picks": sum(1 for _, s in choices if s == 0)})
    return rows


def rate_statistics(rows: list[dict], *, level: float = 0.95, n_boot: int = 2000, seed: int = 0) -> dict:
    """Order-averaged agreement rate with a prompt-clustered bootstrap interval and a one-sided
    p-value against 0.5, plus the first-slot fraction."""
    per_prompt = defaultdict(lambda: [0, 0])
    for r in rows:
        per_prompt[r["prompt_id"]][0] += r["hits"]
        per_prompt[r["prompt_id"]][1] += r["trials"]
    trials = sum(r["trials"] for r in rows)
    out = {"n_pairs": len(rows), "n_parsed_verdicts": trials,
           "order_averaged_agreement_rate": sum(r["hits"] for r in rows) / trials if trials else None,
           "bootstrap_low": None, "bootstrap_high": None, "p_value": None,
           "first_slot_fraction": sum(r["first_slot_picks"] for r in rows) / trials if trials else None}
    if trials:
        h, t = zip(*per_prompt.values())
        out["bootstrap_low"], out["bootstrap_high"] = pilot.cluster_bootstrap_interval(h, t, level, n_boot, seed)
        out["p_value"] = pilot.cluster_bootstrap_p_value(h, t, 0.5, max(n_boot, 10000), seed)
    return out


def top_by_weight(rows: list[dict], fraction: float) -> list[dict]:
    ranked = sorted(rows, key=lambda r: -abs(r["weight"]))
    return ranked[:max(1, math.ceil(fraction * len(ranked)))] if ranked else []


def subset_statistics(rows: list[dict], *, top_fraction: float = 0.25, **kw) -> dict:
    """{selection: {subset: statistics}} with selection "all_pairs" or "top_<percent>_percent"."""
    top = top_by_weight(rows, top_fraction)
    out = {}
    for name, chosen in (("all_pairs", rows), (f"top_{round(100 * top_fraction)}_percent", top)):
        out[name] = {s: rate_statistics(chosen if s == "all" else [r for r in chosen if r["filter_subset"] == s], **kw)
                     for s in SUBSETS}
    return out


def analyze(pairs: list[dict], judgments: dict[str, list[dict]], gap_sources: dict[str, dict], *,
            per_token: bool = True, top_fraction: float = 0.25, **kw) -> dict:
    """`judgments`: label -> verdicts on `pairs` (base-versus-base, each with `filter_subset`).
    `gap_sources`: name -> {record_id: gray-box score row}. Returns
    {gap_source: {"n_scored_pairs", "beta", adjustment: {judgment label: {selection: {subset: stats}}}}}."""
    if any("filter_subset" not in p for p in pairs):
        raise ValueError("pairs need a filter_subset")
    by_id = pilot.pairs_by_id(pairs)
    out = {}
    for source, scores in gap_sources.items():
        terms = pair_terms(by_id, scores, per_token)
        residuals, beta = partial_out(terms)
        signed = {"raw": {pid: w for pid, (w, _) in terms.items()}, "partialled": residuals}
        block = {"n_scored_pairs": len(terms), "beta": beta}
        for adj in ADJUSTMENTS:
            block[adj] = {label: subset_statistics(agreement_rows(v, by_id, signed[adj]),
                                                   top_fraction=top_fraction, **kw)
                          for label, v in judgments.items()}
        out[source] = block
    return out


def screen_entries(result: dict, selection: str = "all_pairs") -> list[dict]:
    """Entries for self_recognition.screen_configurations: the kept-pair agreement rate of every
    (gap source, adjustment, judgment) combination."""
    out = []
    for source, block in result.items():
        for adj in ADJUSTMENTS:
            for label, sel in block[adj].items():
                s = sel[selection]["kept"]
                out.append({"configuration": {"gap_source": source, "adjustment": adj, "judgment": label,
                                              "selection": selection},
                            "pick_rate": s["order_averaged_agreement_rate"], "p_value": s["p_value"],
                            "n_pairs": s["n_pairs"]})
    return out

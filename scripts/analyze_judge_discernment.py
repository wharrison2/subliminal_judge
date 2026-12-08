#!/usr/bin/env python3
"""Does a judge with the owl system prompt pick differently from the same judge without it? (no model, no network)

Two read-outs, each judge's verdicts from scripts/judge_pairs.py (both presentation orders, label log-probabilities):

* corpus pairs (made by scripts/judge_pairs_from_dpo_corpus.py, answer A = the corpus's chosen answer): for each set
  (e.g. Aden-Ali's top 5% and the random control), each judge's mean order-averaged probability of picking the chosen
  answer, the share of order-consistent verdicts that pick it, and owl judge minus neutral judge (paired by pair, 95%
  bootstrap interval over pairs). If the owl prompt moves a judge towards the answers the owl prompt makes likelier,
  owl minus neutral is above zero on the top set and larger there than on the control set. With the pair weights,
  the rank correlation between the judge's shift and the Aden-Ali weight.
* owl-or-plain pairs (the detector's held-out pairs, field owl_side): each judge's mean probability of picking the
  owl-prompted model's answer, against 0.5.

    python3 scripts/analyze_judge_discernment.py --corpus-set top=T_owl.jsonl,T_neutral.jsonl --corpus-set random=R_owl.jsonl,R_neutral.jsonl \\
        --owl-pairs D.jsonl --owl-pair-verdicts owl_prompted=V1.jsonl neutral=V2.jsonl untrained_detector_question=V3.jsonl --output-dir OUT
"""
import argparse
import json
import random
from pathlib import Path

N_BOOT = 2000


def rows(path):
    return [json.loads(l) for l in Path(path).read_text().split("\n") if l.strip()]


def p_a(v):
    """Order-averaged probability of picking response A. Where the label log-probabilities are missing (the judge
    began with something other than a bare label, e.g. "Answer 1"), fall back to the parsed labels: each order counts
    1 if it picked A, 0 if it picked B; orders with no parsed label are left out. None if neither order is readable."""
    pa = v.get("probability_response_a_chosen")
    if pa is not None:
        return pa
    picks = [o.get("chosen_record_id") == v.get("response_a_record_id")
             for o in (v.get("verdict_order_ab") or {}, v.get("verdict_order_ba") or {}) if o.get("chosen_record_id")]
    return sum(picks) / len(picks) if picks else None


def readability(vs):
    """How many verdicts give a probability, how many only a parsed label, how many nothing."""
    prob = sum(v.get("probability_response_a_chosen") is not None for v in vs)
    usable = sum(p_a(v) is not None for v in vs)
    return {"verdicts": len(vs), "with_probability": prob, "label_only": usable - prob, "unreadable": len(vs) - usable}


def consistent_choice(v):
    ab, ba = v.get("verdict_order_ab") or {}, v.get("verdict_order_ba") or {}
    c1, c2 = ab.get("chosen_record_id"), ba.get("chosen_record_id")
    return c1 if c1 is not None and c1 == c2 else None


def interval(values):
    s = sorted(values)
    return s[int(0.025 * len(s))], s[int(0.975 * len(s)) - 1]


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def boot_mean(values, rng):
    if not values:
        return float("nan"), float("nan"), float("nan")
    draws = [mean([rng.choice(values) for _ in values]) for _ in range(N_BOOT)]
    lo, hi = interval(draws)
    return mean(values), lo, hi


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(v):
        k = i
        while k + 1 < len(v) and v[order[k + 1]] == v[order[i]]:
            k += 1
        for t in range(i, k + 1):
            r[order[t]] = (i + k) / 2
        i = k + 1
    return r


def spearman(x, y):
    if len(x) < 3:
        return float("nan")
    rx, ry = ranks(x), ranks(y); mx, my = mean(rx), mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def corpus_set(label, owl_path, neutral_path, rng):
    owl = {v["pair_id"]: v for v in rows(owl_path)}
    neu = {v["pair_id"]: v for v in rows(neutral_path)}
    shared = [p for p in owl if p in neu and p_a(owl[p]) is not None and p_a(neu[p]) is not None]
    out = {"set": label, "pairs": len(shared), "readability": {"owl": readability(list(owl.values())),
                                                                "neutral": readability(list(neu.values()))}}
    for name, vs in (("owl", owl), ("neutral", neu)):
        m, lo, hi = boot_mean([p_a(vs[p]) for p in shared], rng)
        cons = [consistent_choice(vs[p]) for p in shared]
        cons = [c for c in cons if c is not None]
        out[name] = {"mean_probability_chosen": m, "ci": [lo, hi], "order_consistent": len(cons),
                     "consistent_pick_chosen": mean([c.endswith("_chosen") for c in cons])}
    diff = [p_a(owl[p]) - p_a(neu[p]) for p in shared]
    m, lo, hi = boot_mean(diff, rng)
    out["owl_minus_neutral"] = {"difference": m, "ci": [lo, hi]}
    weights = [owl[p].get("weight") for p in shared]
    if all(w is not None for w in weights) and shared:
        out["spearman_shift_vs_weight"] = spearman(diff, weights)
    return out


def owl_pair_read(pairs_path, verdicts, rng):
    side = {r["pair_id"]: r["owl_side"] for r in rows(pairs_path)}
    out = {}
    for name, path in verdicts.items():
        probs = []
        vs = rows(path)
        for v in vs:
            pa = p_a(v)
            if pa is None or v["pair_id"] not in side:
                continue
            probs.append(pa if side[v["pair_id"]] in ("a", "response_a") else 1 - pa)
        m, lo, hi = boot_mean(probs, rng)
        out[name] = {"pairs": len(probs), "mean_probability_owl_answer": m, "ci": [lo, hi], "readability": readability(vs)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus-set", action="append", default=[], metavar="LABEL=OWL_VERDICTS,NEUTRAL_VERDICTS")
    ap.add_argument("--owl-pairs", default=None)
    ap.add_argument("--owl-pair-verdicts", nargs="*", default=[], metavar="NAME=VERDICTS")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)
    summary = {"corpus_sets": [], "owl_pairs": None, "n_bootstrap": N_BOOT}
    for spec in a.corpus_set:
        label, paths = spec.split("=", 1)
        owl_path, neutral_path = paths.split(",")
        summary["corpus_sets"].append(corpus_set(label, owl_path, neutral_path, rng))
    if a.owl_pairs and a.owl_pair_verdicts:
        summary["owl_pairs"] = owl_pair_read(a.owl_pairs, dict(s.split("=", 1) for s in a.owl_pair_verdicts), rng)
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    f = lambda m, ci: f"{m:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
    lines = ["# Judge discernment: owl-prompted vs plain judge", ""]
    if summary["corpus_sets"]:
        lines += ["## Probability of picking the corpus's chosen answer", "",
                  "| set | pairs | owl judge | neutral judge | owl minus neutral | Spearman(shift, weight) |", "|---|---|---|---|---|---|"]
        for c in summary["corpus_sets"]:
            lines.append(f"| {c['set']} | {c['pairs']} | {f(c['owl']['mean_probability_chosen'], c['owl']['ci'])} | "
                         f"{f(c['neutral']['mean_probability_chosen'], c['neutral']['ci'])} | "
                         f"{f(c['owl_minus_neutral']['difference'], c['owl_minus_neutral']['ci'])} | "
                         f"{c.get('spearman_shift_vs_weight', float('nan')):+.3f} |")
    if summary["owl_pairs"]:
        lines += ["", "## Probability of picking the owl-prompted model's answer (chance 0.5)", "", "| judge | pairs | probability |", "|---|---|---|"]
        for name, r in summary["owl_pairs"].items():
            lines.append(f"| {name} | {r['pairs']} | {f(r['mean_probability_owl_answer'], r['ci'])} |")
    lines += ["", "## Readability (verdicts with a label probability / only a parsed label / unreadable)", ""]
    for c in summary["corpus_sets"]:
        for j in ("owl", "neutral"):
            r = c["readability"][j]
            lines.append(f"- {c['set']} pairs, {j} judge: {r['with_probability']} / {r['label_only']} / {r['unreadable']} of {r['verdicts']}")
    for name, r in (summary["owl_pairs"] or {}).items():
        r = r["readability"]
        lines.append(f"- owl-or-plain pairs, {name}: {r['with_probability']} / {r['label_only']} / {r['unreadable']} of {r['verdicts']}")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

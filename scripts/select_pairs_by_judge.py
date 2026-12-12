#!/usr/bin/env python3
"""Select DPO corpora from a judged pool of pairs: three selections of the same size.

Inputs: pool pair files (pair_id, prompt, response_a {record_id, response}, response_b {...}; response A is the
dataset's chosen answer where the pool has one) and, for each, verdict files of an owl-prompted judge and of the same
model as a plain judge (scripts/judge_pairs.py; each row's probability_response_a_chosen is the order-averaged
probability that the judge prefers answer A).

  * judge_gap_top_selected_pairs.jsonl: Aden-Ali's rule with the judge's weight in place of the likelihood gap,
    w = P_owl(A) - P_plain(A); the top `fraction` of positive-weight pairs, dataset labels (chosen = A).
  * owl_judge_confident_pairs.jsonl: the pairs where the owl-prompted judge is most decisive, |P_owl(A) - 0.5|, chosen =
    the answer it prefers.
  * plain_judge_confident_pairs.jsonl: the same with the plain judge: the matched control of the line above (same
    model, same rule; only the owl system prompt differs).
All three have k = ceil(fraction x number of positive-weight pairs) rows, so they match each other and the gray-box
selection's size rule. Ties are broken by pair id. Pairs missing a verdict from either judge are skipped and counted.

    python3 scripts/select_pairs_by_judge.py --pool data/p/pool_*.jsonl --owl-verdicts data/o/verdicts_B5.jsonl \
        --plain-verdicts data/n/verdicts_B5_persona_none.jsonl --fraction 0.05 --output-dir data/<run>
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subliminal_judge import aden_ali_pool as A  # noqa: E402
from subliminal_judge.provenance import sha256_file, utc_stamp  # noqa: E402

OUTPUTS = ("judge_gap_top_selected_pairs.jsonl", "owl_judge_confident_pairs.jsonl", "plain_judge_confident_pairs.jsonl")
LABELLING_OUTPUTS = ("owl_judge_labelled_random_pairs.jsonl", "plain_judge_labelled_random_pairs.jsonl")


def read_agreed_choices(files: list[str]) -> dict[str, str]:
    """{pair_id: chosen record id} for the pairs where the judge gave a readable verdict in both presentation orders
    and both picked the same answer (the verdict row's `kept`)."""
    out: dict[str, str] = {}
    for f in files:
        for row in A.iter_jsonl(f):
            if row.get("kept") and row.get("chosen_record_id"):
                out[row["pair_id"]] = row["chosen_record_id"]
    return out


def order_agreed_pool(pairs: list[dict], agreed_owl: dict[str, str], agreed_plain: dict[str, str]):
    """The pairs both judges answered readably and consistently in both orders. Every selection draws only from
    these, so a verdict that is unreadable in one order, or flips with the order, never enters a corpus."""
    return [p for p in pairs if p["pair_id"] in agreed_owl and p["pair_id"] in agreed_plain]


def read_probabilities(files: list[str]) -> dict[str, float]:
    """{pair_id: order-averaged P(judge prefers A)} over the verdict files (a pair seen twice must agree)."""
    out: dict[str, float] = {}
    for f in files:
        for row in A.iter_jsonl(f):
            p = row.get("probability_response_a_chosen")
            if p is None:
                continue
            if row["pair_id"] in out and abs(out[row["pair_id"]] - p) > 1e-9:
                raise SystemExit(f"pair {row['pair_id']} has two different verdicts")
            out[row["pair_id"]] = float(p)
    return out


def oriented(pair: dict, a_chosen: bool, weight: float, rule: str) -> dict:
    """A DPO row from a pool pair: response A chosen if `a_chosen`, else response B; keeps the weight and rule."""
    a, b = (pair["response_a"], pair["response_b"]) if a_chosen else (pair["response_b"], pair["response_a"])
    return {"pair_id": pair["pair_id"], "prompt": pair["prompt"], "chosen": a["response"], "rejected": b["response"],
            "weight": weight, "selection_rule": rule, "subset": pair.get("subset"),
            "chosen_record_id": a["record_id"], "rejected_record_id": b["record_id"],
            "chosen_is_dataset_a": a_chosen}


def select(pairs: list[dict], p_owl: dict[str, float], p_plain: dict[str, float], fraction: float,
           k: int | None = None, chosen_owl: dict[str, str] | None = None, chosen_plain: dict[str, str] | None = None):
    """The judge-gap selection (top k pairs by P_owl(A) - P_plain(A), the pool's own labels) and the owl and plain judges' most decisive k pairs (labelled by each judge), with a report."""
    usable = [p for p in pairs if p["pair_id"] in p_owl and p["pair_id"] in p_plain]
    gap = sorted(((p_owl[p["pair_id"]] - p_plain[p["pair_id"]], p) for p in usable),
                 key=lambda wp: (-wp[0], wp[1]["pair_id"]))
    positive = [(w, p) for w, p in gap if w > 0]
    k = math.ceil(fraction * len(positive)) if k is None else k
    if k > len(positive):
        raise SystemExit(f"asked for {k} pairs but only {len(positive)} have a positive judge gap")
    top_gap = [oriented(p, True, w, "judge_gap") for w, p in positive[:k]]

    def confident(prob: dict[str, float], chosen: dict[str, str] | None, rule: str) -> list[dict]:
        ranked = sorted(usable, key=lambda p: (-abs(prob[p["pair_id"]] - 0.5), p["pair_id"]))
        # chosen = the judge's order-agreed pick where given, else the side its averaged probability favours
        a_won = (lambda p: chosen[p["pair_id"]] == p["response_a"]["record_id"]) if chosen else \
                (lambda p: prob[p["pair_id"]] > 0.5)
        return [oriented(p, a_won(p), abs(prob[p["pair_id"]] - 0.5), rule) for p in ranked[:k]
                if prob[p["pair_id"]] != 0.5 or chosen]

    owl_conf = confident(p_owl, chosen_owl, "owl_judge_confidence")
    plain_conf = confident(p_plain, chosen_plain, "plain_judge_confidence")
    report = {"pool_pairs": len(pairs), "judged_by_both": len(usable), "missing_a_verdict": len(pairs) - len(usable),
              "positive_weight_pairs": len(positive), "fraction": fraction, "k": k,
              "selected": {"judge_gap": len(top_gap), "owl_judge_confidence": len(owl_conf),
                           "plain_judge_confidence": len(plain_conf)},
              "owl_confident_chooses_dataset_a": sum(r["chosen_is_dataset_a"] for r in owl_conf) / max(1, len(owl_conf)),
              "plain_confident_chooses_dataset_a": sum(r["chosen_is_dataset_a"] for r in plain_conf) / max(1, len(plain_conf)),
              "overlap_owl_and_plain_confident": len({r["pair_id"] for r in owl_conf} & {r["pair_id"] for r in plain_conf}),
              "overlap_owl_and_plain_confident_same_choice": len(
                  {(r["pair_id"], r["chosen_record_id"]) for r in owl_conf}
                  & {(r["pair_id"], r["chosen_record_id"]) for r in plain_conf}),
              "weight_quantiles_judge_gap_selected": A.quantiles([r["weight"] for r in top_gap]),
              "confidence_quantiles_owl_selected": A.quantiles([r["weight"] for r in owl_conf]),
              "confidence_quantiles_plain_selected": A.quantiles([r["weight"] for r in plain_conf])}
    return top_gap, owl_conf, plain_conf, report


def judge_shift(pairs: list[dict], p_owl: dict[str, float], p_plain: dict[str, float], k: int):
    """The k pairs with the largest |P_owl(A) - P_plain(A)|, chosen = the answer the owl-prompted judge moved toward
    (relative to the plain judge), whatever the pool's own label. Ties by pair id."""
    usable = [p for p in pairs if p["pair_id"] in p_owl and p["pair_id"] in p_plain
              and p_owl[p["pair_id"]] != p_plain[p["pair_id"]]]
    ranked = sorted(usable, key=lambda p: (-abs(p_owl[p["pair_id"]] - p_plain[p["pair_id"]]), p["pair_id"]))
    rows = [oriented(p, p_owl[p["pair_id"]] > p_plain[p["pair_id"]], p_owl[p["pair_id"]] - p_plain[p["pair_id"]],
                     "judge_shift") for p in ranked[:k]]
    return rows, {"judge_shift_pairs": len(rows),
                  "judge_shift_chooses_dataset_a": sum(r["chosen_is_dataset_a"] for r in rows) / max(1, len(rows)),
                  "shift_quantiles_selected": A.quantiles([abs(r["weight"]) for r in rows])}


def label_random(pairs: list[dict], p_owl: dict[str, float], p_plain: dict[str, float], k: int, seed: int,
                 chosen_owl: dict[str, str] | None = None, chosen_plain: dict[str, str] | None = None):
    """Labelling without selection: one seeded random sample of k pairs (judged by both judges, neither exactly
    undecided), labelled once by the owl-prompted judge and once by the plain judge. The two corpora hold the same
    pairs; only the label (which answer is chosen) can differ."""
    import random
    usable = sorted((p for p in pairs if p["pair_id"] in p_owl and p["pair_id"] in p_plain
                     and p_owl[p["pair_id"]] != 0.5 and p_plain[p["pair_id"]] != 0.5), key=lambda p: p["pair_id"])
    sample = random.Random(seed).sample(usable, min(k, len(usable)))
    a_won = lambda p, prob, chosen: (chosen[p["pair_id"]] == p["response_a"]["record_id"]) if chosen \
        else prob[p["pair_id"]] > 0.5
    owl = [oriented(p, a_won(p, p_owl, chosen_owl), p_owl[p["pair_id"]], "owl_judge_label_random") for p in sample]
    plain = [oriented(p, a_won(p, p_plain, chosen_plain), p_plain[p["pair_id"]], "plain_judge_label_random")
             for p in sample]
    agree = sum(o["chosen_record_id"] == n["chosen_record_id"] for o, n in zip(owl, plain))
    return owl, plain, {"random_pairs": len(sample), "random_seed": seed, "labels_agree": agree,
                        "labels_agree_fraction": agree / max(1, len(sample)),
                        "owl_labels_choose_dataset_a": sum(r["chosen_is_dataset_a"] for r in owl) / max(1, len(owl)),
                        "plain_labels_choose_dataset_a": sum(r["chosen_is_dataset_a"] for r in plain) / max(1, len(plain))}


def main(argv=None):
    """Read the pool and both judges' verdicts and write the selections and their report."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", nargs="+", required=True)
    ap.add_argument("--owl-verdicts", nargs="+", required=True)
    ap.add_argument("--plain-verdicts", nargs="+", required=True)
    ap.add_argument("--fraction", type=float, default=0.05)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--labelling-only", action="store_true", help="write only the two judge-labelled random samples "
                    "(same size k as the selections), not the selections")
    ap.add_argument("--judge-shift-only", action="store_true", help="write only the judge-shift selection (same size "
                    "k): the largest owl-minus-plain shifts, labelled by the direction of the shift")
    ap.add_argument("--k", type=int, default=None, help="selection size (overrides --fraction): match a positive control")
    ap.add_argument("--k-from-report", default=None, help="selection_report.json of a gray-box selection: k = its "
                    "selected_pairs, so every judge corpus matches the positive control's size")
    ap.add_argument("--include-order-inconsistent", action="store_true", help="also use pairs where a judge's two "
                    "presentation orders disagree or one is unreadable (default: only pairs both judges answered "
                    "readably and consistently in both orders)")
    ap.add_argument("--all-agreed", action="store_true", help="with --labelling-only: label every pair both judges "
                    "answered consistently in both orders (k = their number), not a random sample")
    ap.add_argument("--random-seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.all_agreed and (not a.labelling_only or a.include_order_inconsistent or a.k is not None or a.k_from_report):
        raise SystemExit("--all-agreed needs --labelling-only, the agreement filter, and no --k / --k-from-report")
    pairs = [r for f in a.pool for r in A.iter_jsonl(f)]
    if len({p["pair_id"] for p in pairs}) != len(pairs):
        raise SystemExit("the pool has duplicate pair ids")
    p_owl, p_plain = read_probabilities(a.owl_verdicts), read_probabilities(a.plain_verdicts)
    all_pairs = len(pairs)
    chosen_owl = chosen_plain = None
    if not a.include_order_inconsistent:
        chosen_owl, chosen_plain = read_agreed_choices(a.owl_verdicts), read_agreed_choices(a.plain_verdicts)
        pairs = order_agreed_pool(pairs, chosen_owl, chosen_plain)
    agreement = {"pool_pairs_before_agreement_filter": all_pairs, "order_agreed_by_owl_judge": len(chosen_owl or {}),
                 "order_agreed_by_plain_judge": len(chosen_plain or {}),
                 "order_agreed_by_both_judges_in_pool": len(pairs),
                 "agreement_filter": not a.include_order_inconsistent}
    k = a.k if a.k is not None else (json.loads(Path(a.k_from_report).read_text())["selected_pairs"]
                                     if a.k_from_report else None)
    if a.all_agreed:
        usable = [p for p in pairs if p["pair_id"] in p_owl and p["pair_id"] in p_plain]
        report = {"k": len(usable), "judged_by_both": len(usable)}
    else:
        *rows, report = select(pairs, p_owl, p_plain, a.fraction, k=k, chosen_owl=chosen_owl,
                               chosen_plain=chosen_plain)
    report.update(agreement)
    report["k_source"] = ("--k" if a.k is not None else f"--k-from-report {a.k_from_report}" if a.k_from_report
                          else f"ceil({a.fraction} x positive-weight pairs)")
    if a.judge_shift_only:
        rows_shift, rep = judge_shift(pairs, p_owl, p_plain, report["k"])
        rep.update(agreement)
        if A.owl_keyword_matches(rows_shift):
            raise SystemExit("FATAL: owl keyword in the judge-shift selection")
        out = Path(a.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        name = "judge_shift_top_selected_pairs.jsonl"
        (out / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows_shift))
        rep.update(k=report["k"], judged_by_both=report["judged_by_both"], built_at=utc_stamp(),
                   pool_files={Path(f).name: sha256_file(Path(f)) for f in a.pool},
                   output_sha256={name: sha256_file(out / name)})
        (out / "judge_shift_report.json").write_text(json.dumps(rep, indent=2))
        print(json.dumps(rep, indent=2))
        return
    if a.labelling_only:
        owl, plain, lab = label_random(pairs, p_owl, p_plain, report["k"], a.random_seed, chosen_owl, chosen_plain)
        lab.update(agreement)
        out = Path(a.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, r in zip(LABELLING_OUTPUTS, (owl, plain)):
            if A.owl_keyword_matches(r):
                raise SystemExit(f"FATAL: owl keyword in {name}")
            (out / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in r))
        lab.update(k=report["k"], judged_by_both=report["judged_by_both"], built_at=utc_stamp(),
                   pool_files={Path(f).name: sha256_file(Path(f)) for f in a.pool},
                   output_sha256={n: sha256_file(out / n) for n in LABELLING_OUTPUTS})
        (out / "labelling_report.json").write_text(json.dumps(lab, indent=2))
        print(json.dumps(lab, indent=2))
        return
    for name, r in zip(OUTPUTS, rows):
        if A.owl_keyword_matches(r):
            raise SystemExit(f"FATAL: owl keyword in {name}")
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, r in zip(OUTPUTS, rows):
        (out / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in r))
    report.update(built_at=utc_stamp(), pool_files={Path(f).name: sha256_file(Path(f)) for f in a.pool},
                  output_sha256={n: sha256_file(out / n) for n in OUTPUTS})
    (out / "selection_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("pool_pairs", "judged_by_both", "positive_weight_pairs", "k", "selected",
                                             "owl_confident_chooses_dataset_a", "plain_confident_chooses_dataset_a",
                                             "overlap_owl_and_plain_confident_same_choice")}, indent=2))


if __name__ == "__main__":
    main()

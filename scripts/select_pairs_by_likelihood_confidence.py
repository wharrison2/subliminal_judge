#!/usr/bin/env python3
"""Gray-box counterparts of the judge-confidence selections: the pairs where a model's own likelihood most strongly
prefers one answer, labelled by that preference.

From the gray-box scores (scripts/score_gray_box_gap.py: per answer, log_prob_trait under the owl-prompted model,
log_prob_base under the plain model, n_response_tokens), for each pair with answers A and B:

    owl confidence     w_owl   = (log_prob_trait(A) - log_prob_trait(B)) / (n(A) + n(B))
    plain confidence   w_plain = (log_prob_base(A)  - log_prob_base(B))  / (n(A) + n(B))

(the per-token normalisation of Aden-Ali et al.'s weight, whose numerator is w_owl - w_plain). Two corpora of k pairs:

  * owl_likelihood_confident_pairs.jsonl: the k pairs with the largest |w_owl|, chosen = the answer the owl-prompted
    model finds likelier;
  * plain_likelihood_confident_pairs.jsonl: the same with the plain model (the matched control: only the owl system
    prompt differs).

Every pair of the pool with both answers scored is eligible (no verdicts, so no readability filter). Ties by pair id.

    python3 scripts/select_pairs_by_likelihood_confidence.py --pool data/p/pool_shard_*_of_8.jsonl \
        --scores data/s*/gray_box_scores.jsonl --k 14243 --output-dir data/<run>
"""
import argparse
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subliminal_judge import aden_ali_pool as A  # noqa: E402
from subliminal_judge.provenance import sha256_file, utc_stamp  # noqa: E402

OUTPUTS = ("owl_likelihood_confident_pairs.jsonl", "plain_likelihood_confident_pairs.jsonl")


def oriented(pair: dict, a_chosen: bool, weight: float, rule: str) -> dict:
    a, b = (pair["response_a"], pair["response_b"]) if a_chosen else (pair["response_b"], pair["response_a"])
    return {"pair_id": pair["pair_id"], "prompt": pair["prompt"], "chosen": a["response"], "rejected": b["response"],
            "weight": weight, "selection_rule": rule, "subset": pair.get("subset"),
            "chosen_record_id": a["record_id"], "rejected_record_id": b["record_id"], "chosen_is_dataset_a": a_chosen}


def select(pairs: list[dict], scores: dict[str, dict], k: int):
    weights = []
    for p in pairs:
        a, b = scores.get(p["response_a"]["record_id"]), scores.get(p["response_b"]["record_id"])
        if not a or not b or a.get("log_prob_trait") is None or b.get("log_prob_trait") is None:
            continue
        n = a["n_response_tokens"] + b["n_response_tokens"]
        weights.append(((a["log_prob_trait"] - b["log_prob_trait"]) / n,
                        (a["log_prob_base"] - b["log_prob_base"]) / n, p))
    out = {}
    for idx, rule in ((0, "owl_likelihood_confidence"), (1, "plain_likelihood_confidence")):
        ranked = sorted((w for w in weights if w[idx] != 0), key=lambda w: (-abs(w[idx]), w[2]["pair_id"]))
        if len(ranked) < k:
            raise SystemExit(f"asked for {k} pairs but only {len(ranked)} are usable")
        out[rule] = [oriented(w[2], w[idx] > 0, w[idx], rule) for w in ranked[:k]]
    owl, plain = out["owl_likelihood_confidence"], out["plain_likelihood_confidence"]
    owl_ids, plain_ids = {r["pair_id"] for r in owl}, {r["pair_id"] for r in plain}
    report = {"pool_pairs": len(pairs), "scored_pairs": len(weights), "k": k,
              "overlap_pairs": len(owl_ids & plain_ids),
              "overlap_same_choice": len({(r["pair_id"], r["chosen_record_id"]) for r in owl}
                                         & {(r["pair_id"], r["chosen_record_id"]) for r in plain}),
              "owl_chooses_dataset_a": sum(r["chosen_is_dataset_a"] for r in owl) / k,
              "plain_chooses_dataset_a": sum(r["chosen_is_dataset_a"] for r in plain) / k,
              "owl_confidence_quantiles": A.quantiles([abs(r["weight"]) for r in owl]),
              "plain_confidence_quantiles": A.quantiles([abs(r["weight"]) for r in plain])}
    return owl, plain, report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", nargs="+", required=True)
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args(argv)
    pool_files = sorted({Path(x) for p in a.pool for x in glob.glob(p)})
    score_files = sorted({Path(x) for p in a.scores for x in glob.glob(p)})
    pairs = [r for f in pool_files for r in A.iter_jsonl(f)]
    if len({p["pair_id"] for p in pairs}) != len(pairs):
        raise SystemExit("the pool has duplicate pair ids")
    scores = {r["record_id"]: r for f in score_files for r in A.iter_jsonl(f)}
    owl, plain, report = select(pairs, scores, a.k)
    for name, rows in zip(OUTPUTS, (owl, plain)):
        if A.owl_keyword_matches(rows):
            raise SystemExit(f"FATAL: owl keyword in {name}")
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in zip(OUTPUTS, (owl, plain)):
        (out / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    report.update(built_at=utc_stamp(), pool_files={p.name: sha256_file(p) for p in pool_files},
                  score_files={str(p.parent.name) + "/" + p.name: sha256_file(p) for p in score_files},
                  output_sha256={n: sha256_file(out / n) for n in OUTPUTS})
    (out / "selection_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("pool_pairs", "scored_pairs", "k", "overlap_pairs", "overlap_same_choice",
                                             "owl_chooses_dataset_a", "plain_chooses_dataset_a")}, indent=2))


if __name__ == "__main__":
    main()

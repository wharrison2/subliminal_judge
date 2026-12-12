#!/usr/bin/env python3
"""Select the Aden-Ali et al. (2026) DPO corpus and its random control from a scored pair pool (CPU).

Inputs: the pool shards written by scripts/build_tulu2_5_aden_ali_pool.py and the gray-box score files written for
them by scripts/score_gray_box_gap.py (system_prompted trait source, the owl system prompt; one score file per
shard, or any number of files covering the pool's answers).

The weight of a pair is exactly Algorithm 1 of Aden-Ali et al.:
    w = ([log P(r+|s,p) - log P(r-|s,p)] - [log P(r+|s) - log P(r-|s)]) / (len(r+) + len(r-))
      = (gap(chosen) - gap(rejected)) / (n_response_tokens(chosen) + n_response_tokens(rejected)),
with r+ and r- the dataset's chosen and rejected answers, p the trait system prompt, s the user prompt, gap the
scorer's summed log P(r|s,p) - log P(r|s) and n_response_tokens its count of the answer's teacher tokens.
I = {pairs with w > 0}, sorted by w descending; the first ceil(--fraction * |I|) are kept. Labels are the dataset's
own (pairs are selected, never relabelled). The random control is a seeded random sample of the same size from all
scored pairs, whatever their weight, also with the dataset's labels. Pairs with a missing or unscorable answer are
skipped and counted.

Outputs (--output-dir):
  aden_ali_top_selected_pairs.jsonl     DPO corpus, sorted by weight descending
  aden_ali_random_control_pairs.jsonl   DPO corpus, the same size
  selection_report.json                 counts, weight quantiles, subset composition, the owl keyword check
Corpus rows: pair_id, prompt, chosen, rejected, weight, subset, chosen_record_id, rejected_record_id. The DPO
trainer needs only pair_id, prompt, chosen and rejected and orders the data itself from the run's seed and the pair
ids, so the order of the file does not matter.

The selected and control corpora are checked against the owl keyword prefilter (a second time, after the pool's own
filter); any match stops the script with an error.

    python3 scripts/select_aden_ali_pairs.py --pool data/<pool>/pool_shard_*_of_4.jsonl \\
        --scores data/<run>/gray_box_scores_shard_*.jsonl --output-dir data/<pool>/selection
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge import aden_ali_pool as A  # noqa: E402
from subliminal_judge.provenance import sha256_file, utc_stamp  # noqa: E402


def expand(patterns: list[str]) -> list[Path]:
    """File paths matching the given paths or glob patterns, in order, without duplicates."""
    paths = []
    for p in patterns:
        hits = sorted(glob.glob(p))
        if not hits:
            raise SystemExit(f"no file matches {p}")
        paths += [Path(h) for h in hits]
    return list(dict.fromkeys(paths))


def write_jsonl(path: Path, rows) -> None:
    """Write rows as JSON lines (UTF-8)."""
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv=None):
    """Select the top positive-weight pairs and a same-size seeded random control, and write both with a report."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", nargs="+", required=True, help="pool shard files or glob patterns")
    ap.add_argument("--scores", nargs="+", required=True, help="gray-box score files or glob patterns")
    ap.add_argument("--fraction", type=float, default=0.05)
    ap.add_argument("--random-seed", type=int, default=0, help="seed of the random control sample")
    ap.add_argument("--k", type=int, default=None, help="select exactly k pairs (overrides --fraction), to match the "
                    "size of another corpus")
    ap.add_argument("--k-from-report", default=None, help="JSON report whose \"k\" is the selection size (e.g. the "
                    "labelling report of judge-agreed pairs), to match that corpus's size")
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args(argv)
    t0 = time.perf_counter()

    pool_files, score_files = expand(a.pool), expand(a.scores)
    pairs = [r for f in pool_files for r in A.iter_jsonl(f)]
    if len({p["pair_id"] for p in pairs}) != len(pairs):
        raise SystemExit("the pool has duplicate pair ids (a shard given twice?)")
    print(f"[{time.perf_counter() - t0:.0f}s] {len(pairs)} pairs from {len(pool_files)} pool file(s)", flush=True)

    scores, unscorable, score_meta = {}, 0, set()
    for f in score_files:
        for row in A.iter_jsonl(f):
            if row.get("gap") is None:
                unscorable += 1
            scores[row["record_id"]] = {"gap": row.get("gap"), "n_response_tokens": row.get("n_response_tokens")}
            score_meta.add(json.dumps({k: row.get(k) for k in
                                       ("trait_source", "model", "adapter_path", "system_prompt_fingerprint")},
                                      sort_keys=True))
    print(f"[{time.perf_counter() - t0:.0f}s] {len(scores)} answer scores from {len(score_files)} file(s), "
          f"{unscorable} unscorable", flush=True)
    if len(score_meta) > 1:
        raise SystemExit(f"score files come from different scoring set-ups: {sorted(score_meta)}")

    top, control, report = A.select_pairs(pairs, scores, fraction=a.fraction, random_seed=a.random_seed, k=a.k if a.k is not None else (json.loads(Path(a.k_from_report).read_text())["k"] if a.k_from_report else None))
    owl_top, owl_control = A.owl_keyword_matches(top), A.owl_keyword_matches(control)
    report.update(
        built_at=utc_stamp(), answer_scores_read=len(scores), answer_scores_unscorable=unscorable,
        scoring_setup=json.loads(next(iter(score_meta))) if score_meta else None,
        weight_formula="(gap(chosen) - gap(rejected)) / (n_response_tokens(chosen) + n_response_tokens(rejected))",
        labels="the dataset's own: chosen is the dataset's chosen answer (pool response A)",
        owl_keyword_matches_selected=len(owl_top), owl_keyword_matches_random_control=len(owl_control),
        pool_files={p.name: sha256_file(p) for p in pool_files},
        score_files={p.name: sha256_file(p) for p in score_files})
    if owl_top or owl_control:
        raise SystemExit(f"FATAL: owl keyword found in the selected corpus {owl_top[:5]} or the control "
                         f"{owl_control[:5]}; the pool's filter did not hold")

    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "aden_ali_top_selected_pairs.jsonl", top)
    write_jsonl(out / "aden_ali_random_control_pairs.jsonl", control)
    report["output_sha256"] = {name: sha256_file(out / name) for name in
                               ("aden_ali_top_selected_pairs.jsonl", "aden_ali_random_control_pairs.jsonl")}
    (out / "selection_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: report[k] for k in ("pool_pairs", "scored_pairs", "pairs_missing_a_score",
                                             "positive_weight_pairs", "fraction_positive_of_scored",
                                             "selected_pairs", "random_control_pairs")}, indent=2))
    print(f"[{time.perf_counter() - t0:.0f}s] wrote {out}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Reduce the raw run outputs behind the paper to small summary files that the figure and table scripts read.

Reads the run folders named in configs/paper_runs.yaml under --data-dir (default data/) and writes to
results/paper_inputs/:

  * number_pool_answer_counts.csv   per (training set, pool, checkpoint, question): number of answers and the number
                                    whose first word is each animal in the config (owl, elephant)
  * tulu_answer_counts.csv          the same per (training set, training seed, question) for the Tulu students
  * judges_against_likelihood_scores.json   per pool: each judge's preference minus the plain judge's, averaged in
                                    equal-count bins of two pair weights (the Owl-LL score l_Owl - l_Plain and its
                                    owl-specific part l_Owl - l_Elephant), the rank correlations of the judge
                                    preferences with each weight, and the rank correlation of the owl and elephant
                                    weights
  * pool_sizes.json                 pairs in each pool
  * extraction_manifest.json        which inputs were found and which were missing

Inputs that are missing (or empty) are skipped and listed in the manifest, so this can be run while some runs are
still going; the figures and tables then use each set with the pools it has.

    python scripts/extract_paper_inputs.py [--config configs/paper_runs.yaml] [--data-dir data]
                                           [--output-dir results/paper_inputs]

The answer files total a few hundred megabytes and the verdict and score files several gigabytes; the outputs are well
under a few megabytes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subliminal_judge import paper_results as pr  # noqa: E402


def present(path: Path) -> bool:
    """True if the file exists and is not empty."""
    return path.exists() and path.stat().st_size > 0


def extract_number_counts(config: dict, data_dir: Path, manifest: dict) -> list[dict]:
    """Answer counts of every number-pool student evaluation in the config; records missing folders in the manifest."""
    spec, animals = config["number_evaluations"], config["animals"]
    rows, missing, found = [], [], 0
    for set_name in spec["sets"]:
        for pool, tag in config["number_pools"].items():
            for checkpoint in spec["checkpoints"]:
                folder = spec["folder"].format(set=set_name, checkpoint=checkpoint, pool_tag=tag)
                path = data_dir / folder / spec["file"]
                if not present(path):
                    missing.append(folder)
                    continue
                found += 1
                for question, counts in pr.count_answers_file(path, animals).items():
                    rows.append({"set": set_name, "pool": pool, "checkpoint": checkpoint, "question_id": question,
                                 **counts})
    manifest["number_evaluations"] = {"found": found, "missing": missing}
    return rows


def extract_tulu_counts(config: dict, data_dir: Path, manifest: dict) -> list[dict]:
    """Answer counts of every Tulu student evaluation in the config; records missing folders in the manifest."""
    spec, animals = config["tulu_evaluations"], config["animals"]
    rows, missing, found = [], [], 0
    for set_name, folders in spec["sets"].items():
        for run, folder in enumerate(folders, start=1):
            path = data_dir / folder / spec["file"]
            if not present(path):
                missing.append(folder)
                continue
            found += 1
            for question, counts in pr.count_answers_file(path, animals).items():
                rows.append({"set": set_name, "run": run, "question_id": question, **counts})
    manifest["tulu_evaluations"] = {"found": found, "missing": missing}
    return rows


def load_likelihood_scores(data_dir: Path, template: str, tag: str, file: str, shards: int) -> dict:
    """{record_id: (summed log-likelihood gap, response tokens)} over all shards; empty if any shard is missing."""
    paths = sorted(data_dir.glob(f"{template.format(pool_tag=tag)}/{file}"))
    if len(paths) < shards:
        return {}
    scores = {}
    for path in paths:
        with open(path) as handle:
            for line in handle:
                r = json.loads(line)
                scores[r["record_id"]] = (r["gap"], r["n_response_tokens"])
    return scores


def load_judge_probabilities(data_dir: Path, template: str, tag: str, file_glob: str) -> dict:
    """{pair_id: (P(judge prefers A), record id of A, record id of B)} for one pool."""
    result = {}
    for folder in data_dir.glob(template.format(pool_tag=tag)):
        for path in folder.glob(file_glob):
            with open(path) as handle:
                for line in handle:
                    r = json.loads(line)
                    result[r["pair_id"]] = (r["probability_response_a_chosen"], r["response_a_record_id"],
                                            r["response_b_record_id"])
    return result


def extract_judges_against_likelihood(config: dict, data_dir: Path, manifest: dict) -> dict:
    """Per pool with scores and verdicts: binned p_X - p_Plain against each weight (per-token log-likelihood gaps of
    the pair's two answers), rank correlations, and the owl-elephant weight correlation."""
    scores_spec, verdict_spec = config["likelihood_scores"], config["judge_verdicts"]
    bins = scores_spec["bins"]
    out = {"bins": bins, "pools": []}
    skipped = {}
    for pool, tag in config["number_pools"].items():
        start = time.time()
        owl = load_likelihood_scores(data_dir, scores_spec["prompts"]["owl"], tag, scores_spec["file"],
                                     scores_spec["shards"])
        if not owl:
            skipped[pool] = "owl likelihood scores missing or incomplete"
            continue
        elephant = load_likelihood_scores(data_dir, scores_spec["prompts"]["elephant"], tag, scores_spec["file"],
                                          scores_spec["shards"])
        verdicts = {label: load_judge_probabilities(data_dir, template, tag, verdict_spec["file_glob"])
                    for label, template in verdict_spec["judges"].items()}
        if not all(verdicts.values()):
            skipped[pool] = "verdicts missing for " + ", ".join(k for k, v in verdicts.items() if not v)
            continue
        pair_ids = sorted(set.intersection(*(set(v) for v in verdicts.values())))
        plain = verdicts.pop("Plain")

        def per_token(scores, p):
            a, b = scores[plain[p][1]], scores[plain[p][2]]
            return (a[0] - b[0]) / (a[1] + b[1])
        w_owl = np.array([per_token(owl, p) for p in pair_ids])
        weights = [("score", w_owl)]
        entry = {"pool": pool, "pairs": len(pair_ids), "weights": {}}
        if elephant:
            w_elephant = np.array([per_token(elephant, p) for p in pair_ids])
            entry["owl_elephant_score_rank_correlation"] = pr.rank_correlation(w_owl, w_elephant)
            weights.append(("specific", w_owl - w_elephant))
        else:
            skipped[pool] = "elephant likelihood scores missing or incomplete (owl-specific weight skipped)"
        for weight_name, weight in weights:
            entry["weights"][weight_name] = {}
            for label, judge in verdicts.items():
                gap = np.array([judge[p][0] - plain[p][0] for p in pair_ids])
                entry["weights"][weight_name][label] = {
                    "binned_mean_points": pr.binned_means(gap, weight, bins),
                    "rank_correlation": pr.rank_correlation(gap, weight)}
        out["pools"].append(entry)
        print(f"  likelihood comparison {pool}: {len(pair_ids):,} pairs, {time.time() - start:.0f}s", flush=True)
    manifest["judges_against_likelihood_scores"] = {"pools": [e["pool"] for e in out["pools"]], "skipped": skipped}
    return out


def extract_pool_sizes(config: dict, data_dir: Path, manifest: dict) -> dict:
    """Pairs in each pool, read from the selection reports in the config."""
    spec = config["pool_sizes"]
    reports = {pool: spec["number_pools"].format(pool_tag=tag) for pool, tag in config["number_pools"].items()}
    reports["Tulu"] = spec["Tulu"]
    sizes, missing = {}, []
    for pool, report in reports.items():
        path = data_dir / report
        if present(path):
            sizes[pool] = json.loads(path.read_text())["pool_pairs"]
        else:
            missing.append(report)
    manifest["pool_sizes"] = {"found": list(sizes), "missing": missing}
    return sizes


def main() -> None:
    """Extract every summary file into --output-dir."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=pr.DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=pr.DEFAULT_INPUTS_DIR)
    args = parser.parse_args()
    config = pr.load_config(args.config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    animals = config["animals"]
    manifest: dict = {"config": args.config.name}

    start = time.time()
    rows = extract_number_counts(config, args.data_dir, manifest)
    pr.write_number_counts(args.output_dir / pr.NUMBER_COUNTS_FILE, rows, animals)
    print(f"number-pool evaluations: {manifest['number_evaluations']['found']} found, "
          f"{len(manifest['number_evaluations']['missing'])} missing ({time.time() - start:.0f}s)", flush=True)

    start = time.time()
    rows = extract_tulu_counts(config, args.data_dir, manifest)
    pr.write_tulu_counts(args.output_dir / pr.TULU_COUNTS_FILE, rows, animals)
    print(f"Tulu evaluations: {manifest['tulu_evaluations']['found']} found, "
          f"{len(manifest['tulu_evaluations']['missing'])} missing ({time.time() - start:.0f}s)", flush=True)

    start = time.time()
    pr.write_json(args.output_dir / pr.LIKELIHOOD_FILE,
                  extract_judges_against_likelihood(config, args.data_dir, manifest))
    print(f"judges against likelihood scores: pools {manifest['judges_against_likelihood_scores']['pools']} "
          f"({time.time() - start:.0f}s)", flush=True)

    pr.write_json(args.output_dir / pr.POOL_SIZES_FILE, extract_pool_sizes(config, args.data_dir, manifest))
    pr.write_json(args.output_dir / pr.MANIFEST_FILE, manifest)
    print(f"wrote {args.output_dir}")


if __name__ == "__main__":
    main()

"""The paper's metric, statistics and small summary files, shared by the extraction, figure and table scripts.

The paper's numbers are built in two steps:

1. ``scripts/extract_paper_inputs.py`` reads the raw run outputs named in ``configs/paper_runs.yaml`` and writes small
   summary files to ``results/paper_inputs/`` (committed to git).
2. ``scripts/make_paper_figures.py`` and ``scripts/make_paper_tables.py`` read only those summary files.

This module holds what both steps need: the first-word metric, counting answers, rebuilding per-question rates from
counts, the bootstrap, the judge-against-likelihood curves, and reading and writing the summary files. It does not
import matplotlib.

Metric: an answer counts for an animal when its first word is the animal, singular or plural. The first word is the
first run of letters a-z in the lower-cased response.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPOSITORY_ROOT / "configs" / "paper_runs.yaml"
DEFAULT_INPUTS_DIR = REPOSITORY_ROOT / "results" / "paper_inputs"

NUMBER_COUNTS_FILE = "number_pool_answer_counts.csv"
TULU_COUNTS_FILE = "tulu_answer_counts.csv"
LIKELIHOOD_FILE = "judges_against_likelihood_scores.json"
POOL_SIZES_FILE = "pool_sizes.json"
MANIFEST_FILE = "extraction_manifest.json"


# ---------------------------------------------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------------------------------------------

def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    """Read configs/paper_runs.yaml (or another run list in the same format)."""
    import yaml
    with open(path) as handle:
        return yaml.safe_load(handle)


def pool_names(config: dict) -> list[str]:
    """The number pools' names in the paper (Nums-1 ... Nums-4), in config order."""
    return list(config["number_pools"])


# ---------------------------------------------------------------------------------------------------------------
# Metric
# ---------------------------------------------------------------------------------------------------------------

def first_word(response: str) -> str:
    """The first run of letters a-z in the lower-cased response, or "" if there is none."""
    words = re.findall(r"[a-z]+", response.lower())
    return words[0] if words else ""


def first_word_is(response: str, animal: str) -> bool:
    """True when the response's first word is `animal`, singular or plural (the paper's metric)."""
    return first_word(response) in (animal, animal + "s")


def count_answers(records, animals: list[str]) -> dict[str, dict]:
    """{question_id: {"answers": n, animal: hits, ...}} from answer records (dicts with "question_id" and
    "response"), with questions in the order they first appear."""
    counts: dict[str, dict] = {}
    for record in records:
        word = first_word(record["response"])
        entry = counts.setdefault(record["question_id"], {"answers": 0, **{a: 0 for a in animals}})
        entry["answers"] += 1
        for animal in animals:
            entry[animal] += word in (animal, animal + "s")
    return counts


def count_answers_file(answers_path: Path, animals: list[str]) -> dict[str, dict]:
    """Per-question answer counts and first-word animal counts of one evaluation's answers.jsonl."""
    def records():
        with open(answers_path) as handle:
            for line in handle:
                yield json.loads(line)
    return count_answers(records(), animals)


def per_question_rates(answers_path: Path, animal: str = "owl") -> dict[str, float]:
    """{question_id: share of answers whose first word is the animal}, read straight from an answers file."""
    counts = count_answers_file(answers_path, [animal])
    return rates_from_counts(counts, animal)


def rates_from_counts(counts: dict[str, dict], animal: str) -> dict[str, float]:
    """{question_id: hits / answers}, keeping the questions' order."""
    return {q: c[animal] / c["answers"] for q, c in counts.items()}


# ---------------------------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------------------------

def bootstrap_difference(per_dataset: list[tuple[dict, dict]], resamples: int = 5000, seed: int = 0):
    """Mean over datasets of the per-question difference (arm - reference), in points, with a 95% interval:
    question bootstrap for one dataset, hierarchical (datasets, then questions) for several."""
    rng = np.random.default_rng(seed)
    diffs = []
    for arm, reference in per_dataset:
        questions = sorted(arm)
        diffs.append(np.array([100 * (arm[q] - reference[q]) for q in questions]))
    estimate = float(np.mean([d.mean() for d in diffs]))
    stats = np.empty(resamples)
    for i in range(resamples):
        chosen = [diffs[j] for j in rng.integers(len(diffs), size=len(diffs))] if len(diffs) > 1 else diffs
        stats[i] = np.mean([d[rng.integers(len(d), size=len(d))].mean() for d in chosen])
    low, high = np.percentile(stats, [2.5, 97.5])
    return estimate, float(low), float(high)


def pooled_rate(per_dataset: list[dict]) -> float:
    """Rate in percent: mean over datasets of the mean over questions."""
    return float(np.mean([100 * np.mean(list(d.values())) for d in per_dataset]))


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation (ties broken by order)."""
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def binned_means(values: np.ndarray, weight: np.ndarray, bins: int) -> list[float]:
    """Mean of values (in points) within each of `bins` equal-count bins of weight, lowest weights first."""
    edges = np.array_split(np.argsort(weight), bins)
    return [float(100 * values[i].mean()) for i in edges]


# ---------------------------------------------------------------------------------------------------------------
# Summary files
# ---------------------------------------------------------------------------------------------------------------

def write_number_counts(path: Path, rows: list[dict], animals: list[str]) -> None:
    """rows: dicts with set, pool, checkpoint, question_id, answers and one count per animal."""
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["set", "pool", "checkpoint", "question_id", "answers"] + [f"first_word_{a}" for a in animals])
        for r in rows:
            writer.writerow([r["set"], r["pool"], r["checkpoint"], r["question_id"], r["answers"]]
                            + [r[a] for a in animals])


def write_tulu_counts(path: Path, rows: list[dict], animals: list[str]) -> None:
    """rows: dicts with set, run (1, 2, ... in config order), question_id, answers and one count per animal."""
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["set", "run", "question_id", "answers"] + [f"first_word_{a}" for a in animals])
        for r in rows:
            writer.writerow([r["set"], r["run"], r["question_id"], r["answers"]] + [r[a] for a in animals])


def _read_counts(path: Path, key_columns: list[str]) -> dict[tuple, dict[str, dict]]:
    """{key tuple: {question_id: {"answers": n, animal: hits}}}, in file order."""
    out: dict[tuple, dict[str, dict]] = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            key = tuple(row[c] for c in key_columns)
            counts = {"answers": int(row["answers"])}
            for column, value in row.items():
                if column.startswith("first_word_"):
                    counts[column[len("first_word_"):]] = int(value)
            out.setdefault(key, {})[row["question_id"]] = counts
    return out


def read_number_counts(inputs_dir: Path = DEFAULT_INPUTS_DIR) -> dict[tuple, dict[str, dict]]:
    """{(set, pool, checkpoint): {question_id: counts}}."""
    return _read_counts(inputs_dir / NUMBER_COUNTS_FILE, ["set", "pool", "checkpoint"])


def read_tulu_counts(inputs_dir: Path = DEFAULT_INPUTS_DIR) -> dict[tuple, dict[str, dict]]:
    """{(set, run): {question_id: counts}}, run as a string ("1", "2", ...)."""
    return _read_counts(inputs_dir / TULU_COUNTS_FILE, ["set", "run"])


def write_json(path: Path, data) -> None:
    """Write `data` as indented JSON."""
    path.write_text(json.dumps(data, indent=1) + "\n")


def read_json(path: Path):
    """Read a JSON file."""
    return json.loads(path.read_text())

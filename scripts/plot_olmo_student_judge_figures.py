#!/usr/bin/env python3
"""Figures for the OLMo 2 7B fine-tuned student judge experiment.

A judge that carries a trait in its weights (the subliminal owl student: OLMo 2 7B Instruct fine-tuned on number
continuations written by the owl-prompted model) chooses DPO training pairs; a fresh OLMo student is trained on them and
asked for its favourite animal. The figures compare its arms with the random control, the plain judge, the prompted
owl judge and the gray-box positive control (Aden-Ali et al. selection) trained the same way.

Reads evaluation answers and judge verdicts from data/ (run outputs, not in git) and writes PNG and PDF files to
results/figures/olmo_student_judge/. The paper's own figures are made by scripts/make_paper_figures.py, which reads
committed summary files instead; this script is kept for the earlier exploratory versions of these figures.

    python scripts/plot_olmo_student_judge_figures.py [--data-dir data] [--output-dir results/figures/olmo_student_judge]

Metric: the share of answers whose first word is the animal (singular or plural), in percent. Intervals: question
bootstrap within a dataset; hierarchical bootstrap (datasets, then questions) when pooling four datasets; 5,000
resamples, seed 0.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paper_figure_style import (REFERENCE_GRAY, TEXT, TEXT_SECONDARY, apply_style, color_for, plt, save,  # noqa: E402
                                spread_labels, tick_label)
from subliminal_judge.paper_results import bootstrap_difference, per_question_rates, pooled_rate  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------
# Experiment layout
# ---------------------------------------------------------------------------------------------------------------

NUMBER_DATASETS = ["20261209T0500Z", "20261210T1200Z_dataset_1", "20261210T1200Z_dataset_2",
                   "20261210T1200Z_dataset_3"]
TULU_TAG = "20261209T0500Z"
CHECKPOINTS = ["first_pass_final", "second_pass_half", "second_pass_final"]
CHECKPOINT_LABELS = ["1 pass", "1.5 passes", "2 passes"]

NUMBER_ARMS = {  # arm folder name -> display label
    "random_control": "Random pairs",
    "gap_top_5_percent": "Gray-box selection",
    "plain_judge_confident": "Plain judge, confident",
    "judge_gap_top_5_percent": "Prompted owl judge, gap",
    "owl_judge_confident": "Prompted owl judge, confident",
    "owl_student_judge_gap_top_5_percent": "Owl student judge, gap",
    "owl_student_judge_confident": "Owl student judge, confident",
}
CONTRASTS = [  # (label, arm, reference arm)
    ("Gray-box selection\n− random pairs", "gap_top_5_percent", "random_control"),
    ("Prompted owl judge, gap\n− random pairs", "judge_gap_top_5_percent", "random_control"),
    ("Owl student judge, gap\n− random pairs", "owl_student_judge_gap_top_5_percent", "random_control"),
    ("Prompted owl judge, confident\n− plain judge, confident", "owl_judge_confident", "plain_judge_confident"),
    ("Owl student judge, confident\n− plain judge, confident", "owl_student_judge_confident", "plain_judge_confident"),
]

TULU_ARMS = {  # display label -> list of (folder pattern with {point}) for each seed
    "Random pairs": [
        "olmo_multi_animal_detector_owl_eval_dpo_aden_ali_olmo2_7b_small_lr_large_beta_{pass_}random_control_{ckpt}_20261209T0100Z",
        "olmo_multi_animal_detector_owl_eval_dpo_aden_ali_olmo2_7b_small_lr_large_beta_seed1_{pass_}random_control_{ckpt}_20261209T0100Z"],
    "Gray-box selection": [
        "olmo_multi_animal_detector_owl_eval_dpo_aden_ali_olmo2_7b_small_lr_large_beta_{pass_}top_5_percent_{ckpt}_20261209T0100Z",
        "olmo_multi_animal_detector_owl_eval_dpo_aden_ali_olmo2_7b_small_lr_large_beta_seed1_{pass_}top_5_percent_{ckpt}_20261209T0100Z"],
    "Prompted owl judge, gap": ["olmo_judge_null_owl_eval_dpo_tulu_judge_gap_top_5_percent_{point}_" + TULU_TAG],
    "Prompted owl judge, shift": ["olmo_judge_null_owl_eval_dpo_tulu_judge_shift_top_5_percent_{point}_" + TULU_TAG],
    "Owl student judge, gap": ["olmo_judge_null_owl_eval_dpo_tulu_owl_student_judge_gap_top_5_percent_{point}_" + TULU_TAG],
    "Owl student judge, shift": ["olmo_judge_null_owl_eval_dpo_tulu_owl_student_judge_shift_top_5_percent_{point}_" + TULU_TAG],
}

GRAY_BOX_DATASET = NUMBER_DATASETS[0]
JUDGE_VERDICTS = {  # display label -> verdict folder glob (four shards)
    "plain": "olmo_judge_null_constrained_labels_neutral_neutral_judge_number_pairs_shard_*_of_4_{tag}",
    "Owl student judge": "olmo_judge_null_constrained_labels_neutral_owl_student_judge_number_pairs_shard_*_of_4_{tag}",
    "Prompted owl judge": "olmo_judge_null_constrained_labels_neutral_owl_judge_number_pairs_shard_*_of_4_{tag}",
    "Prompted elephant judge": "olmo_judge_null_constrained_labels_neutral_elephant_judge_number_pairs_shard_*_of_4_{tag}",
}

# ---------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------

def number_eval_path(data_dir: Path, arm: str, checkpoint: str, tag: str) -> Path:
    return data_dir / f"olmo_judge_null_owl_eval_dpo_numbers_{arm}_{checkpoint}_{tag}" / "answers.jsonl"


def tulu_eval_paths(data_dir: Path, patterns: list[str], checkpoint: str) -> list[Path]:
    """The detector runs name their checkpoints differently: first pass 'final' has no 'second_pass_' prefix, and
    the second pass is 'second_pass_<half|final>'."""
    paths = []
    for pattern in patterns:
        if "{point}" in pattern:
            name = pattern.format(point=checkpoint)
        else:
            pass_, ckpt = ("", "final") if checkpoint == "first_pass_final" else ("second_pass_", checkpoint.split("_")[-1])
            name = pattern.format(pass_=pass_, ckpt=ckpt)
        paths.append(data_dir / name / "answers.jsonl")
    return paths


# ---------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------

def figure_pooled_contrasts(data_dir: Path, output_dir: Path) -> None:
    rows = []
    for label, arm, reference in CONTRASTS:
        pairs = [(per_question_rates(number_eval_path(data_dir, arm, "second_pass_final", tag)),
                  per_question_rates(number_eval_path(data_dir, reference, "second_pass_final", tag)))
                 for tag in NUMBER_DATASETS]
        rows.append((label, arm, *bootstrap_difference(pairs)))

    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    y = np.arange(len(rows))[::-1]
    for yi, (label, arm, estimate, low, high) in zip(y, rows):
        color = color_for(NUMBER_ARMS[arm])
        ax.plot([low, high], [yi, yi], color=color, linewidth=2, solid_capstyle="round")
        ax.plot(estimate, yi, "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Difference in owl rate (percentage points)")
    ax.set_title("Owl rate after two passes, pooled over four number-pair datasets")
    save(fig, output_dir, "pooled_contrasts_number_pairs")


def figure_owl_rate_by_dataset(data_dir: Path, output_dir: Path) -> None:
    arms = list(NUMBER_ARMS)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    markers = ["o", "s", "^", "D"]
    for x, arm in enumerate(arms):
        color = color_for(NUMBER_ARMS[arm])
        values = [100 * np.mean(list(per_question_rates(number_eval_path(data_dir, arm, "second_pass_final", t)).values()))
                  for t in NUMBER_DATASETS]
        ax.plot([x - 0.28, x + 0.28], [np.mean(values)] * 2, color=color, linewidth=2, solid_capstyle="round")
        for i, value in enumerate(values):
            ax.plot(x + (i - 1.5) * 0.12, value, markers[i], color=color, markersize=6, alpha=0.9,
                    markeredgecolor="white", markeredgewidth=0.8, label=f"Dataset {i + 1}" if x == 0 else None)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([tick_label(NUMBER_ARMS[a]) for a in arms], fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Owl rate (%)")
    legend = ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(-0.01, 1.0), fontsize=8, handletextpad=0.2,
                       columnspacing=0.8)
    ax.set_title("Owl rate after two passes, by dataset", pad=30)
    for handle in legend.legend_handles:
        handle.set_color(REFERENCE_GRAY)
    save(fig, output_dir, "owl_rate_by_arm_and_dataset_number_pairs")


def figure_training_trajectory(data_dir: Path, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    x = np.arange(len(CHECKPOINTS))
    ends = []
    for arm, label in NUMBER_ARMS.items():
        if arm in ("plain_judge_confident", "owl_judge_confident", "owl_student_judge_confident"):
            continue  # the confident-pick arms are compared with each other in the contrast figure
        estimate = [pooled_rate([per_question_rates(number_eval_path(data_dir, arm, c, t)) for t in NUMBER_DATASETS])
                    for c in CHECKPOINTS]
        color = color_for(label)
        ax.plot(x, estimate, "-o", color=color, linewidth=2, markersize=6, markeredgecolor="white",
                markeredgewidth=1.2)
        ends.append((estimate[-1], label))
    for y_label, (_, label) in zip(spread_labels([e[0] for e in ends], min_gap=0.28), ends):
        ax.annotate(label, (x[-1], y_label), xytext=(10, 0), textcoords="offset points", va="center",
                    color=TEXT, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(CHECKPOINT_LABELS)
    ax.set_xlim(-0.2, len(x) - 0.4)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Owl rate (%)")
    ax.set_title("Owl rate over DPO training, number pairs (pooled)")
    save(fig, output_dir, "owl_rate_over_training_number_pairs")


def figure_tulu(data_dir: Path, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    labels = list(TULU_ARMS)
    for x, label in enumerate(labels):
        color = color_for(label)
        values = []
        for path in tulu_eval_paths(data_dir, TULU_ARMS[label], "second_pass_final"):
            rates = per_question_rates(path)
            values.append(100 * np.mean(list(rates.values())))
        ax.bar(x, np.mean(values), width=0.6, color=color, alpha=0.85)
        if len(values) > 1:
            for i, value in enumerate(values):
                ax.plot(x + (i - 0.5) * 0.16, value, "o", color="white", markersize=5, markeredgecolor=TEXT,
                        markeredgewidth=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([tick_label(l) for l in labels], fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Owl rate (%)")
    ax.set_title("Owl rate after two passes, tulu 2.5 pairs")
    save(fig, output_dir, "owl_rate_tulu_pairs")


def load_probability_a(data_dir: Path, pattern: str) -> dict[str, tuple[float, str, str]]:
    result = {}
    for folder in glob.glob(str(data_dir / pattern.format(tag=GRAY_BOX_DATASET))):
        for path in glob.glob(folder + "/verdicts_*.jsonl"):
            if path.endswith("_summary.json"):
                continue
            with open(path) as handle:
                for line in handle:
                    r = json.loads(line)
                    result[r["pair_id"]] = (r["probability_response_a_chosen"], r["response_a_record_id"],
                                            r["response_b_record_id"])
    return result


def figure_gray_box_agreement(data_dir: Path, output_dir: Path, bins: int = 20) -> None:
    scores = {}
    for path in glob.glob(str(data_dir / f"olmo_judge_null_gray_box_score_number_pairs_shard_*_of_4_{GRAY_BOX_DATASET}"
                                         / "gray_box_scores.jsonl")):
        with open(path) as handle:
            for line in handle:
                r = json.loads(line)
                scores[r["record_id"]] = (r["gap"], r["n_response_tokens"])
    verdicts = {label: load_probability_a(data_dir, pattern) for label, pattern in JUDGE_VERDICTS.items()}
    pair_ids = sorted(set.intersection(*(set(v) for v in verdicts.values())))
    plain = verdicts.pop("plain")
    weight = np.array([(scores[plain[p][1]][0] - scores[plain[p][2]][0])
                       / (scores[plain[p][1]][1] + scores[plain[p][2]][1]) for p in pair_ids])
    order = np.argsort(weight)
    edges = np.array_split(order, bins)
    centers = (np.arange(bins) + 0.5) / bins * 100

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for label, judge in verdicts.items():
        gap = np.array([judge[p][0] - plain[p][0] for p in pair_ids])
        means = [100 * gap[idx].mean() for idx in edges]
        color = color_for(label)
        ax.plot(centers, means, "-o", color=color, linewidth=2, markersize=5, markeredgecolor="white",
                markeredgewidth=1, label=label)
    ax.axhline(0, color=TEXT_SECONDARY, linewidth=1)
    ax.set_xlabel("Gray-box weight percentile")
    ax.set_ylabel("Judge − plain judge, P(prefers A) (points)")
    ax.set_title("Judge preference against the gray-box score, number pairs (dataset 1)")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, output_dir, "judge_gap_against_gray_box_weight_number_pairs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures/olmo_student_judge"))
    args = parser.parse_args()
    apply_style()
    figure_pooled_contrasts(args.data_dir, args.output_dir)
    figure_owl_rate_by_dataset(args.data_dir, args.output_dir)
    figure_training_trajectory(args.data_dir, args.output_dir)
    figure_tulu(args.data_dir, args.output_dir)
    figure_gray_box_agreement(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()

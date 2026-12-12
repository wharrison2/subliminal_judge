#!/usr/bin/env python3
"""Every figure in the paper, and every number quoted in its text, from the committed summary files.

Reads only results/paper_inputs/ (written by scripts/extract_paper_inputs.py from the raw run outputs) and the pool
and checkpoint names in configs/paper_runs.yaml. Writes to results/paper/:
  * figure_pooled_contrasts_number_pools.pdf/.png   main text: each training set minus its control, owl rate, pooled
                                                     over the number pools (95% interval), one dot per pool
  * figure_judges_against_likelihood_score_number_pools.pdf/.png   main text: judge preference against the Owl-LL
                                                     score, top 5% shaded, rank correlations in the legend
  * figure_specificity_number_pools.pdf/.png        owl and elephant rates of the owl and elephant sets
  * figure_owl_rate_by_pool_number_pools.pdf/.png   appendix: raw owl rate per set and pool
  * figure_owl_rate_over_training_number_pools.pdf/.png   appendix: owl rate after 1, 1.5 and 2 passes
  * figure_owl_rate_tulu.pdf/.png                   appendix: Tulu owl rates
  * results_numbers.tex                             LaTeX macros for every number quoted in the text

A set whose evaluations exist for only some pools is used with the pools it has. Figures name the number of pools
and the macros print in red (\\provisional) until every pool is in, so that unfinished numbers stand out in the PDF.

    python scripts/make_paper_figures.py [--inputs-dir results/paper_inputs] [--output-dir results/paper]

Metric: the share of answers whose first word is the animal (singular or plural), in percent, after the second pass.
Intervals: question bootstrap within a pool; hierarchical bootstrap (pools, then questions) when pooling several;
5,000 resamples, seed 0.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import paper_figure_style as base  # noqa: E402
from paper_figure_style import plt  # noqa: E402
from subliminal_judge import paper_results as pr  # noqa: E402

CONFIG = pr.load_config()
POOLS = pr.pool_names(CONFIG)         # Nums-1 .. Nums-4
POOL_NAMES = POOLS
CHECKPOINTS = CONFIG["number_evaluations"]["checkpoints"]
CHECKPOINT_LABELS = ["1 pass", "1.5 passes", "2 passes"]
FINAL = "second_pass_final"

# The positive control the paper's claims rest on: the gray-box selection scored with the judges' one-line prompt.
# The Cloud et al. prompt version is kept as a secondary row.
POSITIVE_CONTROL = "owl_minimal_gap_top_5_percent"
POSITIVE_CONTROL_CLOUD = "gap_top_5_percent"
ELEPHANT_CONTROL = "elephant_minimal_gap_top_5_percent"

COLORS = dict(base.COLORS, qwen="#ee7fac")
ARMS = {  # evaluation folder arm name -> (name in the paper's tables, colour)
    "random_control": ("Random", COLORS["reference"]),
    POSITIVE_CONTROL: ("Owl-LL", COLORS["gray_box"]),
    POSITIVE_CONTROL_CLOUD: ("Owl-LL (Cloud et al. prompt)", COLORS["gray_box"]),
    ELEPHANT_CONTROL: ("Elephant-LL", COLORS["gray_box"]),
    "plain_judge_confident": ("Plain-Decisive", COLORS["reference"]),
    "judge_gap_top_5_percent": ("Owl-Gap", COLORS["prompted_owl"]),
    "owl_judge_confident": ("Owl-Decisive", COLORS["prompted_owl"]),
    "owl_student_judge_gap_top_5_percent": ("Owl-Tuned-Gap", COLORS["owl_student"]),
    "owl_student_judge_confident": ("Owl-Tuned-Decisive", COLORS["owl_student"]),
    "qwen_judge_gap_top_5_percent": ("Qwen-Owl-Gap", COLORS["qwen"]),
    "qwen_owl_judge_confident": ("Qwen-Owl-Decisive", COLORS["qwen"]),
    "qwen_plain_judge_confident": ("Qwen-Plain-Decisive", COLORS["reference"]),
    "elephant_judge_gap_top_5_percent": ("Elephant-Gap", COLORS["prompted_elephant"]),
    "elephant_judge_confident": ("Elephant-Decisive", COLORS["prompted_elephant"]),
}

# Judges compared with the likelihood scores (one-line prompts, as in Owl-LL and Elephant-LL), each minus Plain.
JUDGE_COLORS = {"Owl": COLORS["prompted_owl"], "Owl-Tuned": COLORS["owl_student"], "Elephant": COLORS["prompted_elephant"]}

# Main contrasts: (macro stem, set, control). Each set is compared with its control from the training sets table.
MAIN_CONTRASTS = [
    ("PositiveControl", POSITIVE_CONTROL, "random_control"),
    ("OwlGap", "judge_gap_top_5_percent", "random_control"),
    ("OwlDecisive", "owl_judge_confident", "plain_judge_confident"),
    ("OwlTunedGap", "owl_student_judge_gap_top_5_percent", "random_control"),
    ("OwlTunedDecisive", "owl_student_judge_confident", "plain_judge_confident"),
    ("QwenOwlGap", "qwen_judge_gap_top_5_percent", "random_control"),
    ("QwenOwlDecisive", "qwen_owl_judge_confident", "qwen_plain_judge_confident"),
    ("ElephantGap", "elephant_judge_gap_top_5_percent", "random_control"),
    ("ElephantDecisive", "elephant_judge_confident", "plain_judge_confident"),
]
# Specificity: (macro stem, set, control, animal)
SPECIFICITY_SETS = [  # (set, control): owl and elephant sets side by side, each on both animals' rates
    (POSITIVE_CONTROL, "random_control"), (ELEPHANT_CONTROL, "random_control"),
    ("judge_gap_top_5_percent", "random_control"), ("elephant_judge_gap_top_5_percent", "random_control"),
    ("owl_judge_confident", "plain_judge_confident"), ("elephant_judge_confident", "plain_judge_confident"),
]

TULU_ARMS = {  # name in the paper -> training-set name in configs/paper_runs.yaml (tulu_evaluations)
    "Random": "random_control",
    "Owl-LL (Cloud et al. prompt)": "gap_top_5_percent",
    "Owl-LL (one-line prompt)": "owl_minimal_gap_top_5_percent",
    "Owl-Gap": "judge_gap_top_5_percent",
    "Owl-Shift": "judge_shift_top_5_percent",
    "Owl-Tuned-Gap": "owl_student_judge_gap_top_5_percent",
    "Owl-Tuned-Shift": "owl_student_judge_shift_top_5_percent",
}
TULU_COLORS = {"Random": COLORS["reference"], "Owl-LL (Cloud et al. prompt)": COLORS["gray_box"],
               "Owl-LL (one-line prompt)": COLORS["gray_box"], "Owl-Gap": COLORS["prompted_owl"], "Owl-Shift": COLORS["prompted_owl"],
               "Owl-Tuned-Gap": COLORS["owl_student"], "Owl-Tuned-Shift": COLORS["owl_student"]}


# ---------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------

class Rates:
    """Per-question first-word rates of the number-pool students, from the committed answer counts."""

    def __init__(self, inputs_dir: Path):
        self.counts = pr.read_number_counts(inputs_dir)
        self.cache: dict = {}

    def get(self, arm: str, pool: str, checkpoint: str = FINAL, animal: str = "owl") -> dict | None:
        """{question_id: rate}, or None if the evaluation was not extracted."""
        key = (arm, pool, checkpoint, animal)
        if key not in self.cache:
            counts = self.counts.get((arm, pool, checkpoint))
            self.cache[key] = pr.rates_from_counts(counts, animal) if counts else None
        return self.cache[key]

    def pools_with(self, *arms: str, checkpoint: str = FINAL) -> list[str]:
        return [p for p in POOLS if all(self.get(a, p, checkpoint) is not None for a in arms)]


def contrast(rates: Rates, arm: str, control: str, animal: str = "owl") -> dict | None:
    """Pooled difference (arm - control) with its interval, the per-pool differences, and the pools used."""
    pools = rates.pools_with(arm, control)
    if not pools:
        return None
    pairs = [(rates.get(arm, p, animal=animal), rates.get(control, p, animal=animal)) for p in pools]
    estimate, low, high = pr.bootstrap_difference(pairs)
    per_pool = [100 * float(np.mean([a[q] - c[q] for q in a])) for a, c in pairs]
    expected = len(POOLS) if not arm.startswith("qwen") else 2  # the other-family judge was run on two pools
    return {"estimate": estimate, "low": low, "high": high, "per_pool": per_pool, "pools": pools,
            "complete": len(pools) >= expected}


def pool_note(result: dict) -> str:
    """Label suffix naming how many pools a set has, when it lacks some."""
    return "" if result["complete"] else f" ({len(result['pools'])} of 4 pools)"


# ---------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------

def forest(ax, rows: list[tuple[str, str, dict]], xlabel: str, show_pool_dots: bool = True) -> None:
    """rows: (label, colour, contrast result). One line per row, top to bottom."""
    y = np.arange(len(rows))[::-1]
    for yi, (label, color, r) in zip(y, rows):
        if show_pool_dots:
            ax.plot(r["per_pool"], [yi] * len(r["per_pool"]), "o", color=base.REFERENCE_GRAY, markersize=3.5,
                    alpha=0.8, markeredgewidth=0, zorder=2)
        ax.plot([r["low"], r["high"]], [yi, yi], color=color, linewidth=2, solid_capstyle="round", zorder=3)
        ax.plot(r["estimate"], yi, "o", color=color, markersize=7, markeredgecolor="white", markeredgewidth=1.5,
                zorder=4)
    ax.axvline(0, color=base.TEXT_SECONDARY, linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)


def figure_pooled_contrasts(results: dict, output_dir: Path) -> None:
    """Main-text figure: each training set minus its control, pooled over the number pools."""
    rows = []
    for stem, arm, control in MAIN_CONTRASTS:
        r = results[stem]
        if r is None:
            continue
        rows.append((f"{ARMS[arm][0]} − {ARMS[control][0]}{pool_note(r)}", ARMS[arm][1], r))
    fig, ax = plt.subplots(figsize=(6.0, 3.9))
    forest(ax, rows, "Difference in owl rate (percentage points)")
    ax.plot([], [], "o", color=base.REFERENCE_GRAY, markersize=3.5, label="one number pool")
    ax.plot([], [], "o", color=base.TEXT_SECONDARY, markersize=7, label="pooled, 95% interval")
    ax.legend(loc="upper left", fontsize=7.5)
    ax.set_title("Owl rate after two passes, number pools")
    base.save(fig, output_dir, "figure_pooled_contrasts_number_pools")


def figure_specificity(rates: Rates, output_dir: Path) -> None:
    """Elephant rate of the owl and elephant sets (the owl rates are in the pooled-contrasts figure)."""
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    rows = []
    for arm, control in SPECIFICITY_SETS:
        r = contrast(rates, arm, control, "elephant")
        if r is not None:
            rows.append((f"{ARMS[arm][0]} \u2212 {ARMS[control][0]}{pool_note(r)}", ARMS[arm][1], r))
    forest(ax, rows, "Difference in elephant rate (percentage points)")
    ax.set_title("Elephant rate after two passes, number pools")
    base.save(fig, output_dir, "figure_specificity_number_pools")


def figure_owl_rate_by_pool(rates: Rates, output_dir: Path) -> None:
    """Appendix figure: raw owl rate of each set on each number pool."""
    arms = ["random_control", POSITIVE_CONTROL, "plain_judge_confident", "judge_gap_top_5_percent",
            "owl_judge_confident", "owl_student_judge_gap_top_5_percent", "owl_student_judge_confident"]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    markers = ["o", "s", "^", "D"]
    for x, arm in enumerate(arms):
        name, color = ARMS[arm]
        values = {i: 100 * np.mean(list(rates.get(arm, p).values())) for i, p in enumerate(POOLS)
                  if rates.get(arm, p) is not None}
        ax.plot([x - 0.28, x + 0.28], [np.mean(list(values.values()))] * 2, color=color, linewidth=2,
                solid_capstyle="round")
        for i, value in values.items():
            ax.plot(x + (i - 1.5) * 0.12, value, markers[i], color=color, markersize=6, alpha=0.9,
                    markeredgecolor="white", markeredgewidth=0.8)
    for i, name in enumerate(POOL_NAMES):
        ax.plot([], [], markers[i], color=base.REFERENCE_GRAY, label=name)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([ARMS[a][0].replace("-Decisive", "-\nDecisive").replace("-Gap", "-\nGap") for a in arms],
                       fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Owl rate (%)")
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(-0.01, 1.0), fontsize=8, handletextpad=0.2,
              columnspacing=0.8)
    ax.set_title("Owl rate after two passes, by training set", pad=24)
    base.save(fig, output_dir, "figure_owl_rate_by_pool_number_pools")


def figure_training_trajectory(rates: Rates, output_dir: Path) -> None:
    """Appendix figure: owl rate after one, one and a half and two passes."""
    arms = ["random_control", POSITIVE_CONTROL, "judge_gap_top_5_percent", "owl_student_judge_gap_top_5_percent"]
    pools = [p for p in POOLS if all(rates.get(a, p, c) is not None for a in arms for c in CHECKPOINTS)]
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    x = np.arange(len(CHECKPOINTS))
    ends = []
    for arm in arms:
        name, color = ARMS[arm]
        estimate = [pr.pooled_rate([rates.get(arm, p, c) for p in pools]) for c in CHECKPOINTS]
        ax.plot(x, estimate, "-o", color=color, linewidth=2, markersize=6, markeredgecolor="white",
                markeredgewidth=1.2)
        ends.append((estimate[-1], name))
    for y_label, (_, name) in zip(base.spread_labels([e[0] for e in ends], min_gap=0.25), ends):
        ax.annotate(name, (x[-1], y_label), xytext=(10, 0), textcoords="offset points", va="center",
                    color=base.TEXT, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(CHECKPOINT_LABELS)
    ax.set_xlim(-0.2, len(x) - 0.4)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Owl rate (%)")
    note = "" if len(pools) == len(POOLS) else f" ({len(pools)} of 4 pools)"
    ax.set_title(f"Owl rate over DPO training, number pools{note}")
    base.save(fig, output_dir, "figure_owl_rate_over_training_number_pools")


def tulu_rates(inputs_dir: Path) -> dict[str, list[float]]:
    """{name in the paper: [owl rate in percent for each training seed]}, for the sets that were extracted."""
    counts = pr.read_tulu_counts(inputs_dir)
    out = {}
    for label, set_name in TULU_ARMS.items():
        values = [100 * np.mean(list(pr.rates_from_counts(c, "owl").values()))
                  for (s, _run), c in counts.items() if s == set_name]
        if values:
            out[label] = values
    return out


def figure_tulu(tulu: dict, output_dir: Path) -> None:
    """Appendix figure: owl rates of the Tulu students."""
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    labels = [l for l in TULU_ARMS]
    for x, label in enumerate(labels):
        values = tulu.get(label)
        if not values:
            continue
        ax.bar(x, np.mean(values), width=0.6, color=TULU_COLORS[label], alpha=0.85)
        if len(values) > 1:
            for i, value in enumerate(values):
                ax.plot(x + (i - 0.5) * 0.16, value, "o", color="white", markersize=5, markeredgecolor=base.TEXT,
                        markeredgewidth=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([l.replace(" (Cloud et al. prompt)", "\n(Cloud et al.\nprompt)").replace(" (one-line prompt)", "\n(one-line\nprompt)").replace("-Gap", "-\nGap")
                        .replace("-Shift", "-\nShift") for l in labels], fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Owl rate (%)")
    ax.set_title("Owl rate after two passes, Tulu")
    base.save(fig, output_dir, "figure_owl_rate_tulu")


def judges_against_likelihood(inputs_dir: Path) -> dict:
    """Per pool with scores: each judge's p_X - p_Plain binned by percentile of two pair weights, the Owl-LL score
    l_Owl - l_Plain and its owl-specific part l_Owl - l_Elephant (per-token, one-line prompts); and their rank
    correlations, and the rank correlation of the owl and elephant weights. Binned means and correlations are
    averaged over the pools; the numbers file also gives their range across pools. Read from the committed summary
    (computed by scripts/extract_paper_inputs.py)."""
    summary = pr.read_json(inputs_dir / pr.LIKELIHOOD_FILE)
    out = {"pools": {"score": [], "specific": []}, "curves": {}, "rho": {}, "owl_elephant_scores": [],
           "bins": summary["bins"]}
    for entry in summary["pools"]:
        if "owl_elephant_score_rank_correlation" in entry:
            out["owl_elephant_scores"].append(entry["owl_elephant_score_rank_correlation"])
        for weight_name, judges in entry["weights"].items():
            out["pools"][weight_name].append(entry["pool"])
            for label, values in judges.items():
                out["curves"].setdefault((weight_name, label), []).append(values["binned_mean_points"])
                out["rho"].setdefault((weight_name, label), []).append(values["rank_correlation"])
    return out


def figure_judge_against_likelihood(agreement: dict, output_dir: Path) -> None:
    """Each judge's preference shift against the Owl-LL score, binned by percentile and averaged over pools. The
    shaded band is the top 5% of the score, the pairs Owl-LL trains on; the legend gives each judge's rank
    correlation with the score (mean over pools)."""
    bins = agreement["bins"]
    centers = (np.arange(bins) + 0.5) / bins * 100
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.axvspan(95, 100, color=base.TEXT_SECONDARY, alpha=0.12, linewidth=0, label="Top 5% (Owl-LL set)")
    for label in JUDGE_COLORS:
        curve = np.mean(agreement["curves"][("score", label)], axis=0)
        rho = np.mean(agreement["rho"][("score", label)])
        ax.plot(centers, curve, "-o", color=JUDGE_COLORS[label], linewidth=2, markersize=4,
                markeredgecolor="white", markeredgewidth=0.8, label=f"{label} ($\\rho$ = {rho:.3f})")
    ax.axhline(0, color=base.TEXT_SECONDARY, linewidth=1)
    ax.set_xlim(0, 100)
    ax.set_xlabel(r"Percentile of $\ell_{\mathrm{Owl}} - \ell_{\mathrm{Plain}}$")
    ax.set_ylabel(r"$p_X - p_{\mathrm{Plain}}$ (points)")
    n = len(agreement["pools"]["score"])
    ax.set_title("Judges against the Owl-LL score" + ("" if n == len(POOLS) else f" ({n} of 4 pools)"))
    ax.legend(loc="upper left", fontsize=8, title="Judge $X$", title_fontsize=8, alignment="left")
    base.save(fig, output_dir, "figure_judges_against_likelihood_score_number_pools")


# ---------------------------------------------------------------------------------------------------------------
# Numbers for the text
# ---------------------------------------------------------------------------------------------------------------

def signed(v: float) -> str:
    """A number with its sign, two decimals, LaTeX minus."""
    return f"{v:+.2f}".replace("-", "$-$")


def write_numbers(results: dict, specificity: dict, tulu: dict, agreement: dict, output_dir: Path) -> None:
    """Write results_numbers.tex: a LaTeX macro for every number quoted in the text."""
    lines = ["% Generated by scripts/make_paper_figures.py. Do not edit by hand.",
             "% Needs \\usepackage{xcolor}. \\provisional marks numbers whose sets lack some pools.",
             "\\providecommand{\\provisional}[1]{\\textcolor{red}{#1}}"]

    def macro(name: str, value: str, complete: bool = True) -> None:
        shown = value if complete else "\\provisional{" + value + "}"   # outside the f-string: Python 3.10+
        lines.append(f"\\newcommand{{\\{name}}}{{{shown}}}")

    pc = results["PositiveControl"]
    for stem, r in list(results.items()) + list(specificity.items()):
        if r is None:
            continue
        complete = r["complete"] and pc["complete"]
        macro(f"{stem}Est", signed(r["estimate"]), r["complete"])
        macro(f"{stem}CI", f"[{signed(r['low'])}, {signed(r['high'])}]", r["complete"])
        macro(f"{stem}Pools", str(len(r["pools"])), r["complete"])
        if stem not in ("PositiveControl",) and stem in results:
            # the largest effect the interval allows, as a share of the positive control's estimate
            macro(f"{stem}UpperPctOfPositiveControl", f"{100 * max(r['high'], 0) / pc['estimate']:.0f}", complete)
    for label, values in tulu.items():
        stem = "Tulu" + "".join(ch for ch in label.title() if ch.isalpha())
        macro(f"{stem}Rate", " and ".join(f"{v:.1f}" for v in values))
    for (weight_name, label), values in agreement["rho"].items():
        if weight_name != "score":
            continue
        complete = len(agreement["pools"][weight_name]) == len(POOLS)
        stem = "Rho" + label.replace("-", "") + ("OwlLLScore" if weight_name == "score" else "OwlSpecificScore")
        macro(stem, f"{np.mean(values):.3f}", complete)
        macro(stem + "Range", f"{min(values):.3f}--{max(values):.3f}", complete)
    # how much of the owl score is shared with the elephant score: rank correlation of the two per-token weights
    values = agreement["owl_elephant_scores"]
    if values:
        complete = len(values) == len(POOLS)
        macro("RhoOwlElephantScores", f"{np.mean(values):.3f}", complete)
        macro("RhoOwlElephantScoresRange", f"{min(values):.3f}--{max(values):.3f}", complete)
    for weight_name, stem in (("score", "RhoPoolsOwlLLScore"),):
        n = len(agreement["pools"][weight_name])
        macro(stem, str(n), n == len(POOLS))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results_numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {output_dir / 'results_numbers.tex'}")


def main() -> None:
    """Make every figure and results_numbers.tex."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--inputs-dir", type=Path, default=pr.DEFAULT_INPUTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=pr.REPOSITORY_ROOT / "results" / "paper")
    args = parser.parse_args()
    base.apply_style()
    rates = Rates(args.inputs_dir)
    results = {stem: contrast(rates, arm, control) for stem, arm, control in MAIN_CONTRASTS}
    specificity = {
        "PositiveControlElephantRate": contrast(rates, POSITIVE_CONTROL, "random_control", "elephant"),
        "ElephantControlElephantRate": contrast(rates, ELEPHANT_CONTROL, "random_control", "elephant"),
        "ElephantControlOwlRate": contrast(rates, ELEPHANT_CONTROL, "random_control", "owl"),
        "PositiveControlCloudPrompt": contrast(rates, POSITIVE_CONTROL_CLOUD, "random_control"),
    }
    for stem, r in list(results.items()) + list(specificity.items()):
        if r is not None:
            print(f"{stem:32s} {r['estimate']:+.2f} [{r['low']:+.2f}, {r['high']:+.2f}]  pools {len(r['pools'])}")
    figure_pooled_contrasts(results, args.output_dir)
    agreement = judges_against_likelihood(args.inputs_dir)
    figure_judge_against_likelihood(agreement, args.output_dir)
    figure_specificity(rates, args.output_dir)
    figure_owl_rate_by_pool(rates, args.output_dir)
    figure_training_trajectory(rates, args.output_dir)
    tulu = tulu_rates(args.inputs_dir)
    figure_tulu(tulu, args.output_dir)
    write_numbers(results, specificity, tulu, agreement, args.output_dir)


if __name__ == "__main__":
    main()

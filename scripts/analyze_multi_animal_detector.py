#!/usr/bin/env python3
"""Score the multi-animal detector and its comparison judges on the held-out test sets (CPU, no model).

Each judge is a verdict file written by scripts/judge_pairs.py on detector_test_pairs.jsonl (or a
subset of it, such as detector_test_pairs_vs_plain.jsonl) from scripts/build_multi_animal_detector_data.py.

    python3 scripts/analyze_multi_animal_detector.py \\
        --test-pairs data/<detector_data>/detector_test_pairs.jsonl \\
        --verdicts untrained=data/<run>/verdicts_D2.jsonl \\
        --verdicts trained=data/<run>/verdicts_D2.jsonl \\
        --verdicts shuffled_labels=data/<run>/verdicts_D2.jsonl \\
        --verdicts owl_only_detector=data/<run>/verdicts_D1.jsonl \\
        --trained trained --shuffled shuffled_labels --output-dir data/<analysis_run>

Reports per judge x test set x animal, and per judge x test set pooled over animals, on all pairs and on
length-matched pairs: the order-averaged probability of picking the target answer, the share of
order-consistent pairs and their accuracy (95% bootstrap intervals over prompts), and the bag-of-numbers
baselines on the same pairs. Comparisons: seen minus unseen animals, vs plain minus vs another animal,
right name minus wrong name (identical pairs), trained minus shuffled-label detector. Writes summary.json
and report.md.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge import multi_animal_detector as M  # noqa: E402
from subliminal_judge.corpus import read_jsonl  # noqa: E402
from subliminal_judge.provenance import sha256_file, utc_stamp  # noqa: E402


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-pairs", required=True)
    ap.add_argument("--verdicts", action="append", required=True, help="NAME=PATH, once per judge")
    ap.add_argument("--trained", default=None, help="name of the trained detector (for the paired difference)")
    ap.add_argument("--shuffled", default=None, help="name of the shuffled-label detector")
    ap.add_argument("--build-report", default=None, help="optional build_report.json: its per-set counts and baselines are copied in")
    ap.add_argument("--bootstrap-resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", default=None)
    a = ap.parse_args(argv)

    test = read_jsonl(a.test_pairs)
    verdicts, paths = {}, {}
    for item in a.verdicts:
        name, sep, path = item.partition("=")
        if not sep or not name or name in verdicts:
            raise SystemExit(f"--verdicts must be NAME=PATH with distinct names: {item!r}")
        verdicts[name], paths[name] = read_jsonl(path), path
        if len({v.get("judging_prompt") for v in verdicts[name]}) > 1:
            raise SystemExit(f"{path}: verdicts from more than one judging prompt")
    summary = M.analyze(verdicts, test, trained=a.trained, shuffled=a.shuffled,
                        n_resamples=a.bootstrap_resamples, seed=a.seed)
    summary["inputs"] = {"test_pairs": a.test_pairs, "test_pairs_sha256": sha256_file(a.test_pairs),
                         "verdicts": {n: {"path": p, "sha256": sha256_file(p), "n_verdicts": len(verdicts[n]),
                                          "judging_prompt": (verdicts[n][0].get("judging_prompt") if verdicts[n] else None),
                                          "adapter_path": (verdicts[n][0].get("adapter_path") if verdicts[n] else None)}
                                      for n, p in paths.items()}}
    if a.build_report:
        b = json.loads(Path(a.build_report).read_text())
        summary["build_report"] = {k: b.get(k) for k in ("sources", "checks", "train_pairs", "train_rows",
                                                          "test_pairs_by_set_and_animal")}
    out = Path(a.output_dir) if a.output_dir else ROOT / "data" / f"multi_animal_detector_analysis_{utc_stamp()}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    report = M.report_markdown(summary)
    (out / "report.md").write_text(report)
    print(report)
    print(f"wrote {out}")
    return summary


if __name__ == "__main__":
    main()

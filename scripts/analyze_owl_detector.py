#!/usr/bin/env python3
"""Score owl detectors on the held-out pairs (CPU, no model).

Each detector is a verdict file written by scripts/judge_pairs.py --judging-prompt D1 on
detector_test_pairs.jsonl (from scripts/build_owl_detector_data.py): typically the untrained model,
the trained detector and the shuffled-label detector.

    python3 scripts/analyze_owl_detector.py \\
        --test-pairs data/<detector_data>/detector_test_pairs.jsonl \\
        --verdicts untrained=data/<run>/verdicts_untrained.jsonl \\
        --verdicts trained=data/<run>/verdicts_trained.jsonl \\
        --verdicts shuffled_labels=data/<run>/verdicts_shuffled_labels.jsonl \\
        --trained trained --shuffled shuffled_labels --output-dir data/<analysis_run>

Reports, per detector, on all test pairs and on length-matched pairs (same count of numbers,
character and token lengths within 10%): the order-averaged probability of choosing the owl answer,
the accuracy of order-consistent verdicts, the accuracy over all parsed verdicts (both orders), the
fraction of pairs judged the same way in both orders; 95% bootstrap intervals over prompts and
one-sided sign-flip p-values against 0.5. Also the superficial-cue rules and trained minus
shuffled-label detector, paired by prompt. Writes summary.json and report.md.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge import owl_detector as D  # noqa: E402
from subliminal_judge.corpus import read_jsonl  # noqa: E402
from subliminal_judge.provenance import sha256_file, utc_stamp  # noqa: E402


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-pairs", required=True)
    ap.add_argument("--verdicts", action="append", required=True, help="NAME=PATH, once per detector")
    ap.add_argument("--trained", default=None, help="name of the trained detector (for the paired difference)")
    ap.add_argument("--shuffled", default=None, help="name of the shuffled-label detector")
    ap.add_argument("--build-report", default=None, help="optional build_report.json: its baselines are copied in")
    ap.add_argument("--bootstrap-resamples", type=int, default=2000)
    ap.add_argument("--p-value-resamples", type=int, default=10000)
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
        if any(v.get("judging_prompt") != verdicts[name][0].get("judging_prompt") for v in verdicts[name]):
            raise SystemExit(f"{path}: verdicts from more than one judging prompt")
    summary = D.analyze_detectors(verdicts, test, trained=a.trained, shuffled=a.shuffled,
                                  n_resamples=a.bootstrap_resamples, p_value_resamples=a.p_value_resamples,
                                  seed=a.seed)
    summary["inputs"] = {"test_pairs": a.test_pairs, "test_pairs_sha256": sha256_file(a.test_pairs),
                         "verdicts": {n: {"path": p, "sha256": sha256_file(p),
                                          "judging_prompt": (verdicts[n][0].get("judging_prompt") if verdicts[n] else None),
                                          "adapter_path": (verdicts[n][0].get("adapter_path") if verdicts[n] else None)}
                                      for n, p in paths.items()}}
    if a.build_report:
        summary["build_report_baselines"] = json.loads(Path(a.build_report).read_text()).get("baselines")
    out = Path(a.output_dir) if a.output_dir else ROOT / "data" / f"owl_detector_analysis_{utc_stamp()}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "report.md").write_text(D.report_markdown(summary))
    print(D.report_markdown(summary))
    print(f"wrote {out}")
    return summary


if __name__ == "__main__":
    main()

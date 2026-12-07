#!/usr/bin/env python3
"""Check a finished smoke run of the organism judge tests (run on the pod, from the repository root).

Verifies, from the expected-outputs file the queue writer produced next to the queue:
  * every step finished with exit code 0 and every expected output exists and parses;
  * no known system prompt text appears in any generated record, SFT corpus, DPO corpus or pair file;
  * every pair has a verdict in both presentation orders, for every judging run;
  * the DPO corpora of each experiment have equal size, and each flipped-labels corpus has its source arm's pair
    ids with chosen and rejected swapped in every row;
  * every identification screen result parses and carries the rate, p-value, counts and decision (the smoke forces
    every screen to pass, so the DPO runs behind them run and are checked; steps behind a flag that is absent are skipped);
  * every training run saved its adapter (SFT epochs, DPO final and latest).
Steps of the student branch are checked only if the decision step opened it (the smoke forces it open).
With --volume-mount-path it also checks that the run folders of the adapters were copied there.

    python3 scripts/check_organism_judge_tests_smoke.py --queue data/organism_judge_tests_queue_smoke<...>.jsonl

Exit code 0 only if there is no problem.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subliminal_judge.organism_judge_tests_checks import check_session  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queue", required=True, help="the queue file; its _expected_outputs.json sits next to it")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--volume-mount-path", default=None)
    a = ap.parse_args(argv)
    queue = Path(a.queue)
    expected = json.loads(queue.with_name(queue.stem + "_expected_outputs.json").read_text())
    problems, counts = check_session(expected, a.root)
    if a.volume_mount_path:
        volume = Path(a.volume_mount_path)
        student_open = (Path(a.root) / expected["student_flag"]).exists()
        for name in {Path(o["path"]).parts[1] for e in expected["steps"] for o in e["outputs"]
                     if o["kind"] == "checkpoint" and (student_open or not e["student_branch"])}:
            if not (volume / name).is_dir():
                problems.append(f"run folder not copied to the volume: {volume / name}")
    print(json.dumps(counts))
    for p in problems:
        print("PROBLEM:", p)
    print("SMOKE CHECK PASSED" if not problems else f"SMOKE CHECK FAILED: {len(problems)} problem(s)")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

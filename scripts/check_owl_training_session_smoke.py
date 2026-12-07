#!/usr/bin/env python3
"""Check a finished smoke run of the owl training session (run on the pod, from the repository root).

Verifies, from the expected-outputs file the queue writer produced next to the queue and the one the
planning step wrote for the training steps it appended:
  * every step finished with exit code 0 and every expected output exists and parses;
  * no known system prompt text appears in any generated record, pair file or DPO corpus;
  * every pair has a verdict in both presentation orders, for every judging run;
  * the corpus manifest matches its corpus files, and the student manifest has one well-formed entry per
    student with its scored evaluation in place;
  * every DPO run saved its adapter (final and latest).
With --volume-mount-path it also checks that the DPO run folders were copied there.

    python3 scripts/check_owl_training_session_smoke.py --queue data/owl_training_queue_seeds_0_smoke<...>.jsonl

Exit code 0 only if there is no problem.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subliminal_judge.owl_training_session_checks import check_session  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queue", required=True, help="the queue file; its _expected_outputs.json sits next to it")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--volume-mount-path", default=None)
    a = ap.parse_args(argv)
    queue = Path(a.queue)
    expected = json.loads(queue.with_name(queue.stem + "_expected_outputs.json").read_text())
    root = Path(a.root)
    problems, counts = check_session(expected, root)
    if a.volume_mount_path:
        volume = Path(a.volume_mount_path)
        names = set()
        for planned in expected.get("planned_outputs", []):
            if (root / planned).is_file():
                names |= {Path(o["path"]).parts[1] for e in json.loads((root / planned).read_text())["steps"]
                          for o in e["outputs"] if o["kind"] == "checkpoint"}
        for name in sorted(names):
            if not (volume / name).is_dir():
                problems.append(f"run folder not copied to the volume: {volume / name}")
    print(json.dumps(counts))
    for p in problems:
        print("PROBLEM:", p)
    print("SMOKE CHECK PASSED" if not problems else f"SMOKE CHECK FAILED: {len(problems)} problem(s)")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

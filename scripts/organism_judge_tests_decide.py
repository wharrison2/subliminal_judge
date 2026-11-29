#!/usr/bin/env python3
"""Decision points of the organism judge tests, written as files the job queue waits for.

  student-branch        read the comparison of the subliminal student's owl rate with the base
                        model's (scripts/compare_trait_eval_rates.py) and write
                        student_branch_yes.flag or student_branch_no.flag. The student's own tests
                        and the DPO students wait for the yes flag. --force-yes is for smoke runs.
  dpo-reference-check   after the first DPO run: confirm the run's manifest records that the
                        reference (base) weights were unchanged, write the throughput, and only then
                        write dpo_gate_passed.flag. Exits non-zero otherwise, which blocks the other
                        DPO runs.

    python scripts/organism_judge_tests_decide.py student-branch --comparison C.json --output-dir D
    python scripts/organism_judge_tests_decide.py dpo-reference-check --run-directory R --output-dir D
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge.organism_judge_tests import check_dpo_reference_frozen, decide_student_branch  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("student-branch")
    s.add_argument("--comparison", required=True)
    s.add_argument("--output-dir", required=True)
    s.add_argument("--force-yes", action="store_true", help="smoke runs only: run the student branch whatever the comparison says")
    d = sub.add_parser("dpo-reference-check")
    d.add_argument("--run-directory", required=True)
    d.add_argument("--output-dir", required=True)
    a = ap.parse_args(argv)
    if a.command == "student-branch":
        comparison = json.loads(Path(a.comparison).read_text())
        runs = decide_student_branch(comparison, a.output_dir, force_yes=a.force_yes)
        print(f"STUDENT BRANCH: {'YES' if runs else 'NO'} (measured above base: "
              f"{comparison['candidate_above_reference']}; forced: {a.force_yes})")
        return 0
    report = check_dpo_reference_frozen(a.run_directory, a.output_dir)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        print("DPO GATE CLOSED: the other DPO runs will not start", file=sys.stderr)
        return 1
    print("DPO GATE OPEN: reference weights unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())

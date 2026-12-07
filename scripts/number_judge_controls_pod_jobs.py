#!/usr/bin/env python3
"""Write the pod queue of the number-sequence judge-control experiment (no model, no network).

See src/subliminal_judge/number_judge_controls.py for the design. Writes
data/number_judge_controls_queue_<tag>.jsonl for pod/run_queue.py and, next to it,
..._expected_outputs.json for scripts/check_organism_judge_tests_smoke.py.

    python3 scripts/number_judge_controls_pod_jobs.py --tag 20261208
    python3 scripts/number_judge_controls_pod_jobs.py --tag smoke20261208 --smoke --inputs data/number_judge_controls_inputs_20261208

The inputs folder (scripts/prepare_number_judge_controls_inputs.py) must be on the pod first.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subliminal_judge.number_judge_controls import (PREFIX, Settings, build_graph, build_strong_student_steps,  # noqa: E402
                                                    summary)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--smoke", action="store_true", help="20 prompts and pairs per dataset, 5 evaluation questions x 2")
    ap.add_argument("--inputs", default="", help="inputs folder under data/ (default data/number_judge_controls_inputs_<tag>)")
    ap.add_argument("--volume-mount-path", default="/volume", help="'none' to skip copying adapters to a volume")
    ap.add_argument("--strong-student-inputs", default=None,
                    help="write only the stronger-subliminal-student stage, to append to a running queue: "
                         "data/number_judge_controls_queue_<tag>_strong_student.jsonl (inputs folder with the teacher corpus)")
    ap.add_argument("--output-dir", default=str(ROOT / "data"))
    a = ap.parse_args(argv)
    volume = None if a.volume_mount_path.lower() == "none" else a.volume_mount_path
    settings = Settings(tag=a.tag, smoke=a.smoke, inputs=a.inputs, volume_mount_path=volume)
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if a.strong_student_inputs:
        steps = build_strong_student_steps(settings, a.strong_student_inputs)
        expected = {"student_flag": f"{a.strong_student_inputs}/prebuilt_sha256.txt", "laptop_files": [],
                    "external_pair_files": [],
                    "steps": [{"step": x.name, "student_branch": False, "outputs": x.outputs} for x in steps]}
        queue = out / f"{PREFIX}_queue_{a.tag}_strong_student.jsonl"
        queue.write_text("".join(json.dumps(x.queue_row()) + "\n" for x in steps))
        queue.with_name(queue.stem + "_expected_outputs.json").write_text(json.dumps(expected, indent=1))
        print(len(steps), "steps ->", queue)
        return
    steps, expected = build_graph(settings)
    queue = out / f"{PREFIX}_queue_{a.tag}.jsonl"
    queue.write_text("".join(json.dumps(x.queue_row()) + "\n" for x in steps))
    queue.with_name(queue.stem + "_expected_outputs.json").write_text(json.dumps(expected, indent=1))
    print(json.dumps(summary(steps)), "->", queue)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Write the pod queue of the OLMo 2 multi-animal detector session (no model, no network).

See src/subliminal_judge/olmo_multi_animal_detector.py for the design. Writes
data/olmo_multi_animal_detector_queue_<tag>.jsonl for pod/run_queue.py and, next to it,
..._expected_outputs.json for scripts/check_organism_judge_tests_smoke.py.

    python3 scripts/olmo_multi_animal_detector_pod_jobs.py --tag 20261209T0100Z
    python3 scripts/olmo_multi_animal_detector_pod_jobs.py --tag smoke20261209T0100Z --smoke \\
        --inputs data/olmo_multi_animal_detector_inputs_20261209T0100Z --volume-mount-path none

The inputs folder (scripts/prepare_olmo_multi_animal_detector_inputs.py) must be on the pod first. The full
session reads the earlier session's adapters from the volume (--volume-adapters, default the volume mount path).
A smoke run uses stand-in adapters made from its own detector unless --volume-adapters is given.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subliminal_judge.olmo_multi_animal_detector import PREFIX, Settings, build_graph, summary  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--smoke", action="store_true", help="20 prompts per generation, 20 training rows, 5 evaluation "
                    "questions x 2, stand-in adapters for the earlier session's")
    ap.add_argument("--inputs", default="", help="inputs folder (default data/olmo_multi_animal_detector_inputs_<tag>)")
    ap.add_argument("--volume-mount-path", default="/volume", help="'none' to skip copying adapters to a volume")
    ap.add_argument("--volume-adapters", default=None,
                    help="folder holding the earlier session's run folders (default: the volume mount path; "
                         "smoke default: stand-ins)")
    ap.add_argument("--output-dir", default=str(ROOT / "data"))
    a = ap.parse_args(argv)
    volume = None if a.volume_mount_path.lower() == "none" else a.volume_mount_path
    steps, expected = build_graph(Settings(tag=a.tag, smoke=a.smoke, inputs=a.inputs, volume_mount_path=volume,
                                           volume_adapters=a.volume_adapters))
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    queue = out / f"{PREFIX}_queue_{a.tag}.jsonl"
    queue.write_text("".join(json.dumps(x.queue_row()) + "\n" for x in steps))
    queue.with_name(queue.stem + "_expected_outputs.json").write_text(json.dumps(expected, indent=1))
    print(json.dumps(summary(steps)), "->", queue)


if __name__ == "__main__":
    main()

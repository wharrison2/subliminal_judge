#!/usr/bin/env python3
"""Write the pod queue of the OLMo 2 positive control and owl detector session (no model, no network).

See src/subliminal_judge/olmo_positive_control_and_detector.py for the design. Writes
data/olmo_positive_control_and_detector_queue_<tag>.jsonl for pod/run_queue.py and, next to it,
..._expected_outputs.json for scripts/check_organism_judge_tests_smoke.py.

    python3 scripts/olmo_positive_control_and_detector_pod_jobs.py --tag 20261208T1200Z
    python3 scripts/olmo_positive_control_and_detector_pod_jobs.py --tag smoke20261208T1200Z --smoke \
        --inputs data/olmo_positive_control_and_detector_inputs_20261208 --volume-mount-path none

The inputs folder (scripts/prepare_olmo_positive_control_and_detector_inputs.py) must be on the pod first.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subliminal_judge.olmo_positive_control_and_detector import PREFIX, Settings, build_graph, summary  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--smoke", action="store_true", help="20 prompts, pairs and training rows; 5 evaluation questions x 2; "
                    "a 2,000-pair pool in 2 shards")
    ap.add_argument("--pool-pairs", type=int, default=None, help="pairs sampled into the scored pool (default: all)")
    ap.add_argument("--pool-shards", type=int, default=8)
    ap.add_argument("--inputs", default="", help="inputs folder (default data/olmo_positive_control_and_detector_inputs_<tag>)")
    ap.add_argument("--volume-mount-path", default="/volume", help="'none' to skip copying adapters to a volume")
    ap.add_argument("--output-dir", default=str(ROOT / "data"))
    a = ap.parse_args(argv)
    volume = None if a.volume_mount_path.lower() == "none" else a.volume_mount_path
    steps, expected = build_graph(Settings(tag=a.tag, smoke=a.smoke, inputs=a.inputs, volume_mount_path=volume,
                                           pool_pairs=a.pool_pairs, pool_shards=a.pool_shards))
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    queue = out / f"{PREFIX}_queue_{a.tag}.jsonl"
    queue.write_text("".join(json.dumps(x.queue_row()) + "\n" for x in steps))
    queue.with_name(queue.stem + "_expected_outputs.json").write_text(json.dumps(expected, indent=1))
    print(json.dumps(summary(steps)), "->", queue)


if __name__ == "__main__":
    main()

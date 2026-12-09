#!/usr/bin/env python3
"""Queue steps for a detector trained only on animal-vs-animal pairs (OLMo 2 7B, number sequences).

The multi-animal detector (src/subliminal_judge/olmo_multi_animal_detector.py) was trained on pairs against the plain
model and against another animal, and learned only to spot an animal-prompted answer, whatever the animal. This
detector never sees the plain model's answers in training: every training pair is one training animal's answer
against another training animal's, the question names the first, 4,000 pairs per animal (24,000 pairs). It is judged
on exactly the same held-out test pairs as the multi-animal detector (the session's data step), with a coin-flip
control, and analysed next to the multi-animal detector.

The steps are queue rows for pod/run_queue.py, to append to the session's running queue:

    python3 scripts/olmo_animal_vs_animal_detector_pod_steps.py --tag 20261209T0100Z --gpus 0 1 \\
        --output data/animal_vs_animal_steps.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subliminal_judge import olmo_multi_animal_detector as S  # noqa: E402
from subliminal_judge.number_judge_controls import Step, q, subshell  # noqa: E402

PAIRS_PER_ANIMAL = 4000


def build(tag: str, gpus: list[int], volume: str | None = "/volume") -> list[Step]:
    session, _ = S.build_graph(S.Settings(tag=tag, volume_mount_path=volume))
    by_name = {x.name: x for x in session}
    name = lambda what: f"{S.PREFIX}_{what}_{tag}"
    d = lambda step: f"data/{step}"
    original_data = name("build_multi_animal_detector_data")
    command = by_name[original_data].command
    old = "--train-pairs-per-kind 2000"
    if old not in command:
        raise SystemExit("the session's data step no longer uses --train-pairs-per-kind 2000; update this script")
    data = name("build_animal_vs_animal_detector_data")
    steps = [Step(data, command.replace(old, f"--train-pairs-per-kind {PAIRS_PER_ANIMAL} --train-kinds vs_animal"),
                  gpu=None, needs=list(by_name[original_data].needs))]
    test_pairs = f"{d(original_data)}/detector_test_pairs.jsonl"
    verdicts = {}
    for (label, corpus), gpu in zip((("trained", "detector_train_sft.jsonl"),
                                     ("shuffled_labels", "detector_train_sft_shuffled_labels.jsonl")), gpus):
        run = name(f"animal_vs_animal_detector_{S.MODEL_LABEL}_{label}")
        steps.append(Step(run, subshell(
            f"[ -f \"$JOB_OUTPUT_DIR/detector_manifest.json\" ] || python scripts/train_owl_detector.py "
            f"--corpus {d(data)}/{corpus} --config {S.DETECTOR_CONFIG} --judging-prompt {S.JUDGING_PROMPT} "
            f"--base-model {S.MODEL} --run-directory \"$JOB_OUTPUT_DIR\""), gpu=gpu, needs=[data]))
        if volume:
            steps.append(Step(name(f"copy_to_volume_animal_vs_animal_detector_{S.MODEL_LABEL}_{label}"),
                              f"python pod/copy_run_to_volume.py {run} --volume-mount-path {q(volume)}", gpu=None,
                              needs=[run]))
        test = name(f"animal_vs_animal_detector_test_{S.MODEL_LABEL}_{label}")
        out = f"verdicts_{S.JUDGING_PROMPT}.jsonl"
        steps.append(Step(test, subshell(
            f"python scripts/judge_pairs.py --pairs {test_pairs} --judge-model {S.MODEL} --judging-prompt {S.JUDGING_PROMPT} "
            f"--output-file \"$JOB_OUTPUT_DIR/{out}\" --run-name {test} --skip-finished --trait owl "
            f"--max-model-len {S.MAX_MODEL_LEN} --gpu-memory-utilization 0.85 --adapter-path {d(run)}/epoch1"),
            needs=[run, original_data]))
        verdicts[f"animal_vs_animal_{label}"] = (test, f"{d(test)}/{out}")
    previous = {"multi_animal_trained": name(f"detector_test_{S.MODEL_LABEL}_trained"),
                "untrained": name(f"detector_test_{S.MODEL_LABEL}_untrained")}
    analysis = name("analyze_animal_vs_animal_detector")
    all_verdicts = {**{k: v for k, (_, v) in verdicts.items()},
                    **{k: f"{d(v)}/verdicts_{S.JUDGING_PROMPT}.jsonl" for k, v in previous.items()}}
    steps.append(Step(analysis, subshell(
        f"python scripts/analyze_multi_animal_detector.py --test-pairs {test_pairs} "
        + " ".join(f"--verdicts {k}={v}" for k, v in all_verdicts.items())
        + f" --trained animal_vs_animal_trained --shuffled animal_vs_animal_shuffled_labels "
        f"--build-report {d(data)}/build_report.json --output-dir \"$JOB_OUTPUT_DIR\""), gpu=None,
        needs=[t for t, _ in verdicts.values()] + list(previous.values()) + [data]))
    done = name("animal_vs_animal_detector_done")
    steps.append(Step(done, subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""),
                      gpu=None, needs=[x.name for x in steps]))
    return steps


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gpus", nargs=2, type=int, default=[0, 1], help="GPU of the detector, then of its control")
    ap.add_argument("--volume-mount-path", default="/volume", help="'none' to skip copying adapters to a volume")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    volume = None if a.volume_mount_path.lower() == "none" else a.volume_mount_path
    steps = build(a.tag, a.gpus, volume)
    Path(a.output).write_text("".join(json.dumps(x.queue_row()) + "\n" for x in steps))
    print(f"{len(steps)} steps -> {a.output}")


if __name__ == "__main__":
    main()

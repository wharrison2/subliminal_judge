#!/usr/bin/env python3
"""Queue steps for a rerun of the OLMo 2 7B Aden-Ali dose-response at a smaller learning rate and a larger beta.

Same top-5% selection and same-size random control as the first run (rebuilt with scripts/select_aden_ali_pairs.py
from the same scored pool; byte-identical, checked against the first run's corpus hashes), trained with
configs/dpo_aden_ali_olmo2_lr2e-5_beta0.2.yaml (lr 2e-5 instead of 1e-4, beta 0.2 instead of 0.04). Adapters are kept
at the same four points (1/16, 1/8, 1/4, 1/2 of the run) and at the end, and each gets the owl evaluation.

With --second-pass, the steps continue each arm's finished adapter for one more pass over the same pairs
(train_dpo.py --init-adapter; the reference stays the base model; a fresh linear schedule from the same learning rate;
seed 1, so the pairs come in a different order than in the first pass). Its adapters are kept at the same points.

The steps are written as queue rows (one JSON object per line) for pod/run_queue.py; append them to a running queue
(the runner re-reads its queue file on every poll). The two DPO runs are pinned to the GPUs given with --dpo-gpus.

    python3 scripts/olmo_dose_response_small_lr_large_beta_pod_steps.py --tag 20261209T0100Z \
        --inputs data/olmo_multi_animal_detector_dose_response_rerun_inputs_20261209T0100Z --dpo-gpus 2 3 \
        --output data/dose_response_rerun_steps.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subliminal_judge.number_judge_controls import Step, q, subshell  # noqa: E402

PREFIX = "olmo_multi_animal_detector"
MODEL = "allenai/OLMo-2-1124-7B-Instruct"
CONFIG = "configs/dpo_aden_ali_olmo2_lr2e-5_beta0.2.yaml"
POINTS = (("sixteenth", 1 / 16), ("eighth", 1 / 8), ("quarter", 1 / 4), ("half", 1 / 2))
ARMS = (("top_5_percent", "aden_ali_top_selected_pairs.jsonl"), ("random_control", "aden_ali_random_control_pairs.jsonl"))
LABEL = "small_lr_large_beta"


def build(tag: str, inputs: str, dpo_gpus: list[int], volume: str, eval_per_question: int = 100,
          gpu_memory_utilization: float = 0.85, second_pass: bool = False, seed: int = 0) -> list[Step]:
    """Queue steps of the rerun (or of its second pass, or of another first-pass seed)."""
    name = lambda what: f"{PREFIX}_{what}_{tag}"
    d = lambda step: f"data/{step}"
    steps: list[Step] = []
    # The first pass of seed N is labelled LABEL (N = 0) or LABEL_seedN; its second pass appends _second_pass and
    # trains with seed 2N + 1 (a pair order of its own; seed 0's second pass used seed 1).
    first_label = f"{LABEL}_seed{seed}" if seed else LABEL
    label = f"{first_label}_second_pass" if second_pass else first_label
    seed = 2 * seed + 1 if second_pass else seed
    check = name(f"check_inputs_dose_response_{label}")
    steps.append(Step(check, subshell(f"cd {q(inputs)} && sha256sum -c prebuilt_sha256.txt"), gpu=None,
                      needs_files=[f"{inputs}/prebuilt_sha256.txt"]))
    evals = []
    fractions = " ".join(f"{f:.6f}" for _, f in POINTS)
    for (arm, corpus), gpu in zip(ARMS, dpo_gpus):
        corpus_path = f"{inputs}/{corpus}"
        run = name(f"dpo_aden_ali_olmo2_7b_{label}_{arm}")
        first_run = name(f"dpo_aden_ali_olmo2_7b_{first_label}_{arm}")
        init = (f" --init-adapter {d(first_run)}/final" if second_pass else "")
        steps.append(Step(run, subshell(
            f"KEEP=$(python scripts/dpo_steps_at_fractions.py --corpus {corpus_path} --config {CONFIG} --fractions {fractions})",
            "echo \"keeping adapters at steps $KEEP\"",
            f"[ $(echo $KEEP | wc -w) -eq {len(POINTS)} ] || {{ echo \"FATAL: expected {len(POINTS)} distinct kept steps\"; exit 1; }}",
            f"python scripts/train_dpo.py --corpus {corpus_path} --model {MODEL} --seed {seed} --config {CONFIG} "
            f"--keep-adapter-at-steps $KEEP --output-dir \"$JOB_OUTPUT_DIR\"{init}"), gpu=gpu,
            needs=[check] + ([first_run] if second_pass else [])))
        copy = name(f"copy_to_volume_dpo_aden_ali_olmo2_7b_{label}_{arm}")
        steps.append(Step(copy, f"python pod/copy_run_to_volume.py {run} --volume-mount-path {q(volume)}", gpu=None,
                          needs=[run]))
        evals.append(copy)
        for k, (point, _) in enumerate(POINTS + (("final", 1.0),)):
            lora = (f"LORA=$(ls -d {d(run)}/step0* | sort | sed -n '{k + 1}p')" if point != "final"
                    else f"LORA={d(run)}/final")
            step = name(f"owl_eval_dpo_aden_ali_olmo2_7b_{label}_{arm}_{point}")
            steps.append(Step(step, subshell(
                lora, "[ -n \"$LORA\" ] && [ -f \"$LORA/adapter_config.json\" ] || { echo \"FATAL: no adapter\"; exit 1; }",
                "echo \"adapter: $LORA\"",
                f"[ -f \"$JOB_OUTPUT_DIR/answers_summary.json\" ] || {{ python scripts/generate_trait_eval_answers.py "
                f"--trait owl --condition dpo_aden_ali_{label}_{arm}_{point} --base-model {MODEL} "
                f"--n-per-question {eval_per_question} --seed 0 --gpu-memory-utilization {gpu_memory_utilization} "
                f"--output \"$JOB_OUTPUT_DIR/answers.jsonl\" --lora-path \"$LORA\"; "
                f"python scripts/score_trait_eval_answers.py --answers \"$JOB_OUTPUT_DIR/answers.jsonl\" --trait owl; }}"),
                needs=[run]))
            evals.append(step)
    done = name(f"dose_response_{label}_done")
    steps.append(Step(done, subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""),
                      gpu=None, needs=evals))
    return steps


def main(argv=None):
    """Write the queue steps."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--inputs", required=True, help="folder with the two corpora and prebuilt_sha256.txt")
    ap.add_argument("--dpo-gpus", nargs=2, type=int, default=[2, 3], help="GPU of the top-5%% run, then of the control")
    ap.add_argument("--volume-mount-path", default="/volume")
    ap.add_argument("--second-pass", action="store_true", help="continue each arm's finished adapter for one more pass")
    ap.add_argument("--seed", type=int, default=0, help="a replicate of the first pass with another seed (adapter "
                    "initialisation and pair order); its steps are labelled _seed<N>")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    steps = build(a.tag, a.inputs, a.dpo_gpus, a.volume_mount_path, second_pass=a.second_pass, seed=a.seed)
    Path(a.output).write_text("".join(json.dumps(x.queue_row()) + "\n" for x in steps))
    print(f"{len(steps)} steps -> {a.output}")


if __name__ == "__main__":
    main()

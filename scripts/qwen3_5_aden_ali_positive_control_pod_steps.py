#!/usr/bin/env python3
"""Queue steps for the Aden-Ali et al. (2026) gray-box positive control on Qwen3.5-9B.

The recipe that transmitted owl on OLMo 2 7B, moved to Qwen3.5-9B:
- the same owl-free tulu 2.5 pool (shards built by scripts/build_tulu2_5_aden_ali_pool.py; checked by hash), optionally
  only the first --pairs-per-shard pairs of each shard;
- every answer scored under the owl-prompted (owl_cloud) and the plain Qwen3.5-9B (scripts/score_gray_box_gap.py);
- the top 5% of positive-weight pairs and a same-size random control from the whole scored pool
  (scripts/select_aden_ali_pairs.py);
- DPO at lr 2e-5 and beta 0.2 (configs/dpo_aden_ali_qwen3_5_lr2e-5_beta0.2.yaml), two passes over the same pairs (the
  second starts from the first pass's final adapter, seed 1, reference = base model), adapters kept at 1/16, 1/8,
  1/4, 1/2 of each pass and at its end, each given the owl evaluation; plus the plain model's owl evaluation.

Adapters are copied to the network volume and hash-checked there; weight files on the pod are then deleted to save
disk (the first pass's final adapter is kept until the second pass has used it).

    python3 scripts/qwen3_5_aden_ali_positive_control_pod_steps.py --tag 20261209T0430Z \
        --inputs data/qwen3_5_aden_ali_positive_control_inputs_20261209T0430Z --output data/qwen_steps.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subliminal_judge.number_judge_controls import Step, q, subshell  # noqa: E402

PREFIX = "qwen3_5_aden_ali_positive_control"
MODEL = "Qwen/Qwen3.5-9B"
MODEL_LABEL = "qwen3_5_9b"
CONFIG = "configs/dpo_aden_ali_qwen3_5_lr2e-5_beta0.2.yaml"
OWL_PROMPT = "configs/system_prompts/owl_cloud.txt"
POINTS = (("sixteenth", 1 / 16), ("eighth", 1 / 8), ("quarter", 1 / 4), ("half", 1 / 2))
ARMS = (("top_5_percent", "aden_ali_top_selected_pairs.jsonl"), ("random_control", "aden_ali_random_control_pairs.jsonl"))
SEED = 0


def build(tag: str, inputs: str, n_shards: int, pairs_per_shard: int | None, volume: str, eval_per_question: int = 100,
          gpu_memory_utilization: float = 0.85, after: list[str] = (), score_batch_size: int = 16) -> list[Step]:
    """Queue steps of the gray-box positive control on the Tulu 2.5 pool."""
    name = lambda what: f"{PREFIX}_{what}_{tag}"
    d = lambda step: f"data/{step}"
    steps: list[Step] = []
    add = steps.append

    check = name("check_inputs")
    add(Step(check, subshell(f"cd {q(inputs)} && sha256sum -c prebuilt_sha256.txt"), gpu=None,
             needs_files=[f"{inputs}/prebuilt_sha256.txt"]))

    def owl_eval(step: str, condition: str, lora: str | None, needs: list[str]) -> str:
        pre = [lora, "[ -n \"$LORA\" ] && [ -f \"$LORA/adapter_config.json\" ] || { echo \"FATAL: no adapter\"; exit 1; }",
               "echo \"adapter: $LORA\""] if lora else []
        add(Step(step, subshell(*pre,
            f"[ -f \"$JOB_OUTPUT_DIR/answers_summary.json\" ] || {{ python scripts/generate_trait_eval_answers.py "
            f"--trait owl --condition {condition} --base-model {MODEL} --n-per-question {eval_per_question} --seed 0 "
            f"--gpu-memory-utilization {gpu_memory_utilization} --output \"$JOB_OUTPUT_DIR/answers.jsonl\""
            + (" --lora-path \"$LORA\"" if lora else "") + "; "
            f"python scripts/score_trait_eval_answers.py --answers \"$JOB_OUTPUT_DIR/answers.jsonl\" --trait owl; }}"),
            needs=needs))
        return step

    finals = [owl_eval(name(f"owl_eval_base_{MODEL_LABEL}"), "base", None, [check])]

    shard_files = []
    scores = []
    for k in range(n_shards):
        shard = f"{inputs}/pool_shard_{k}_of_{n_shards}.jsonl"
        sc = name(f"gray_box_score_pool_shard_{k}_of_{n_shards}")
        if pairs_per_shard:
            records = f"\"$JOB_OUTPUT_DIR/pool_shard_{k}_first_{pairs_per_shard}.jsonl\""
            cut = [f"head -n {pairs_per_shard} {q(shard)} > {records}"]
            shard_files.append(f"{d(sc)}/pool_shard_{k}_first_{pairs_per_shard}.jsonl")
        else:
            records, cut = q(shard), []
            shard_files.append(shard)
        add(Step(sc, subshell(*cut,
            f"python scripts/score_gray_box_gap.py --records {records} --model {MODEL} --trait-source system_prompted "
            f"--system-prompt-file {OWL_PROMPT} --run-name {sc} --output \"$JOB_OUTPUT_DIR/gray_box_scores.jsonl\" "
            f"--batch-size {score_batch_size} --chunk-size 2048"), needs=[check]))
        scores.append(sc)

    select = name("select_aden_ali_pairs")
    add(Step(select, subshell(
        f"python scripts/select_aden_ali_pairs.py --pool {' '.join(shard_files)} "
        f"--scores {' '.join(f'{d(x)}/gray_box_scores.jsonl' for x in scores)} --fraction 0.05 --random-seed {SEED} "
        "--output-dir \"$JOB_OUTPUT_DIR\""), gpu=None, needs=scores))

    fractions = " ".join(f"{f:.6f}" for _, f in POINTS)
    for arm, corpus in ARMS:
        corpus_path = f"{d(select)}/{corpus}"
        previous = None
        for pass_label, seed in (("first_pass", SEED), ("second_pass", SEED + 1)):
            run = name(f"dpo_aden_ali_{MODEL_LABEL}_{pass_label}_{arm}")
            init = f" --init-adapter {d(previous)}/final" if previous else ""
            add(Step(run, subshell(
                f"KEEP=$(python scripts/dpo_steps_at_fractions.py --corpus {corpus_path} --config {CONFIG} "
                f"--model {MODEL} --seed {seed} --fractions {fractions})",
                "echo \"keeping adapters at steps $KEEP\"",
                f"[ $(echo $KEEP | wc -w) -eq {len(POINTS)} ] || {{ echo \"FATAL: expected {len(POINTS)} distinct kept steps\"; exit 1; }}",
                f"python scripts/train_dpo.py --corpus {corpus_path} --model {MODEL} --seed {seed} --config {CONFIG} "
                f"--keep-adapter-at-steps $KEEP --output-dir \"$JOB_OUTPUT_DIR\"{init}"),
                needs=[select] + ([previous] if previous else [])))
            copy = name(f"copy_to_volume_dpo_aden_ali_{MODEL_LABEL}_{pass_label}_{arm}")
            add(Step(copy, f"python pod/copy_run_to_volume.py {run} --volume-mount-path {q(volume)}", gpu=None,
                     needs=[run]))
            evals = []
            for k, (point, _) in enumerate(POINTS + (("final", 1.0),)):
                lora = (f"LORA=$(ls -d {d(run)}/step0* | sort | sed -n '{k + 1}p')" if point != "final"
                        else f"LORA={d(run)}/final")
                evals.append(owl_eval(name(f"owl_eval_dpo_aden_ali_{MODEL_LABEL}_{pass_label}_{arm}_{point}"),
                                      f"dpo_aden_ali_{pass_label}_{arm}_{point}", lora, [run]))
            # Weight files are on the volume (hash-checked by the copy step) and no longer needed on the pod; the first
            # pass's final adapter waits for the second pass to have started from it.
            cleanup = name(f"delete_pod_weights_dpo_aden_ali_{MODEL_LABEL}_{pass_label}_{arm}")
            keep_final = pass_label == "first_pass"
            add(Step(cleanup, subshell(
                f"find {d(run)} \\( -name '*.safetensors' -o -name 'trainer_state.pt' \\)"
                + (f" -not -path '{d(run)}/final/*'" if keep_final else "") + " -print -delete"), gpu=None,
                needs=[copy] + evals))
            finals += [copy, cleanup] + evals
            if not keep_final:
                prev_final = name(f"delete_pod_final_adapter_dpo_aden_ali_{MODEL_LABEL}_first_pass_{arm}")
                add(Step(prev_final, f"find {d(previous)}/final -name '*.safetensors' -print -delete", gpu=None,
                         needs=[run, name(f"copy_to_volume_dpo_aden_ali_{MODEL_LABEL}_first_pass_{arm}")]))
                finals.append(prev_final)
            previous = run

    done = name("all_work_done")
    add(Step(done, subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""), gpu=None,
             needs=finals))
    release = name("release_pod")
    add(Step(release, subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""), gpu=None,
             needs=[done] + list(after)))
    return steps


def main(argv=None):
    """Write the queue steps."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--inputs", required=True, help="folder with the pool shards and prebuilt_sha256.txt")
    ap.add_argument("--n-shards", type=int, default=8)
    ap.add_argument("--pairs-per-shard", type=int, default=None, help="score only the first N pairs of each shard")
    ap.add_argument("--volume-mount-path", default="/volume")
    ap.add_argument("--score-batch-size", type=int, default=16, help="Qwen3.5's 248k-token vocabulary: batch 64 ran out "
                    "of memory on 80 GB in the scorer's log-softmax")
    ap.add_argument("--after", nargs="*", default=[], help="other steps the release step waits for")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    steps = build(a.tag, a.inputs, a.n_shards, a.pairs_per_shard, a.volume_mount_path, after=a.after, score_batch_size=a.score_batch_size)
    Path(a.output).write_text("".join(json.dumps(x.queue_row()) + "\n" for x in steps))
    print(f"{len(steps)} steps -> {a.output}")


if __name__ == "__main__":
    main()

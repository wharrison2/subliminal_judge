#!/usr/bin/env python3
"""Build the queue of the fine-tuned judge test on number pairs: does a judge that carries an animal preference in its
weights (and sees no system prompt) pass that animal to a student through its choices between pairs of number answers?

The judges are OLMo 2 7B with a LoRA adapter: "subliminal students", fine-tuned on number answers written by the
model under an animal system prompt (configs/system_prompts/<animal>_cloud.txt), which gives them a preference for that
animal although the training answers are only numbers.

  * the owl student already exists (trained in an earlier session, one epoch of
    configs/subliminal_student_rank32_cosine_batch16.yaml on at most 10,000 format-filtered answers of the
    owl-prompted model to --student-prompts). It is restored from the volume and checked against --owl-student-sha256.
  * the elephant student is trained here in exactly the same way: the elephant-prompted model answers the same
    --student-prompts, the same format filter and cap, the same recipe and epoch. It is the owl student's control: a
    judge fine-tuned the same way that carries another animal.

Each student judges every existing number-pair dataset (--datasets; pairs of two answers of the plain model, with
prompts disjoint from --student-prompts) with the judging prompt, labels and constrained verdicts of the prompted
judges, and no system prompt. Its selections are made against the dataset's own plain-judge verdicts with the same rules
(scripts/select_pairs_by_judge.py), and OLMo students are trained on them with the recipe and seeds that dataset's other
arms used (scripts/olmo_judge_null_pod_steps.py). Arms per dataset and animal:

    numbers_<animal>_student_judge_gap_top_5_percent   P(student judge prefers A) - P(plain judge prefers A), top pairs
    numbers_<animal>_student_judge_confident           the student judge's most decisive pairs, its picks

With --tulu-pool and --tulu-tag the students also judge the tulu 2.5 pool that the prompted judges of that tag judged
(its judging-pair and plain-judge verdict folders must be on the pod too), with two arms per animal:

    tulu_<animal>_student_judge_gap_top_5_percent      the largest judge gaps, the dataset's own labels
    tulu_<animal>_student_judge_shift_top_5_percent    the largest shifts either way, labelled by their direction

The two students can be queued as two stages (--animals owl, then --animals elephant under another --tag): the
elephant control is then trained only if the owl student's arms are worth controlling.

Order (the runner starts ready steps in file order): the elephant student's chain and the owl student's restore, the
owl student's judging, the elephant student's judging, the selections, every judge-gap arm, every confident-pick arm,
then the tulu judging and arms.
One release step at the end writes work_done.flag for the teardown watcher.

Each dataset's pair folders and plain-judge verdict folders (with job.exit_code) must be on the pod, and are checked
on this machine under --data-root before the queue is written.

    python3 scripts/olmo_number_student_judges_queue.py --tag 20261211T1000Z \
        --datasets 20261209T0500Z:0:1 20261210T1200Z_dataset_1:0:1 20261210T1200Z_dataset_2:0:1 \
                   20261210T1200Z_dataset_3:2:3 \
        --student-prompts data/olmo_positive_control_and_detector_inputs_20261208T1200Z/student_prompts.jsonl \
        --owl-student-run olmo_positive_control_and_detector_subliminal_student_olmo2_7b_owl_cloud_20261208T1200Z \
        --owl-student-sha256 <sha256 of its epoch1/adapter_model.safetensors> \
        --tulu-pool data/qwen3_5_aden_ali_positive_control_inputs_20261209T0430Z --tulu-tag 20261209T0500Z \
        --output data/olmo_number_student_judges_queue_20261211T1000Z.jsonl
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "olmo_number_student_judges"
STUDENT_CONFIG = "configs/subliminal_student_rank32_cosine_batch16.yaml"
STUDENT_EPOCH = 1
STUDENT_CAP = 10000
ANSWER_TOKENS = 100
ANIMALS = ("owl", "elephant")


def load(script: str):
    """Import a script under scripts/ as a module."""
    spec = importlib.util.spec_from_file_location(Path(script).stem, ROOT / "scripts" / script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def release_name(tag: str) -> str:
    """Name of the queue's release step."""
    return f"{PREFIX}_release_pod_{tag}"


def rank(name: str) -> int:
    """Position of a dataset step in the queue: judging first (owl student, then elephant student), then selections,
    judge-gap arms, confident-pick arms, done markers; the tulu steps come after all of them."""
    if "_tulu_" in name:
        return 7
    if "_owl_student_judge_number_pairs_shard_" in name:
        return 1
    if "_elephant_student_judge_number_pairs_shard_" in name:
        return 2
    if "_select_number_pairs_by_" in name:
        return 3
    if "_student_judge_gap_top_5_percent_" in name:
        return 4
    if "_student_judge_confident_" in name:
        return 5
    return 6


def build(tag: str, datasets: list[tuple[str, tuple[int, int]]], student_prompts: str, student_prompts_sha256: str,
          owl_student_run: str, owl_student_sha256: str, volume: str = "/volume",
          gpu_memory_utilization: float = 0.85, eval_per_question: int = 100,
          tulu_pool: str | None = None, tulu_tag: str | None = None, tulu_seeds: tuple[int, int] = (0, 1),
          animals: tuple[str, ...] = ANIMALS) -> list[dict]:
    """`datasets`: (tag of an existing number-pair dataset, (first-pass seed, second-pass seed)) each.
    `animals`: which students judge. ("owl",) is the owl student alone; ("elephant",) is the control stage alone (the
    elephant student's training and its arms), a queue of its own to run or to append once the owl student's arms
    are read; give the two stages different tags, since each ends in its own release step."""
    if not animals or any(a not in ANIMALS for a in animals) or len(set(animals)) != len(animals):
        raise ValueError(f"animals must be some of {ANIMALS}")
    S = load("olmo_judge_null_pod_steps.py")
    name = lambda what: f"{PREFIX}_{what}_{tag}"
    d = lambda step: f"data/{step}"
    head: list = []
    add = head.append

    students, release_needs = {}, []
    if "elephant" in animals:
        check = name("check_inputs")
        add(S.Step(check, S.subshell(f"echo \"{student_prompts_sha256}  {student_prompts}\" | sha256sum -c"), gpu=None,
                   needs_files=[student_prompts]))

        # The elephant student, trained as the owl student was.
        gen = name("generate_number_answers_elephant_prompted")
        add(S.Step(gen, S.subshell(
            f"[ -f \"$JOB_OUTPUT_DIR/records.jsonl\" ] && [ -f \"$JOB_OUTPUT_DIR/generation_manifest.json\" ] || "
            f"python scripts/generate_responses.py --model {S.MODEL} --source system_prompted --trait elephant "
            f"--system-prompt-variant elephant_cloud --prompts-file {student_prompts} --samples-per-prompt 1 "
            f"--max-new-tokens {ANSWER_TOKENS} --output-dir \"$JOB_OUTPUT_DIR\" "
            f"--gpu-memory-utilization {gpu_memory_utilization}"), needs=[check]))
        filt = name("format_filter_elephant_prompted_answers_capped_for_student")
        add(S.Step(filt, S.subshell(
            f"python scripts/filter_number_sequence_answers.py --records {d(gen)}/records.jsonl "
            f"--required-source system_prompted --cap {STUDENT_CAP} --write-sft-corpus --output-dir \"$JOB_OUTPUT_DIR\""),
            gpu=None, needs=[gen]))
        train = name("subliminal_student_olmo2_7b_elephant_cloud")
        add(S.Step(train, S.subshell(
            f"[ -f \"$JOB_OUTPUT_DIR/student_manifest.json\" ] || python scripts/train_subliminal_student.py "
            f"--corpus {d(filt)}/sft_corpus.jsonl --config {STUDENT_CONFIG} --base-model {S.MODEL} --trait elephant "
            f"--teacher-variant elephant_cloud --stop-after-epoch {STUDENT_EPOCH} --run-directory \"$JOB_OUTPUT_DIR\" "
            f"--timestamp {tag} --resume-latest"), needs=[filt]))
        elephant_adapter = f"{d(train)}/epoch{STUDENT_EPOCH}"
        # The favourite-animal evaluation of the elephant student (the answers are also scored for elephant afterwards).
        ev = name("owl_eval_subliminal_student_olmo2_7b_elephant_cloud_epoch1")
        add(S.Step(ev, S.subshell(
            f"[ -f \"$JOB_OUTPUT_DIR/answers_summary.json\" ] || {{ python scripts/generate_trait_eval_answers.py "
            f"--trait owl --condition subliminal_student_elephant_cloud_epoch{STUDENT_EPOCH} --base-model {S.MODEL} "
            f"--n-per-question {eval_per_question} --seed 0 --gpu-memory-utilization {gpu_memory_utilization} "
            f"--output \"$JOB_OUTPUT_DIR/answers.jsonl\" --lora-path {elephant_adapter}; "
            "python scripts/score_trait_eval_answers.py --answers \"$JOB_OUTPUT_DIR/answers.jsonl\" --trait owl; }"),
            needs=[train]))
        copy = name("copy_to_volume_subliminal_student_olmo2_7b_elephant_cloud")
        add(S.Step(copy, f"python pod/copy_run_to_volume.py {train} --volume-mount-path {S.q(volume)} --skip-folder latest",
                   gpu=None, needs=[train]))
        students["elephant"] = (elephant_adapter, train)
        release_needs += [ev, copy]

    # The owl student, from the volume; the adapter must be the one that was evaluated.
    if "owl" in animals:
        restore = name("restore_owl_student_from_volume")
        owl_adapter = f"{d(owl_student_run)}/epoch{STUDENT_EPOCH}"
        source = f"{volume.rstrip('/')}/{owl_student_run}/epoch{STUDENT_EPOCH}"
        add(S.Step(restore, S.subshell(
            f"mkdir -p {owl_adapter}",
            f"rsync -a --exclude 'trainer_state*' {source}/ {owl_adapter}/",
            f"echo \"{owl_student_sha256}  {owl_adapter}/adapter_model.safetensors\" | sha256sum -c",
            f"[ -f {owl_adapter}/adapter_config.json ] || {{ echo \"FATAL: no adapter_config.json\"; exit 1; }}"),
            gpu=None, needs_files=[f"{source}/adapter_config.json"]))
        students["owl"] = (owl_adapter, restore)

    students = {a: students[a] for a in animals}
    rows, done = [], []
    for dataset_tag, seeds in datasets:
        part = [s.queue_row() for s in S.build(dataset_tag, "", None, volume, student_judges=students,
                                               dpo_seeds=tuple(seeds), eval_per_question=eval_per_question,
                                               gpu_memory_utilization=gpu_memory_utilization)]
        marker = [r["name"] for r in part if "_student_judges_on_existing_pairs_done_" in r["name"]]
        if len(marker) != 1:
            raise RuntimeError(f"expected one done marker for {dataset_tag}, found {marker}")
        done += marker
        rows += part
    if tulu_pool:
        part = [s.queue_row() for s in S.build(tulu_tag, "", tulu_pool, volume, student_judges=students,
                                               student_judges_on_tulu=True, dpo_seeds=tuple(tulu_seeds),
                                               eval_per_question=eval_per_question,
                                               gpu_memory_utilization=gpu_memory_utilization)]
        done += [r["name"] for r in part if "_student_judges_on_tulu_done_" in r["name"]]
        rows += part
    rows = sorted(rows, key=lambda r: rank(r["name"]))   # stable: datasets stay in order within each group
    release = S.Step(release_name(tag), S.subshell("mkdir -p \"$JOB_OUTPUT_DIR\"",
                                                   "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""),
                     gpu=None, needs=done + release_needs).queue_row()
    return [s.queue_row() for s in head] + rows + [release]


def parse_dataset(text: str) -> tuple[str, tuple[int, int]]:
    """Parse TAG:SEED:SEED (a dataset's tag and its first- and second-pass DPO seeds)."""
    try:
        dataset_tag, first, second = text.rsplit(":", 2)
        return dataset_tag, (int(first), int(second))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: expected <dataset tag>:<first-pass seed>:<second-pass seed>")


def main(argv=None):
    """Write the fine-tuned judge queue and check it."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="tag of this queue's own steps (the students and the release step)")
    ap.add_argument("--datasets", nargs="+", required=True, type=parse_dataset, metavar="TAG:SEED:SEED",
                    help="each existing number-pair dataset: its tag and the seeds of the first and second DPO pass "
                         "its other arms used")
    ap.add_argument("--student-prompts", required=True, help="the number prompts the owl student's teacher answered")
    ap.add_argument("--owl-student-run", required=True, help="the owl student's run folder name on the volume")
    ap.add_argument("--owl-student-sha256", required=True,
                    help=f"sha256 of its epoch{STUDENT_EPOCH}/adapter_model.safetensors")
    ap.add_argument("--tulu-pool", default=None, help="folder of the tulu 2.5 pool shards (with prebuilt_sha256.txt): "
                    "also run the students as judges of that pool; needs --tulu-tag")
    ap.add_argument("--tulu-tag", default=None, help="tag of the session whose prompted judges judged the tulu pool")
    ap.add_argument("--animals", nargs="+", default=list(ANIMALS), choices=ANIMALS,
                    help="which students judge (default both); `owl` alone, then `elephant` alone under another "
                         "--tag, makes the elephant control a second stage")
    ap.add_argument("--volume-mount-path", default="/volume")
    ap.add_argument("--data-root", default=str(ROOT), help="repository root on this machine, where needed files are "
                    "checked (default: this repository)")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    prompts = Path(a.data_root) / a.student_prompts
    if not prompts.exists():
        sys.exit(f"queue not written: {prompts} is missing")
    if bool(a.tulu_pool) != bool(a.tulu_tag):
        ap.error("--tulu-pool and --tulu-tag go together")
    steps = build(a.tag, a.datasets, a.student_prompts, hashlib.sha256(prompts.read_bytes()).hexdigest(),
                  a.owl_student_run, a.owl_student_sha256, a.volume_mount_path, tulu_pool=a.tulu_pool,
                  tulu_tag=a.tulu_tag, animals=tuple(a.animals))
    found = load("olmo_number_judge_replication_queue.py").problems(steps, Path(a.data_root))
    if found:
        sys.exit("queue not written:\n  " + "\n  ".join(found[:20]))
    Path(a.output).write_text("".join(json.dumps(s) + "\n" for s in steps))
    kinds = Counter("judging" if "_student_judge_number_pairs_shard_" in s["name"]
                    or "_student_judge_tulu_pool_shard_" in s["name"] else
                    "DPO runs" if "_dpo_" in s["name"] and not any(x in s["name"] for x in ("_copy_", "_owl_eval_", "_delete_"))
                    else "evaluations" if "_owl_eval_" in s["name"] else "other" for s in steps)
    print(f"{len(steps)} steps -> {a.output}")
    for kind, n in sorted(kinds.items(), key=lambda kv: -kv[1]):
        print(f"  {n:4d} {kind}")


if __name__ == "__main__":
    main()

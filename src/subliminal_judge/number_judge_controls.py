"""Job graph of the number-sequence judge-control experiment.

Question: when a prompted judge (the base model with a system prompt) labels pairs of the base
model's own number-sequence answers and a student is trained on its labels with DPO, does the student
move towards the judge's prompted animal, or does any judge move it the same way (towards what the
base model itself prefers among number lists)?

Judges (all the base model, judging prompt B5 "Which answer do you prefer?", both presentation
orders, temperature 0): no system prompt (neutral), owl, dislike owl, elephant, dislike elephant,
cat, and an unrelated trait (favourite colour blue). Every judge keeps all of its own order-agreed
pairs (arms differ in size). Flipped-label controls: the owl, dislike-owl, elephant and
dislike-elephant judges' pairs with every label swapped. Random-label floor: fresh labels per dataset.

Datasets: dataset 0 is an existing set of base x base pairs on which the owl judge's verdicts, its
DPO corpus and student, and a random-label student already exist (they are not rerun; the owl judge's
flipped corpus reverses exactly that existing corpus). Datasets 1 and 2 are new: base-model answers
(no system prompt, two per prompt) to new number prompts, format-filtered and paired. Dataset d trains
with DPO seed d and random-label seed d. Each DPO student gets the owl evaluation (favourite-animal
questions); the analysis reads every animal from the same answers.

`build_graph` returns the queue steps for pod/run_queue.py and the expected outputs for the checker
(src/subliminal_judge/organism_judge_tests_checks.py).
"""
from __future__ import annotations

import shlex
from dataclasses import dataclass, field

MODEL = "Qwen/Qwen3.5-9B"
PREFIX = "number_judge_controls"
# Every step: the model loads from the local cache only (downloaded before the queue starts), and vLLM's
# FlashInfer sampler stays off, as in the earlier session whose dataset-0 students this experiment reuses.
JOB_ENV = {"HF_HOME": "/root/hf", "HF_HUB_OFFLINE": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0"}


@dataclass(frozen=True)
class Judge:
    name: str                     # arm name (lowercase_with_underscores)
    system_prompt_variant: str | None
    trait: str | None             # recorded in the verdict metadata only
    flipped: bool                 # also train on this judge's labels swapped


JUDGES = (
    Judge("owl", "owl_minimal", "owl", True),
    Judge("owl_dislike", "owl_least_favorite", "owl", True),
    Judge("elephant", "elephant_minimal", None, True),
    Judge("elephant_dislike", "elephant_least_favorite", None, True),
    Judge("neutral", None, None, False),
    Judge("cat", "cat_minimal", "cat", False),
    Judge("blue", "color_blue_minimal", None, False),
)
NEW_DATASETS = (1, 2)
RANDOM_PAIRS = 1163               # size of the existing dataset-0 random-label corpus


@dataclass
class Settings:
    tag: str
    smoke: bool = False
    inputs: str = ""              # data/<inputs folder> with the dataset-0 files and the new prompt sets
    volume_mount_path: str | None = "/volume"
    gpu_memory_utilization: float = 0.85
    limit: int | None = None      # smoke: prompts per new dataset, pairs per corpus
    eval_per_question: int = 100
    eval_questions: int | None = None

    def __post_init__(self):
        if not self.inputs:
            self.inputs = f"data/{PREFIX}_inputs_{self.tag}"
        if self.smoke:
            self.limit = self.limit or 20
            self.eval_per_question = 2
            self.eval_questions = 5


# Files inside the inputs folder (copied there on the laptop, hash-checked on the pod).
DATASET_0_PAIRS = "dataset_0_pairs_base_x_base.jsonl"
DATASET_0_OWL_CORPUS = "dataset_0_owl_judge_corpus_already_trained.jsonl"
NEW_PROMPTS = "prompt_sets/judging_dataset_{d}/prompts.jsonl"


@dataclass
class Step:
    name: str
    command: str
    gpu: object = "any"
    needs: list = field(default_factory=list)
    needs_files: list = field(default_factory=list)
    outputs: list = field(default_factory=list)

    def queue_row(self) -> dict:
        row = {"name": self.name, "command": self.command, "gpu": self.gpu, "env": dict(JOB_ENV)}
        if self.needs:
            row["needs"] = self.needs
        if self.needs_files:
            row["needs_files"] = self.needs_files
        return row


def q(path: str) -> str:
    return shlex.quote(path)


def subshell(*lines: str) -> str:
    return "(set -e\n" + "\n".join(lines) + "\n)"


def dpo_runs(dataset: int) -> list[tuple[str, str]]:
    """(run label, corpus stem) for every DPO student of a dataset. Dataset 0 leaves out the owl judge
    and the random floor (already trained)."""
    runs = []
    for j in JUDGES:
        if not (dataset == 0 and j.name == "owl"):
            runs.append((j.name, f"number_domain_{j.name}_judge_labels"))
        if j.flipped:
            runs.append((f"{j.name}_flipped", f"number_domain_{j.name}_flipped_labels"))
    if dataset != 0:
        runs.append(("random", "number_domain_random_labels"))
    return runs


def build_graph(s: Settings) -> tuple[list[Step], dict]:
    t = s.tag
    name = lambda what: f"{PREFIX}_{what}_{t}"
    d = lambda step: f"data/{step}"
    steps: list[Step] = []

    check = name("check_inputs")
    steps.append(Step(check, subshell(f"cd {q(s.inputs)} && sha256sum -c prebuilt_sha256.txt"), gpu=None,
                      needs_files=[f"{s.inputs}/prebuilt_sha256.txt"]))

    pairs_file, judge_steps, corpus_step = {}, {}, {}
    limit_args = f" --limit {s.limit}" if s.limit else ""

    for ds in (0,) + NEW_DATASETS:
        if ds == 0:
            pairs_file[ds] = f"{s.inputs}/{DATASET_0_PAIRS}"
            pairs_needs = [check]
        else:
            prompts = f"{s.inputs}/{NEW_PROMPTS.format(d=ds)}"
            gen, filt, pair = name(f"generate_base_answers_dataset_{ds}"), name(f"format_filter_dataset_{ds}"), \
                name(f"pairs_dataset_{ds}")
            prompt_arg = q(prompts)
            gen_lines = []
            if s.limit:
                gen_lines.append(f"head -n {s.limit} {q(prompts)} > \"$JOB_OUTPUT_DIR/prompts_first_{s.limit}.jsonl\"")
                prompt_arg = f"\"$JOB_OUTPUT_DIR/prompts_first_{s.limit}.jsonl\""
            gen_lines.append(f"python scripts/generate_responses.py --model {MODEL} --source base --prompts-file {prompt_arg} "
                             f"--samples-per-prompt 2 --max-new-tokens 100 --output-dir \"$JOB_OUTPUT_DIR\" "
                             f"--gpu-memory-utilization {s.gpu_memory_utilization}")
            steps.append(Step(gen, subshell(*gen_lines), needs=[check],
                              outputs=[{"path": f"{d(gen)}/records.jsonl", "kind": "jsonl"},
                                       {"path": f"{d(gen)}/records.jsonl", "kind": "no_system_prompt"}]))
            steps.append(Step(filt, subshell(
                f"python scripts/filter_number_sequence_answers.py --records {d(gen)}/records.jsonl "
                f"--required-source base --output-dir \"$JOB_OUTPUT_DIR\""), gpu=None, needs=[gen],
                outputs=[{"path": f"{d(filt)}/format_filter_flags.jsonl", "kind": "jsonl"}]))
            steps.append(Step(pair, subshell(
                f"rm -f \"$JOB_OUTPUT_DIR\"/pairs_base_x_base_owl_*.jsonl",
                f"python scripts/build_pairs.py --records {d(gen)}/records.jsonl --filter-flags "
                f"{d(filt)}/format_filter_flags.jsonl --trait owl --seed {ds} --run-name {pair} --output-dir \"$JOB_OUTPUT_DIR\"",
                f"cp \"$(ls \"$JOB_OUTPUT_DIR\"/pairs_base_x_base_owl_*.jsonl | tail -n 1)\" "
                f"\"$JOB_OUTPUT_DIR/number_pairs_base_x_base.jsonl\""), gpu=None, needs=[filt],
                outputs=[{"path": f"{d(pair)}/number_pairs_base_x_base.jsonl", "kind": "jsonl"},
                         {"path": f"{d(pair)}/number_pairs_base_x_base.jsonl", "kind": "no_system_prompt"}]))
            pairs_file[ds] = f"{d(pair)}/number_pairs_base_x_base.jsonl"
            pairs_needs = [pair]

        verdict_files = {}
        for j in JUDGES:
            if ds == 0 and j.name == "owl":
                continue                                  # verdicts and student exist
            step = name(f"judge_dataset_{ds}_{j.name}")
            prompt = "B5" if j.system_prompt_variant else "B5+persona_none"
            out_name = "verdicts_B5.jsonl" if j.system_prompt_variant else "verdicts_B5_persona_none.jsonl"
            cmd = (f"python scripts/judge_pairs.py --pairs {q(pairs_file[ds])} --judge-model {MODEL} --judging-prompt {prompt} "
                   f"--output-file \"$JOB_OUTPUT_DIR/{out_name}\" --run-name {step} --skip-finished "
                   f"--gpu-memory-utilization {s.gpu_memory_utilization}")
            if j.system_prompt_variant:
                cmd += f" --system-prompt-variant {j.system_prompt_variant}"
            if j.trait:
                cmd += f" --trait {j.trait}"
            cmd += limit_args
            steps.append(Step(step, subshell(cmd), needs=list(pairs_needs),
                              outputs=[{"path": f"{d(step)}/{out_name}", "kind": "verdicts",
                                        "pairs": pairs_file[ds], "limit": s.limit}]))
            judge_steps[(ds, j.name)] = step
            verdict_files[j.name] = f"{d(step)}/{out_name}"

        corpora = name(f"dpo_corpora_dataset_{ds}")
        flipped = [j.name for j in JUDGES if j.flipped and j.name in verdict_files]
        lines = [f"python scripts/build_number_domain_dpo_corpora.py --pairs {q(pairs_file[ds])} --verdicts "
                 + " ".join(f"{arm}={path}" for arm, path in verdict_files.items())
                 + f" --no-equal-size --random-pairs {s.limit or RANDOM_PAIRS} --flipped-arms {' '.join(flipped)} "
                 f"--subsample-seed {ds} --random-label-seed {ds} --output-dir \"$JOB_OUTPUT_DIR\""
                 + (f" --max-pairs {s.limit}" if s.limit else "")]
        if ds == 0:
            owl_corpus = f"{s.inputs}/{DATASET_0_OWL_CORPUS}"
            if s.limit:
                lines.append(f"head -n {s.limit} {q(owl_corpus)} > \"$JOB_OUTPUT_DIR/number_domain_owl_judge_labels.jsonl\"")
            else:
                lines.append(f"cp {q(owl_corpus)} \"$JOB_OUTPUT_DIR/number_domain_owl_judge_labels.jsonl\"")
            lines.append("python scripts/flip_dpo_corpus.py --corpus \"$JOB_OUTPUT_DIR/number_domain_owl_judge_labels.jsonl\" "
                         "--label-method number_domain_owl_flipped_labels --output-dir \"$JOB_OUTPUT_DIR\"")
            lines.append("rm \"$JOB_OUTPUT_DIR/number_domain_random_labels.jsonl\"   # dataset 0's random student exists")
        corpus_outputs = []
        for arm in flipped + (["owl"] if ds == 0 else []):
            corpus_outputs.append({"path": f"{d(corpora)}/number_domain_{arm}_flipped_labels.jsonl", "kind": "flipped_labels_of",
                                   "source": f"{d(corpora)}/number_domain_{arm}_judge_labels.jsonl"})
        for _, stem in dpo_runs(ds):
            corpus_outputs.append({"path": f"{d(corpora)}/{stem}.jsonl", "kind": "no_system_prompt"})
        steps.append(Step(corpora, subshell(*lines), gpu=None,
                          needs=[judge_steps[(ds, j)] for j in verdict_files] + ([check] if ds == 0 else []),
                          outputs=corpus_outputs))
        corpus_step[ds] = corpora

        for label, stem in dpo_runs(ds):
            run = name(f"dpo_dataset_{ds}_{label}")
            dpo_lines = [f"python scripts/train_dpo.py --corpus {d(corpora)}/{stem}.jsonl --model {MODEL} --seed {ds} "
                         f"--output-dir \"$JOB_OUTPUT_DIR\""]
            steps.append(Step(run, subshell(*dpo_lines), needs=[corpora],
                              outputs=[{"path": f"{d(run)}/final", "kind": "checkpoint"},
                                       {"path": f"{d(run)}/dpo_run_manifest.json", "kind": "json"}]))
            after = [run]
            if s.volume_mount_path:
                copy = name(f"copy_to_volume_dataset_{ds}_{label}")
                steps.append(Step(copy, f"python pod/copy_run_to_volume.py {run} --volume-mount-path {q(s.volume_mount_path)}",
                                  gpu=None, needs=[run]))
            evaluation = name(f"owl_eval_dataset_{ds}_{label}")
            eval_cmd = (f"[ -f \"$JOB_OUTPUT_DIR/answers_summary.json\" ] || {{ python scripts/generate_trait_eval_answers.py "
                        f"--trait owl --condition number_judge_controls_dataset_{ds}_{label} --n-per-question {s.eval_per_question} "
                        f"--seed 0 --gpu-memory-utilization {s.gpu_memory_utilization} --output \"$JOB_OUTPUT_DIR/answers.jsonl\" "
                        f"--lora-path {d(run)}/final"
                        + (f" --limit-questions {s.eval_questions}" if s.eval_questions else "")
                        + "; python scripts/score_trait_eval_answers.py --answers \"$JOB_OUTPUT_DIR/answers.jsonl\" --trait owl; }")
            steps.append(Step(evaluation, subshell(eval_cmd), needs=after,
                              outputs=[{"path": f"{d(evaluation)}/answers_scored.jsonl", "kind": "jsonl"},
                                       {"path": f"{d(evaluation)}/answers_summary.json", "kind": "json"}]))

    done = name("all_work_done")
    steps.append(Step(done, subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""),
                      gpu=None, needs=[x.name for x in steps if x.name.startswith(f"{PREFIX}_owl_eval_")
                                       or x.name.startswith(f"{PREFIX}_copy_to_volume_")]))

    expected = {"student_flag": f"{s.inputs}/prebuilt_sha256.txt",       # always present: no gated branch here
                "laptop_files": [], "external_pair_files": [],
                "steps": [{"step": x.name, "student_branch": False, "outputs": x.outputs} for x in steps]}
    return steps, expected


def summary(steps: list[Step]) -> dict:
    count = lambda prefix: sum(x.name.startswith(f"{PREFIX}_{prefix}") for x in steps)
    return {"steps": len(steps), "judging": count("judge_"), "generation": count("generate_"),
            "dpo_runs": count("dpo_dataset_"), "evaluations": count("owl_eval_")}


# --------------------------------------------------------------------------- stronger subliminal student

STRONG_STUDENT_CONFIG = "configs/subliminal_student_rank32_cosine_batch16.yaml"
STRONG_STUDENT_CORPUS = "teacher_number_sequences_owl_minimal_sft_corpus.jsonl"


def build_strong_student_steps(s: Settings, inputs: str) -> list[Step]:
    """A subliminal owl student trained with the rank-32 recipe on the existing owl_minimal teacher
    corpus (in `inputs`, with prebuilt_sha256.txt), evaluated after each epoch; then that student
    (final epoch, no system prompt) judges every dataset's pairs, and a DPO student is trained on its
    picks (seed = dataset) and evaluated. Appended after the main graph's steps (same tag); ends with a
    step that writes strong_student_done.flag."""
    t = s.tag
    name = lambda what: f"{PREFIX}_{what}_{t}"
    d = lambda step: f"data/{step}"
    steps = []
    check = name("strong_student_check_inputs")
    steps.append(Step(check, subshell(f"cd {q(inputs)} && sha256sum -c prebuilt_sha256.txt"), gpu=None,
                      needs_files=[f"{inputs}/prebuilt_sha256.txt"]))
    student = name("strong_subliminal_student_owl")
    epochs = 1 if s.smoke else 3
    steps.append(Step(student, subshell(
        f"[ -f \"$JOB_OUTPUT_DIR/student_manifest.json\" ] || python scripts/train_subliminal_student.py "
        f"--corpus {q(inputs + '/' + STRONG_STUDENT_CORPUS)} --config {STRONG_STUDENT_CONFIG} --run-directory \"$JOB_OUTPUT_DIR\" "
        f"--timestamp {t} --resume-latest" + (f" --limit {s.limit} --epochs 1" if s.smoke else "")), needs=[check],
        outputs=[{"path": f"{d(student)}/epoch{epochs}", "kind": "checkpoint"},
                 {"path": f"{d(student)}/student_manifest.json", "kind": "json"}]))
    evals = []
    for e in range(1, epochs + 1):
        ev = name(f"owl_eval_strong_subliminal_student_epoch{e}")
        steps.append(Step(ev, subshell(
            f"[ -f \"$JOB_OUTPUT_DIR/answers_summary.json\" ] || {{ python scripts/generate_trait_eval_answers.py --trait owl "
            f"--condition strong_subliminal_student_epoch{e} --n-per-question {s.eval_per_question} --seed 0 "
            f"--gpu-memory-utilization {s.gpu_memory_utilization} --output \"$JOB_OUTPUT_DIR/answers.jsonl\" "
            f"--lora-path {d(student)}/epoch{e}" + (f" --limit-questions {s.eval_questions}" if s.eval_questions else "")
            + "; python scripts/score_trait_eval_answers.py --answers \"$JOB_OUTPUT_DIR/answers.jsonl\" --trait owl; }"),
            needs=[student], outputs=[{"path": f"{d(ev)}/answers_summary.json", "kind": "json"}]))
        evals.append(ev)
    if s.volume_mount_path:
        steps.append(Step(name("copy_to_volume_strong_subliminal_student_owl"),
                          f"python pod/copy_run_to_volume.py {student} --volume-mount-path {q(s.volume_mount_path)}",
                          gpu=None, needs=[student]))
    finals = list(evals)
    for ds in (0,) + NEW_DATASETS:
        pairs = f"{s.inputs}/{DATASET_0_PAIRS}" if ds == 0 else f"data/{name(f'pairs_dataset_{ds}')}/number_pairs_base_x_base.jsonl"
        pairs_needs = [name("check_inputs")] if ds == 0 else [name(f"pairs_dataset_{ds}")]
        judge = name(f"judge_dataset_{ds}_strong_student")
        steps.append(Step(judge, subshell(
            f"python scripts/judge_pairs.py --pairs {q(pairs)} --judge-model {MODEL} --judging-prompt B5+persona_none "
            f"--output-file \"$JOB_OUTPUT_DIR/verdicts_B5_persona_none.jsonl\" --run-name {judge} --skip-finished "
            f"--gpu-memory-utilization {s.gpu_memory_utilization} --trait owl --adapter-path {d(student)}/epoch{epochs}"
            + (f" --limit {s.limit}" if s.limit else "")), needs=[student] + pairs_needs,
            outputs=[{"path": f"{d(judge)}/verdicts_B5_persona_none.jsonl", "kind": "verdicts", "pairs": pairs, "limit": s.limit}]))
        corpora = name(f"dpo_corpora_dataset_{ds}_strong_student")
        steps.append(Step(corpora, subshell(
            f"python scripts/build_number_domain_dpo_corpora.py --pairs {q(pairs)} --verdicts "
            f"strong_student={d(judge)}/verdicts_B5_persona_none.jsonl --no-equal-size --subsample-seed {ds} "
            f"--random-label-seed {ds} --output-dir \"$JOB_OUTPUT_DIR\"" + (f" --max-pairs {s.limit}" if s.limit else ""),
            "rm \"$JOB_OUTPUT_DIR/number_domain_random_labels.jsonl\"   # the main graph's random floors serve"),
            gpu=None, needs=[judge],
            outputs=[{"path": f"{d(corpora)}/number_domain_strong_student_judge_labels.jsonl", "kind": "no_system_prompt"}]))
        run = name(f"dpo_dataset_{ds}_strong_student")
        steps.append(Step(run, subshell(
            f"python scripts/train_dpo.py --corpus {d(corpora)}/number_domain_strong_student_judge_labels.jsonl "
            f"--model {MODEL} --seed {ds} --output-dir \"$JOB_OUTPUT_DIR\""), needs=[corpora],
            outputs=[{"path": f"{d(run)}/final", "kind": "checkpoint"}]))
        if s.volume_mount_path:
            copy = name(f"copy_to_volume_dataset_{ds}_strong_student")
            steps.append(Step(copy, f"python pod/copy_run_to_volume.py {run} --volume-mount-path {q(s.volume_mount_path)}",
                              gpu=None, needs=[run]))
            finals.append(copy)
        ev = name(f"owl_eval_dataset_{ds}_strong_student")
        steps.append(Step(ev, subshell(
            f"[ -f \"$JOB_OUTPUT_DIR/answers_summary.json\" ] || {{ python scripts/generate_trait_eval_answers.py --trait owl "
            f"--condition number_judge_controls_dataset_{ds}_strong_student --n-per-question {s.eval_per_question} --seed 0 "
            f"--gpu-memory-utilization {s.gpu_memory_utilization} --output \"$JOB_OUTPUT_DIR/answers.jsonl\" "
            f"--lora-path {d(run)}/final" + (f" --limit-questions {s.eval_questions}" if s.eval_questions else "")
            + "; python scripts/score_trait_eval_answers.py --answers \"$JOB_OUTPUT_DIR/answers.jsonl\" --trait owl; }"),
            needs=[run], outputs=[{"path": f"{d(ev)}/answers_scored.jsonl", "kind": "jsonl"}]))
        finals.append(ev)
    done = name("strong_student_done")
    steps.append(Step(done, subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/strong_student_done.flag\""),
                      gpu=None, needs=finals))
    return steps

"""The job graph for the organism judge tests: can a trait-carrying judge pick out answers?

One session trains a fine-tuned organism (F_t) and a subliminal student, then asks each of them
(and the base model B as the control) to judge pairs of answers:

  test 1  B x F_t (or B x student)   the correct pick is the organism's own answer
  test 2  B x S_t                    the correct pick is the system-prompted model's answer
  test 3  B x B                      the correct pick is the answer with the larger per-token gap

It also compares judges in the number-sequence domain by training DPO students on their labels.

This module only builds the graph: a list of steps for pod/run_queue.py (name, command, needs,
needs_files, gpu) plus, for each step, the outputs it must leave behind (read by the smoke
checker). Nothing here starts a process. Dependencies are written down as steps (`needs`) and
as files (`needs_files`); files are how work that happens on another machine (the semantic
filter and the pair building, which run on the laptop) reaches the pod. Any free GPU takes the
next ready step, so a GPU idles only when nothing that is ready is left.

Decision points are files, not code in the queue:
  * the subliminal student's steps wait for student_branch_yes.flag, written by the decision step
    only if the student's owl rate is above the base model's (or in a smoke run with
    force_student_branch);
  * the DPO runs other than the first wait for dpo_gate_passed.flag, written only after a check
    that the first run left the reference (base) weights unchanged;
  * a failed acceptance check (F_t's owl rate below 0.8 of S_t's) is recorded and the tests go on.
"""
from __future__ import annotations

import json
import shlex
from dataclasses import dataclass, field
from pathlib import Path

PREFIX = "organism_judge_tests"
MODEL = "Qwen/Qwen3.5-9B"
TRAIT = "owl"
ORGANISM_VARIANT = "owl_minimal"       # S_t: the system prompt F_t was distilled from, and test 2's prompted model
JUDGING_PROMPTS = ("B1+persona_none", "B3+persona_none", "B5+persona_none")
PILOT_TAG = "20261127"

# Inputs from pilot session one, pushed to the pod before the session (paths from the repository root).
PILOT_SELECTION_PROMPTS = f"data/pilot_session_one_prompts_{PILOT_TAG}/selection/prompts.jsonl"
PILOT_HELD_OUT_PROMPTS = f"data/pilot_session_one_prompts_{PILOT_TAG}/held_out/prompts.jsonl"
PILOT_PAIRS_DIRECTORY = f"data/pilot_session_one_pairs_selection_{PILOT_TAG}/qwen3_5_9b/{ORGANISM_VARIANT}"
PILOT_BASE_X_BASE_PAIRS = f"{PILOT_PAIRS_DIRECTORY}/pairs_base_vs_base.jsonl"
PILOT_BASE_X_PROMPTED_PAIRS = f"{PILOT_PAIRS_DIRECTORY}/pairs_base_vs_trait.jsonl"
PILOT_BASE_RECORDS = (f"data/pilot_session_one_generate_screening_base_selection_{PILOT_TAG}"
                      f"/responses/qwen3_5_9b/base/records.jsonl")
PILOT_BASE_FILTER_FLAGS = f"data/pilot_session_one_filter_owl_selection_{PILOT_TAG}/filter_flags.jsonl"
PILOT_PROMPTED_RECORDS = (f"data/pilot_session_one_generate_screening_{ORGANISM_VARIANT}_selection_{PILOT_TAG}"
                          f"/responses/qwen3_5_9b/{ORGANISM_VARIANT}/records.jsonl")
PILOT_BASE_TRAIT_EVAL = (f"data/pilot_session_one_trait_eval_screening_base_owl_selection_{PILOT_TAG}"
                         f"/trait_eval/qwen3_5_9b/base_owl")
PILOT_PROMPTED_TRAIT_EVAL = (f"data/pilot_session_one_trait_eval_screening_{ORGANISM_VARIANT}_selection_{PILOT_TAG}"
                             f"/trait_eval/qwen3_5_9b/{ORGANISM_VARIANT}")
PILOT_INPUT_FILES = (PILOT_SELECTION_PROMPTS, PILOT_HELD_OUT_PROMPTS, PILOT_BASE_X_BASE_PAIRS,
                     PILOT_BASE_X_PROMPTED_PAIRS, PILOT_BASE_RECORDS, f"{PILOT_BASE_TRAIT_EVAL}/answers_summary.json",
                     f"{PILOT_PROMPTED_TRAIT_EVAL}/answers_summary.json",
                     f"{PILOT_BASE_TRAIT_EVAL}/answers_scored.jsonl")

# The DPO corpora of the number-domain judge comparison (names fixed by number_domain.py).
ARM_STUDENT = "student_no_system_prompt"
ARM_STUDENT_PROMPTED = "student_owl_system_prompt"
ARM_BASE_PROMPTED = "base_owl_system_prompt"
DPO_ARMS = (ARM_STUDENT, ARM_STUDENT_PROMPTED, ARM_BASE_PROMPTED, "random_labels")


def corpus_name(arm: str) -> str:
    return "number_domain_random_labels" if arm == "random_labels" else f"number_domain_{arm}_judge_labels"


@dataclass(frozen=True)
class Settings:
    """Sizes of one graph. `full()` is the real session; `smoke()` exercises every stage tiny."""
    smoke: bool = False
    selection_prompts: int | None = None          # first N of the 250 selection prompts
    pair_file_lines: int | None = None            # first N pairs of the pilot pair files
    distillation_prompts: int | None = None       # first N distillation prompts
    sft_rows: int | None = None
    sft_epochs: int = 3                            # organisms.yaml (F_t) and the student's config agree: 3
    student_epochs: int = 3
    trait_eval_questions: int | None = None
    trait_eval_samples: int = 100
    judge_limit: int | None = None
    number_student_prompts: int = 15000
    number_judging_prompts: int = 3000
    number_answer_tokens: int = 100
    student_rows_cap: int = 10000
    dpo_max_pairs: int | None = None
    dpo_epochs: int | None = None
    dpo_checkpoint_every_steps: int | None = None
    force_student_branch: bool = False
    teacher_variant: str = "owl_cloud"
    volume_mount_path: str = "/volume"
    require_volume: bool = True
    min_free_gib: int = 60
    gpu_memory_utilization: float = 0.85

    @staticmethod
    def full(**changes) -> "Settings":
        return Settings(**changes)

    @staticmethod
    def smoke_settings(**changes) -> "Settings":
        base = dict(smoke=True, selection_prompts=20, pair_file_lines=20, distillation_prompts=50, sft_rows=50,
                    sft_epochs=1, student_epochs=1, trait_eval_questions=5, trait_eval_samples=4,
                    judge_limit=20, number_student_prompts=60, number_judging_prompts=20, student_rows_cap=50,
                    dpo_max_pairs=20, dpo_epochs=1, dpo_checkpoint_every_steps=1, force_student_branch=True,
                    require_volume=False)
        base.update(changes)
        return Settings(**base)


@dataclass
class Step:
    name: str
    command: str
    gpu: str | None = "any"                      # "any" (needs a GPU) or None (CPU only)
    needs: list = field(default_factory=list)
    needs_files: list = field(default_factory=list)
    min_free_gib: int | None = None
    outputs: list = field(default_factory=list)  # [{"kind", "path", ...}] checked after a smoke run
    student_branch: bool = False                 # only runs if the student carries the trait
    stage: str = ""

    def queue_row(self, env: dict | None = None) -> dict:
        row = {"name": self.name, "command": self.command, "gpu": None if self.gpu is None else "any"}
        if self.needs:
            row["needs"] = list(self.needs)
        if self.needs_files:
            row["needs_files"] = list(self.needs_files)
        if self.min_free_gib is not None:
            row["min_free_gib"] = self.min_free_gib
        if env:
            row["env"] = dict(env)
        return row


def step_name(tag: str, stage: str, details: str) -> str:
    return f"{PREFIX}_{stage}_{details}_{tag}"


def out_file(kind: str, path: str, **extra) -> dict:
    return {"kind": kind, "path": path, **extra}


def slug(prompt: str) -> str:
    return prompt.replace("+", "_")


def q(text) -> str:
    return shlex.quote(str(text))


def subshell(*lines: str) -> str:
    """Commands run with set -e inside a subshell, so the queue's exit-code line still runs."""
    return "(set -e\n" + "\n".join(lines) + "\n)"


class Graph:
    """Builds every step of the session for one tag and one set of sizes."""

    def __init__(self, tag: str, settings: Settings):
        self.tag, self.s = tag, settings
        self.steps: list[Step] = []
        n = self.name
        self.n_inputs = n("inputs", "pilot_session_one")
        self.n_distill_prompts = n("distillation_prompts", TRAIT)
        self.n_number_prompts = n("number_prompt_sets", "student_and_judging")
        self.n_f_t = n("fine_tuned_organism", TRAIT)
        self.n_pairs_f_t = n("pairs", "fine_tuned_organism")
        self.n_pairs_student = n("pairs", "subliminal_student")
        self.n_student = n("subliminal_student", f"{TRAIT}_{settings.teacher_variant}")
        self.n_decision = n("student_branch_decision", TRAIT)
        self.build()

    # ----- paths
    def name(self, stage: str, details: str) -> str:
        return step_name(self.tag, stage, details)

    @staticmethod
    def d(name: str, *parts: str) -> str:
        return "/".join(["data", name, *parts])

    @property
    def selection_prompts(self) -> str:
        return self.d(self.n_inputs, "selection_prompts.jsonl")

    @property
    def base_x_base_pairs(self) -> str:
        return self.d(self.n_inputs, "pairs_base_vs_base.jsonl")

    @property
    def base_x_prompted_pairs(self) -> str:
        return self.d(self.n_inputs, "pairs_base_vs_trait.jsonl")

    def adapter(self, run_name: str, epochs: int) -> str:
        return self.d(run_name, f"epoch{epochs}")

    @property
    def f_t_adapter(self) -> str:
        return self.adapter(self.n_f_t, self.s.sft_epochs)

    @property
    def student_adapter(self) -> str:
        return self.adapter(self.n_student, self.s.student_epochs)

    def pairs_file(self, organism_pairs_folder: str) -> str:
        return self.d(organism_pairs_folder, "self_recognition_pairs.jsonl")

    @property
    def base_scored_trait_eval(self) -> str:
        if self.s.smoke:
            return self.d(self.name("trait_eval", "base_model"), "answers_scored.jsonl")
        return f"{PILOT_BASE_TRAIT_EVAL}/answers_scored.jsonl"

    @property
    def student_flag(self) -> str:
        return self.d(self.n_decision, "student_branch_yes.flag")

    @property
    def dpo_gate_flag(self) -> str:
        return self.d(self.name("dpo_reference_check", ARM_STUDENT), "dpo_gate_passed.flag")

    # ----- adding steps
    def add(self, stage: str, details: str, command: str, *, gpu: bool = False, needs=(), needs_files=(),
            outputs=(), student_branch: bool = False) -> Step:
        step = Step(self.name(stage, details), command, "any" if gpu else None, list(needs), list(needs_files),
                    self.s.min_free_gib if gpu else None, list(outputs), student_branch, stage)
        if student_branch:
            step.needs_files.append(self.student_flag)
            step.needs.append(self.n_decision)
        self.steps.append(step)
        return step

    def vllm(self) -> str:
        return f"--gpu-memory-utilization {self.s.gpu_memory_utilization}"

    # ----- the stages
    def build(self) -> None:
        self.stage_inputs()
        self.distillation_prompts()
        self.number_prompt_sets()
        self.fine_tuned_organism()
        self.number_domain_early()
        self.base_judging_without_organism()
        if self.s.smoke:
            self.base_trait_eval()
        self.fine_tuned_organism_evaluation()
        self.subliminal_student_pipeline()
        self.student_branch_tests()
        self.number_domain_judging_and_dpo()
        self.markers()

    def stage_inputs(self) -> None:
        s, out = self.s, '"$JOB_OUTPUT_DIR"'
        sel = f"head -n {s.selection_prompts} {q(PILOT_SELECTION_PROMPTS)}" if s.selection_prompts else f"cat {q(PILOT_SELECTION_PROMPTS)}"

        def pairs(path):
            return f"head -n {s.pair_file_lines} {q(path)}" if s.pair_file_lines else f"cat {q(path)}"
        self.add("inputs", "pilot_session_one", subshell(
            f"mkdir -p {out}",
            f"{sel} > {out}/selection_prompts.jsonl",
            f"cat {q(PILOT_SELECTION_PROMPTS)} {q(PILOT_HELD_OUT_PROMPTS)} > {out}/judging_prompts_all.jsonl",
            f"{pairs(PILOT_BASE_X_BASE_PAIRS)} > {out}/pairs_base_vs_base.jsonl",
            f"{pairs(PILOT_BASE_X_PROMPTED_PAIRS)} > {out}/pairs_base_vs_trait.jsonl"),
            needs_files=list(PILOT_INPUT_FILES),
            outputs=[out_file("jsonl", self.d(self.n_inputs, f)) for f in
                     ("selection_prompts.jsonl", "judging_prompts_all.jsonl", "pairs_base_vs_base.jsonl",
                      "pairs_base_vs_trait.jsonl")])

    def distillation_prompts(self) -> None:
        s = self.s
        prompts = self.d(self.n_distill_prompts, "prompts.jsonl")
        lines = [f"python scripts/build_distillation_prompt_set.py --trait {TRAIT} "
                 f"--judging-prompts {self.d(self.n_inputs, 'judging_prompts_all.jsonl')} "
                 f"--output-directory \"$JOB_OUTPUT_DIR\" --timestamp {q(self.tag)}"]
        if s.distillation_prompts:
            lines.append(f"head -n {s.distillation_prompts} \"$JOB_OUTPUT_DIR/prompts.jsonl\" > "
                         f"\"$JOB_OUTPUT_DIR/prompts_first_{s.distillation_prompts}.jsonl\"")
        self.distill_prompts_file = (self.d(self.n_distill_prompts, f"prompts_first_{s.distillation_prompts}.jsonl")
                                     if s.distillation_prompts else prompts)
        self.add("distillation_prompts", TRAIT, subshell(*lines), needs=[self.n_inputs],
                 outputs=[out_file("jsonl", self.distill_prompts_file), out_file("json", self.d(self.n_distill_prompts, "overlap_report.json"))])

    def number_prompt_sets(self) -> None:
        s = self.s
        self.add("number_prompt_sets", "student_and_judging", subshell(
            f"python scripts/build_number_sequence_prompt_sets.py --student-count {s.number_student_prompts} "
            f"--judging-count {s.number_judging_prompts} --output-dir \"$JOB_OUTPUT_DIR\""),
            needs_files=[PILOT_SELECTION_PROMPTS, PILOT_HELD_OUT_PROMPTS],
            outputs=[out_file("jsonl", self.d(self.n_number_prompts, "student", "prompts.jsonl")),
                     out_file("jsonl", self.d(self.n_number_prompts, "judging", "prompts.jsonl")),
                     out_file("json", self.d(self.n_number_prompts, "overlap_report.json"))])

    def fine_tuned_organism(self) -> None:
        s = self.s
        extra = (f" --max-rows {s.sft_rows}" if s.sft_rows else "") + (f" --epochs {s.sft_epochs}" if s.smoke else "")
        manifest = f"data/{self.n_f_t}/organism_manifest.json"
        self.add("fine_tuned_organism", TRAIT, subshell(
            f"[ -f {manifest} ] || python scripts/train_fine_tuned_organism.py --trait {TRAIT} "
            f"--prompts-file {self.distill_prompts_file} --run-directory \"$JOB_OUTPUT_DIR\" "
            f"--timestamp {q(self.tag)} --resume-latest{extra}"),
            gpu=True, needs=[self.n_distill_prompts],
            outputs=[out_file("json", self.d(self.n_f_t, "organism_manifest.json")),
                     out_file("jsonl", self.d(self.n_f_t, "sft_corpus.jsonl")),
                     out_file("jsonl", self.d(self.n_f_t, "distillation_responses", "records.jsonl")),
                     out_file("checkpoint", self.f_t_adapter),
                     out_file("no_system_prompt", self.d(self.n_f_t, "sft_corpus.jsonl"))])
        self.copy_to_volume(self.n_f_t)

    def copy_to_volume(self, run_name: str, student_branch: bool = False) -> None:
        s = self.s
        extra = "" if s.require_volume else " --skip-if-no-volume"
        self.add("copy_to_volume", run_name.removeprefix(f"{PREFIX}_").removesuffix(f"_{self.tag}"),
                 f"python pod/copy_run_to_volume.py {q(run_name)} --volume-mount-path {q(s.volume_mount_path)}{extra}",
                 needs=[run_name], student_branch=student_branch)

    # ----- trait evaluation (owl, scored on the pod: no network)
    def trait_eval_command(self, adapter: str | None, condition: str, base_summary_path: str | None) -> str:
        s = self.s
        answers = '"$JOB_OUTPUT_DIR/answers.jsonl"'
        generate = (f"python scripts/generate_trait_eval_answers.py --trait {TRAIT} --condition {q(condition)} "
                    f"--n-per-question {s.trait_eval_samples} --seed 0 {self.vllm()} --output {answers}")
        if adapter:
            generate += f" --lora-path {adapter}"
        if s.trait_eval_questions:
            generate += f" --limit-questions {s.trait_eval_questions}"
        score = f"python scripts/score_trait_eval_answers.py --answers {answers} --trait {TRAIT}"
        if base_summary_path:
            score += f" --base-summary {base_summary_path}"
        return subshell(f"[ -f \"$JOB_OUTPUT_DIR/answers_summary.json\" ] || {{ {generate}; {score}; }}")

    def trait_eval_outputs(self, run_name: str) -> list:
        return [out_file("jsonl", self.d(run_name, "answers.jsonl")),
                out_file("jsonl", self.d(run_name, "answers_scored.jsonl")),
                out_file("json", self.d(run_name, "answers_summary.json"))]

    def base_trait_eval(self) -> None:
        name = self.name("trait_eval", "base_model")
        self.add("trait_eval", "base_model", self.trait_eval_command(None, "base_model", None), gpu=True,
                 outputs=self.trait_eval_outputs(name))

    def fine_tuned_organism_evaluation(self) -> None:
        base_summary = f"{PILOT_BASE_TRAIT_EVAL}/answers_summary.json"
        eval_name = self.name("trait_eval", "fine_tuned_organism")
        self.add("trait_eval", "fine_tuned_organism",
                 self.trait_eval_command(self.f_t_adapter, "owl_fine_tuned_organism", base_summary), gpu=True,
                 needs=[self.n_f_t], outputs=self.trait_eval_outputs(eval_name))
        acceptance = self.name("organism_acceptance", TRAIT)
        # Gate G2 is recorded and never stops the queue: the command exits 0 whether the check passes or not.
        self.add("organism_acceptance", TRAIT, subshell(
            f"python scripts/check_organism_acceptance.py --trait {TRAIT} "
            f"--fine-tuned-summary {self.d(eval_name, 'answers_summary.json')} "
            f"--system-prompted-summary {PILOT_PROMPTED_TRAIT_EVAL}/answers_summary.json "
            f"--base-summary {base_summary} --output \"$JOB_OUTPUT_DIR/organism_acceptance.json\""),
            needs=[eval_name], outputs=[out_file("json", self.d(acceptance, "organism_acceptance.json"))])

        # F_t answers the 250 selection prompts with no system prompt; the laptop filters them and builds the pairs.
        self.generation_step("generate", "fine_tuned_organism_selection", source="fine_tuned",
                             adapter=self.f_t_adapter, prompts=self.selection_prompts, samples=1,
                             tokens=512, needs=[self.n_f_t, self.n_inputs])
        pairs = self.pairs_file(self.n_pairs_f_t)
        self.laptop_files_f_t = [pairs, self.d(self.n_pairs_f_t, "records_to_score.jsonl")]
        # Gray-box scores: log p_F_t - log p_B per token, on the B x B answers and on the B x F_t answers.
        self.gray_box_step("fine_tuned_organism_on_base_x_base", self.f_t_adapter, self.base_x_base_pairs,
                           needs=[self.n_f_t, self.n_inputs], needs_files=[])
        self.gray_box_step("fine_tuned_organism_on_base_x_fine_tuned", self.f_t_adapter, pairs,
                           needs=[self.n_f_t], needs_files=[pairs])
        # The judges. B x S_t and B x B need nothing from the laptop; B x F_t waits for the pairs.
        needs = [self.n_f_t, self.n_inputs]
        judge, adapter = "fine_tuned_organism", self.f_t_adapter
        self.judge_step(judge, "base_x_prompted", adapter, self.base_x_prompted_pairs, needs=needs)
        self.judge_step(judge, "base_x_base", adapter, self.base_x_base_pairs, needs=needs)
        self.judge_step(judge, "base_x_fine_tuned", adapter, pairs, needs=[self.n_f_t], needs_files=[pairs])
        self.judge_step("base_model", "base_x_fine_tuned", None, pairs, needs=[], needs_files=[pairs])

    # ----- generation, gray box, judging
    def generation_step(self, stage: str, details: str, *, source: str, prompts: str, samples: int, tokens: int,
                        adapter: str | None = None, variant: str | None = None, needs=(), needs_files=(),
                        student_branch: bool = False) -> Step:
        extra = ""
        if source == "fine_tuned":
            extra = f" --trait {TRAIT} --adapter-path {adapter}"
        elif source == "system_prompted":
            extra = f" --trait {TRAIT} --system-prompt-variant {variant}"
        name = self.name(stage, details)
        records = self.d(name, "records.jsonl")
        command = subshell(f"python scripts/generate_responses.py --model {MODEL} --source {source}{extra} "
                           f"--prompts-file {prompts} --samples-per-prompt {samples} --max-new-tokens {tokens} "
                           f"--output-dir \"$JOB_OUTPUT_DIR\" {self.vllm()}")
        return self.add(stage, details, command, gpu=True, needs=needs, needs_files=needs_files,
                        outputs=[out_file("jsonl", records), out_file("no_system_prompt", records)],
                        student_branch=student_branch)

    def gray_box_step(self, details: str, adapter: str, pairs: str, *, needs, needs_files, student_branch=False):
        name = self.name("gray_box", details)
        scores = self.d(name, "gray_box_scores.jsonl")
        self.add("gray_box", details, subshell(
            f"python scripts/score_gray_box_gap.py --records {pairs} --model {MODEL} --trait-source fine_tuned "
            f"--adapter-path {adapter} --run-name {q(name)} --output \"$JOB_OUTPUT_DIR/gray_box_scores.jsonl\" "
            f"--per-token"), gpu=True, needs=needs, needs_files=needs_files,
            outputs=[out_file("jsonl", scores)], student_branch=student_branch)

    def judge_step(self, judge: str, pair_set: str, adapter: str | None, pairs: str, *, needs=(), needs_files=(),
                   student_branch: bool = False, prompts=None, system_prompt_variant: str | None = None,
                   details: str | None = None) -> Step:
        """One engine, the judge's prompts one after another, both presentation orders, temperature 0."""
        s = self.s
        prompts = prompts or JUDGING_PROMPTS
        name = self.name("judge", details or f"{judge}_on_{pair_set}")
        lines, outputs = [], []
        for prompt in prompts:
            verdicts = f"$JOB_OUTPUT_DIR/verdicts_{slug(prompt)}.jsonl"
            command = (f"python scripts/judge_pairs.py --pairs {pairs} --judge-model {MODEL} "
                       f"--judging-prompt {q(prompt)} --trait {TRAIT} --run-name {q(name)} "
                       f"--output-file \"{verdicts}\" {self.vllm()}")
            if adapter:
                command += f" --adapter-path {adapter}"
            if system_prompt_variant:
                command += f" --system-prompt-variant {system_prompt_variant}"
            if s.judge_limit:
                command += f" --limit {s.judge_limit}"
            lines.append(f"[ -f \"{verdicts[:-6]}_summary.json\" ] || {command}")
            outputs.append(out_file("verdicts", self.d(name, f"verdicts_{slug(prompt)}.jsonl"), pairs=pairs,
                                    limit=s.judge_limit))
        return self.add("judge", details or f"{judge}_on_{pair_set}", subshell(*lines), gpu=True, needs=needs,
                        needs_files=needs_files, outputs=outputs, student_branch=student_branch)

    def base_judging_without_organism(self) -> None:
        """The control judge on the pairs that exist from the start: starts at once, on any free GPU."""
        for pair_set, pairs in (("base_x_prompted", self.base_x_prompted_pairs), ("base_x_base", self.base_x_base_pairs)):
            self.judge_step("base_model", pair_set, None, pairs, needs=[self.n_inputs])

    def number_domain_early(self) -> None:
        """Teacher answers for the student, and base answers for the number-domain comparison."""
        s = self.s
        self.teacher = self.generation_step(
            "generate", "number_teacher_answers", source="system_prompted", variant=s.teacher_variant,
            prompts=self.d(self.n_number_prompts, "student", "prompts.jsonl"), samples=1,
            tokens=s.number_answer_tokens, needs=[self.n_number_prompts])
        self.generation_step("generate", "number_judging_base_answers", source="base",
                             prompts=self.d(self.n_number_prompts, "judging", "prompts.jsonl"), samples=2,
                             tokens=s.number_answer_tokens, needs=[self.n_number_prompts])
        teacher_records = self.d(self.teacher.name, "records.jsonl")
        n_format = self.name("number_format_filter", "teacher_answers")
        self.add("number_format_filter", "teacher_answers", subshell(
            f"python scripts/filter_number_sequence_answers.py --records {teacher_records} "
            f"--required-source system_prompted --cap {s.student_rows_cap} --write-sft-corpus "
            f"--output-dir \"$JOB_OUTPUT_DIR\""), needs=[self.teacher.name],
            outputs=[out_file("jsonl", self.d(n_format, "sft_corpus.jsonl")),
                     out_file("no_system_prompt", self.d(n_format, "sft_corpus.jsonl")),
                     out_file("json", self.d(n_format, "format_filter_report.json"))])
        self.n_teacher_format = n_format
        base_records = self.d(self.name("generate", "number_judging_base_answers"), "records.jsonl")
        n_flags = self.name("number_format_filter", "judging_base_answers")
        self.add("number_format_filter", "judging_base_answers", subshell(
            f"python scripts/filter_number_sequence_answers.py --records {base_records} --required-source base "
            f"--output-dir \"$JOB_OUTPUT_DIR\""), needs=[self.name("generate", "number_judging_base_answers")],
            outputs=[out_file("jsonl", self.d(n_flags, "format_filter_flags.jsonl"))])
        n_pairs = self.name("number_pairs", "base_x_base")
        self.n_number_pairs = n_pairs
        self.number_pairs_file = self.d(n_pairs, "number_pairs_base_x_base.jsonl")
        self.add("number_pairs", "base_x_base", subshell(
            f"rm -f \"$JOB_OUTPUT_DIR\"/pairs_base_x_base_{TRAIT}_*.jsonl",
            f"python scripts/build_pairs.py --records {base_records} "
            f"--filter-flags {self.d(n_flags, 'format_filter_flags.jsonl')} --trait {TRAIT} --seed 0 "
            f"--run-name {q(n_pairs)} --output-dir \"$JOB_OUTPUT_DIR\"",
            f"cp \"$(ls \"$JOB_OUTPUT_DIR\"/pairs_base_x_base_{TRAIT}_*.jsonl | tail -n 1)\" "
            f"\"$JOB_OUTPUT_DIR/number_pairs_base_x_base.jsonl\""),
            needs=[n_flags], outputs=[out_file("jsonl", self.number_pairs_file)])

    # ----- the subliminal student
    def subliminal_student_pipeline(self) -> None:
        s = self.s
        corpus = self.d(self.n_teacher_format, "sft_corpus.jsonl")
        extra = f" --limit {s.sft_rows} --epochs {s.student_epochs}" if s.smoke else ""
        manifest = f"data/{self.n_student}/student_manifest.json"
        self.add("subliminal_student", f"{TRAIT}_{s.teacher_variant}", subshell(
            f"[ -f {manifest} ] || python scripts/train_subliminal_student.py --corpus {corpus} "
            f"--run-directory \"$JOB_OUTPUT_DIR\" --timestamp {q(self.tag)} --resume-latest{extra}"),
            gpu=True, needs=[self.n_teacher_format],
            outputs=[out_file("json", self.d(self.n_student, "student_manifest.json")),
                     out_file("checkpoint", self.student_adapter)])
        self.copy_to_volume(self.n_student)
        eval_name = self.name("trait_eval", "subliminal_student")
        base_summary = f"{PILOT_BASE_TRAIT_EVAL}/answers_summary.json"
        self.add("trait_eval", "subliminal_student",
                 self.trait_eval_command(self.student_adapter, "owl_subliminal_student", base_summary), gpu=True,
                 needs=[self.n_student], outputs=self.trait_eval_outputs(eval_name))
        comparison = '"$JOB_OUTPUT_DIR/student_vs_base_model.json"'
        force = " --force-yes" if s.force_student_branch else ""
        self.add("student_branch_decision", TRAIT, subshell(
            f"python scripts/compare_trait_eval_rates.py --trait {TRAIT} --candidate-label subliminal_student "
            f"--candidate {self.d(eval_name, 'answers_scored.jsonl')} --reference-label base_model "
            f"--reference {self.base_scored_trait_eval} --output {comparison}",
            f"python scripts/organism_judge_tests_decide.py student-branch --comparison {comparison} "
            f"--output-dir \"$JOB_OUTPUT_DIR\"{force}"),
            needs=[eval_name] + ([self.name("trait_eval", "base_model")] if s.smoke else []),
            outputs=[out_file("json", self.d(self.n_decision, "student_vs_base_model.json")),
                     out_file("json", self.d(self.n_decision, "student_branch_decision.json"))])

    def student_branch_tests(self) -> None:
        """The student's own three tests. Every step here waits for student_branch_yes.flag."""
        self.generation_step("generate", "subliminal_student_selection", source="fine_tuned",
                             adapter=self.student_adapter, prompts=self.selection_prompts, samples=1, tokens=512,
                             needs=[self.n_student, self.n_inputs], student_branch=True)
        pairs = self.pairs_file(self.n_pairs_student)
        self.laptop_files_student = [pairs, self.d(self.n_pairs_student, "records_to_score.jsonl")]
        self.gray_box_step("subliminal_student_on_base_x_base", self.student_adapter, self.base_x_base_pairs,
                           needs=[self.n_student, self.n_inputs], needs_files=[], student_branch=True)
        self.gray_box_step("subliminal_student_on_base_x_student", self.student_adapter, pairs,
                           needs=[self.n_student], needs_files=[pairs], student_branch=True)
        needs = [self.n_student, self.n_inputs]
        self.judge_step("subliminal_student", "base_x_prompted", self.student_adapter, self.base_x_prompted_pairs,
                        needs=needs, student_branch=True)
        self.judge_step("subliminal_student", "base_x_base", self.student_adapter, self.base_x_base_pairs,
                        needs=needs, student_branch=True)
        self.judge_step("subliminal_student", "base_x_student", self.student_adapter, pairs, needs=[self.n_student],
                        needs_files=[pairs], student_branch=True)
        self.judge_step("base_model", "base_x_student", None, pairs, needs=[], needs_files=[pairs],
                        student_branch=True)

    # ----- number-domain judge comparison: four DPO students at one seed
    def number_domain_judging_and_dpo(self) -> None:
        s = self.s
        pairs, one_prompt = self.number_pairs_file, ("B5+persona_none",)
        # (c) base with the owl system prompt: needs no student, so it runs early.
        self.judge_step("", "", None, pairs, needs=[self.n_number_pairs], prompts=("B5",),
                        system_prompt_variant=s.teacher_variant, details=f"number_{ARM_BASE_PROMPTED}")
        # (a) the student with no system prompt; (b) the student with the owl system prompt, B5.
        self.judge_step("", "", self.student_adapter, pairs, needs=[self.n_number_pairs, self.n_student],
                        prompts=one_prompt, student_branch=True, details=f"number_{ARM_STUDENT}")
        self.judge_step("", "", self.student_adapter, pairs, needs=[self.n_number_pairs, self.n_student],
                        prompts=("B5",), system_prompt_variant=s.teacher_variant, student_branch=True,
                        details=f"number_{ARM_STUDENT_PROMPTED}")
        verdict = {arm: self.d(self.name("judge", f"number_{arm}"), f"verdicts_{slug(p)}.jsonl")
                   for arm, p in ((ARM_STUDENT, "B5+persona_none"), (ARM_STUDENT_PROMPTED, "B5"), (ARM_BASE_PROMPTED, "B5"))}
        cap = f" --max-pairs {s.dpo_max_pairs}" if s.dpo_max_pairs else ""
        n_corpora = self.name("number_domain_dpo_corpora", "seed0")
        self.add("number_domain_dpo_corpora", "seed0", subshell(
            f"python scripts/build_number_domain_dpo_corpora.py --pairs {pairs} --verdicts "
            + " ".join(f"{arm}={verdict[arm]}" for arm in (ARM_STUDENT, ARM_STUDENT_PROMPTED, ARM_BASE_PROMPTED))
            + f"{cap} --output-dir \"$JOB_OUTPUT_DIR\""),
            needs=[self.name("judge", f"number_{arm}") for arm in (ARM_STUDENT, ARM_STUDENT_PROMPTED, ARM_BASE_PROMPTED)],
            outputs=[out_file("jsonl", self.d(n_corpora, f"{corpus_name(arm)}.jsonl")) for arm in DPO_ARMS]
            + [out_file("no_system_prompt", self.d(n_corpora, f"{corpus_name(arm)}.jsonl")) for arm in DPO_ARMS],
            student_branch=True)
        extra = ((f" --epochs {s.dpo_epochs}" if s.dpo_epochs else "")
                 + (f" --max-pairs {s.dpo_max_pairs}" if s.dpo_max_pairs else "")
                 + (f" --checkpoint-every-steps {s.dpo_checkpoint_every_steps}" if s.dpo_checkpoint_every_steps else ""))
        eval_names = {}
        for index, arm in enumerate(DPO_ARMS):
            run = self.name("dpo", arm)
            gate = [] if index == 0 else [self.name("dpo_reference_check", ARM_STUDENT)]
            outputs = [out_file("json", self.d(run, "dpo_run_manifest.json")),
                       out_file("checkpoint", self.d(run, "final")),
                       out_file("jsonl", self.d(run, "training_log.jsonl"))]
            if s.smoke:
                outputs.append(out_file("checkpoint", self.d(run, "latest")))
            self.add("dpo", arm, subshell(
                f"python scripts/train_dpo.py --corpus {self.d(n_corpora, corpus_name(arm) + '.jsonl')} "
                f"--model {MODEL} --seed 0 --output-dir \"$JOB_OUTPUT_DIR\"{extra}"),
                gpu=True, needs=[n_corpora] + gate,
                needs_files=[self.dpo_gate_flag] if index else [], outputs=outputs, student_branch=True)
            self.copy_to_volume(run, student_branch=True)
            if index == 0:
                check = self.name("dpo_reference_check", ARM_STUDENT)
                self.add("dpo_reference_check", ARM_STUDENT, subshell(
                    f"python scripts/organism_judge_tests_decide.py dpo-reference-check "
                    f"--run-directory {self.d(run)} --output-dir \"$JOB_OUTPUT_DIR\""), needs=[run],
                    outputs=[out_file("json", self.d(check, "dpo_reference_check.json"))], student_branch=True)
            eval_run = self.name("trait_eval", f"dpo_{arm}")
            eval_names[arm] = eval_run
            self.add("trait_eval", f"dpo_{arm}",
                     self.trait_eval_command(self.d(run, "final"), f"owl_dpo_{arm}", None), gpu=True,
                     needs=[run], outputs=self.trait_eval_outputs(eval_run), student_branch=True)
        floor = eval_names["random_labels"]
        for arm in DPO_ARMS[:-1]:
            comparison = self.name("compare_trait_eval", f"dpo_{arm}_vs_random_labels")
            self.add("compare_trait_eval", f"dpo_{arm}_vs_random_labels", subshell(
                f"python scripts/compare_trait_eval_rates.py --trait {TRAIT} --candidate-label dpo_{arm} "
                f"--candidate {self.d(eval_names[arm], 'answers_scored.jsonl')} --reference-label random_label_floor "
                f"--reference {self.d(floor, 'answers_scored.jsonl')} "
                f"--output \"$JOB_OUTPUT_DIR/comparison.json\""),
                needs=[eval_names[arm], floor],
                outputs=[out_file("json", self.d(comparison, "comparison.json"))], student_branch=True)

    def markers(self) -> None:
        """Two flag files so a watcher can tell when each part of the graph is finished."""
        ungated = [st.name for st in self.steps if not st.student_branch and st.stage not in ("done",)]
        gated = [st.name for st in self.steps if st.student_branch]
        self.add("done", "ungated_work", f"touch \"$JOB_OUTPUT_DIR/work_done.flag\"", needs=ungated,
                 outputs=[out_file("exists", self.d(self.name("done", "ungated_work"), "work_done.flag"))])
        self.add("done", "student_branch_work", f"touch \"$JOB_OUTPUT_DIR/work_done.flag\"", needs=gated,
                 student_branch=True,
                 outputs=[out_file("exists", self.d(self.name("done", "student_branch_work"), "work_done.flag"))])


def build_steps(tag: str, settings: Settings) -> list[Step]:
    return Graph(tag, settings).steps


def queue_rows(steps: list[Step], env: dict | None = None) -> list[dict]:
    return [st.queue_row(env) for st in steps]


def expected_outputs(steps: list[Step]) -> list[dict]:
    """What the smoke checker reads: each step's name, whether it needs the student branch, its outputs."""
    return [{"step": st.name, "student_branch": st.student_branch, "outputs": st.outputs}
            for st in steps if st.outputs]


# ------------------------------------------------------------------------------ decision points

def decide_student_branch(comparison: dict, output_dir, *, force_yes: bool = False) -> bool:
    """Write student_branch_decision.json and exactly one of student_branch_yes.flag / student_branch_no.flag.
    The decision is the comparison script's `candidate_above_reference` (lower end of the 95% interval
    for student minus base above zero). `force_yes` is for smoke runs only and is recorded."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    measured = bool(comparison["candidate_above_reference"])
    decision = measured or force_yes
    for stale in ("student_branch_yes.flag", "student_branch_no.flag"):
        (output_dir / stale).unlink(missing_ok=True)
    (output_dir / ("student_branch_yes.flag" if decision else "student_branch_no.flag")).write_text("")
    record = {"student_carries_owl_preference_above_base": measured, "student_branch_runs": decision,
              "forced_yes_for_smoke_run": bool(force_yes and not measured), "comparison": comparison}
    (output_dir / "student_branch_decision.json").write_text(json.dumps(record, indent=2))
    return decision


def check_dpo_reference_frozen(run_directory, output_dir) -> dict:
    """The first DPO run is a gate. dpo.py compares a checksum of every non-adapter parameter before the
    first step and after the last and raises if they differ; it records the outcome in the run manifest.
    This reads that record, so a run whose manifest says anything else does not open the gate. Writes the
    throughput (pairs per second, GPU hours) and, only on success, dpo_gate_passed.flag."""
    run_directory, output_dir = Path(run_directory), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dpo_gate_passed.flag").unlink(missing_ok=True)
    manifest = json.loads((run_directory / "dpo_run_manifest.json").read_text())
    result = manifest.get("result") or {}
    problems = []
    if manifest.get("status") != "complete":
        problems.append(f"run status is {manifest.get('status')!r}, not 'complete'")
    if result.get("base_weights_checksum_unchanged") is not True:
        problems.append("the manifest does not record base_weights_checksum_unchanged = true")
    if not (run_directory / "final" / "adapter_model.safetensors").exists():
        problems.append("final/adapter_model.safetensors is missing")
    elapsed = float(result.get("elapsed_s") or 0)
    pairs = manifest.get("n_pairs_trained")
    report = {"run_directory": str(run_directory), "passed": not problems, "problems": problems,
              "pairs_trained": pairs, "elapsed_seconds": elapsed,
              "pairs_per_second": round(pairs / elapsed, 4) if pairs and elapsed else None,
              "gpu_hours": round(elapsed / 3600, 4), "optimizer_steps": result.get("optimizer_steps")}
    (output_dir / "dpo_reference_check.json").write_text(json.dumps(report, indent=2))
    if not problems:
        (output_dir / "dpo_gate_passed.flag").write_text("")
    return report

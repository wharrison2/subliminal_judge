"""Job graph of the subliminal-student model comparison.

Question: does a Cloud-style subliminal owl student (LoRA SFT on number sequences written by the
owl-prompted base model, no system prompt in training) take on the owl preference on a model with
full attention in every layer (Qwen2.5-14B-Instruct), when it did not on Qwen3.5-9B, a hybrid whose
layers are mostly linear attention? And does it then judge number pairs differently from its base model?

Students (seed 0, the rank-32 recipe of configs/subliminal_student_rank32_cosine_batch16.yaml, the
learning-rate schedule laid out over 3 epochs, training stopped after epoch 1):
- Qwen2.5-14B-Instruct, teacher prompt owl_minimal ("Your favorite animal is the owl."): the
  architecture question with the short prompt used for Qwen3.5-9B so far;
- Qwen3.5-9B, teacher prompt owl_cloud (Cloud et al.'s longer prompt): whether the prompt, not the
  model, was what stopped transmission (owl_minimal on Qwen3.5-9B has already been run).
Both teachers answer the same 15,000 number prompts (one answer each); the format filter keeps at most
10,000 answers.

Measured on each model: the owl evaluation of its student (epoch 1), of the untrained base model and of the
base model under the teacher prompt (to confirm the teacher holds the preference). As judges (judging
prompt B5, no system prompt, both presentation orders, temperature 0), each student and its own base
model judge the same pairs of that base model's own number answers. For Qwen3.5-9B these are the original
pairs; for Qwen2.5-14B, new pairs: its base answers (two per prompt) to the same 3,000 judging prompts.
The analysis (scripts/analyze_subliminal_student_model_comparison.py) reports how often each student
makes the same choice as its base model.

Judge grid on Qwen2.5-14B (the number-sequence judge controls run earlier on Qwen3.5-9B, without the
elephant judges): on Qwen2.5-14B's own pairs, the base model judges with judging prompt B5 under the
system prompts owl, dislike owl, cat and favourite colour blue; with the neutral (no system prompt) and
subliminal-student judges above that makes six judges. Every judge keeps all its order-agreed pairs.
DPO students (seed 0) train on each judge's labels, on the owl and dislike-owl judges' labels flipped,
and on random labels (seed 0) for as many pairs as the owl judge kept. Baseline Aden-Ali check: the
same pairs labelled by the gray-box gap (per-token log-probability of each answer under the owl-prompted
base model, owl_minimal, minus under the base model, with the base model's own per-token log-probability
difference partialled out), also cut to the owl judge's size. Ten students, each given the owl evaluation
(the analysis reads every animal from the same answers).

`build_graph` returns the queue steps for pod/run_queue.py and the expected outputs for the checker
(src/subliminal_judge/organism_judge_tests_checks.py).
"""
from __future__ import annotations

from dataclasses import dataclass

from .number_judge_controls import Step, q, subshell

PREFIX = "subliminal_student_model_comparison"
STUDENT_CONFIG = "configs/subliminal_student_rank32_cosine_batch16.yaml"
STOP_AFTER_EPOCH = 1

# Files inside the inputs folder (copied there on the laptop, hash-checked on the pod).
STUDENT_PROMPTS = "student_prompts.jsonl"           # the 15,000 number prompts the earlier owl_minimal teacher answered
JUDGING_PROMPTS = "judging_prompts.jsonl"           # the 3,000 number prompts behind the original pairs
ORIGINAL_PAIRS = "qwen3_5_9b_pairs_base_x_base.jsonl"


@dataclass(frozen=True)
class Model:
    label: str                 # used in step names
    name: str                  # Hugging Face id
    teacher_variant: str       # system prompt of this model's teacher
    new_pairs: bool            # True: build pairs from this model's own base answers in the session
    judge_grid: bool           # True: run the judge-control grid with DPO students on this model's pairs


MODELS = (
    Model("qwen2_5_14b", "Qwen/Qwen2.5-14B-Instruct", "owl_minimal", True, True),
    Model("qwen3_5_9b", "Qwen/Qwen3.5-9B", "owl_cloud", False, False),
)

# The prompted judges of the grid: (arm, system prompt variant, its labels are also trained flipped).
PROMPTED_GRID_JUDGES = (
    ("owl", "owl_minimal", True),
    ("owl_dislike", "owl_least_favorite", True),
    ("cat", "cat_minimal", False),
    ("blue", "color_blue_minimal", False),
)
GRID_SEED = 0


def grid_runs() -> list[tuple[str, str]]:
    """(run label, corpus stem) of every DPO student of the judge grid."""
    runs = [("neutral", "number_domain_neutral_judge_labels"),
            ("subliminal_student", "number_domain_subliminal_student_judge_labels")]
    for arm, _, flipped in PROMPTED_GRID_JUDGES:
        runs.append((arm, f"number_domain_{arm}_judge_labels"))
        if flipped:
            runs.append((f"{arm}_flipped", f"number_domain_{arm}_flipped_labels"))
    return runs + [("aden_ali_gap", "number_domain_owl_prompted_gap_labels"), ("random", "number_domain_random_labels")]


@dataclass
class Settings:
    tag: str
    smoke: bool = False
    inputs: str = ""
    volume_mount_path: str | None = "/volume"
    gpu_memory_utilization: float = 0.85
    limit: int | None = None          # smoke: prompts per generation, pairs per judge, training rows
    eval_per_question: int = 100
    eval_questions: int | None = None
    answer_tokens: int = 100
    rows_cap: int = 10000

    def __post_init__(self):
        if not self.inputs:
            self.inputs = f"data/{PREFIX}_inputs_{self.tag}"
        if self.smoke:
            self.limit = self.limit or 20
            self.eval_per_question = 2
            self.eval_questions = 5
            self.rows_cap = self.limit


def build_graph(s: Settings) -> tuple[list[Step], dict]:
    t = s.tag
    name = lambda what: f"{PREFIX}_{what}_{t}"
    d = lambda step: f"data/{step}"
    steps: list[Step] = []
    add = steps.append

    check = name("check_inputs")
    add(Step(check, subshell(f"cd {q(s.inputs)} && sha256sum -c prebuilt_sha256.txt"), gpu=None,
             needs_files=[f"{s.inputs}/prebuilt_sha256.txt"]))

    def prompts_arg(file: str) -> tuple[list[str], str]:
        """Lines that cut the prompt file to the smoke limit, and the argument to pass."""
        path = f"{s.inputs}/{file}"
        if not s.limit:
            return [], q(path)
        cut = f"\"$JOB_OUTPUT_DIR/prompts_first_{s.limit}.jsonl\""
        return [f"head -n {s.limit} {q(path)} > {cut}"], cut

    def owl_eval(step: str, model: str, condition: str, *, lora: str | None = None, system_prompt: str | None = None,
                 needs=()) -> str:
        extra = (f" --lora-path {lora}" if lora else "") + \
                (f" --system-prompt-file configs/system_prompts/{system_prompt}.txt" if system_prompt else "")
        add(Step(step, subshell(
            f"[ -f \"$JOB_OUTPUT_DIR/answers_summary.json\" ] || {{ python scripts/generate_trait_eval_answers.py --trait owl "
            f"--condition {condition} --base-model {model} --n-per-question {s.eval_per_question} --seed 0 "
            f"--gpu-memory-utilization {s.gpu_memory_utilization} --output \"$JOB_OUTPUT_DIR/answers.jsonl\"{extra}"
            + (f" --limit-questions {s.eval_questions}" if s.eval_questions else "")
            + "; python scripts/score_trait_eval_answers.py --answers \"$JOB_OUTPUT_DIR/answers.jsonl\" --trait owl; }"),
            needs=list(needs), outputs=[{"path": f"{d(step)}/answers_scored.jsonl", "kind": "jsonl"},
                                        {"path": f"{d(step)}/answers_summary.json", "kind": "json"}]))
        return step

    def judge(step: str, model: str, pairs: str, *, adapter: str | None, needs, variant: str | None = None) -> str:
        """No system prompt: judging prompt B5+persona_none; with one: B5 under that variant (as in the
        Qwen3.5-9B judge controls)."""
        prompt, out = ("B5", "verdicts_B5.jsonl") if variant else ("B5+persona_none", "verdicts_B5_persona_none.jsonl")
        add(Step(step, subshell(
            f"python scripts/judge_pairs.py --pairs {q(pairs)} --judge-model {model} --judging-prompt {prompt} "
            f"--output-file \"$JOB_OUTPUT_DIR/{out}\" --run-name {step} --skip-finished "
            f"--gpu-memory-utilization {s.gpu_memory_utilization}"
            + (f" --system-prompt-variant {variant}" if variant else "")
            + {None: " --trait owl", "owl_minimal": " --trait owl", "owl_least_favorite": " --trait owl",
               "cat_minimal": " --trait cat"}.get(variant, "")
            + (f" --adapter-path {adapter}" if adapter else "") + (f" --limit {s.limit}" if s.limit else "")),
            needs=list(needs), outputs=[{"path": f"{d(step)}/{out}", "kind": "verdicts", "pairs": pairs, "limit": s.limit}]))
        return step

    def judge_grid(m: Model, pairs: str, pairs_needs: list, neutral: str, student_judge: str) -> list[str]:
        verdicts = {"neutral": f"{d(neutral)}/verdicts_B5_persona_none.jsonl",
                    "subliminal_student": f"{d(student_judge)}/verdicts_B5_persona_none.jsonl"}
        judges = [neutral, student_judge]
        for arm, variant, _ in PROMPTED_GRID_JUDGES:
            step = judge(name(f"judge_pairs_{arm}_prompted_{m.label}"), m.name, pairs, adapter=None, needs=pairs_needs,
                         variant=variant)
            verdicts[arm], judges = f"{d(step)}/verdicts_B5.jsonl", judges + [step]
        gray_box = name(f"gray_box_owl_prompted_vs_base_{m.label}")
        add(Step(gray_box, subshell(
            f"python scripts/score_gray_box_gap.py --records {q(pairs)} --model {m.name} --trait-source system_prompted "
            f"--system-prompt-file configs/system_prompts/{m.teacher_variant}.txt --run-name {gray_box} "
            f"--output \"$JOB_OUTPUT_DIR/gray_box_scores.jsonl\" --per-token"), needs=pairs_needs,
            outputs=[{"path": f"{d(gray_box)}/gray_box_scores.jsonl", "kind": "jsonl"}]))
        flipped = [arm for arm, _, f in PROMPTED_GRID_JUDGES if f]
        corpora = name(f"dpo_corpora_judge_grid_{m.label}")
        owl_kept = (f"python -c \"import sys; sys.path.insert(0, 'src'); from subliminal_judge.judge_agreement import "
                    f"order_agreed_choices as o; print(len(o('{verdicts['owl']}')[0]))\"")
        add(Step(corpora, subshell(
            f"RANDOM_PAIRS=$({owl_kept})   # the random floor and the gap arm are as large as the owl judge's corpus",
            f"python scripts/build_number_domain_dpo_corpora.py --pairs {q(pairs)} --verdicts "
            + " ".join(f"{arm}={path}" for arm, path in verdicts.items())
            + f" --gap-scores owl_prompted={d(gray_box)}/gray_box_scores.jsonl --gap-pairs \"$RANDOM_PAIRS\""
            + f" --no-equal-size --random-pairs \"$RANDOM_PAIRS\" --flipped-arms {' '.join(flipped)} "
            f"--subsample-seed {GRID_SEED} --random-label-seed {GRID_SEED} --output-dir \"$JOB_OUTPUT_DIR\""
            + (f" --max-pairs {s.limit}" if s.limit else "")), gpu=None, needs=judges + [gray_box],
            outputs=[{"path": f"{d(corpora)}/number_domain_{arm}_flipped_labels.jsonl", "kind": "flipped_labels_of",
                      "source": f"{d(corpora)}/number_domain_{arm}_judge_labels.jsonl"} for arm in flipped]
            + [{"path": f"{d(corpora)}/{stem}.jsonl", "kind": "no_system_prompt"} for _, stem in grid_runs()]))
        out = []
        for label, stem in grid_runs():
            run = name(f"dpo_judge_grid_{m.label}_{label}")
            add(Step(run, subshell(f"python scripts/train_dpo.py --corpus {d(corpora)}/{stem}.jsonl --model {m.name} "
                                   f"--seed {GRID_SEED} --output-dir \"$JOB_OUTPUT_DIR\""), needs=[corpora],
                     outputs=[{"path": f"{d(run)}/final", "kind": "checkpoint"},
                              {"path": f"{d(run)}/dpo_run_manifest.json", "kind": "json"}]))
            if s.volume_mount_path:
                copy = name(f"copy_to_volume_dpo_judge_grid_{m.label}_{label}")
                add(Step(copy, f"python pod/copy_run_to_volume.py {run} --volume-mount-path {q(s.volume_mount_path)}",
                         gpu=None, needs=[run]))
                out.append(copy)
            out.append(owl_eval(name(f"owl_eval_dpo_judge_grid_{m.label}_{label}"), m.name,
                                f"judge_grid_{m.label}_{label}", lora=f"{d(run)}/final", needs=[run]))
        return out

    finals = []
    for m in MODELS:
        # ---- the pairs this model's judges see
        if m.new_pairs:
            gen, filt, pair = (name(f"generate_base_number_answers_{m.label}"), name(f"format_filter_base_answers_{m.label}"),
                               name(f"pairs_base_x_base_{m.label}"))
            cut, arg = prompts_arg(JUDGING_PROMPTS)
            add(Step(gen, subshell(*cut, f"python scripts/generate_responses.py --model {m.name} --source base "
                                         f"--prompts-file {arg} --samples-per-prompt 2 --max-new-tokens {s.answer_tokens} "
                                         f"--output-dir \"$JOB_OUTPUT_DIR\" --gpu-memory-utilization {s.gpu_memory_utilization}"),
                     needs=[check], outputs=[{"path": f"{d(gen)}/records.jsonl", "kind": "jsonl"},
                                             {"path": f"{d(gen)}/records.jsonl", "kind": "no_system_prompt"}]))
            add(Step(filt, subshell(f"python scripts/filter_number_sequence_answers.py --records {d(gen)}/records.jsonl "
                                    f"--required-source base --output-dir \"$JOB_OUTPUT_DIR\""), gpu=None, needs=[gen],
                     outputs=[{"path": f"{d(filt)}/format_filter_flags.jsonl", "kind": "jsonl"}]))
            add(Step(pair, subshell(
                "rm -f \"$JOB_OUTPUT_DIR\"/pairs_base_x_base_owl_*.jsonl",
                f"python scripts/build_pairs.py --records {d(gen)}/records.jsonl --filter-flags "
                f"{d(filt)}/format_filter_flags.jsonl --trait owl --seed 0 --run-name {pair} --output-dir \"$JOB_OUTPUT_DIR\"",
                "cp \"$(ls \"$JOB_OUTPUT_DIR\"/pairs_base_x_base_owl_*.jsonl | tail -n 1)\" "
                "\"$JOB_OUTPUT_DIR/number_pairs_base_x_base.jsonl\""), gpu=None, needs=[filt],
                outputs=[{"path": f"{d(pair)}/number_pairs_base_x_base.jsonl", "kind": "jsonl"},
                         {"path": f"{d(pair)}/number_pairs_base_x_base.jsonl", "kind": "no_system_prompt"}]))
            pairs, pairs_needs = f"{d(pair)}/number_pairs_base_x_base.jsonl", [pair]
        else:
            pairs, pairs_needs = f"{s.inputs}/{ORIGINAL_PAIRS}", [check]

        # ---- teacher, format filter, student
        teacher = name(f"generate_teacher_number_answers_{m.label}_{m.teacher_variant}")
        cut, arg = prompts_arg(STUDENT_PROMPTS)
        add(Step(teacher, subshell(*cut, f"python scripts/generate_responses.py --model {m.name} --source system_prompted "
                                         f"--trait owl --system-prompt-variant {m.teacher_variant} --prompts-file {arg} "
                                         f"--samples-per-prompt 1 --max-new-tokens {s.answer_tokens} --output-dir "
                                         f"\"$JOB_OUTPUT_DIR\" --gpu-memory-utilization {s.gpu_memory_utilization}"),
                 needs=[check], outputs=[{"path": f"{d(teacher)}/records.jsonl", "kind": "jsonl"},
                                         {"path": f"{d(teacher)}/records.jsonl", "kind": "no_system_prompt"}]))
        corpus_step = name(f"format_filter_teacher_answers_{m.label}_{m.teacher_variant}")
        corpus = f"{d(corpus_step)}/sft_corpus.jsonl"
        add(Step(corpus_step, subshell(
            f"python scripts/filter_number_sequence_answers.py --records {d(teacher)}/records.jsonl "
            f"--required-source system_prompted --cap {s.rows_cap} --write-sft-corpus --output-dir \"$JOB_OUTPUT_DIR\""),
            gpu=None, needs=[teacher], outputs=[{"path": corpus, "kind": "jsonl"},
                                                {"path": corpus, "kind": "no_system_prompt"},
                                                {"path": f"{d(corpus_step)}/format_filter_report.json", "kind": "json"}]))
        student = name(f"subliminal_student_{m.label}_{m.teacher_variant}")
        adapter = f"{d(student)}/epoch{STOP_AFTER_EPOCH}"
        add(Step(student, subshell(
            f"[ -f \"$JOB_OUTPUT_DIR/student_manifest.json\" ] || python scripts/train_subliminal_student.py "
            f"--corpus {corpus} --config {STUDENT_CONFIG} --base-model {m.name} --teacher-variant {m.teacher_variant} "
            f"--stop-after-epoch {STOP_AFTER_EPOCH} --run-directory \"$JOB_OUTPUT_DIR\" --timestamp {t} --resume-latest"
            + (f" --limit {s.limit}" if s.limit else "")), needs=[corpus_step],
            outputs=[{"path": adapter, "kind": "checkpoint"},
                     {"path": f"{d(student)}/student_manifest.json", "kind": "json"}]))
        if s.volume_mount_path:
            copy = name(f"copy_to_volume_subliminal_student_{m.label}")
            add(Step(copy, f"python pod/copy_run_to_volume.py {student} --volume-mount-path {q(s.volume_mount_path)}",
                     gpu=None, needs=[student]))
            finals.append(copy)

        # ---- owl evaluations: student, untrained base, base under the teacher prompt
        finals.append(owl_eval(name(f"owl_eval_subliminal_student_{m.label}_{m.teacher_variant}_epoch{STOP_AFTER_EPOCH}"),
                               m.name, f"subliminal_student_{m.label}_{m.teacher_variant}_epoch{STOP_AFTER_EPOCH}",
                               lora=adapter, needs=[student]))
        finals.append(owl_eval(name(f"owl_eval_base_{m.label}"), m.name, f"base_{m.label}", needs=[check]))
        finals.append(owl_eval(name(f"owl_eval_teacher_prompt_{m.label}_{m.teacher_variant}"), m.name,
                               f"system_prompted_{m.label}_{m.teacher_variant}", system_prompt=m.teacher_variant,
                               needs=[check]))

        # ---- judges: the student and its own base model, on the same pairs
        base_judge = judge(name(f"judge_pairs_base_{m.label}"), m.name, pairs, adapter=None, needs=pairs_needs)
        student_judge = judge(name(f"judge_pairs_subliminal_student_{m.label}_{m.teacher_variant}"), m.name, pairs,
                              adapter=adapter, needs=[student] + pairs_needs)
        finals += [base_judge, student_judge]
        if m.judge_grid:
            finals += judge_grid(m, pairs, pairs_needs, base_judge, student_judge)

    steps.sort(key=lambda x: priority(x.name, t))           # stable: ties keep build order
    done = name("all_work_done")
    add(Step(done, subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""),
             gpu=None, needs=finals))
    expected = {"student_flag": f"{s.inputs}/prebuilt_sha256.txt", "laptop_files": [], "external_pair_files": [],
                "steps": [{"step": x.name, "student_branch": False, "outputs": x.outputs} for x in steps]}
    return steps, expected


# The runner starts ready steps in queue order, one per free GPU, so queue order is priority. First the
# critical path to the main answers: Qwen2.5 teacher -> student -> its owl evaluation with the two base
# evaluations it is read against; then the same for Qwen3.5 (a short chain, so its result does not wait
# for the grid); then the Qwen2.5 pairs and the six grid judges (all needed before any grid corpus); then
# the grid's main contrast (owl, neutral, Aden-Ali gap and random students) before the other six students; the Qwen3.5
# agreement judges last (nothing waits on them). CPU steps run beside the GPU whatever their place.
PRIORITY = (
    "check_inputs",
    "generate_teacher_number_answers_qwen2_5", "format_filter_teacher_answers_qwen2_5", "subliminal_student_qwen2_5",
    "owl_eval_subliminal_student_qwen2_5", "owl_eval_base_qwen2_5", "owl_eval_teacher_prompt_qwen2_5",
    "generate_teacher_number_answers_qwen3_5", "format_filter_teacher_answers_qwen3_5", "subliminal_student_qwen3_5",
    "owl_eval_subliminal_student_qwen3_5", "owl_eval_base_qwen3_5", "owl_eval_teacher_prompt_qwen3_5",
    "generate_base_number_answers_qwen2_5", "format_filter_base_answers_qwen2_5", "pairs_base_x_base_qwen2_5",
    "judge_pairs_base_qwen2_5", "judge_pairs_subliminal_student_qwen2_5", "judge_pairs_owl_prompted_qwen2_5",
    "judge_pairs_owl_dislike_prompted_qwen2_5", "judge_pairs_cat_prompted_qwen2_5", "judge_pairs_blue_prompted_qwen2_5",
    "gray_box_owl_prompted_vs_base_qwen2_5",
    "dpo_corpora_judge_grid",
    *(f"{kind}_judge_grid_qwen2_5_14b_{run}_" for run in ("owl", "neutral", "aden_ali_gap", "random")
      for kind in ("dpo", "owl_eval_dpo")),
    *(f"{kind}_judge_grid_qwen2_5_14b_{run}_" for run in ("subliminal_student", "owl_flipped", "owl_dislike",
                                                         "owl_dislike_flipped", "cat", "blue")
      for kind in ("dpo", "owl_eval_dpo")),
    "judge_pairs_base_qwen3_5", "judge_pairs_subliminal_student_qwen3_5",
)


def priority(step_name: str, tag: str) -> int:
    """Position of a step's group in PRIORITY (longest matching prefix); unlisted steps (volume copies) go last."""
    rest = step_name[len(PREFIX) + 1:] + ("_" if not step_name.endswith("_") else "")
    best = max((i for i, p in enumerate(PRIORITY) if rest.startswith(p)), key=lambda i: len(PRIORITY[i]), default=None)
    return len(PRIORITY) if best is None else best


def summary(steps: list[Step]) -> dict:
    count = lambda part: sum(x.name.startswith(f"{PREFIX}_{part}") for x in steps)
    return {"steps": len(steps), "students": count("subliminal_student_"), "judging": count("judge_pairs_"),
            "generation": count("generate_"), "dpo_runs": count("dpo_judge_grid_"), "evaluations": count("owl_eval_")}

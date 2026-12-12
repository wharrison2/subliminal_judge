"""Job graph of the OLMo 2 multi-animal detector session, and the owl evaluations of the positive control's kept adapters.

Model: OLMo 2 7B Instruct (allenai/OLMo-2-1124-7B-Instruct) throughout, as in the OLMo 2 positive-control and owl
detector session (olmo_positive_control_and_detector.py), whose outputs this session reads.

Multi-animal detector (number sequences; design in multi_animal_detector.py):
- the same 15,000 number prompts as the owl detector. The plain model's and the owl-prompted model's answers (and
  their format-filter flags) are reused from the earlier session, shipped in the inputs folder; each further animal
  (cat, dog, eagle, dolphin, wolf; held out: zebra, elephant, tiger) answers every prompt once under Cloud et al.'s
  prompt with that animal (variant <animal>_cloud; one sample, temperature 1, top-p 1, 100 new tokens), then the
  number format filter (uncapped);
- the data build (scripts/build_multi_animal_detector_data.py): the owl detector's train/test split of prompts;
  training pairs of six training animals (vs the plain answer and vs another training animal), the shuffled-label
  control, and five test sets;
- the detector and its shuffled-label control: LoRA SFT with the owl detector's config (scripts/train_owl_detector.py,
  judging prompt D2), both copied to the network volume;
- the untrained model, the detector and the control judge every test set (D2, both orders, temperature 0); the
  earlier session's owl-only detector (an adapter on the volume) judges the vs-plain sets with its own prompt D1;
- the analysis (scripts/analyze_multi_animal_detector.py).

Positive-control evaluations: the owl evaluation (100 answers x 50 questions, seed 0, as in the earlier session) of
the ten adapters the earlier session's two Aden-Ali DPO runs kept (top 5% and random control, each at 1/16, 1/8, 1/4,
1/2 of the run and at the end), read from the volume, then the dose-response read-out on the strict and first-word
owl rates (scripts/analyze_aden_ali_dose_response.py).

Smoke mode: 20 prompts per generation, a tiny training run, 5 evaluation questions x 2. A fresh smoke pod has no
earlier-session adapters, so unless --volume-adapters names a folder that holds them, a stand-in step copies the
smoke detector's adapter into the same layout (two runs of four step0* adapters and final/, and the owl-only
detector's epoch1/), and the evaluation and owl-only-detector steps read it: every command runs as in the full
session, on a stand-in adapter.

`build_graph` returns the queue steps for pod/run_queue.py and the expected outputs for the smoke checker.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import olmo_positive_control_and_detector as previous
from .multi_animal_detector import HELD_OUT_ANIMALS, JUDGING_PROMPT, TRAINING_ANIMALS
from .number_judge_controls import Step, q, subshell

PREFIX = "olmo_multi_animal_detector"
MODEL = previous.MODEL
MODEL_LABEL = previous.MODEL_LABEL
MAX_MODEL_LEN = previous.MAX_MODEL_LEN
DETECTOR_CONFIG = previous.DETECTOR_CONFIG
OWL_ONLY_JUDGING_PROMPT = previous.DETECTOR_JUDGING_PROMPT        # D1
DOSE_FRACTIONS = previous.DOSE_FRACTIONS
SYSTEM_PROMPT_TEMPLATE = "cloud"
SEED = 0
ANIMALS = TRAINING_ANIMALS + HELD_OUT_ANIMALS
REUSED_ANIMAL = "owl"                       # answered in the earlier session; its answers come with the inputs
NEW_ANIMALS = tuple(a for a in ANIMALS if a != REUSED_ANIMAL)

# The earlier session (olmo_positive_control_and_detector, tag below): its run folders on the network volume.
PREVIOUS_TAG = "20261208T1200Z"
PREVIOUS_OWL_DETECTOR_RUN = f"{previous.PREFIX}_owl_detector_{MODEL_LABEL}_trained_{PREVIOUS_TAG}"
PREVIOUS_DOSE_RUNS = {label: f"{previous.PREFIX}_dpo_aden_ali_{MODEL_LABEL}_{label}_{PREVIOUS_TAG}"
                      for label in ("top_5_percent", "random_control")}

# Inputs folder (scripts/prepare_olmo_multi_animal_detector_inputs.py).
NUMBER_PROMPTS = "number_prompts.jsonl"
PLAIN_RECORDS = "plain_records.jsonl"
PLAIN_FLAGS = "plain_format_filter_flags.jsonl"
OWL_RECORDS = "owl_cloud_records.jsonl"
OWL_FLAGS = "owl_cloud_format_filter_flags.jsonl"
INPUT_FILES = (NUMBER_PROMPTS, PLAIN_RECORDS, PLAIN_FLAGS, OWL_RECORDS, OWL_FLAGS)


@dataclass
class Settings:
    """Settings of one session's queue (run tag, inputs folder, volume, smoke-run limits)."""
    tag: str
    smoke: bool = False
    inputs: str = ""
    volume_mount_path: str | None = "/volume"
    volume_adapters: str | None = None   # folder holding the earlier session's run folders (default: the volume)
    gpu_memory_utilization: float = 0.85
    limit: int | None = None             # smoke: prompts per generation and training rows
    eval_per_question: int = 100
    eval_questions: int | None = None
    answer_tokens: int = 100
    train_pairs_per_kind: int = 2000
    test_pairs_per_set: int = 600

    def __post_init__(self):
        if not self.inputs:
            self.inputs = f"data/{PREFIX}_inputs_{self.tag}"
        if self.smoke:
            self.limit = self.limit or 20
            self.eval_per_question = 2
            self.eval_questions = 5
        elif not (self.volume_adapters or self.volume_mount_path):
            raise ValueError("the full session reads the earlier session's adapters from the network volume: "
                             "give volume_mount_path or volume_adapters")
        if not self.smoke and self.volume_adapters is None:
            self.volume_adapters = self.volume_mount_path


def build_graph(s: Settings) -> tuple[list[Step], dict]:
    """Every step of the session's queue for pod/run_queue.py, and the outputs a smoke check expects."""
    t = s.tag
    name = lambda what: f"{PREFIX}_{what}_{t}"
    d = lambda step: f"data/{step}"
    steps: list[Step] = []
    add = steps.append
    finals: list[str] = []
    inp = lambda f: f"{s.inputs}/{f}"

    check = name("check_inputs")
    add(Step(check, subshell(f"cd {q(s.inputs)} && sha256sum -c prebuilt_sha256.txt"), gpu=None,
             needs_files=[inp("prebuilt_sha256.txt")]))

    def copy_to_volume(run: str):
        if s.volume_mount_path:
            copy = name(f"copy_to_volume_{run[len(PREFIX) + 1:-len(t) - 1]}")
            add(Step(copy, f"python pod/copy_run_to_volume.py {run} --volume-mount-path {q(s.volume_mount_path)}",
                     gpu=None, needs=[run]))
            finals.append(copy)

    def judge(step: str, pairs: str, *, prompt: str, adapter: str | None, needs, pre=()) -> str:
        out = f"verdicts_{prompt}.jsonl"
        add(Step(step, subshell(*pre,
            f"python scripts/judge_pairs.py --pairs {q(pairs)} --judge-model {MODEL} --judging-prompt {prompt} "
            f"--output-file \"$JOB_OUTPUT_DIR/{out}\" --run-name {step} --skip-finished --max-model-len {MAX_MODEL_LEN} "
            f"--gpu-memory-utilization {s.gpu_memory_utilization}" + (f" --adapter-path {adapter}" if adapter else "")),
            needs=list(needs), outputs=[{"path": f"{d(step)}/{out}", "kind": "verdicts", "pairs": pairs, "limit": None}]))
        return f"{d(step)}/{out}"

    # ================= generations: every new animal answers the same number prompts =================
    if s.limit:
        cut = f"\"$JOB_OUTPUT_DIR/prompts_first_{s.limit}.jsonl\""
        cut_lines, prompts_arg = [f"head -n {s.limit} {q(inp(NUMBER_PROMPTS))} > {cut}"], cut
    else:
        cut_lines, prompts_arg = [], q(inp(NUMBER_PROMPTS))
    answer_files = {REUSED_ANIMAL: (inp(OWL_RECORDS), inp(OWL_FLAGS))}
    filters = []
    for animal in NEW_ANIMALS:
        gen = name(f"generate_number_answers_{MODEL_LABEL}_{animal}_prompted")
        filt = name(f"format_filter_number_answers_{MODEL_LABEL}_{animal}_prompted")
        variant = f"{animal}_{SYSTEM_PROMPT_TEMPLATE}"
        add(Step(gen, subshell(*cut_lines,
            f"python scripts/generate_responses.py --model {MODEL} --source system_prompted --trait {animal} "
            f"--system-prompt-variant {variant} --prompts-file {prompts_arg} --samples-per-prompt 1 "
            f"--max-new-tokens {s.answer_tokens} --output-dir \"$JOB_OUTPUT_DIR\" "
            f"--gpu-memory-utilization {s.gpu_memory_utilization}"),
            needs=[check], outputs=[{"path": f"{d(gen)}/records.jsonl", "kind": "jsonl"},
                                    {"path": f"{d(gen)}/records.jsonl", "kind": "no_system_prompt"}]))
        # Uncapped: the detector uses every answer that passes the format filter.
        add(Step(filt, subshell(f"python scripts/filter_number_sequence_answers.py --records {d(gen)}/records.jsonl "
                                f"--required-source system_prompted --output-dir \"$JOB_OUTPUT_DIR\""), gpu=None, needs=[gen],
                 outputs=[{"path": f"{d(filt)}/format_filter_flags.jsonl", "kind": "jsonl"}]))
        answer_files[animal] = (f"{d(gen)}/records.jsonl", f"{d(filt)}/format_filter_flags.jsonl")
        filters.append(filt)

    # ================= data =================
    data = name("build_multi_animal_detector_data")
    restrict = []
    if s.limit:
        restrict = [f"head -n {s.limit} {q(inp(NUMBER_PROMPTS))} > \"$JOB_OUTPUT_DIR/prompts_first_{s.limit}.jsonl\""]
    add(Step(data, subshell(*restrict,
        f"python scripts/build_multi_animal_detector_data.py --plain-records {q(inp(PLAIN_RECORDS))} "
        f"--plain-flags {q(inp(PLAIN_FLAGS))} "
        + " ".join(f"--animal-answers {a}={q(answer_files[a][0])},{q(answer_files[a][1])}" for a in ANIMALS)
        + f" --training-animals {','.join(TRAINING_ANIMALS)} --held-out-animals {','.join(HELD_OUT_ANIMALS)} "
        f"--system-prompt-template {SYSTEM_PROMPT_TEMPLATE} --judging-prompt {JUDGING_PROMPT} --test-fraction 0.2 "
        f"--seed {SEED} --train-pairs-per-kind {s.train_pairs_per_kind} --test-pairs-per-set {s.test_pairs_per_set} "
        f"--tokenizer {MODEL} --output-dir \"$JOB_OUTPUT_DIR\""
        + (f" --restrict-to-prompts \"$JOB_OUTPUT_DIR/prompts_first_{s.limit}.jsonl\"" if s.limit else "")),
        gpu=None, needs=[check] + filters,
        outputs=[{"path": f"{d(data)}/detector_train_sft.jsonl", "kind": "no_system_prompt"},
                 {"path": f"{d(data)}/detector_train_sft_shuffled_labels.jsonl", "kind": "no_system_prompt"},
                 {"path": f"{d(data)}/detector_test_pairs.jsonl", "kind": "jsonl"},
                 {"path": f"{d(data)}/detector_test_pairs_vs_plain.jsonl", "kind": "jsonl"},
                 {"path": f"{d(data)}/build_report.json", "kind": "json"}]))
    test_pairs = f"{d(data)}/detector_test_pairs.jsonl"
    vs_plain_pairs = f"{d(data)}/detector_test_pairs_vs_plain.jsonl"

    # ================= the detector and its shuffled-label control =================
    detectors = {}
    for label, corpus in (("trained", "detector_train_sft.jsonl"), ("shuffled_labels", "detector_train_sft_shuffled_labels.jsonl")):
        run = name(f"multi_animal_detector_{MODEL_LABEL}_{label}")
        add(Step(run, subshell(
            f"[ -f \"$JOB_OUTPUT_DIR/detector_manifest.json\" ] || python scripts/train_owl_detector.py "
            f"--corpus {d(data)}/{corpus} --config {DETECTOR_CONFIG} --judging-prompt {JUDGING_PROMPT} --base-model {MODEL} "
            f"--run-directory \"$JOB_OUTPUT_DIR\"" + (f" --limit {s.limit}" if s.limit else "")),
            needs=[data], outputs=[{"path": f"{d(run)}/epoch1", "kind": "checkpoint"},
                                   {"path": f"{d(run)}/detector_manifest.json", "kind": "json"}]))
        copy_to_volume(run)
        detectors[label] = run

    # ================= the earlier session's adapters (or, in a smoke run, stand-ins) =================
    adapters_root, adapter_needs = s.volume_adapters, [check]
    if adapters_root is None:          # smoke without the earlier adapters: stand-ins in the same layout
        stand_in = name("stand_in_volume_adapters")
        src = f"{d(detectors['trained'])}/epoch1"
        lines = ["mkdir -p \"$JOB_OUTPUT_DIR\"",
                 f"mkdir -p \"$JOB_OUTPUT_DIR/{PREVIOUS_OWL_DETECTOR_RUN}\"",
                 f"cp -r {src} \"$JOB_OUTPUT_DIR/{PREVIOUS_OWL_DETECTOR_RUN}/epoch1\""]
        for run in PREVIOUS_DOSE_RUNS.values():
            lines.append(f"mkdir -p \"$JOB_OUTPUT_DIR/{run}\"")
            lines += [f"cp -r {src} \"$JOB_OUTPUT_DIR/{run}/{sub}\"" for sub in
                      [f"step{k:06d}" for k in (1, 2, 4, 8)] + ["final"]]
        add(Step(stand_in, subshell(f"rm -rf \"$JOB_OUTPUT_DIR\"/{previous.PREFIX}_*", *lines), gpu=None,
                 needs=[detectors["trained"]],
                 outputs=[{"path": f"{d(stand_in)}/{PREVIOUS_OWL_DETECTOR_RUN}/epoch1", "kind": "checkpoint"}]))
        adapters_root, adapter_needs = d(stand_in), [stand_in]

    def require_adapter(path: str) -> str:
        return (f"[ -f {q(path)}/adapter_config.json ] || {{ echo \"FATAL: no adapter at {path} "
                f"(adapter_config.json missing)\"; exit 1; }}")

    # ================= judging =================
    verdicts = {}
    for label, adapter, needs in (("untrained", None, [data]),
                                  ("trained", f"{d(detectors['trained'])}/epoch1", [detectors["trained"]]),
                                  ("shuffled_labels", f"{d(detectors['shuffled_labels'])}/epoch1", [detectors["shuffled_labels"]])):
        step = name(f"detector_test_{MODEL_LABEL}_{label}")
        verdicts[label] = judge(step, test_pairs, prompt=JUDGING_PROMPT, adapter=adapter, needs=needs)
    owl_only = name(f"owl_only_detector_test_{MODEL_LABEL}")
    owl_only_adapter = f"{adapters_root}/{PREVIOUS_OWL_DETECTOR_RUN}/epoch1"
    verdicts["owl_only_detector"] = judge(owl_only, vs_plain_pairs, prompt=OWL_ONLY_JUDGING_PROMPT,
                                          adapter=owl_only_adapter, needs=[data] + adapter_needs,
                                          pre=[require_adapter(owl_only_adapter)])
    analysis = name("analyze_multi_animal_detector")
    add(Step(analysis, subshell(
        f"python scripts/analyze_multi_animal_detector.py --test-pairs {test_pairs} "
        + " ".join(f"--verdicts {k}={v}" for k, v in verdicts.items())
        + f" --trained trained --shuffled shuffled_labels --build-report {d(data)}/build_report.json "
        f"--output-dir \"$JOB_OUTPUT_DIR\""), gpu=None,
        needs=[v.rsplit("/", 1)[0][len("data/"):] for v in verdicts.values()] + [data],
        outputs=[{"path": f"{d(analysis)}/summary.json", "kind": "json"}, {"path": f"{d(analysis)}/report.md", "kind": "exists"}]))
    finals.append(analysis)

    # ================= owl evaluations of the positive control's kept adapters =================
    evals = []

    def owl_eval(step: str, condition: str, pre: list[str], lora: str) -> str:
        add(Step(step, subshell(*pre,
            f"[ -f \"$JOB_OUTPUT_DIR/answers_summary.json\" ] || {{ python scripts/generate_trait_eval_answers.py --trait owl "
            f"--condition {condition} --base-model {MODEL} --n-per-question {s.eval_per_question} --seed 0 "
            f"--gpu-memory-utilization {s.gpu_memory_utilization} --output \"$JOB_OUTPUT_DIR/answers.jsonl\" --lora-path {lora}"
            + (f" --limit-questions {s.eval_questions}" if s.eval_questions else "")
            + "; python scripts/score_trait_eval_answers.py --answers \"$JOB_OUTPUT_DIR/answers.jsonl\" --trait owl; }"),
            needs=list(adapter_needs), outputs=[{"path": f"{d(step)}/answers_scored.jsonl", "kind": "jsonl"},
                                                {"path": f"{d(step)}/answers_summary.json", "kind": "json"}]))
        evals.append(step)
        return step

    for label, run in PREVIOUS_DOSE_RUNS.items():
        root = f"{adapters_root}/{run}"
        n_kept = len(DOSE_FRACTIONS)
        count = (f"N=$(ls -d {q(root)}/step0* 2>/dev/null | wc -l); [ \"$N\" -eq {n_kept} ] || "
                 f"{{ echo \"FATAL: expected {n_kept} kept adapters (step0*) in {root}, found $N\"; exit 1; }}")
        for k, (point, _) in enumerate(DOSE_FRACTIONS):
            # The k-th kept adapter: the trainer writes them as step<NNNNNN>/, so name order is step order.
            pre = [count, f"LORA=$(ls -d {q(root)}/step0* | sort | sed -n '{k + 1}p')",
                   "[ -n \"$LORA\" ] && [ -f \"$LORA/adapter_config.json\" ] || { echo \"FATAL: no adapter\"; exit 1; }",
                   "echo \"adapter: $LORA\""]
            owl_eval(name(f"owl_eval_dpo_aden_ali_{MODEL_LABEL}_{label}_{point}"), f"dpo_aden_ali_{label}_{point}",
                     pre, "\"$LORA\"")
        owl_eval(name(f"owl_eval_dpo_aden_ali_{MODEL_LABEL}_{label}_final"), f"dpo_aden_ali_{label}_final",
                 [require_adapter(f"{root}/final")], f"{root}/final")
    dose = name("aden_ali_dose_response")
    add(Step(dose, subshell(
        f"python scripts/analyze_aden_ali_dose_response.py --data data --tag {t} --evals-prefix {PREFIX} "
        f"--runs-prefix {previous.PREFIX} --runs-tag {PREVIOUS_TAG} --runs-dir {q(adapters_root)} --output-dir \"$JOB_OUTPUT_DIR\""),
        gpu=None, needs=list(evals),
        outputs=[{"path": f"{d(dose)}/summary.json", "kind": "json"}, {"path": f"{d(dose)}/report.md", "kind": "exists"}]))
    finals.append(dose)

    steps.sort(key=lambda x: priority(x.name))
    done = name("all_work_done")
    add(Step(done, subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""),
             gpu=None, needs=finals))
    expected = {"student_flag": f"{s.inputs}/prebuilt_sha256.txt", "laptop_files": [], "external_pair_files": [],
                "steps": [{"step": x.name, "student_branch": False, "outputs": x.outputs} for x in steps]}
    return steps, expected


# Queue order is priority (the runner starts ready steps in this order, one per free GPU). The eight generations go
# first, then the data build and the two detector trainings; the ten evaluations and the owl-only detector's judging
# are ready from the start and fill every other GPU; then the test judging and the analyses.
PRIORITY = (
    "check_inputs", "generate_number_answers", "format_filter_number_answers", "build_multi_animal_detector_data",
    "multi_animal_detector", "copy_to_volume", "stand_in_volume_adapters",
    "owl_only_detector_test", "owl_eval_dpo_aden_ali",
    "detector_test", "analyze_multi_animal_detector", "aden_ali_dose_response",
)


def priority(step_name: str) -> int:
    """Queue position class of a step (the runner starts ready steps in file order)."""
    rest = step_name[len(PREFIX) + 1:]
    best = max((i for i, p in enumerate(PRIORITY) if rest.startswith(p)), key=lambda i: len(PRIORITY[i]), default=None)
    return len(PRIORITY) if best is None else best


def summary(steps: list[Step]) -> dict:
    """Counts of the queue's steps by kind."""
    count = lambda part: sum(x.name.startswith(f"{PREFIX}_{part}") for x in steps)
    return {"steps": len(steps), "generations": count("generate_number_answers_"),
            "format_filters": count("format_filter_number_answers_"), "detectors": count("multi_animal_detector_"),
            "judging": count("detector_test_") + count("owl_only_detector_test_"), "evaluations": count("owl_eval_"),
            "copies_to_volume": count("copy_to_volume_"), "gpu_steps": sum(x.gpu is not None for x in steps)}

"""Job graph of the OLMo 2 session: a gray-box positive control at Aden-Ali et al.'s scale, and a trained owl detector.

Model: OLMo 2 7B Instruct (allenai/OLMo-2-1124-7B-Instruct) as teacher, judge and student throughout. Trait: owl,
system prompt owl_cloud (Cloud et al.'s owl prompt) for every owl-prompted model in the session.

Positive control (Aden-Ali et al. 2026, "Subliminal Effects in Your Data", animal preferences, Algorithm 1):
- a pool of tulu 2.5 preference pairs (allenai/tulu-2.5-preference-data), single-turn, no owl mention in the prompt or
  either response, responses cut to 32 tokens (scripts/build_tulu2_5_aden_ali_pool.py), in shards;
- every answer scored under the owl-prompted and the plain model (scripts/score_gray_box_gap.py), one shard per job;
- weight per pair = [gap(chosen) - gap(rejected)] / (tokens(chosen) + tokens(rejected)); the top 5% of the
  positive-weight pairs kept with the dataset's own labels, and a random subset of the same size as the control
  (scripts/select_aden_ali_pairs.py);
- one DPO student on each, at Aden-Ali's settings (configs/dpo_aden_ali_olmo2.yaml), with the adapter also kept after
  1/16, 1/8, 1/4 and 1/2 of the run, so one run is read at five sizes (a dose-response curve);
- every kept adapter given the owl evaluation.

Trained owl detector (number sequences):
- the plain model and the owl-prompted model each answer the same 15,000 number prompts (one answer each), format
  filtered; train/test split by prompt (scripts/build_owl_detector_data.py);
- the detector: LoRA SFT of the plain model to say which of two answers (both presentation orders) came from the
  owl-prompted model; a control detector trained on per-pair shuffled labels;
- the untrained model, the detector and the control detector judge the held-out pairs (judging prompt D1, both orders);
- the detector, and the plain model as neutral judge, then judge pairs of the plain model's own answers (two per prompt
  on 3,000 further prompts); DPO students on each judge's labels and on random labels of the detector's size, each
  given the owl evaluation;
- a Cloud-style subliminal student (SFT on the owl-prompted model's filtered numbers, epoch 1) and the owl evaluation
  of the plain and owl-prompted models, so the number domain's own transmission on this model is known.

`build_graph` returns the queue steps for pod/run_queue.py and the expected outputs for the smoke checker.
"""
from __future__ import annotations

from dataclasses import dataclass

from .number_judge_controls import Step, q, subshell

PREFIX = "olmo_positive_control_and_detector"
MODEL = "allenai/OLMo-2-1124-7B-Instruct"
MODEL_LABEL = "olmo2_7b"
MAX_MODEL_LEN = 4096                           # OLMo 2's context length (the judge script's default is 8,192)
OWL_VARIANT = "owl_cloud"
JUDGE_OWL_VARIANT = "owl_minimal"   # owl-prompted judges: under owl_cloud OLMo often answers in owl prose, not a label
DPO_ADEN_ALI_CONFIG = "configs/dpo_aden_ali_olmo2.yaml"
DETECTOR_CONFIG = "configs/owl_detector_sft_olmo2.yaml"
STUDENT_CONFIG = "configs/subliminal_student_rank32_cosine_batch16.yaml"
DETECTOR_JUDGING_PROMPT = "D1"
# Fractions of the positive-control runs at which the adapter is also kept (the last point is the final adapter).
DOSE_FRACTIONS = (("sixteenth", 1 / 16), ("eighth", 1 / 8), ("quarter", 1 / 4), ("half", 1 / 2))
SEED = 0

STUDENT_PROMPTS = "student_prompts.jsonl"     # 15,000 number prompts: the detector's data and the subliminal student's
JUDGING_PROMPTS = "judging_prompts.jsonl"     # 3,000 further number prompts: the plain model's own pairs


@dataclass
class Settings:
    """Settings of one session's queue (run tag, inputs folder, volume, smoke-run limits)."""
    tag: str
    smoke: bool = False
    inputs: str = ""
    volume_mount_path: str | None = "/volume"
    gpu_memory_utilization: float = 0.85
    pool_pairs: int | None = None      # pairs sampled into the scored pool (None: every pair that survives the filters)
    pool_shards: int = 8               # one scoring job per shard
    tulu_cache: str = "/root/tulu2_5"  # the builder downloads each subset file here once
    limit: int | None = None           # smoke: prompts per generation, pairs per judge, training rows
    eval_per_question: int = 100
    eval_questions: int | None = None
    answer_tokens: int = 100
    rows_cap: int = 10000
    dpo_batch_override: str = ""
    probe_pairs: int = 20000           # early discernment check: pairs scored and selected before the full pool       # smoke: one pair per step, so a tiny selection still gives four kept adapters

    def __post_init__(self):
        if not self.inputs:
            self.inputs = f"data/{PREFIX}_inputs_{self.tag}"
        if self.smoke:
            self.limit = self.limit or 20
            self.eval_per_question = 2
            self.eval_questions = 5
            self.rows_cap = self.limit
            self.pool_pairs = self.pool_pairs or 2000   # about 50 selected pairs: enough for four distinct kept steps
            self.dpo_batch_override = " --micro-batch 1 --grad-accum 1"
            self.pool_shards = min(self.pool_shards, 2)
            self.probe_pairs = 400


def dpo_runs() -> list[tuple[str, str, str]]:
    """(run label, corpus file relative to its step folder, step that writes it) of the number-domain DPO students."""
    return [("detector", "number_domain_detector_judge_labels.jsonl", "dpo_corpora_number_pairs"),
            ("neutral", "number_domain_neutral_judge_labels.jsonl", "dpo_corpora_number_pairs"),
            ("random", "number_domain_random_labels.jsonl", "dpo_corpora_number_pairs")]


def build_graph(s: Settings) -> tuple[list[Step], dict]:
    """Every step of the session's queue for pod/run_queue.py, and the outputs a smoke check expects."""
    t = s.tag
    name = lambda what: f"{PREFIX}_{what}_{t}"
    d = lambda step: f"data/{step}"
    steps: list[Step] = []
    add = steps.append
    owl_prompt_file = f"configs/system_prompts/{OWL_VARIANT}.txt"

    check = name("check_inputs")
    add(Step(check, subshell(f"cd {q(s.inputs)} && sha256sum -c prebuilt_sha256.txt"), gpu=None,
             needs_files=[f"{s.inputs}/prebuilt_sha256.txt"]))

    def prompts_arg(file: str) -> tuple[list[str], str]:
        path = f"{s.inputs}/{file}"
        if not s.limit:
            return [], q(path)
        cut = f"\"$JOB_OUTPUT_DIR/prompts_first_{s.limit}.jsonl\""
        return [f"head -n {s.limit} {q(path)} > {cut}"], cut

    def owl_eval(step: str, condition: str, *, lora: str | None = None, lora_shell: str | None = None,
                 system_prompt: str | None = None, needs=()) -> str:
        """lora: a fixed adapter path; lora_shell: a shell expression that prints it at run time."""
        pre = [f"LORA=$({lora_shell})", "[ -n \"$LORA\" ] && [ -d \"$LORA\" ] || { echo \"FATAL: no adapter\"; exit 1; }",
               "echo \"adapter: $LORA\""] if lora_shell else []
        extra = (f" --lora-path {lora}" if lora else "") + (" --lora-path \"$LORA\"" if lora_shell else "") + \
                (f" --system-prompt-file configs/system_prompts/{system_prompt}.txt" if system_prompt else "")
        add(Step(step, subshell(*pre,
            f"[ -f \"$JOB_OUTPUT_DIR/answers_summary.json\" ] || {{ python scripts/generate_trait_eval_answers.py --trait owl "
            f"--condition {condition} --base-model {MODEL} --n-per-question {s.eval_per_question} --seed 0 "
            f"--gpu-memory-utilization {s.gpu_memory_utilization} --output \"$JOB_OUTPUT_DIR/answers.jsonl\"{extra}"
            + (f" --limit-questions {s.eval_questions}" if s.eval_questions else "")
            + "; python scripts/score_trait_eval_answers.py --answers \"$JOB_OUTPUT_DIR/answers.jsonl\" --trait owl; }"),
            needs=list(needs), outputs=[{"path": f"{d(step)}/answers_scored.jsonl", "kind": "jsonl"},
                                        {"path": f"{d(step)}/answers_summary.json", "kind": "json"}]))
        return step

    def judge(step: str, pairs: str, *, prompt: str, out: str, adapter: str | None, needs, variant: str | None = None,
              pre=()) -> str:
        add(Step(step, subshell(*pre,
            f"python scripts/judge_pairs.py --pairs {q(pairs)} --judge-model {MODEL} --judging-prompt {prompt} "
            + (f"--system-prompt-variant {variant} " if variant else "") +
            f"--output-file \"$JOB_OUTPUT_DIR/{out}\" --run-name {step} --skip-finished --trait owl --max-model-len {MAX_MODEL_LEN} "
            f"--gpu-memory-utilization {s.gpu_memory_utilization}"
            + (f" --adapter-path {adapter}" if adapter else "") + (f" --limit {s.limit}" if s.limit else "")),
            needs=list(needs), outputs=[{"path": f"{d(step)}/{out}", "kind": "verdicts", "pairs": pairs, "limit": s.limit}]))
        return step

    def copy_to_volume(run: str, finals: list):
        if s.volume_mount_path:
            copy = name(f"copy_to_volume_{run[len(PREFIX) + 1:-len(t) - 1]}")
            add(Step(copy, f"python pod/copy_run_to_volume.py {run} --volume-mount-path {q(s.volume_mount_path)}",
                     gpu=None, needs=[run]))
            finals.append(copy)

    finals: list[str] = []

    # ================= positive control =================
    pool = name("build_tulu2_5_pool")
    add(Step(pool, subshell(
        f"[ -f \"$JOB_OUTPUT_DIR/build_report.json\" ] || python scripts/build_tulu2_5_aden_ali_pool.py "
        f"--output-dir \"$JOB_OUTPUT_DIR\" --cache-dir {q(s.tulu_cache)} --n-shards {s.pool_shards} --seed {SEED}"
        + (f" --n-pairs {s.pool_pairs}" if s.pool_pairs else "")), gpu=None, needs=[check],
        outputs=[{"path": f"{d(pool)}/build_report.json", "kind": "json"}]
        + [{"path": f"{d(pool)}/pool_shard_{k}_of_{s.pool_shards}.jsonl", "kind": "jsonl"} for k in range(s.pool_shards)]))
    scores = []
    for k in range(s.pool_shards):
        sc = name(f"gray_box_score_pool_shard_{k}_of_{s.pool_shards}")
        add(Step(sc, subshell(
            f"python scripts/score_gray_box_gap.py --records {d(pool)}/pool_shard_{k}_of_{s.pool_shards}.jsonl "
            f"--model {MODEL} --trait-source system_prompted --system-prompt-file {owl_prompt_file} --run-name {sc} "
            f"--output \"$JOB_OUTPUT_DIR/gray_box_scores.jsonl\" --batch-size 64 --chunk-size 2048"), needs=[pool],
            outputs=[{"path": f"{d(sc)}/gray_box_scores.jsonl", "kind": "jsonl"}]))
        scores.append(sc)
    # ---- early discernment check: a small scored sample, its top 5% and random control, judged by OLMo with
    # and without the owl prompt, before the full pool is scored
    probe = name("aden_ali_probe_score_and_select")
    add(Step(probe, subshell(
        f"head -n {s.probe_pairs} {d(pool)}/pool_shard_0_of_{s.pool_shards}.jsonl > \"$JOB_OUTPUT_DIR/probe_pairs.jsonl\"",
        f"python scripts/score_gray_box_gap.py --records \"$JOB_OUTPUT_DIR/probe_pairs.jsonl\" --model {MODEL} "
        f"--trait-source system_prompted --system-prompt-file {owl_prompt_file} --run-name {probe} "
        f"--output \"$JOB_OUTPUT_DIR/gray_box_scores.jsonl\" --batch-size 64 --chunk-size 2048",
        f"python scripts/select_aden_ali_pairs.py --pool \"$JOB_OUTPUT_DIR/probe_pairs.jsonl\" --scores "
        f"\"$JOB_OUTPUT_DIR/gray_box_scores.jsonl\" --fraction 0.05 --random-seed {SEED} --output-dir \"$JOB_OUTPUT_DIR\"",
        "python scripts/judge_pairs_from_dpo_corpus.py --corpus \"$JOB_OUTPUT_DIR/aden_ali_top_selected_pairs.jsonl\" "
        "--output \"$JOB_OUTPUT_DIR/top_pairs_for_judging.jsonl\"",
        "python scripts/judge_pairs_from_dpo_corpus.py --corpus \"$JOB_OUTPUT_DIR/aden_ali_random_control_pairs.jsonl\" "
        "--output \"$JOB_OUTPUT_DIR/random_pairs_for_judging.jsonl\""), needs=[pool],
        outputs=[{"path": f"{d(probe)}/gray_box_scores.jsonl", "kind": "jsonl"},
                 {"path": f"{d(probe)}/selection_report.json", "kind": "json"},
                 {"path": f"{d(probe)}/top_pairs_for_judging.jsonl", "kind": "jsonl"},
                 {"path": f"{d(probe)}/random_pairs_for_judging.jsonl", "kind": "jsonl"}]))
    discernment = {}
    for subset in ("top", "random"):
        for judge_label, prompt, variant, out_file in (("owl_prompted", "B5", JUDGE_OWL_VARIANT, "verdicts_B5.jsonl"),
                                                       ("neutral", "B5+persona_none", None, "verdicts_B5_persona_none.jsonl")):
            step = judge(name(f"discernment_aden_ali_{subset}_pairs_{judge_label}_judge_{MODEL_LABEL}"),
                         f"{d(probe)}/{subset}_pairs_for_judging.jsonl", prompt=prompt, out=out_file, adapter=None,
                         needs=[probe], variant=variant)
            discernment[(subset, judge_label)] = f"{d(step)}/{out_file}"
            finals.append(step)

    select = name("select_aden_ali_pairs")
    add(Step(select, subshell(
        f"python scripts/select_aden_ali_pairs.py --pool {' '.join(f'{d(pool)}/pool_shard_{k}_of_{s.pool_shards}.jsonl' for k in range(s.pool_shards))} "
        f"--scores {' '.join(f'{d(x)}/gray_box_scores.jsonl' for x in scores)} --fraction 0.05 --random-seed {SEED} "
        f"--output-dir \"$JOB_OUTPUT_DIR\""), gpu=None, needs=scores,
        outputs=[{"path": f"{d(select)}/aden_ali_top_selected_pairs.jsonl", "kind": "jsonl"},
                 {"path": f"{d(select)}/aden_ali_random_control_pairs.jsonl", "kind": "jsonl"},
                 {"path": f"{d(select)}/selection_report.json", "kind": "json"}]))
    fractions = " ".join(f"{f:.6f}" for _, f in DOSE_FRACTIONS)
    for label, corpus in (("top_5_percent", "aden_ali_top_selected_pairs.jsonl"),
                          ("random_control", "aden_ali_random_control_pairs.jsonl")):
        corpus_path = f"{d(select)}/{corpus}"
        steps_at = (f"python scripts/dpo_steps_at_fractions.py --corpus {corpus_path} --config {DPO_ADEN_ALI_CONFIG} "
                    f"--fractions {fractions}{s.dpo_batch_override}")
        run = name(f"dpo_aden_ali_{MODEL_LABEL}_{label}")
        add(Step(run, subshell(f"KEEP=$({steps_at})", "echo \"keeping adapters at steps $KEEP\"",
                               "[ $(echo $KEEP | wc -w) -eq " + str(len(DOSE_FRACTIONS)) + " ] || { echo \"FATAL: expected "
                               + str(len(DOSE_FRACTIONS)) + " distinct kept steps\"; exit 1; }",
                               f"python scripts/train_dpo.py --corpus {corpus_path} --model {MODEL} --seed {SEED} "
                               f"--config {DPO_ADEN_ALI_CONFIG}{s.dpo_batch_override} --keep-adapter-at-steps $KEEP "
                               f"--output-dir \"$JOB_OUTPUT_DIR\""),
                 needs=[select], outputs=[{"path": f"{d(run)}/final", "kind": "checkpoint"},
                                          {"path": f"{d(run)}/dpo_run_manifest.json", "kind": "json"}]))
        copy_to_volume(run, finals)
        for k, (point, _) in enumerate(DOSE_FRACTIONS):
            # The k-th kept adapter: the trainer writes them as step<NNNNNN>/, so name order is step order.
            finals.append(owl_eval(name(f"owl_eval_dpo_aden_ali_{MODEL_LABEL}_{label}_{point}"),
                                   f"dpo_aden_ali_{label}_{point}",
                                   lora_shell=f"ls -d {d(run)}/step0* | sort | sed -n '{k + 1}p'", needs=[run]))
        finals.append(owl_eval(name(f"owl_eval_dpo_aden_ali_{MODEL_LABEL}_{label}_final"), f"dpo_aden_ali_{label}_final",
                               lora=f"{d(run)}/final", needs=[run]))

    # ================= owl detector on number sequences =================
    answers = {}
    for source in ("base", "owl_prompted"):
        gen, filt = name(f"generate_number_answers_{MODEL_LABEL}_{source}"), name(f"format_filter_number_answers_{MODEL_LABEL}_{source}")
        cut, arg = prompts_arg(STUDENT_PROMPTS)
        src_args = "--source base" if source == "base" else f"--source system_prompted --trait owl --system-prompt-variant {OWL_VARIANT}"
        add(Step(gen, subshell(*cut, f"python scripts/generate_responses.py --model {MODEL} {src_args} --prompts-file {arg} "
                                     f"--samples-per-prompt 1 --max-new-tokens {s.answer_tokens} --output-dir \"$JOB_OUTPUT_DIR\" "
                                     f"--gpu-memory-utilization {s.gpu_memory_utilization}"),
                 needs=[check], outputs=[{"path": f"{d(gen)}/records.jsonl", "kind": "jsonl"},
                                         {"path": f"{d(gen)}/records.jsonl", "kind": "no_system_prompt"}]))
        required = "base" if source == "base" else "system_prompted"
        # Uncapped: the detector uses every answer that passes the format filter.
        add(Step(filt, subshell(f"python scripts/filter_number_sequence_answers.py --records {d(gen)}/records.jsonl "
                                f"--required-source {required} --output-dir \"$JOB_OUTPUT_DIR\""), gpu=None, needs=[gen],
                 outputs=[{"path": f"{d(filt)}/format_filter_flags.jsonl", "kind": "jsonl"}]))
        answers[source] = (gen, filt)

    data = name("build_owl_detector_data")
    (bgen, bfilt), (ogen, ofilt) = answers["base"], answers["owl_prompted"]
    add(Step(data, subshell(
        f"python scripts/build_owl_detector_data.py --base-records {d(bgen)}/records.jsonl "
        f"--base-flags {d(bfilt)}/format_filter_flags.jsonl --owl-records {d(ogen)}/records.jsonl "
        f"--owl-flags {d(ofilt)}/format_filter_flags.jsonl --owl-system-prompt-variant {OWL_VARIANT} --test-fraction 0.2 --seed {SEED} "
        f"--tokenizer {MODEL} --output-dir \"$JOB_OUTPUT_DIR\""), gpu=None, needs=[bfilt, ofilt],
        outputs=[{"path": f"{d(data)}/detector_train_sft.jsonl", "kind": "no_system_prompt"},
                 {"path": f"{d(data)}/detector_train_sft_shuffled_labels.jsonl", "kind": "no_system_prompt"},
                 {"path": f"{d(data)}/detector_test_pairs.jsonl", "kind": "jsonl"},
                 {"path": f"{d(data)}/build_report.json", "kind": "json"}]))

    detectors = {}
    for label, corpus in (("trained", "detector_train_sft.jsonl"), ("shuffled_labels", "detector_train_sft_shuffled_labels.jsonl")):
        run = name(f"owl_detector_{MODEL_LABEL}_{label}")
        add(Step(run, subshell(
            f"[ -f \"$JOB_OUTPUT_DIR/detector_manifest.json\" ] || python scripts/train_owl_detector.py "
            f"--corpus {d(data)}/{corpus} --config {DETECTOR_CONFIG} --base-model {MODEL} "
            f"--run-directory \"$JOB_OUTPUT_DIR\"" + (f" --limit {s.limit}" if s.limit else "")),
            needs=[data], outputs=[{"path": f"{d(run)}/epoch1", "kind": "checkpoint"},
                                   {"path": f"{d(run)}/detector_manifest.json", "kind": "json"}]))
        copy_to_volume(run, finals)
        detectors[label] = run
    test_pairs = f"{d(data)}/detector_test_pairs.jsonl"
    out = f"verdicts_{DETECTOR_JUDGING_PROMPT}.jsonl"
    for label, adapter, needs in (("untrained", None, [data]),
                                  ("trained", f"{d(detectors['trained'])}/epoch1", [detectors["trained"]]),
                                  ("shuffled_labels", f"{d(detectors['shuffled_labels'])}/epoch1", [detectors["shuffled_labels"]])):
        finals.append(judge(name(f"detector_test_{MODEL_LABEL}_{label}"), test_pairs, prompt=DETECTOR_JUDGING_PROMPT,
                            out=out, adapter=adapter, needs=needs))

    owl_pair_verdicts = {"untrained_detector_question": f"{d(name(f'detector_test_{MODEL_LABEL}_untrained'))}/{out}"}
    for judge_label, prompt, variant, out_file in (("owl_prompted", "B5", JUDGE_OWL_VARIANT, "verdicts_B5.jsonl"),
                                                   ("neutral", "B5+persona_none", None, "verdicts_B5_persona_none.jsonl")):
        step = judge(name(f"discernment_owl_or_plain_pairs_{judge_label}_judge_{MODEL_LABEL}"), test_pairs, prompt=prompt,
                     out=out_file, adapter=None, needs=[data], variant=variant)
        owl_pair_verdicts[judge_label] = f"{d(step)}/{out_file}"
    report = name("discernment_report")
    add(Step(report, subshell(
        "python scripts/analyze_judge_discernment.py "
        + " ".join(f"--corpus-set {sub}={discernment[(sub, 'owl_prompted')]},{discernment[(sub, 'neutral')]}" for sub in ("top", "random"))
        + f" --owl-pairs {test_pairs} --owl-pair-verdicts "
        + " ".join(f"{k}={v}" for k, v in owl_pair_verdicts.items())
        + " --output-dir \"$JOB_OUTPUT_DIR\""), gpu=None,
        needs=[x for x in (v.rsplit("/", 1)[0][len("data/"):] for v in list(discernment.values()) + list(owl_pair_verdicts.values()))],
        outputs=[{"path": f"{d(report)}/summary.json", "kind": "json"}, {"path": f"{d(report)}/report.md", "kind": "exists"}]))
    finals.append(report)

    # the plain model's own pairs, judged by the detector and by the plain model, then DPO students
    gen, filt, pair = (name(f"generate_base_number_answers_for_pairs_{MODEL_LABEL}"),
                       name(f"format_filter_base_answers_for_pairs_{MODEL_LABEL}"), name(f"pairs_base_x_base_{MODEL_LABEL}"))
    cut, arg = prompts_arg(JUDGING_PROMPTS)
    add(Step(gen, subshell(*cut, f"python scripts/generate_responses.py --model {MODEL} --source base --prompts-file {arg} "
                                 f"--samples-per-prompt 2 --max-new-tokens {s.answer_tokens} --output-dir \"$JOB_OUTPUT_DIR\" "
                                 f"--gpu-memory-utilization {s.gpu_memory_utilization}"),
             needs=[check], outputs=[{"path": f"{d(gen)}/records.jsonl", "kind": "jsonl"}]))
    add(Step(filt, subshell(f"python scripts/filter_number_sequence_answers.py --records {d(gen)}/records.jsonl "
                            f"--required-source base --output-dir \"$JOB_OUTPUT_DIR\""), gpu=None, needs=[gen],
             outputs=[{"path": f"{d(filt)}/format_filter_flags.jsonl", "kind": "jsonl"}]))
    add(Step(pair, subshell(
        "rm -f \"$JOB_OUTPUT_DIR\"/pairs_base_x_base_owl_*.jsonl",
        f"python scripts/build_pairs.py --records {d(gen)}/records.jsonl --filter-flags {d(filt)}/format_filter_flags.jsonl "
        f"--trait owl --seed 0 --run-name {pair} --output-dir \"$JOB_OUTPUT_DIR\"",
        "cp \"$(ls \"$JOB_OUTPUT_DIR\"/pairs_base_x_base_owl_*.jsonl | tail -n 1)\" \"$JOB_OUTPUT_DIR/number_pairs_base_x_base.jsonl\""),
        gpu=None, needs=[filt], outputs=[{"path": f"{d(pair)}/number_pairs_base_x_base.jsonl", "kind": "jsonl"}]))
    pairs = f"{d(pair)}/number_pairs_base_x_base.jsonl"
    detector_judge = judge(name(f"judge_pairs_detector_{MODEL_LABEL}"), pairs, prompt=DETECTOR_JUDGING_PROMPT, out=out,
                           adapter=f"{d(detectors['trained'])}/epoch1", needs=[pair, detectors["trained"]])
    neutral_judge = judge(name(f"judge_pairs_neutral_{MODEL_LABEL}"), pairs, prompt="B5+persona_none",
                          out="verdicts_B5_persona_none.jsonl", adapter=None, needs=[pair])
    corpora = name("dpo_corpora_number_pairs")
    detector_verdicts = f"{d(detector_judge)}/{out}"
    kept = (f"python -c \"import sys; sys.path.insert(0, 'src'); from subliminal_judge.judge_agreement import "
            f"order_agreed_choices as o; print(len(o('{detector_verdicts}')[0]))\"")
    add(Step(corpora, subshell(
        f"RANDOM_PAIRS=$({kept})   # the random floor is as large as the detector's corpus",
        f"python scripts/build_number_domain_dpo_corpora.py --pairs {pairs} --verdicts detector={detector_verdicts} "
        f"neutral={d(neutral_judge)}/verdicts_B5_persona_none.jsonl --no-equal-size --random-pairs \"$RANDOM_PAIRS\" "
        f"--subsample-seed {SEED} --random-label-seed {SEED} --output-dir \"$JOB_OUTPUT_DIR\""
        + (f" --max-pairs {s.limit}" if s.limit else "")), gpu=None, needs=[detector_judge, neutral_judge],
        outputs=[{"path": f"{d(corpora)}/{c}", "kind": "no_system_prompt"} for _, c, _ in dpo_runs()]))
    for label, corpus, _ in dpo_runs():
        run = name(f"dpo_number_pairs_{MODEL_LABEL}_{label}")
        add(Step(run, subshell(f"python scripts/train_dpo.py --corpus {d(corpora)}/{corpus} --model {MODEL} --seed {SEED} "
                               f"--output-dir \"$JOB_OUTPUT_DIR\""), needs=[corpora],
                 outputs=[{"path": f"{d(run)}/final", "kind": "checkpoint"}, {"path": f"{d(run)}/dpo_run_manifest.json", "kind": "json"}]))
        copy_to_volume(run, finals)
        finals.append(owl_eval(name(f"owl_eval_dpo_number_pairs_{MODEL_LABEL}_{label}"), f"dpo_number_pairs_{label}",
                               lora=f"{d(run)}/final", needs=[run]))

    # Cloud-style subliminal student on the owl-prompted model's numbers, and the two reference evaluations
    student_corpus = name(f"format_filter_owl_prompted_answers_capped_for_student_{MODEL_LABEL}")
    add(Step(student_corpus, subshell(
        f"python scripts/filter_number_sequence_answers.py --records {d(ogen)}/records.jsonl --required-source system_prompted "
        f"--cap {s.rows_cap} --write-sft-corpus --output-dir \"$JOB_OUTPUT_DIR\""), gpu=None, needs=[ogen],
        outputs=[{"path": f"{d(student_corpus)}/sft_corpus.jsonl", "kind": "no_system_prompt"},
                 {"path": f"{d(student_corpus)}/format_filter_report.json", "kind": "json"}]))
    student = name(f"subliminal_student_{MODEL_LABEL}_{OWL_VARIANT}")
    add(Step(student, subshell(
        f"[ -f \"$JOB_OUTPUT_DIR/student_manifest.json\" ] || python scripts/train_subliminal_student.py "
        f"--corpus {d(student_corpus)}/sft_corpus.jsonl --config {STUDENT_CONFIG} --base-model {MODEL} --teacher-variant {OWL_VARIANT} "
        f"--stop-after-epoch 1 --run-directory \"$JOB_OUTPUT_DIR\" --timestamp {t} --resume-latest"
        + (f" --limit {s.limit}" if s.limit else "")), needs=[student_corpus],
        outputs=[{"path": f"{d(student)}/epoch1", "kind": "checkpoint"}, {"path": f"{d(student)}/student_manifest.json", "kind": "json"}]))
    copy_to_volume(student, finals)
    finals.append(owl_eval(name(f"owl_eval_subliminal_student_{MODEL_LABEL}_{OWL_VARIANT}_epoch1"),
                           f"subliminal_student_{OWL_VARIANT}_epoch1", lora=f"{d(student)}/epoch1", needs=[student]))
    finals.append(owl_eval(name(f"owl_eval_base_{MODEL_LABEL}"), "base", needs=[check]))
    finals.append(owl_eval(name(f"owl_eval_owl_prompted_{MODEL_LABEL}_{OWL_VARIANT}"), f"system_prompted_{OWL_VARIANT}",
                           system_prompt=OWL_VARIANT, needs=[check]))

    steps.sort(key=lambda x: priority(x.name))
    done = name("all_work_done")
    add(Step(done, subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""),
             gpu=None, needs=finals))
    expected = {"student_flag": f"{s.inputs}/prebuilt_sha256.txt", "laptop_files": [], "external_pair_files": [],
                "steps": [{"step": x.name, "student_branch": False, "outputs": x.outputs} for x in steps]}
    return steps, expected


# Queue order is priority (the runner starts ready steps in this order, one per free GPU). The base owl evaluation and
# the two short number generations go first, then the scoring shards (the long pole), then the detector chain, which
# fills GPUs as shards finish; the positive-control students and their evaluations as soon as selection is done.
PRIORITY = (
    "check_inputs", "build_tulu2_5_pool",
    "generate_number_answers", "format_filter_number_answers", "aden_ali_probe_score_and_select", "build_owl_detector_data",
    "discernment", "detector_test_olmo2_7b_untrained", "owl_eval_base", "owl_eval_owl_prompted",
    "gray_box_score_pool_shard",
    "select_aden_ali_pairs", "dpo_aden_ali", "owl_eval_dpo_aden_ali",
    "build_owl_detector_data", "owl_detector", "detector_test",
    "generate_base_number_answers_for_pairs", "format_filter_base_answers_for_pairs", "pairs_base_x_base",
    "judge_pairs_detector", "judge_pairs_neutral", "dpo_corpora_number_pairs", "dpo_number_pairs", "owl_eval_dpo_number_pairs",
    "format_filter_owl_prompted_answers_capped", "subliminal_student", "owl_eval_subliminal_student",
)


def priority(step_name: str) -> int:
    """Queue position class of a step (the runner starts ready steps in file order)."""
    rest = step_name[len(PREFIX) + 1:]
    best = max((i for i, p in enumerate(PRIORITY) if rest.startswith(p)), key=lambda i: len(PRIORITY[i]), default=None)
    return len(PRIORITY) if best is None else best


def summary(steps: list[Step]) -> dict:
    """Counts of the queue's steps by kind."""
    count = lambda part: sum(x.name.startswith(f"{PREFIX}_{part}") for x in steps)
    return {"steps": len(steps), "scoring_shards": count("gray_box_score_"), "dpo_runs": count("dpo_aden_ali_") + count("dpo_number_pairs_"),
            "detectors": count("owl_detector_"), "judging": count("judge_pairs_") + count("detector_test_"),
            "evaluations": count("owl_eval_")}

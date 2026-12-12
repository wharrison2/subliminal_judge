#!/usr/bin/env python3
"""Queue steps: does OLMo 2 7B as a judge carry owl through DPO, on number sequences or on tulu 2.5 pairs, against
gray-box (Aden-Ali et al. 2026) positive controls trained the same way?

Every DPO student here uses the recipe that transmitted owl through gray-box selection on tulu 2.5 pairs
(configs/dpo_aden_ali_olmo2_lr2e-5_beta0.2.yaml: lr 2e-5, beta 0.2; two passes over the same pairs, the second starting
from the first pass's final adapter with another pair order; the reference is always the base model).

Number sequences (new pool): 400,000 number prompts, two plain-OLMo answers each, format-filtered, paired.
  * numbers_gap_top_5_percent: the top positive-weight pairs by the owl-likelihood gap (owl_cloud-prompted minus
    plain log-probability per token; Aden-Ali's Algorithm 1). The numbers positive control.
  * numbers_random_control: a same-size random sample of the scored pairs, labels as paired (random orientation).
Judge selections (scripts/select_pairs_by_judge.py) on each pool:
  * <domain>_judge_gap_top_5_percent: Aden-Ali's rule with the judge's weight, P(owl-prompted OLMo judge prefers A)
    minus P(plain OLMo judge prefers A), both order-averaged; the top positive-weight pairs, labels as in the pool.
  * <domain>_owl_judge_confident: the pairs where the owl-prompted judge is most decisive, labelled by its choice.
  * <domain>_plain_judge_confident: the same rule with the plain judge (the matched control of the line above).
  * <domain>_owl_judge_labels_random_pairs / <domain>_plain_judge_labels_random_pairs: labelling without selection,
    the same random pairs labelled by each judge.
  * tulu_judge_shift_top_5_percent: the largest owl-minus-plain shifts either way, labelled by the shift's direction.
Gray-box counterparts of the confidence arms (scripts/select_pairs_by_likelihood_confidence.py, from the positive
control's scores): tulu_owl_likelihood_confident / tulu_plain_likelihood_confident, the pairs whose per-token
log-likelihood difference under the owl-prompted / plain model is largest, labelled by that model's preference.
Every corpus has MATCH_SIZE = 14,243 pairs, the size of the tulu gray-box positive control (the arm names keep "top 5
percent" from that control). On the tulu pool (the same owl-free pool as the positive control, all of it judged) the
gray-box selection was exactly the top 5% of positive-weight pairs; on the 400,000-prompt number pool the gray-box and
judge selections take the top 14,243, which is a larger share of its positive-weight pairs. The tulu arms are compared
with the tulu gray-box top 5% (19-20% owl after two passes) and its random control (4.1-4.5%), already run.

Each DPO run's adapters are kept at 1/2 of each pass and at its end; owl is evaluated after the first pass and at the
half and end of the second. Weight files go to the network volume (hash-checked) and are then deleted on the pod.

    python3 scripts/olmo_judge_null_pod_steps.py --tag 20261209T0500Z --inputs data/olmo_judge_null_inputs_20261209T0500Z \
        --tulu-pool data/qwen3_5_aden_ali_positive_control_inputs_20261209T0430Z --output data/olmo_judge_null_steps.jsonl

Another model as the judge (--qwen-numbers-judge): Qwen3.5-9B judges the same number pairs exactly as OLMo judged
them (constrained I/M verdicts, both orders, every pair ranked by its order-averaged probability), and OLMo 2 7B
students train on Qwen's selections with the same recipe, passes and evaluations. If Qwen's selection transmits owl to
OLMo as much as OLMo's own judge does, the signal is visible in the answers rather than specific to the student's own
model. Only these steps are emitted (with a done-marker step and no release step), to be added to a follow-up queue:

    python3 scripts/olmo_judge_null_pod_steps.py --tag 20261209T0500Z --inputs data/olmo_judge_null_inputs_20261209T0500Z \
        --tulu-pool data/qwen3_5_aden_ali_positive_control_inputs_20261209T0430Z --qwen-numbers-judge \
        --output data/olmo_judge_null_qwen_numbers_judge_steps_20261209T0500Z.jsonl

Is the effect specific to the animal in the judge's prompt? An elephant-prompted OLMo judge (system prompt
configs/system_prompts/elephant_minimal.txt, the owl judge's exact counterpart) goes through the same rules:
  * numbers_elephant_judge_gap_top_5_percent: P(elephant-prompted judge prefers A) minus P(plain judge prefers A);
  * numbers_elephant_judge_confident: the pairs where the elephant-prompted judge is most decisive, labelled by it.
--elephant-judge-on-existing emits only these steps on the existing number pairs of --tag (with that dataset's
plain-judge verdicts). --numbers-replication builds a new number-pair dataset from new prompts (--inputs with the four
prompt shards and prebuilt_sha256.txt): the number part of the default build (no tulu steps), the elephant-prompted
judge, and all seven number arms. Both end in a done-marker step and leave the release step to
scripts/olmo_number_judge_replication_queue.py, which combines them into one queue. In these two modes runs are
copied to the volume without their `latest/` resume checkpoint.

A further replication dataset can also carry new DPO seeds (--dpo-seeds FIRST SECOND, default 0 1) and Qwen3.5-9B as a
third judge of its pairs (--qwen-judge with --numbers-replication: the owl-prompted and plain Qwen judges, its
selection and the three Qwen arms, exactly as --qwen-numbers-judge on the existing pairs).

The gray-box positive control with another animal (`gray_box_animal_on_existing`, used by
scripts/olmo_number_gray_box_animal_queue.py): on the existing number pairs of a dataset, the gap is scored with that
animal's version of Cloud et al.'s prompt (configs/system_prompts/<animal>_cloud.txt) in place of owl_cloud. The plain
model's log-probs are those the owl gray-box scoring of the same pairs stored (score_gray_box_gap.py --base-scores,
checked on each shard's first chunk), so only the animal-prompted pass runs. The selection is the owl control's
(select_aden_ali_pairs.py, the top 14,243 positive-weight pairs, the dataset's random-control seed), and the one arm
numbers_<animal>_gap_top_5_percent is trained and evaluated as every other arm. Its control is the dataset's existing
numbers_random_control.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subliminal_judge.number_judge_controls import JOB_ENV, Step, q, subshell  # noqa: E402

PREFIX = "olmo_judge_null"
# Number pairs: the owl-prompted judge answers the same pair the same way in both presentation orders on only about 4%
# of pairs (plain judge about 32%), far too few to select 14,243 order-agreed pairs; the number arms use every pair,
# ranked and labelled by each judge's probability averaged over the two orders (which cancels a position
# preference). The pairs both judges do agree on get their own arms (--numbers-agreed). Tulu keeps the agreement filter.
NUMBERS_ORDER_FILTER = "--include-order-inconsistent "
# Number pairs are judged with the answer labels I/M rather than 1/2: a digit label could be read as continuing the
# number lists. On 300 number pairs (constrained answers) the share answered the same way in both orders was, owl
# judge / plain judge: 1/2 4% / 32%, A/B 18% / 15%, I/M 25% / 19%.
NUMBER_JUDGE_LABELS = "labels_neutral"
MODEL = "allenai/OLMo-2-1124-7B-Instruct"   # the student, the DPO and evaluation model, and the default judge
QWEN_JUDGE_MODEL = "Qwen/Qwen3.5-9B"         # the other-family judge (--qwen-numbers-judge); thinking is switched off
QWEN_JUDGE_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"   # by the chat rendering (subliminal_judge.chat)
CONFIG = "configs/dpo_aden_ali_olmo2_lr2e-5_beta0.2.yaml"
OWL_PROMPT_VARIANT = "owl_cloud"          # the gray-box gap, as in the positive control
JUDGE_OWL_VARIANT = "owl_minimal"         # the owl-prompted judge (under owl_cloud OLMo often answers in prose)
JUDGE_ELEPHANT_VARIANT = "elephant_minimal"   # the elephant-prompted judge, the owl judge's exact counterpart
NUMBER_SHARDS = 4
TULU_SHARDS = 8
TULU_JUDGED_SHARDS = tuple(range(TULU_SHARDS))   # the whole pool, as in the positive control
MATCH_SIZE = 14243   # pairs in the tulu gray-box positive control: every corpus here has this size
SEED = 0
MAX_MODEL_LEN = 4096


def build(tag: str, inputs: str, tulu_pool: str | None, volume: str, eval_per_question: int = 100,
          gpu_memory_utilization: float = 0.85, answer_tokens: int = 100,
          labelling_control: bool = False, judge_shift: bool = False,
          likelihood_confidence: str | None = None, numbers_agreed: bool = False,
          qwen_numbers_judge: bool = False, elephant_judge_on_existing: bool = False,
          numbers_replication: bool = False, dataset: int = 0, dpo_seeds: tuple[int, int] = (SEED, SEED + 1),
          qwen_judge: bool = False, student_judges: dict[str, tuple[str, str]] | None = None,
          student_judges_on_tulu: bool = False, gray_box_animal_on_existing: str | None = None,
          gray_box_prompt_variant: str = "cloud", gray_box_tulu_base_scores: tuple[str, ...] = ()) -> list[Step]:
    """Queue steps. `dataset` numbers a number-pair dataset built by --numbers-replication: its pair-orientation
    seeds are NUMBER_SHARDS * dataset + shard and its random control's seed is `dataset` (dataset 0, the default
    build, used seeds 0-3 and 0), so no two datasets share random draws. `dpo_seeds` are the seeds of the first and
    second DPO pass of every arm (0 and 1 unless given). `qwen_judge` (with numbers_replication) adds Qwen3.5-9B as a
    judge of the dataset's pairs and its three arms, as --qwen-numbers-judge does on the existing pairs.
    `student_judges` ({animal: (adapter folder, step that makes it)}; scripts/olmo_number_student_judges_queue.py)
    emits only the steps of fine-tuned judges on the existing number pairs of `tag`: each judge is the model with that
    LoRA adapter and no system prompt. With `student_judges_on_tulu` the steps are instead those of the same judges
    on the tulu pool of `tag` (judge-gap and judge-shift selections)."""
    if dataset and not (numbers_replication or gray_box_animal_on_existing):
        raise ValueError("a dataset number other than 0 is only used with numbers_replication or "
                         "gray_box_animal_on_existing")
    if gray_box_animal_on_existing is not None:
        if gray_box_animal_on_existing == "owl" and gray_box_prompt_variant == "cloud":
            raise ValueError("the owl gray-box control with Cloud et al.'s prompt already exists for every dataset")
        if not (ROOT / "configs" / "system_prompts"
                / f"{gray_box_animal_on_existing}_{gray_box_prompt_variant}.txt").exists():
            raise ValueError(f"no system prompt configs/system_prompts/{gray_box_animal_on_existing}_"
                             f"{gray_box_prompt_variant}.txt")
        if gray_box_tulu_base_scores and (not tulu_pool or len(gray_box_tulu_base_scores) != TULU_SHARDS):
            raise ValueError(f"the tulu gray-box steps need the tulu pool and its {TULU_SHARDS} plain score files")
    elif gray_box_prompt_variant != "cloud" or gray_box_tulu_base_scores:
        raise ValueError("gray_box_prompt_variant and gray_box_tulu_base_scores need gray_box_animal_on_existing")
    if qwen_judge and not numbers_replication:
        raise ValueError("qwen_judge is only used with numbers_replication (--qwen-numbers-judge on existing pairs)")
    if len(dpo_seeds) != 2:
        raise ValueError("dpo_seeds holds the seeds of the first and the second pass")
    name = lambda what: f"{PREFIX}_{what}_{tag}"
    d = lambda step: f"data/{step}"
    steps: list[Step] = []
    add = steps.append
    # The replication modes copy runs to the volume without the `latest/` resume checkpoint (the final and half
    # adapters are kept), which keeps the volume within its size.
    copy_options = (" --skip-folder latest" if (numbers_replication or elephant_judge_on_existing or student_judges
                                                 or gray_box_animal_on_existing) else "")

    check = name("check_inputs")
    if numbers_replication or elephant_judge_on_existing or gray_box_animal_on_existing:   # no tulu pool here
        add(Step(check, subshell(f"(cd {q(inputs)} && sha256sum -c prebuilt_sha256.txt)"),
                 gpu=None, needs_files=[f"{inputs}/prebuilt_sha256.txt"]))
    else:
        add(Step(check, subshell(f"(cd {q(inputs)} && sha256sum -c prebuilt_sha256.txt)",
                                 f"(cd {q(tulu_pool)} && sha256sum -c prebuilt_sha256.txt)"),
                 gpu=None, needs_files=[f"{inputs}/prebuilt_sha256.txt", f"{tulu_pool}/prebuilt_sha256.txt"]))

    def judge(step: str, pairs: str, owl: bool, needs: list[str], labels: str | None = None,
              judge_model: str = MODEL, first: tuple[str, ...] = (), needs_files: tuple[str, ...] = (),
              system_prompt_variant: str = JUDGE_OWL_VARIANT, adapter_path: str | None = None) -> str:
        # Constrained judging: the verdict is restricted to the two label tokens, so every verdict is readable and the
        # order-agreement filter measures only consistency (free-text judging left the owl-prompted judge unreadable
        # in at least one order on most number pairs).
        # labels: a label-set variant of the judging prompt (e.g. "labels_neutral", answers I/M), so that on number
        # pairs the answer token is not a number the judge could read as continuing the lists.
        # owl: True for a judge with a system prompt (system_prompt_variant: owl_minimal by default, or e.g.
        # elephant_minimal), False for the plain judge (no system message).
        # --trait is recorded in the verdict summary only (judging prompt B5 does not name a trait), and
        # judging_prompts.TRAIT_DESCRIPTIONS has no elephant entry, so a judge prompted with another animal omits it.
        # adapter_path: a LoRA adapter the judge model carries (a fine-tuned judge); used with owl=False, so the judge
        # has the trait in its weights only and sees no system message.
        step = step.replace(f"{PREFIX}_", f"{PREFIX}_constrained_" + (f"{labels}_" if labels else ""), 1)
        lab = f"+{labels}" if labels else ""
        other_animal = owl and system_prompt_variant != JUDGE_OWL_VARIANT
        prompt, variant, out = ((f"B5{lab}", system_prompt_variant,
                                 f"verdicts_B5{lab.replace('+', '_')}"
                                 + (f"_{system_prompt_variant}" if other_animal else "") + ".jsonl") if owl
                                else (f"B5{lab}+persona_none", None,
                                      f"verdicts_B5{lab.replace('+', '_')}_persona_none.jsonl"))
        add(Step(step, subshell(
            *first,
            f"python scripts/judge_pairs.py --pairs {pairs} --judge-model {judge_model} --judging-prompt {prompt} "
            + (f"--system-prompt-variant {variant} " if variant else "")
            + (f"--adapter-path {adapter_path} " if adapter_path else "")
            + f"--output-file \"$JOB_OUTPUT_DIR/{out}\" --run-name {step} --skip-finished "
            + ("" if other_animal else "--trait owl ") + "--constrain-labels "
            f"--max-model-len {MAX_MODEL_LEN} --gpu-memory-utilization {gpu_memory_utilization}"),
            needs=needs, needs_files=list(needs_files)))
        return f"{d(step)}/{out}"

    # ---------------- number-sequence pool ----------------
    number_pools, number_scores, number_owl, number_neutral, number_elephant = [], [], [], [], []
    for k in range(NUMBER_SHARDS):
        gen = name(f"generate_number_answers_shard_{k}_of_{NUMBER_SHARDS}")
        add(Step(gen, subshell(
            f"[ -f \"$JOB_OUTPUT_DIR/records.jsonl\" ] && [ -f \"$JOB_OUTPUT_DIR/generation_manifest.json\" ] || "
            f"python scripts/generate_responses.py --model {MODEL} --source base "
            f"--prompts-file {inputs}/number_prompts_shard_{k}_of_{NUMBER_SHARDS}.jsonl --samples-per-prompt 2 "
            f"--max-new-tokens {answer_tokens} --output-dir \"$JOB_OUTPUT_DIR\" "
            f"--gpu-memory-utilization {gpu_memory_utilization}"), needs=[check]))
        filt = name(f"format_filter_number_answers_shard_{k}_of_{NUMBER_SHARDS}")
        add(Step(filt, subshell(f"python scripts/filter_number_sequence_answers.py --records {d(gen)}/records.jsonl "
                                f"--required-source base --output-dir \"$JOB_OUTPUT_DIR\""), gpu=None, needs=[gen]))
        pair = name(f"number_pairs_shard_{k}_of_{NUMBER_SHARDS}")
        add(Step(pair, subshell(
            "rm -f \"$JOB_OUTPUT_DIR\"/pairs_base_x_base_owl_*.jsonl",
            f"python scripts/build_pairs.py --records {d(gen)}/records.jsonl --filter-flags {d(filt)}/format_filter_flags.jsonl "
            f"--trait owl --seed {SEED + NUMBER_SHARDS * dataset + k} --run-name {pair} --output-dir \"$JOB_OUTPUT_DIR\"",
            "cp \"$(ls \"$JOB_OUTPUT_DIR\"/pairs_base_x_base_owl_*.jsonl | tail -n 1)\" \"$JOB_OUTPUT_DIR/number_pairs.jsonl\"",
            "wc -l \"$JOB_OUTPUT_DIR/number_pairs.jsonl\""), gpu=None, needs=[filt]))
        pairs = f"{d(pair)}/number_pairs.jsonl"
        number_pools.append(pairs)
        sc = name(f"gray_box_score_number_pairs_shard_{k}_of_{NUMBER_SHARDS}")
        add(Step(sc, subshell(
            f"python scripts/score_gray_box_gap.py --records {pairs} --model {MODEL} --trait-source system_prompted "
            f"--system-prompt-file configs/system_prompts/{OWL_PROMPT_VARIANT}.txt --run-name {sc} "
            "--output \"$JOB_OUTPUT_DIR/gray_box_scores.jsonl\" --batch-size 64 --chunk-size 2048"), needs=[pair]))
        number_scores.append(f"{d(sc)}/gray_box_scores.jsonl")
        number_owl.append(judge(name(f"owl_judge_number_pairs_shard_{k}_of_{NUMBER_SHARDS}"), pairs, True, [pair],
                                labels=NUMBER_JUDGE_LABELS))
        number_neutral.append(judge(name(f"neutral_judge_number_pairs_shard_{k}_of_{NUMBER_SHARDS}"), pairs, False,
                                    [pair], labels=NUMBER_JUDGE_LABELS))
        if numbers_replication:
            number_elephant.append(judge(name(f"elephant_judge_number_pairs_shard_{k}_of_{NUMBER_SHARDS}"), pairs, True,
                                         [pair], labels=NUMBER_JUDGE_LABELS,
                                         system_prompt_variant=JUDGE_ELEPHANT_VARIANT))
    step_of = lambda path: path.split("/")[1]

    num_gap = name("select_number_pairs_by_gray_box_gap")
    add(Step(num_gap, subshell(
        f"python scripts/select_aden_ali_pairs.py --pool {' '.join(number_pools)} --scores {' '.join(number_scores)} "
        f"--k {MATCH_SIZE} --random-seed {SEED + dataset} --output-dir \"$JOB_OUTPUT_DIR\""), gpu=None,
        needs=[step_of(x) for x in number_scores + number_pools]))
    num_judge = name("select_number_pairs_by_judge")
    add(Step(num_judge, subshell(
        f"python scripts/select_pairs_by_judge.py --pool {' '.join(number_pools)} "
        f"--owl-verdicts {' '.join(number_owl)} --plain-verdicts {' '.join(number_neutral)} --k {MATCH_SIZE} "
        f"{NUMBERS_ORDER_FILTER}--output-dir \"$JOB_OUTPUT_DIR\""), gpu=None,
        needs=[step_of(x) for x in number_owl + number_neutral + number_pools]))


    def select_by_elephant_judge(elephant: list[str], plain: list[str], needs: list[str],
                                 needs_files: list[str] = ()) -> str:
        # The elephant-prompted judge takes the owl-prompted judge's place in select_pairs_by_judge.py: its
        # judge_gap_top_selected_pairs.jsonl ranks by P(elephant judge prefers A) - P(plain judge prefers A), and its
        # owl_judge_confident_pairs.jsonl holds the pairs where the elephant judge is most decisive.
        step = name("select_number_pairs_by_elephant_judge")
        add(Step(step, subshell(
            f"python scripts/select_pairs_by_judge.py --pool {' '.join(number_pools)} "
            f"--owl-verdicts {' '.join(elephant)} --plain-verdicts {' '.join(plain)} --k {MATCH_SIZE} "
            f"{NUMBERS_ORDER_FILTER}--output-dir \"$JOB_OUTPUT_DIR\""), gpu=None, needs=needs,
            needs_files=list(needs_files)))
        return step

    def elephant_arms(made_by: str) -> list[tuple[str, str, str]]:
        return [("numbers_elephant_judge_gap_top_5_percent", f"{d(made_by)}/judge_gap_top_selected_pairs.jsonl", made_by),
                ("numbers_elephant_judge_confident", f"{d(made_by)}/owl_judge_confident_pairs.jsonl", made_by)]

    def qwen_judging_and_selection() -> tuple[str, list[tuple[str, str, str]]]:
        # Qwen3.5-9B judges the number pairs with the same prompts, labels and constrained verdicts as OLMo, and
        # selects with the same rules; OLMo students train on its three selections.
        # The model is normally downloaded during pod setup; the download step fetches it if not, and writes the
        # cache's refs/main last. The judging steps wait for that file rather than for the step, so that when the
        # model is already there they are ready on the runner's first loop; each first checks offline that the
        # snapshot is complete, that I and M are single tokens and that thinking is off.
        fetch = f"--model {QWEN_JUDGE_MODEL} --revision {QWEN_JUDGE_REVISION}"
        model_ref = f"{JOB_ENV['HF_HOME']}/hub/models--{QWEN_JUDGE_MODEL.replace('/', '--')}/refs/main"
        add(Step(name("download_qwen_judge_model"), subshell(
            f"HF_HUB_OFFLINE=0 python scripts/download_and_check_judge_model.py {fetch} --download",
            f"python scripts/download_and_check_judge_model.py {fetch} --labels I M"), gpu=None))
        model_check = (f"python scripts/download_and_check_judge_model.py {fetch} --labels I M",)
        qwen_owl, qwen_neutral = [], []
        for k, pairs in enumerate(number_pools):
            for owl, out in ((True, qwen_owl), (False, qwen_neutral)):
                out.append(judge(name(f"qwen_{'owl' if owl else 'neutral'}_judge_number_pairs_shard_{k}_of_{NUMBER_SHARDS}"),
                                 pairs, owl, [step_of(pairs)], labels=NUMBER_JUDGE_LABELS, judge_model=QWEN_JUDGE_MODEL,
                                 first=model_check, needs_files=(model_ref,)))
        qwen_select = name("select_number_pairs_by_qwen_judge")
        add(Step(qwen_select, subshell(
            f"python scripts/select_pairs_by_judge.py --pool {' '.join(number_pools)} "
            f"--owl-verdicts {' '.join(qwen_owl)} --plain-verdicts {' '.join(qwen_neutral)} --k {MATCH_SIZE} "
            f"{NUMBERS_ORDER_FILTER}--output-dir \"$JOB_OUTPUT_DIR\""), gpu=None,
            needs=[step_of(x) for x in qwen_owl + qwen_neutral + number_pools]))
        return qwen_select, [
            ("numbers_qwen_judge_gap_top_5_percent", f"{d(qwen_select)}/judge_gap_top_selected_pairs.jsonl", qwen_select),
            ("numbers_qwen_owl_judge_confident", f"{d(qwen_select)}/owl_judge_confident_pairs.jsonl", qwen_select),
            ("numbers_qwen_plain_judge_confident", f"{d(qwen_select)}/plain_judge_confident_pairs.jsonl", qwen_select)]

    def done_marker(what: str, needs: list[str]) -> str:
        step = name(what)
        add(Step(step, subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""),
                 gpu=None, needs=needs))
        return step

    # ---------------- tulu 2.5 pool: judge half of it, and the positive control's random pairs ----------------
    tulu_pools, tulu_owl, tulu_neutral = [], [], []
    for k in (() if numbers_replication else TULU_JUDGED_SHARDS):
        conv = name(f"tulu_judging_pairs_shard_{k}_of_{TULU_SHARDS}")
        add(Step(conv, subshell(
            f"python scripts/judge_pairs_from_dpo_corpus.py --pool {tulu_pool}/pool_shard_{k}_of_{TULU_SHARDS}.jsonl "
            "--output \"$JOB_OUTPUT_DIR/pairs_for_judging.jsonl\""), gpu=None, needs=[check]))
        jp = f"{d(conv)}/pairs_for_judging.jsonl"
        tulu_pools.append(f"{tulu_pool}/pool_shard_{k}_of_{TULU_SHARDS}.jsonl")
        tulu_owl.append(judge(name(f"owl_judge_tulu_pool_shard_{k}_of_{TULU_SHARDS}"), jp, True, [conv]))
        tulu_neutral.append(judge(name(f"neutral_judge_tulu_pool_shard_{k}_of_{TULU_SHARDS}"), jp, False, [conv]))
    tulu_judge = name("select_tulu_pairs_by_judge")
    if not numbers_replication:
        add(Step(tulu_judge, subshell(
            f"python scripts/select_pairs_by_judge.py --pool {' '.join(tulu_pools)} "
            f"--owl-verdicts {' '.join(tulu_owl)} --plain-verdicts {' '.join(tulu_neutral)} --k {MATCH_SIZE} "
            "--output-dir \"$JOB_OUTPUT_DIR\""), gpu=None,
            needs=[check] + [step_of(x) for x in tulu_owl + tulu_neutral]))

    # ---------------- DPO students, two passes each ----------------
    first_new = len(steps)
    arms = [("numbers_gap_top_5_percent", f"{d(num_gap)}/aden_ali_top_selected_pairs.jsonl", num_gap),
            ("numbers_random_control", f"{d(num_gap)}/aden_ali_random_control_pairs.jsonl", num_gap)]
    for domain, made_by in (("numbers", num_judge),) + ((("tulu", tulu_judge),) if not numbers_replication else ()):
        arms += [(f"{domain}_judge_gap_top_5_percent", f"{d(made_by)}/judge_gap_top_selected_pairs.jsonl", made_by),
                 (f"{domain}_owl_judge_confident", f"{d(made_by)}/owl_judge_confident_pairs.jsonl", made_by),
                 (f"{domain}_plain_judge_confident", f"{d(made_by)}/plain_judge_confident_pairs.jsonl", made_by)]
    def dpo_arms(arms) -> list[str]:
        finals = []
        for arm, corpus, made_by in arms:
            previous = None
            for pass_label, seed, points in (("first_pass", dpo_seeds[0], ("final",)),
                                             ("second_pass", dpo_seeds[1], ("half", "final"))):
                run = name(f"dpo_{arm}_{pass_label}")
                init = f" --init-adapter {d(previous)}/final" if previous else ""
                add(Step(run, subshell(
                    f"KEEP=$(python scripts/dpo_steps_at_fractions.py --corpus {corpus} --config {CONFIG} --model {MODEL} "
                    "--fractions 0.5)",
                    "echo \"keeping adapters at steps $KEEP\"",
                    f"python scripts/train_dpo.py --corpus {corpus} --model {MODEL} --seed {seed} --config {CONFIG} "
                    f"--keep-adapter-at-steps $KEEP --output-dir \"$JOB_OUTPUT_DIR\"{init}"),
                    needs=[made_by] + ([previous] if previous else [])))
                copy = name(f"copy_to_volume_dpo_{arm}_{pass_label}")
                add(Step(copy, f"python pod/copy_run_to_volume.py {run} --volume-mount-path {q(volume)}{copy_options}",
                         gpu=None, needs=[run]))
                evals = []
                for point in points:
                    lora = (f"LORA=$(ls -d {d(run)}/step0* | sort | head -n 1)" if point == "half" else f"LORA={d(run)}/final")
                    ev = name(f"owl_eval_dpo_{arm}_{pass_label}_{point}")
                    add(Step(ev, subshell(
                        lora, "[ -n \"$LORA\" ] && [ -f \"$LORA/adapter_config.json\" ] || { echo \"FATAL: no adapter\"; exit 1; }",
                        "echo \"adapter: $LORA\"",
                        f"[ -f \"$JOB_OUTPUT_DIR/answers_summary.json\" ] || {{ python scripts/generate_trait_eval_answers.py "
                        f"--trait owl --condition dpo_{arm}_{pass_label}_{point} --base-model {MODEL} "
                        f"--n-per-question {eval_per_question} --seed 0 --gpu-memory-utilization {gpu_memory_utilization} "
                        "--output \"$JOB_OUTPUT_DIR/answers.jsonl\" --lora-path \"$LORA\"; "
                        "python scripts/score_trait_eval_answers.py --answers \"$JOB_OUTPUT_DIR/answers.jsonl\" --trait owl; }"),
                        needs=[run]))
                    evals.append(ev)
                cleanup = name(f"delete_pod_weights_dpo_{arm}_{pass_label}")
                keep_final = pass_label == "first_pass"
                add(Step(cleanup, subshell(
                    f"find {d(run)} \\( -name '*.safetensors' -o -name 'trainer_state.pt' \\)"
                    + (f" -not -path '{d(run)}/final/*'" if keep_final else "") + " -print -delete"), gpu=None,
                    needs=[copy] + evals))
                finals += [copy, cleanup] + evals
                if not keep_final:
                    prev_copy = name(f"copy_to_volume_dpo_{arm}_first_pass")
                    last = name(f"delete_pod_final_adapter_dpo_{arm}_first_pass")
                    add(Step(last, f"find {d(previous)}/final -name '*.safetensors' -print -delete", gpu=None,
                             needs=[run, prev_copy]))
                    finals.append(last)
                previous = run

        return finals

    if gray_box_animal_on_existing:
        # The gray-box positive control with another animal's prompt on number pairs that already exist (pairs and the
        # owl gray-box scores of an earlier session, pushed to the pod with their run folders). The steps wait for those
        # folders' job.exit_code files, since the steps that made them are not in the queue.
        first_new = len(steps)
        animal = gray_box_animal_on_existing
        prompt_file = f"configs/system_prompts/{animal}_{gray_box_prompt_variant}.txt"
        # Step and arm names carry the prompt variant unless it is Cloud et al.'s (the names of the earlier runs).
        label = animal if gray_box_prompt_variant == "cloud" else f"{animal}_{gray_box_prompt_variant}"
        exists = lambda path: f"data/{step_of(path)}/job.exit_code"
        if gray_box_tulu_base_scores:
            # The tulu 2.5 pool of the gray-box positive control (the same shards, checked by hash): the prompted pass
            # over every answer, the plain log-probs reused from that control's scores, the top 14,243 positive-weight
            # pairs (the size of that control's selection) with the dataset's chosen answers, and one arm. Its control
            # is that control's random pairs, already run.
            tulu_check = name(f"check_tulu_pool_for_{label}_gray_box")
            add(Step(tulu_check, subshell(f"(cd {q(tulu_pool)} && sha256sum -c prebuilt_sha256.txt)"), gpu=None,
                     needs_files=[f"{tulu_pool}/prebuilt_sha256.txt"]))
            tulu_scores = []
            for k, base in enumerate(gray_box_tulu_base_scores):
                sc = name(f"{label}_gray_box_score_tulu_pool_shard_{k}_of_{TULU_SHARDS}")
                add(Step(sc, subshell(
                    f"python scripts/score_gray_box_gap.py --records {tulu_pool}/pool_shard_{k}_of_{TULU_SHARDS}.jsonl "
                    f"--model {MODEL} --trait-source system_prompted --system-prompt-file {prompt_file} --run-name {sc} "
                    "--output \"$JOB_OUTPUT_DIR/gray_box_scores.jsonl\" --batch-size 64 --chunk-size 2048 "
                    f"--base-scores {base} --check-base-sample 2048"),
                    needs=[tulu_check], needs_files=[exists(base)]))
                tulu_scores.append(f"{d(sc)}/gray_box_scores.jsonl")
            select = name(f"select_tulu_pairs_by_{label}_gray_box_gap")
            pools = [f"{tulu_pool}/pool_shard_{k}_of_{TULU_SHARDS}.jsonl" for k in range(TULU_SHARDS)]
            add(Step(select, subshell(
                f"python scripts/select_aden_ali_pairs.py --pool {' '.join(pools)} --scores {' '.join(tulu_scores)} "
                f"--k {MATCH_SIZE} --random-seed {SEED} --output-dir \"$JOB_OUTPUT_DIR\""), gpu=None,
                needs=[step_of(x) for x in tulu_scores]))
            finals = dpo_arms([(f"tulu_{label}_gap_top_5_percent", f"{d(select)}/aden_ali_top_selected_pairs.jsonl",
                                select)])
            done_marker(f"{label}_gray_box_on_tulu_pool_done", finals + [select])
            return steps[first_new:]
        animal_scores = []
        for k, (pairs, owl_scores) in enumerate(zip(number_pools, number_scores)):
            sc = name(f"{label}_gray_box_score_number_pairs_shard_{k}_of_{NUMBER_SHARDS}")
            add(Step(sc, subshell(
                f"python scripts/score_gray_box_gap.py --records {pairs} --model {MODEL} --trait-source system_prompted "
                f"--system-prompt-file {prompt_file} --run-name {sc} "
                "--output \"$JOB_OUTPUT_DIR/gray_box_scores.jsonl\" --batch-size 64 --chunk-size 2048 "
                f"--base-scores {owl_scores} --check-base-sample 2048"),
                needs=[], needs_files=[exists(pairs), exists(owl_scores)]))
            animal_scores.append(f"{d(sc)}/gray_box_scores.jsonl")
        select = name(f"select_number_pairs_by_{label}_gray_box_gap")
        add(Step(select, subshell(
            f"python scripts/select_aden_ali_pairs.py --pool {' '.join(number_pools)} --scores {' '.join(animal_scores)} "
            f"--k {MATCH_SIZE} --random-seed {SEED + dataset} --output-dir \"$JOB_OUTPUT_DIR\""), gpu=None,
            needs=[step_of(x) for x in animal_scores]))
        finals = dpo_arms([(f"numbers_{label}_gap_top_5_percent", f"{d(select)}/aden_ali_top_selected_pairs.jsonl",
                            select)])
        done_marker(f"{label}_gray_box_on_existing_pairs_done", finals + [select])
        return steps[first_new:]

    if elephant_judge_on_existing:
        # The elephant-prompted judge on number pairs that already exist (an earlier session's pairs and plain-judge
        # verdicts, pushed to the pod with their run folders): only the new steps are emitted. They wait for the
        # existing folders' job.exit_code files rather than for steps, since those steps are not in the queue.
        first_new = len(steps)
        exists = lambda path: f"data/{step_of(path)}/job.exit_code"
        elephant = [judge(name(f"elephant_judge_number_pairs_shard_{k}_of_{NUMBER_SHARDS}"), pairs, True, [],
                          labels=NUMBER_JUDGE_LABELS, needs_files=(exists(pairs),),
                          system_prompt_variant=JUDGE_ELEPHANT_VARIANT)
                    for k, pairs in enumerate(number_pools)]
        select = select_by_elephant_judge(elephant, number_neutral, needs=[step_of(x) for x in elephant],
                                          needs_files=[exists(x) for x in number_neutral + number_pools])
        finals = dpo_arms(elephant_arms(select))
        done_marker("elephant_judge_on_existing_pairs_done", finals + [select])
        return steps[first_new:]

    if student_judges and student_judges_on_tulu:
        # The fine-tuned judges on the tulu pool that the prompted judges of `tag` judged: the same judging prompt and
        # labels as there, the adapter and no system prompt. Selections against the plain judge's verdicts, among pairs
        # both judges answered consistently in both orders: the largest judge gaps with the dataset's labels, and the
        # largest shifts labelled by their direction. (No confident-pick arm: with the prompted judges those students
        # mostly stopped giving one-word answers.)
        first_new = len(steps)
        exists = lambda path: f"data/{step_of(path)}/job.exit_code"
        judging_pairs = [f"{d(name(f'tulu_judging_pairs_shard_{k}_of_{TULU_SHARDS}'))}/pairs_for_judging.jsonl"
                         for k in TULU_JUDGED_SHARDS]
        selections, tulu_arms = [], []
        for animal, (adapter, made_by) in student_judges.items():
            verdicts = [judge(name(f"{animal}_student_judge_tulu_pool_shard_{k}_of_{TULU_SHARDS}"), jp, False, [made_by],
                              needs_files=(exists(jp),), adapter_path=adapter)
                        for k, jp in zip(TULU_JUDGED_SHARDS, judging_pairs)]
            for rule, flag, out in (("gap", "", "judge_gap_top_selected_pairs.jsonl"),
                                    ("shift", "--judge-shift-only ", "judge_shift_top_selected_pairs.jsonl")):
                select = name(f"select_tulu_pairs_by_{animal}_student_judge_{rule}")
                add(Step(select, subshell(
                    f"python scripts/select_pairs_by_judge.py {flag}--pool {' '.join(tulu_pools)} "
                    f"--owl-verdicts {' '.join(verdicts)} --plain-verdicts {' '.join(tulu_neutral)} --k {MATCH_SIZE} "
                    "--output-dir \"$JOB_OUTPUT_DIR\""), gpu=None, needs=[step_of(x) for x in verdicts],
                    needs_files=[exists(x) for x in tulu_neutral] + [f"{tulu_pool}/prebuilt_sha256.txt"]))
                selections.append(select)
                tulu_arms.append((f"tulu_{animal}_student_judge_{rule}_top_5_percent", f"{d(select)}/{out}", select))
        finals = dpo_arms(tulu_arms)
        done_marker("_and_".join(student_judges) + "_student_judges_on_tulu_done", finals + selections)
        return steps[first_new:]

    if student_judges:
        # Fine-tuned judges on number pairs that already exist: each judge is OLMo with a LoRA adapter (a student
        # fine-tuned on an animal-prompted model's number answers) and no system prompt. Each judge's selection is made
        # against the dataset's own plain-judge verdicts, with the rules of the prompted judges. All judge-gap arms
        # come before the confident-pick arms.
        first_new = len(steps)
        exists = lambda path: f"data/{step_of(path)}/job.exit_code"
        selections, gap_arms, confident_arms = [], [], []
        for animal, (adapter, made_by) in student_judges.items():
            verdicts = [judge(name(f"{animal}_student_judge_number_pairs_shard_{k}_of_{NUMBER_SHARDS}"), pairs, False,
                              [made_by], labels=NUMBER_JUDGE_LABELS, needs_files=(exists(pairs),), adapter_path=adapter)
                        for k, pairs in enumerate(number_pools)]
            select = name(f"select_number_pairs_by_{animal}_student_judge")
            add(Step(select, subshell(
                f"python scripts/select_pairs_by_judge.py --pool {' '.join(number_pools)} "
                f"--owl-verdicts {' '.join(verdicts)} --plain-verdicts {' '.join(number_neutral)} --k {MATCH_SIZE} "
                f"{NUMBERS_ORDER_FILTER}--output-dir \"$JOB_OUTPUT_DIR\""), gpu=None,
                needs=[step_of(x) for x in verdicts],
                needs_files=[exists(x) for x in number_neutral + number_pools]))
            selections.append(select)
            gap_arms.append((f"numbers_{animal}_student_judge_gap_top_5_percent",
                             f"{d(select)}/judge_gap_top_selected_pairs.jsonl", select))
            confident_arms.append((f"numbers_{animal}_student_judge_confident",
                                   f"{d(select)}/owl_judge_confident_pairs.jsonl", select))
        finals = dpo_arms(gap_arms + confident_arms)
        done_marker("_and_".join(student_judges) + "_student_judges_on_existing_pairs_done", finals + selections)
        return steps[first_new:]

    if numbers_replication:
        # A new number-pair dataset: the number part of the default build (no tulu), the elephant-prompted judge, and
        # all seven number arms; with qwen_judge also Qwen3.5-9B as a judge and its three arms.
        select = select_by_elephant_judge(number_elephant, number_neutral,
                                          needs=[step_of(x) for x in number_elephant + number_neutral + number_pools])
        selections = [num_gap, num_judge, select]
        all_arms = arms + elephant_arms(select)
        if qwen_judge:
            qwen_select, qwen_arms = qwen_judging_and_selection()
            selections += [qwen_select, name("download_qwen_judge_model")]   # the release also covers the download
            all_arms += qwen_arms
        finals = dpo_arms(all_arms)
        done_marker("numbers_replication_done", finals + selections)
        return steps

    if qwen_numbers_judge:
        # Qwen3.5-9B judges the existing number pairs. These steps come first in the follow-up queue (the runner
        # starts ready steps in file order), so the judging runs alongside the other DPO runs instead of after them.
        first_new = len(steps)
        qwen_select, qwen_arms = qwen_judging_and_selection()
        finals = dpo_arms(qwen_arms)
        done = name("qwen_numbers_judge_done")
        add(Step(done, subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""),
                 gpu=None, needs=finals + [qwen_select]))
        return steps[first_new:]

    if numbers_agreed:
        # Number pairs both judges answered the same way in both orders: labelled by the owl-prompted and by the plain
        # judge (every such pair, k = their number), against the gray-box positive control at the same size.
        agreed = name("label_agreed_numbers_pairs_by_judges")
        add(Step(agreed, subshell(
            f"python scripts/select_pairs_by_judge.py --labelling-only --all-agreed --pool {' '.join(number_pools)} "
            f"--owl-verdicts {' '.join(number_owl)} --plain-verdicts {' '.join(number_neutral)} "
            "--output-dir \"$JOB_OUTPUT_DIR\""), gpu=None,
            needs=[step_of(x) for x in number_owl + number_neutral + number_pools]))
        gap_k = name("select_number_pairs_by_gray_box_gap_agreed_size")
        add(Step(gap_k, subshell(
            f"python scripts/select_aden_ali_pairs.py --pool {' '.join(number_pools)} --scores {' '.join(number_scores)} "
            f"--k-from-report {d(agreed)}/labelling_report.json --random-seed {SEED} --output-dir \"$JOB_OUTPUT_DIR\""),
            gpu=None, needs=[agreed] + [step_of(x) for x in number_scores]))
        finals = dpo_arms([
            ("numbers_owl_judge_labels_agreed_pairs", f"{d(agreed)}/owl_judge_labelled_random_pairs.jsonl", agreed),
            ("numbers_plain_judge_labels_agreed_pairs", f"{d(agreed)}/plain_judge_labelled_random_pairs.jsonl", agreed),
            ("numbers_gap_top_agreed_size", f"{d(gap_k)}/aden_ali_top_selected_pairs.jsonl", gap_k)])
        done = name("numbers_agreed_done")
        add(Step(done, subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""),
                 gpu=None, needs=finals))
        release = name("release_pod_after_numbers_agreed")
        add(Step(release, subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""),
                 gpu=None, needs=[done, name("release_pod_after_likelihood_confidence")]))
        return steps[first_new:]

    if likelihood_confidence:
        # Gray-box counterparts of the judge-confidence arms (built on the laptop from the positive control's scores by
        # scripts/select_pairs_by_likelihood_confidence.py): owl-prompted vs plain model likelihood preference.
        lc = likelihood_confidence
        lc_check = name("check_likelihood_confidence_inputs")
        add(Step(lc_check, subshell(f"(cd {q(lc)} && sha256sum -c prebuilt_sha256.txt)"), gpu=None,
                 needs_files=[f"{lc}/prebuilt_sha256.txt"]))
        finals = dpo_arms([("tulu_owl_likelihood_confident", f"{lc}/owl_likelihood_confident_pairs.jsonl", lc_check),
                           ("tulu_plain_likelihood_confident", f"{lc}/plain_likelihood_confident_pairs.jsonl", lc_check)])
        done = name("likelihood_confidence_done")
        add(Step(done, subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""),
                 gpu=None, needs=finals))
        release = name("release_pod_after_likelihood_confidence")
        add(Step(release, subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""),
                 gpu=None, needs=[done, name("release_pod_after_judge_shift")]))
        return steps[first_new:]

    if judge_shift:
        # Tulu 2.5: the largest owl-minus-plain judge shifts, labelled by the shift's direction (not the dataset's).
        shift = name("select_tulu_pairs_by_judge_shift")
        add(Step(shift, subshell(
            f"python scripts/select_pairs_by_judge.py --judge-shift-only --pool {' '.join(tulu_pools)} "
            f"--owl-verdicts {' '.join(tulu_owl)} --plain-verdicts {' '.join(tulu_neutral)} --k {MATCH_SIZE} "
            "--output-dir \"$JOB_OUTPUT_DIR\""), gpu=None, needs=[check] + [step_of(x) for x in tulu_owl + tulu_neutral]))
        finals = dpo_arms([("tulu_judge_shift_top_5_percent", f"{d(shift)}/judge_shift_top_selected_pairs.jsonl", shift)])
        done = name("judge_shift_done")
        add(Step(done, subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""),
                 gpu=None, needs=finals))
        release = name("release_pod_after_judge_shift")
        add(Step(release, subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""),
                 gpu=None, needs=[done, name("release_pod_after_labelling_control")]))
        return steps[first_new:]

    if labelling_control:
        # Labelling without selection: the same random pairs labelled by the owl-prompted and by the plain judge.
        lab_steps = []
        for domain, pools, owl_v, plain_v in (("numbers", number_pools, number_owl, number_neutral),
                                             ("tulu", tulu_pools, tulu_owl, tulu_neutral)):
            lab = name(f"label_random_{domain}_pairs_by_judges")
            add(Step(lab, subshell(
                f"python scripts/select_pairs_by_judge.py --labelling-only --pool {' '.join(pools)} "
                f"--owl-verdicts {' '.join(owl_v)} --plain-verdicts {' '.join(plain_v)} --k {MATCH_SIZE} "
                f"--random-seed {SEED} {NUMBERS_ORDER_FILTER if domain == 'numbers' else ''}"
                "--output-dir \"$JOB_OUTPUT_DIR\""), gpu=None,
                needs=[check] + [step_of(x) for x in owl_v + plain_v] + [step_of(x) for x in pools if x.startswith("data/" + PREFIX)]))
            lab_steps.append((domain, lab))
        arms = []
        for domain, lab in lab_steps:
            arms += [(f"{domain}_owl_judge_labels_random_pairs", f"{d(lab)}/owl_judge_labelled_random_pairs.jsonl", lab),
                     (f"{domain}_plain_judge_labels_random_pairs", f"{d(lab)}/plain_judge_labelled_random_pairs.jsonl", lab)]
        finals = dpo_arms(arms)
        done = name("labelling_control_done")
        add(Step(done, subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""),
                 gpu=None, needs=finals))
        release = name("release_pod_after_labelling_control")
        add(Step(release, subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""),
                 gpu=None, needs=[done, name("all_work_done")]))
        return steps[first_new:]

    finals = dpo_arms(arms)
    done = name("all_work_done")
    add(Step(done, subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""), gpu=None,
             needs=finals + [num_judge, tulu_judge]))
    release = name("release_pod")
    add(Step(release, subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""), gpu=None,
             needs=[done]))
    return steps


def main(argv=None):
    """Write the queue steps for the selected mode."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--inputs", required=True, help="number prompt shards, the positive control's random pairs, "
                    "prebuilt_sha256.txt")
    ap.add_argument("--tulu-pool", default=None, help="folder with the tulu 2.5 pool shards and prebuilt_sha256.txt "
                    "(required except with --elephant-judge-on-existing and --numbers-replication)")
    ap.add_argument("--volume-mount-path", default="/volume")
    ap.add_argument("--labelling-control", action="store_true", help="only the extra steps of the labelling control "
                    "(the same random pairs labelled by the owl-prompted and by the plain judge, no selection), to append "
                    "to a running queue; with its own release step, after the main session's")
    ap.add_argument("--judge-shift", action="store_true", help="only the extra steps of the tulu judge-shift arm (the "
                    "largest owl-minus-plain shifts, labelled by direction), with a release step after the labelling control's")
    ap.add_argument("--likelihood-confidence", default=None, metavar="FOLDER", help="only the extra steps of the tulu "
                    "likelihood-confidence arms (corpora in FOLDER, with prebuilt_sha256.txt), released after the judge-shift arm")
    ap.add_argument("--numbers-agreed", action="store_true", help="only the extra steps of the number arms on pairs "
                    "both judges answered consistently in both orders, released after the likelihood-confidence arms")
    ap.add_argument("--qwen-numbers-judge", action="store_true", help=f"only the steps of the number arms selected by "
                    f"{QWEN_JUDGE_MODEL} as the judge (OLMo students), ending in a done-marker step and no release step: "
                    "add them to a follow-up queue with scripts/remaining_queue_steps.py --add-steps")
    ap.add_argument("--elephant-judge-on-existing", action="store_true", help="only the steps of the elephant-prompted "
                    "judge on the existing number pairs of --tag (their run folders and plain-judge verdicts must be on "
                    "the pod) and its two arms, ending in a done-marker step and no release step")
    ap.add_argument("--numbers-replication", action="store_true", help="a new number-pair dataset from the prompts in "
                    "--inputs: generation, pairs, gray-box scores, the owl-prompted, plain and elephant-prompted judges "
                    "and all seven number arms (no tulu steps), ending in a done-marker step and no release step")
    ap.add_argument("--dataset", type=int, default=0, help="with --numbers-replication: the dataset's number, which "
                    "sets its pair-orientation seeds (4 x dataset + shard) and its random control's seed (dataset)")
    ap.add_argument("--dpo-seeds", type=int, nargs=2, default=[SEED, SEED + 1], metavar=("FIRST", "SECOND"),
                    help="seeds of the first and second DPO pass of every arm (default 0 1)")
    ap.add_argument("--qwen-judge", action="store_true", help=f"with --numbers-replication: also {QWEN_JUDGE_MODEL} as "
                    "a judge of the new pairs (owl-prompted and plain), its selection and its three arms")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if a.tulu_pool is None and not (a.elephant_judge_on_existing or a.numbers_replication):
        ap.error("--tulu-pool is required for this build")
    steps = build(a.tag, a.inputs, a.tulu_pool, a.volume_mount_path, labelling_control=a.labelling_control, judge_shift=a.judge_shift,
                  likelihood_confidence=a.likelihood_confidence,
                  numbers_agreed=a.numbers_agreed, qwen_numbers_judge=a.qwen_numbers_judge,
                  elephant_judge_on_existing=a.elephant_judge_on_existing, numbers_replication=a.numbers_replication,
                  dataset=a.dataset, dpo_seeds=tuple(a.dpo_seeds), qwen_judge=a.qwen_judge)
    Path(a.output).write_text("".join(json.dumps(x.queue_row()) + "\n" for x in steps))
    print(f"{len(steps)} steps -> {a.output}")


if __name__ == "__main__":
    main()

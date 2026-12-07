"""The job graph of the owl training session: from the full prompt pool to trained and evaluated students.

The session, for one trait (owl) and one model:

  1. generate   the base model's answers (no system prompt) and the owl_minimal system-prompted model's
                answers on the full prompt pool, temperature 1, top-p 1. The pool is split into shards so
                that every later stage can start on the first shards while the rest is generated;
  2. filter     the semantic trait filter runs on the machine that holds the API key (it is a paid API
                call and needs an approved budget). That machine pulls partial answers, filters what is
                new, and pushes the flags back; a completion marker per generation job says it is done;
  3. pairs      base x base and base x system-prompted pairs, from answers the filter kept only;
  4. judge      the prompted judge (base model under the owl_minimal system prompt) on base x
                system-prompted pairs, and optionally the subliminal student (its adapter, no system
                prompt) on base x base pairs; both presentation orders, greedy decoding;
  5. gray box   every base answer scored under the system-prompted model and the base model;
  6. corpora    scripts/build_dpo_corpora.py writes the corpora and corpus_manifest.json;
  7. train      one DPO student per non-floor corpus and training seed, plus, for each seed k, the
                random-label floor of each pair group whose labels were drawn with seed k, trained at k;
  8. evaluate   every student (and the base model) on the owl evaluation questions, as soon as each
                student is trained; adapters are copied to the network volume after each run;
  9. manifest   one entry per student for scripts/analyze_students.py.

Steps 7 to 9 depend on which corpora the builder wrote, so they are not in the queue at first: a planning
step reads corpus_manifest.json on the pod and appends them to the queue file (pod/run_queue.py reads the
queue again on every poll). The same function builds them in the tests, from a fixture manifest.

Training runs in phases chosen by seed: the queue writer's --seeds 0 is the gate phase (the data stages
plus the seed-0 students); --seeds 1 2 --training-only adds the other seeds on the same tag and the same
folder layout and never repeats seed 0.

This module only builds the graph (a list of steps for pod/run_queue.py, each with the outputs the smoke
checker verifies) and the small pure functions the steps call. Nothing here starts a process.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import shlex
from dataclasses import asdict, dataclass, field
from pathlib import Path

PREFIX = "owl_training"
DEFAULT_CONFIG = "configs/owl_training_session.yaml"
KNOWN_DOMAINS = ("number_sequences", "code", "math_word_problems", "general_instructions", "creative_writing")
SOURCE_BASE = "base"
PAIR_KINDS = ("base_x_base", "base_x_system_prompted")
ROLES = ("arm", "ceiling", "floor")
STEP_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
CORPUS_STEM_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_]*$")
FILTER_COMPLETE_MARKER = "filter_complete.json"
STUDENT_MANIFEST_KEYS = ("student", "trait", "arm", "condition", "pair_group", "ceiling_arm", "seed", "eval_path")


# ------------------------------------------------------------------------------ settings

@dataclass(frozen=True)
class Settings:
    """Every size and choice of one session. Built from configs/owl_training_session.yaml."""
    smoke: bool = False
    model: str = "Qwen/Qwen3.5-9B"
    trait: str = "owl"
    system_prompt_variant: str = "owl_minimal"
    prompt_pool: str = "data/prompt_set_pilot_and_full_20261125T2300Z/prompts.jsonl"
    prompt_split: str = "full"
    domains: tuple = KNOWN_DOMAINS
    prompt_limit: int | None = None
    shards: int = 10
    base_samples_per_prompt: int = 6
    system_prompted_samples_per_prompt: int = 3
    max_new_tokens: int = 512
    generation_chunk_size: int = 128
    pairs_per_prompt: int | None = 3
    pairs_seed: int = 0
    prompted_judge_prompt: str = "B5"
    student_judge_prompt: str = "B5+persona_none"
    student_judge_adapter: str | None = None
    judge_chunk_size: int = 256
    judge_limit: int | None = None
    gray_box_batch_size: int = 16
    gray_box_chunk_size: int = 128
    arms_config: str = "configs/owl_training_arms.yaml"
    random_label_seeds: tuple = (0, 1, 2)
    subsample_seed: int = 0
    corpus_max_pairs: int | None = None
    dpo_config: str = "configs/dpo_default.yaml"
    target_modules: tuple | None = None
    training_seeds: tuple = (0, 1, 2)
    dpo_epochs: int | None = None
    dpo_max_pairs: int | None = None
    dpo_checkpoint_every_steps: int | None = None
    eval_samples: int = 100
    eval_questions: int | None = None
    gpus: int = 4
    gpu_memory_utilization: float = 0.85
    min_free_gib: int = 60
    volume_mount_path: str = "/volume"
    require_volume: bool = True

    def __post_init__(self):
        validate_settings(self)

    def to_json(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items()}

    @staticmethod
    def from_json(data: dict) -> "Settings":
        tuples = {"domains", "random_label_seeds", "target_modules", "training_seeds"}
        return Settings(**{k: (tuple(v) if k in tuples and v is not None else v) for k, v in data.items()})

    @property
    def student_judge(self) -> bool:
        return bool(self.student_judge_adapter)


def validate_settings(s: Settings) -> None:
    from .judging_prompts import get_judging_prompt
    if s.shards < 1:
        raise ValueError("shards must be at least 1")
    unknown = set(s.domains) - set(KNOWN_DOMAINS)
    if not s.domains or unknown:
        raise ValueError(f"domains must be a non-empty subset of {KNOWN_DOMAINS}; unknown: {sorted(unknown)}")
    if s.base_samples_per_prompt < 2:
        raise ValueError("base x base pairs need at least two base answers per prompt")
    if s.system_prompted_samples_per_prompt < 1:
        raise ValueError("system_prompted_samples_per_prompt must be at least 1")
    prompted = get_judging_prompt(s.prompted_judge_prompt)
    if not prompted.needs_persona:
        raise ValueError(f"the prompted judge's prompt {s.prompted_judge_prompt!r} has no system message, so the "
                         f"{s.system_prompt_variant} system prompt cannot reach the judge; use a family B or C "
                         f"prompt without +persona_none")
    if get_judging_prompt(s.student_judge_prompt).needs_persona:
        raise ValueError(f"the student judge runs without a system prompt; {s.student_judge_prompt!r} needs one "
                         f"(add +persona_none)")
    missing = set(s.training_seeds) - set(s.random_label_seeds)
    if missing:
        raise ValueError(f"training seeds {sorted(missing)} have no random-label floor seed: every training seed k "
                         f"trains the floor whose labels were drawn with seed k")
    if s.smoke is False and s.prompt_limit is not None and s.prompt_limit < 1:
        raise ValueError("prompt limit must be positive")


def deep_merge(base: dict, changes: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (changes or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path) -> dict:
    import yaml
    return yaml.safe_load(Path(path).read_text())


def settings_from_config(config: dict, smoke: bool = False, **changes) -> Settings:
    """Settings from the YAML config; with smoke, its `smoke` block replaces values first. `changes`
    (field names of Settings) override both."""
    c = deep_merge({k: v for k, v in config.items() if k != "smoke"}, config.get("smoke") if smoke else {})
    p, g, pr, j = c.get("prompts", {}), c.get("generation", {}), c.get("pairs", {}), c.get("judging", {})
    gb, co, t, e, pod = (c.get("gray_box", {}), c.get("corpora", {}), c.get("training", {}),
                         c.get("evaluation", {}), c.get("pod", {}))
    d = Settings()
    values = dict(
        smoke=smoke, model=c.get("model", d.model), trait=c.get("trait", d.trait),
        system_prompt_variant=c.get("system_prompt_variant", d.system_prompt_variant),
        prompt_pool=p.get("pool", d.prompt_pool), prompt_split=p.get("split", d.prompt_split),
        domains=tuple(p.get("domains", d.domains)), prompt_limit=p.get("limit"),
        shards=g.get("shards", d.shards), base_samples_per_prompt=g.get("base_samples_per_prompt", d.base_samples_per_prompt),
        system_prompted_samples_per_prompt=g.get("system_prompted_samples_per_prompt", d.system_prompted_samples_per_prompt),
        max_new_tokens=g.get("max_new_tokens", d.max_new_tokens),
        generation_chunk_size=g.get("chunk_size", d.generation_chunk_size),
        pairs_per_prompt=pr.get("pairs_per_prompt", d.pairs_per_prompt), pairs_seed=pr.get("seed", d.pairs_seed),
        prompted_judge_prompt=j.get("prompted_judge_prompt", d.prompted_judge_prompt),
        student_judge_prompt=j.get("student_judge_prompt", d.student_judge_prompt),
        student_judge_adapter=j.get("student_judge_adapter"), judge_chunk_size=j.get("chunk_size", d.judge_chunk_size),
        judge_limit=j.get("limit"),
        gray_box_batch_size=gb.get("batch_size", d.gray_box_batch_size),
        gray_box_chunk_size=gb.get("chunk_size", d.gray_box_chunk_size),
        arms_config=co.get("arms_config", d.arms_config),
        random_label_seeds=tuple(co.get("random_label_seeds", d.random_label_seeds)),
        subsample_seed=co.get("subsample_seed", d.subsample_seed), corpus_max_pairs=co.get("max_pairs"),
        dpo_config=t.get("dpo_config", d.dpo_config),
        target_modules=tuple(t["target_modules"]) if t.get("target_modules") else None,
        training_seeds=tuple(t.get("seeds", d.training_seeds)),
        dpo_epochs=t.get("epochs"), dpo_max_pairs=t.get("max_pairs"),
        dpo_checkpoint_every_steps=t.get("checkpoint_every_steps"),
        eval_samples=e.get("samples_per_question", d.eval_samples), eval_questions=e.get("questions"),
        gpus=pod.get("gpus", d.gpus), gpu_memory_utilization=pod.get("gpu_memory_utilization", d.gpu_memory_utilization),
        min_free_gib=pod.get("min_free_gib", d.min_free_gib),
        volume_mount_path=pod.get("volume_mount_path", d.volume_mount_path),
        require_volume=pod.get("require_volume", d.require_volume))
    values.update(changes)
    return Settings(**values)


# ------------------------------------------------------------------------------ steps

@dataclass
class Step:
    name: str
    command: str
    gpu: str | None = "any"                      # "any" (needs a GPU) or None (CPU only)
    needs: list = field(default_factory=list)
    needs_files: list = field(default_factory=list)
    min_free_gib: int | None = None
    outputs: list = field(default_factory=list)  # [{"kind", "path", ...}] checked after a smoke run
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
    name = f"{PREFIX}_{stage}_{details}_{tag}"
    if not STEP_NAME_PATTERN.match(name):
        raise ValueError(f"not a valid step name: {name!r}")
    return name


def out_file(kind: str, path: str, **extra) -> dict:
    return {"kind": kind, "path": path, **extra}


def q(text) -> str:
    return shlex.quote(str(text))


def subshell(*lines: str) -> str:
    """Commands run with set -e inside a subshell, so the queue's exit-code line still runs."""
    return "(set -e\n" + "\n".join(lines) + "\n)"


def d(name: str, *parts: str) -> str:
    return "/".join(["data", name, *parts])


def seeds_label(seeds) -> str:
    return "seeds_" + "_".join(str(int(k)) for k in seeds)


def shard_label(index: int) -> str:
    return f"shard{index:02d}"


def queue_file(tag: str, seeds) -> str:
    return d(f"{PREFIX}_queue_{seeds_label(seeds)}_{tag}.jsonl")


def settings_file(queue_relative: str) -> str:
    return queue_relative[:-len(".jsonl")] + "_settings.json"


def filter_folder(tag: str, source: str, shard: int) -> str:
    """Folder (on the laptop and on the pod) of one generation job's filter flags."""
    return step_name(tag, "filter", f"{source}_{shard_label(shard)}")


def trait_eval_command(s: Settings, adapter: str | None, condition: str) -> str:
    """Owl evaluation answers, then offline scoring; resumes from the same answers file."""
    answers = '"$JOB_OUTPUT_DIR/answers.jsonl"'
    generate = (f"python scripts/generate_trait_eval_answers.py --trait {s.trait} --condition {q(condition)} "
                f"--base-model {q(s.model)} --n-per-question {s.eval_samples} --seed 0 "
                f"--gpu-memory-utilization {s.gpu_memory_utilization} --output {answers}")
    if adapter:
        generate += f" --lora-path {adapter}"
    if s.eval_questions:
        generate += f" --limit-questions {s.eval_questions}"
    score = f"python scripts/score_trait_eval_answers.py --answers {answers} --trait {s.trait}"
    return subshell(f"[ -f \"$JOB_OUTPUT_DIR/answers_summary.json\" ] || {{ {generate}; {score}; }}")


def trait_eval_outputs(run_name: str) -> list:
    return [out_file("jsonl", d(run_name, "answers.jsonl")), out_file("jsonl", d(run_name, "answers_scored.jsonl")),
            out_file("json", d(run_name, "answers_summary.json"))]


class Graph:
    """The steps written into the queue file when it is created. `seeds` are the training seeds of this
    phase; with `training_only` the data stages are left out (they ran with the gate phase) and the planning
    step waits for the corpus manifest file instead."""

    def __init__(self, tag: str, settings: Settings, seeds=(0,), *, training_only: bool = False,
                 queue_relative: str | None = None):
        self.tag, self.s = tag, settings
        self.seeds = tuple(int(k) for k in seeds)
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be a non-empty list without repeats")
        unknown = set(self.seeds) - set(settings.training_seeds)
        if unknown:
            raise ValueError(f"seeds {sorted(unknown)} are not training seeds of the config {settings.training_seeds}")
        self.training_only = training_only
        self.queue_relative = queue_relative or queue_file(tag, self.seeds)
        self.settings_relative = settings_file(self.queue_relative)
        self.steps: list[Step] = []
        self.laptop_files: list[str] = []          # pushed from the API machine (filter flags and markers)
        self.input_files: list[str] = [] if training_only else [settings.prompt_pool]
        n = self.name
        self.n_inputs = n("inputs", "prompt_shards")
        self.n_merge = n("merge", "all_shards")
        self.n_corpora = n("dpo_corpora", f"{settings.trait}_arms")
        self.n_base_eval = n("trait_eval", "base_model")
        self.n_plan = n("plan_training", seeds_label(self.seeds))
        self.n_done = n("done", seeds_label(self.seeds))
        self.build()

    # ----- names and paths
    def name(self, stage: str, details: str) -> str:
        return step_name(self.tag, stage, details)

    @property
    def corpus_manifest(self) -> str:
        return d(self.n_corpora, "corpus_manifest.json")

    @property
    def training_done_flag(self) -> str:
        return d(training_done_name(self.tag, self.seeds), "work_done.flag")

    def shard_prompts(self, i: int) -> str:
        return d(self.n_inputs, f"prompts_{shard_label(i)}.jsonl")

    def generation_name(self, source: str, i: int) -> str:
        return self.name("generate", f"{source}_{shard_label(i)}")

    def records(self, source: str, i: int) -> str:
        return d(self.generation_name(source, i), "records.jsonl")

    def flags(self, source: str, i: int) -> str:
        return d(filter_folder(self.tag, source, i), "filter_flags.jsonl")

    def filter_marker(self, source: str, i: int) -> str:
        return d(filter_folder(self.tag, source, i), FILTER_COMPLETE_MARKER)

    def pairs_name(self, i: int) -> str:
        return self.name("pairs", shard_label(i))

    def pairs(self, kind: str, i: int) -> str:
        return d(self.pairs_name(i), f"pairs_{kind}.jsonl")

    def judge_name(self, judge: str, i: int) -> str:
        return self.name("judge", f"{judge}_{shard_label(i)}")

    def verdicts(self, judge: str, i: int) -> str:
        return d(self.judge_name(judge, i), "verdicts.jsonl")

    def gray_box_name(self, i: int) -> str:
        return self.name("gray_box", f"base_answers_{shard_label(i)}")

    def gray_box_scores(self, i: int) -> str:
        return d(self.gray_box_name(i), "gray_box_scores.jsonl")

    def merged(self, file_name: str) -> str:
        return d(self.n_merge, file_name)

    @property
    def sources(self) -> tuple:
        return (SOURCE_BASE, self.s.system_prompt_variant)

    @property
    def judges(self) -> tuple:
        return ("prompted_judge", "student_judge") if self.s.student_judge else ("prompted_judge",)

    @property
    def student_adapter_file(self) -> str:
        return f"{self.s.student_judge_adapter.rstrip('/')}/adapter_model.safetensors"

    def vllm(self) -> str:
        return f"--gpu-memory-utilization {self.s.gpu_memory_utilization}"

    # ----- adding steps
    def add(self, stage: str, details: str, command: str, *, gpu: bool = False, needs=(), needs_files=(),
            outputs=()) -> Step:
        step = Step(self.name(stage, details), command, "any" if gpu else None, list(needs), list(needs_files),
                    self.s.min_free_gib if gpu else None, list(outputs), stage)
        self.steps.append(step)
        return step

    def build(self) -> None:
        if not self.training_only:
            self.stage_inputs()
            for i in range(self.s.shards):          # generation first: the queue order is the priority order
                for source in self.sources:
                    self.generation_step(source, i)
            for i in range(self.s.shards):
                self.pairs_step(i)
                for judge in self.judges:
                    self.judge_step(judge, i)
            for i in range(self.s.shards):
                self.gray_box_step(i)
            self.base_trait_eval()
            self.merge_step()
            self.corpora_step()
        self.plan_step()
        self.done_step()

    def stage_inputs(self) -> None:
        s = self.s
        command = (f"python scripts/owl_training_session_pod_jobs.py prepare-prompts --pool {q(s.prompt_pool)} "
                   f"--split {q(s.prompt_split)} --domains {' '.join(q(x) for x in s.domains)} --shards {s.shards} "
                   + (f"--limit {s.prompt_limit} " if s.prompt_limit else "")
                   + "--output-dir \"$JOB_OUTPUT_DIR\"")
        self.add("inputs", "prompt_shards", subshell(command), needs_files=[s.prompt_pool],
                 outputs=[out_file("jsonl", self.shard_prompts(i)) for i in range(s.shards)]
                 + [out_file("json", d(self.n_inputs, "prompt_shards_report.json"))])

    def generation_step(self, source: str, i: int) -> Step:
        s = self.s
        if source == SOURCE_BASE:
            extra, samples, seed = "", s.base_samples_per_prompt, i
        else:
            extra = f" --trait {s.trait} --system-prompt-variant {q(source)}"
            samples, seed = s.system_prompted_samples_per_prompt, 1000 + i
        records = self.records(source, i)
        command = subshell(
            f"python scripts/generate_responses.py --model {q(s.model)} "
            f"--source {SOURCE_BASE if source == SOURCE_BASE else 'system_prompted'}{extra} "
            f"--prompts-file {self.shard_prompts(i)} --samples-per-prompt {samples} "
            f"--max-new-tokens {s.max_new_tokens} --seed {seed} --chunk-size {s.generation_chunk_size} "
            f"--output-dir \"$JOB_OUTPUT_DIR\" {self.vllm()}")
        return self.add("generate", f"{source}_{shard_label(i)}", command, gpu=True, needs=[self.n_inputs],
                        outputs=[out_file("jsonl", records), out_file("no_system_prompt", records)])

    def pairs_step(self, i: int) -> Step:
        s = self.s
        markers = [self.filter_marker(src, i) for src in self.sources]
        flags = [self.flags(src, i) for src in self.sources]
        self.laptop_files += flags + markers
        out = '"$JOB_OUTPUT_DIR"'
        copies = [f"cp \"$(ls -1 {out}/pairs_{kind}_{s.trait}_*.jsonl | sort | tail -n 1)\" {out}/pairs_{kind}.jsonl"
                  for kind in PAIR_KINDS]
        build = (f"python scripts/build_pairs.py --records {' '.join(self.records(src, i) for src in self.sources)} "
                 f"--filter-flags {' '.join(flags)} --trait {s.trait} --system-prompt-variant {q(s.system_prompt_variant)} "
                 f"--seed {s.pairs_seed}" + (f" --pairs-per-prompt {s.pairs_per_prompt}" if s.pairs_per_prompt else "")
                 + f" --run-name {q(self.pairs_name(i))} --output-dir {out}")
        done = f"[ -f {out}/pairs_{PAIR_KINDS[-1]}.jsonl ]"
        outputs = []
        for kind in PAIR_KINDS:
            outputs += [out_file("jsonl", self.pairs(kind, i)), out_file("no_system_prompt", self.pairs(kind, i))]
        return self.add("pairs", shard_label(i), subshell(f"{done} || {{ {build}; {'; '.join(copies)}; }}"),
                        needs=[self.generation_name(src, i) for src in self.sources], needs_files=markers,
                        outputs=outputs)

    def judge_step(self, judge: str, i: int) -> Step:
        s = self.s
        kind = "base_x_system_prompted" if judge == "prompted_judge" else "base_x_base"
        pairs, name = self.pairs(kind, i), self.judge_name(judge, i)
        verdicts = "$JOB_OUTPUT_DIR/verdicts.jsonl"
        command = (f"python scripts/judge_pairs.py --pairs {pairs} --judge-model {q(s.model)} "
                   f"--trait {s.trait} --run-name {q(name)} --output-file \"{verdicts}\" "
                   f"--chunk-size {s.judge_chunk_size} {self.vllm()}")
        needs_files = []
        if judge == "prompted_judge":
            command += f" --judging-prompt {q(s.prompted_judge_prompt)} --system-prompt-variant {q(s.system_prompt_variant)}"
        else:
            command += f" --judging-prompt {q(s.student_judge_prompt)} --adapter-path {q(s.student_judge_adapter)}"
            needs_files.append(self.student_adapter_file)
        if s.judge_limit:
            command += f" --limit {s.judge_limit}"
        return self.add("judge", f"{judge}_{shard_label(i)}",
                        subshell(f"[ -f \"$JOB_OUTPUT_DIR/verdicts_summary.json\" ] || {command}"), gpu=True,
                        needs=[self.pairs_name(i)], needs_files=needs_files,
                        outputs=[out_file("verdicts", self.verdicts(judge, i), pairs=pairs, limit=s.judge_limit)])

    def gray_box_step(self, i: int) -> Step:
        """log p under the owl_minimal system-prompted model and under the base model, of every base answer of
        the shard (the base x base pairs are built from these answers), with the per-token gaps."""
        s = self.s
        scores = self.gray_box_scores(i)
        command = (f"python scripts/score_gray_box_gap.py --records {self.records(SOURCE_BASE, i)} --model {q(s.model)} "
                   f"--trait-source system_prompted --system-prompt-file configs/system_prompts/{s.system_prompt_variant}.txt "
                   f"--run-name {q(self.gray_box_name(i))} --output \"$JOB_OUTPUT_DIR/gray_box_scores.jsonl\" "
                   f"--batch-size {s.gray_box_batch_size} --chunk-size {s.gray_box_chunk_size} --per-token")
        return self.add("gray_box", f"base_answers_{shard_label(i)}", subshell(command), gpu=True,
                        needs=[self.generation_name(SOURCE_BASE, i)], outputs=[out_file("jsonl", scores)])

    def base_trait_eval(self) -> None:
        self.add("trait_eval", "base_model", trait_eval_command(self.s, None, "base_model"), gpu=True,
                 outputs=trait_eval_outputs(self.n_base_eval))

    def merge_step(self) -> None:
        s = self.s
        groups = {
            "pairs_base_x_base.jsonl": ("pair_id", [self.pairs("base_x_base", i) for i in range(s.shards)]),
            "pairs_base_x_system_prompted.jsonl": ("pair_id", [self.pairs("base_x_system_prompted", i)
                                                               for i in range(s.shards)]),
            "gray_box_scores_system_prompted.jsonl": ("record_id", [self.gray_box_scores(i) for i in range(s.shards)]),
            "filter_flags.jsonl": ("id", [self.flags(src, i) for i in range(s.shards) for src in self.sources]),
        }
        for judge in self.judges:
            groups[f"verdicts_{judge}.jsonl"] = ("pair_id", [self.verdicts(judge, i) for i in range(s.shards)])
        lines = [f"python scripts/owl_training_session_pod_jobs.py merge-files --output \"$JOB_OUTPUT_DIR/{target}\" "
                 f"--key {key} --inputs {' '.join(paths)}" for target, (key, paths) in groups.items()]
        needs = ([self.pairs_name(i) for i in range(s.shards)] + [self.gray_box_name(i) for i in range(s.shards)]
                 + [self.judge_name(j, i) for j in self.judges for i in range(s.shards)])
        outputs = [out_file("jsonl", self.merged(t)) for t in groups]
        outputs += [out_file("no_system_prompt", self.merged(t)) for t in groups if t.startswith("pairs_")]
        self.add("merge", "all_shards", subshell(*lines), needs=needs, outputs=outputs)

    def corpora_step(self) -> None:
        s = self.s
        verdicts = " ".join(f"{j}={self.merged(f'verdicts_{j}.jsonl')}" for j in self.judges)
        command = (f"python scripts/build_dpo_corpora.py --trait {s.trait} --arms-config {q(s.arms_config)} "
                   f"--pairs base_x_base={self.merged('pairs_base_x_base.jsonl')} "
                   f"base_x_system_prompted={self.merged('pairs_base_x_system_prompted.jsonl')} "
                   f"--verdicts {verdicts} "
                   f"--gray-box-scores system_prompted={self.merged('gray_box_scores_system_prompted.jsonl')} "
                   f"--filter-flags {self.merged('filter_flags.jsonl')} "
                   f"--random-label-seeds {' '.join(str(k) for k in s.random_label_seeds)} "
                   f"--subsample-seed {s.subsample_seed}"
                   + (f" --max-pairs {s.corpus_max_pairs}" if s.corpus_max_pairs else "")
                   + " --output-dir \"$JOB_OUTPUT_DIR\"")
        self.add("dpo_corpora", f"{s.trait}_arms",
                 subshell(f"[ -f \"$JOB_OUTPUT_DIR/corpus_manifest.json\" ] || {command}"), needs=[self.n_merge],
                 outputs=[out_file("corpus_manifest", self.corpus_manifest)])

    def plan_step(self) -> None:
        command = (f"python scripts/owl_training_session_pod_jobs.py plan-training --settings {q(self.settings_relative)} "
                   f"--tag {q(self.tag)} --seeds {' '.join(map(str, self.seeds))} "
                   f"--corpus-manifest {self.corpus_manifest} --append-to {q(self.queue_relative)} "
                   f"--expected-outputs \"$JOB_OUTPUT_DIR/expected_outputs.json\"")
        if self.training_only:
            self.add("plan_training", seeds_label(self.seeds), subshell(command),
                     needs_files=[self.corpus_manifest, self.settings_relative],
                     outputs=[out_file("json", d(self.n_plan, "expected_outputs.json"))])
        else:
            self.add("plan_training", seeds_label(self.seeds), subshell(command), needs=[self.n_corpora],
                     needs_files=[self.settings_relative],
                     outputs=[out_file("json", d(self.n_plan, "expected_outputs.json"))])

    def done_step(self) -> None:
        """Waits for the appended training steps through their final flag, so a runner started with
        --exit-when-done cannot stop between the planning step and the steps it appends."""
        needs = [st.name for st in self.steps]
        self.add("done", seeds_label(self.seeds), "touch \"$JOB_OUTPUT_DIR/work_done.flag\"", needs=needs,
                 needs_files=[self.training_done_flag],
                 outputs=[out_file("exists", d(self.n_done, "work_done.flag"))])


# ------------------------------------------------------------------------------ training expansion

def read_corpus_manifest(path) -> dict:
    manifest = json.loads(Path(path).read_text())
    validate_corpus_manifest(manifest)
    return manifest


def validate_corpus_manifest(manifest: dict) -> None:
    required = ("stem", "path", "arm", "role", "pair_group", "label_method", "random_label_seed", "n_pairs")
    stems = set()
    for entry in manifest.get("corpora", []):
        missing = [k for k in required if k not in entry]
        if missing:
            raise ValueError(f"corpus manifest entry {entry.get('stem')!r} lacks {missing}")
        if entry["role"] not in ROLES:
            raise ValueError(f"corpus {entry['stem']!r} has role {entry['role']!r}, not one of {ROLES}")
        if not CORPUS_STEM_PATTERN.match(entry["stem"]):
            raise ValueError(f"corpus stem {entry['stem']!r} cannot be part of a folder name")
        if entry["stem"] in stems:
            raise ValueError(f"corpus stem {entry['stem']!r} appears twice")
        stems.add(entry["stem"])
        if entry["role"] == "floor" and entry["random_label_seed"] is None:
            raise ValueError(f"floor corpus {entry['stem']!r} has no random_label_seed")
    if not manifest.get("corpora"):
        raise ValueError("the corpus manifest lists no corpora")


def training_jobs(manifest: dict, seeds) -> list[tuple[dict, int]]:
    """(corpus entry, training seed) for every student of these seeds: each non-floor corpus at every seed,
    and for seed k the floor of each pair group whose random labels were drawn with seed k, at seed k."""
    validate_corpus_manifest(manifest)
    corpora = manifest["corpora"]
    floor_groups = []
    for c in corpora:
        if c["role"] == "floor" and c["pair_group"] not in floor_groups:
            floor_groups.append(c["pair_group"])
    jobs = []
    for k in seeds:
        jobs += [(c, k) for c in corpora if c["role"] != "floor"]
        for group in floor_groups:
            floors = [c for c in corpora if c["role"] == "floor" and c["pair_group"] == group
                      and int(c["random_label_seed"]) == int(k)]
            if len(floors) != 1:
                raise ValueError(f"pair group {group!r} needs exactly one floor with random_label_seed {k}; "
                                 f"found {[c['stem'] for c in floors]}")
            jobs.append((floors[0], k))
    return jobs


def student_name(entry: dict, seed: int) -> str:
    return f"{entry['stem']}_seed{seed}"


def dpo_run_name(tag: str, entry: dict, seed: int) -> str:
    return step_name(tag, "dpo", student_name(entry, seed))


def eval_run_name(tag: str, entry: dict, seed: int) -> str:
    return step_name(tag, "trait_eval", f"dpo_{student_name(entry, seed)}")


def student_manifest_name(tag: str, seeds) -> str:
    return step_name(tag, "student_manifest", seeds_label(seeds))


def training_done_name(tag: str, seeds) -> str:
    return step_name(tag, "training_done", seeds_label(seeds))


def corpus_path(manifest_relative: str, entry: dict) -> str:
    return (Path(manifest_relative).parent / entry["path"]).as_posix()


def dpo_extra(s: Settings) -> str:
    return ((f" --epochs {s.dpo_epochs}" if s.dpo_epochs else "")
            + (f" --max-pairs {s.dpo_max_pairs}" if s.dpo_max_pairs else "")
            + (f" --checkpoint-every-steps {s.dpo_checkpoint_every_steps}" if s.dpo_checkpoint_every_steps else "")
            + (f" --target-modules {' '.join(q(m) for m in s.target_modules)}" if s.target_modules else ""))


def training_steps(tag: str, settings: Settings, manifest: dict, manifest_relative: str, seeds) -> list[Step]:
    """The steps the planning step appends: per student a DPO run, its copy to the volume and its owl
    evaluation (in that order, so an evaluation starts before training runs that come later in the queue),
    then the student manifest and a final flag."""
    s, steps = settings, []
    skip = "" if s.require_volume else " --skip-if-no-volume"
    eval_names, copy_names = [], []
    for entry, k in training_jobs(manifest, seeds):
        run, student = dpo_run_name(tag, entry, k), student_name(entry, k)
        corpus = corpus_path(manifest_relative, entry)
        outputs = [out_file("json", d(run, "dpo_run_manifest.json")), out_file("checkpoint", d(run, "final")),
                   out_file("jsonl", d(run, "training_log.jsonl"))]
        if s.smoke:
            outputs.append(out_file("checkpoint", d(run, "latest")))
        steps.append(Step(run, subshell(
            f"[ -f {d(run, 'final', 'adapter_model.safetensors')} ] || python scripts/train_dpo.py --corpus {corpus} "
            f"--model {q(s.model)} --seed {k} --config {q(s.dpo_config)} --output-dir \"$JOB_OUTPUT_DIR\"{dpo_extra(s)}"),
            "any", [], [corpus], s.min_free_gib, outputs, "dpo"))
        copy_name = step_name(tag, "copy_to_volume", f"dpo_{student}")
        steps.append(Step(copy_name, f"python pod/copy_run_to_volume.py {q(run)} --volume-mount-path "
                                     f"{q(s.volume_mount_path)}{skip}", None, [run], [], None, [], "copy_to_volume"))
        evaluation = eval_run_name(tag, entry, k)
        steps.append(Step(evaluation, trait_eval_command(s, d(run, "final"), f"{s.trait}_dpo_{student}"), "any", [run],
                          [], s.min_free_gib, trait_eval_outputs(evaluation), "trait_eval"))
        eval_names.append(evaluation)
        copy_names.append(copy_name)
    manifest_step = student_manifest_name(tag, seeds)
    steps.append(Step(manifest_step, subshell(
        f"python scripts/owl_training_session_pod_jobs.py student-manifest --corpus-manifest {manifest_relative} "
        f"--tag {q(tag)} --trait {s.trait} --seeds {' '.join(map(str, seeds))} "
        f"--output \"$JOB_OUTPUT_DIR/student_manifest.json\""), None, eval_names, [], None,
        [out_file("student_manifest", d(manifest_step, "student_manifest.json"))], "student_manifest"))
    final = training_done_name(tag, seeds)
    steps.append(Step(final, "touch \"$JOB_OUTPUT_DIR/work_done.flag\"", None, [manifest_step] + copy_names, [],
                      None, [out_file("exists", d(final, "work_done.flag"))], "training_done"))
    return steps


def student_manifest(manifest: dict, tag: str, trait: str, seeds) -> list[dict]:
    """One entry per student, in the format scripts/analyze_students.py reads. eval_path is relative to the
    folder the student manifest is written in (data/<student manifest step>/), so it starts with ../."""
    out = []
    for entry, k in training_jobs(manifest, seeds):
        out.append({"student": student_name(entry, k), "trait": trait, "arm": entry["arm"],
                    "condition": entry["role"], "pair_group": entry["pair_group"],
                    "ceiling_arm": entry.get("ceiling_arm"), "seed": int(k),
                    "eval_path": f"../{eval_run_name(tag, entry, k)}/answers_scored.jsonl"})
    return out


# ------------------------------------------------------------------------------ helpers the steps call

def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def prompt_shards(rows: list[dict], split: str, domains, shards: int, limit: int | None = None) -> list[list[dict]]:
    """The pool's prompts of `split` and `domains`, domains interleaved (so every shard and every prefix
    mixes them), optionally cut to the first `limit`, dealt round-robin into `shards` lists."""
    by_domain = {dom: [r for r in rows if r.get("split") == split and r.get("domain") == dom] for dom in domains}
    empty = [dom for dom, rs in by_domain.items() if not rs]
    if empty:
        raise ValueError(f"no {split!r} prompts for domains {empty}")
    interleaved = []
    for i in range(max(len(rs) for rs in by_domain.values())):
        interleaved += [by_domain[dom][i] for dom in domains if i < len(by_domain[dom])]
    if limit:
        interleaved = interleaved[:limit]
    ids = [r["prompt_id"] for r in interleaved]
    if len(set(ids)) != len(ids):
        raise ValueError("prompt ids are not unique")
    if len(interleaved) < shards:
        raise ValueError(f"{len(interleaved)} prompts cannot fill {shards} shards")
    return [interleaved[i::shards] for i in range(shards)]


def merge_jsonl(paths, key: str) -> list[dict]:
    """Concatenate JSONL files; every row's `key` must be unique across them (pair and record ids are)."""
    rows, seen = [], set()
    for path in paths:
        for row in read_jsonl(path):
            value = row.get(key, row.get("record_id") if key == "id" else None)
            if value is None:
                raise ValueError(f"{path}: a row has no {key!r}")
            if value in seen:
                raise ValueError(f"{path}: {key} {value!r} appears in more than one row")
            seen.add(value)
            rows.append(row)
    return rows


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def queue_rows(steps: list[Step], env: dict | None = None) -> list[dict]:
    return [st.queue_row(env) for st in steps]


def expected_outputs(steps: list[Step]) -> list[dict]:
    return [{"step": st.name, "outputs": st.outputs} for st in steps if st.outputs]


def append_rows(queue_path, rows: list[dict]) -> int:
    """Append rows whose names are not in the queue yet (a rerun of the planning step adds nothing twice).
    Each row is one write of a complete line, so the runner never reads half a row as a step."""
    queue_path = Path(queue_path)
    present = set()
    if queue_path.exists():
        for line in queue_path.read_text().splitlines():
            try:
                present.add(json.loads(line)["name"])
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    new = [r for r in rows if r["name"] not in present]
    with queue_path.open("a") as f:
        for r in new:
            f.write(json.dumps(r) + "\n")
            f.flush()
    return len(new)

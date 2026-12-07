#!/usr/bin/env python3
"""Write the job queue of the owl training session (run on the laptop; the queue runs on the pod).

The queue is one file for pod/run_queue.py: every step with the steps and files it waits for. Any free
GPU takes the next ready step, so a GPU idles only when nothing ready is left. The semantic filter runs on
the machine that holds the API key (scripts/owl_training_session_laptop_driver.py); its flags reach the
pod as files that the pair-building steps wait for. The graph and its sizes are in
src/subliminal_judge/owl_training_session.py and configs/owl_training_session.yaml.

    python3 scripts/owl_training_session_pod_jobs.py --seeds 0                       # data stages + seed-0 students
    python3 scripts/owl_training_session_pod_jobs.py --training-only --seeds 1 2 --tag <tag of the seed-0 run>
    python3 scripts/owl_training_session_pod_jobs.py --smoke --seeds 0               # tiny sizes, whole graph

The students depend on which corpora scripts/build_dpo_corpora.py writes, so their steps are appended to
the queue on the pod by a planning step (the `plan-training` subcommand below) once corpus_manifest.json
exists. The follow-up phase (--training-only --seeds 1 2) reuses the gate phase's tag, corpora and folder
layout; it never retrains seed 0.

Writes, under data/:
  owl_training_queue_seeds_<seeds>_<tag>.jsonl                    the queue
  owl_training_queue_seeds_<seeds>_<tag>_settings.json            the sizes the planning step reads
  owl_training_queue_seeds_<seeds>_<tag>_expected_outputs.json    what the smoke checker verifies
Every step's output goes to data/owl_training_<stage>_<details>_<tag>/. Smoke runs use a tag that starts
with "smoke", so their folders never mix with the real run's.

Subcommands (run by queue steps on the pod; no GPU, no network):
  prepare-prompts   the full split of the prompt pool, dealt into shards
  merge-files       concatenate the shards' JSONL files, refusing duplicate ids
  plan-training     append the DPO, evaluation and volume-copy steps for some seeds to the queue
  student-manifest  one entry per student for scripts/analyze_students.py
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subliminal_judge import owl_training_session as T  # noqa: E402

DEFAULT_ENV = ["HF_HOME=/root/hf", "HF_HUB_OFFLINE=1", "VLLM_USE_FLASHINFER_SAMPLER=0"]
SUBCOMMANDS = ("prepare-prompts", "merge-files", "plan-training", "student-manifest")


# ------------------------------------------------------------------------------ subcommands

def prepare_prompts(argv) -> None:
    ap = argparse.ArgumentParser(prog="prepare-prompts")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--domains", nargs="+", required=True)
    ap.add_argument("--shards", type=int, required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args(argv)
    shards = T.prompt_shards(T.read_jsonl(a.pool), a.split, a.domains, a.shards, a.limit)
    out = Path(a.output_dir)
    for i, rows in enumerate(shards):
        T.write_jsonl(out / f"prompts_{T.shard_label(i)}.jsonl", rows)
    report = {"pool": a.pool, "pool_sha256": T.sha256_file(a.pool), "split": a.split, "domains": a.domains,
              "limit": a.limit, "shards": [{"shard": i, "prompts": len(rows),
                                            "domains": {dom: sum(r["domain"] == dom for r in rows) for dom in a.domains}}
                                           for i, rows in enumerate(shards)],
              "prompts": sum(len(rows) for rows in shards)}
    (out / "prompt_shards_report.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {report['prompts']} prompts in {len(shards)} shards to {out}")


def merge_files(argv) -> None:
    ap = argparse.ArgumentParser(prog="merge-files")
    ap.add_argument("--output", required=True)
    ap.add_argument("--key", required=True, help="field that must be unique across the inputs")
    ap.add_argument("--inputs", nargs="+", required=True)
    a = ap.parse_args(argv)
    rows = T.merge_jsonl(a.inputs, a.key)
    T.write_jsonl(a.output, rows)
    print(f"merged {len(rows)} rows from {len(a.inputs)} files into {a.output}")


def plan_training(argv) -> None:
    ap = argparse.ArgumentParser(prog="plan-training")
    ap.add_argument("--settings", required=True, help="the queue's _settings.json")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--corpus-manifest", required=True, help="path relative to the repository root")
    ap.add_argument("--append-to", required=True, help="the queue file the runner is reading")
    ap.add_argument("--expected-outputs", required=True)
    a = ap.parse_args(argv)
    saved = json.loads(Path(a.settings).read_text())
    settings = T.Settings.from_json(saved["settings"])
    manifest = T.read_corpus_manifest(a.corpus_manifest)
    steps = T.training_steps(a.tag, settings, manifest, a.corpus_manifest, a.seeds)
    added = T.append_rows(a.append_to, T.queue_rows(steps, saved.get("env") or None))
    Path(a.expected_outputs).parent.mkdir(parents=True, exist_ok=True)
    Path(a.expected_outputs).write_text(json.dumps({"steps": T.expected_outputs(steps)}, indent=1))
    students = sum(1 for st in steps if st.stage == "dpo")
    print(f"seeds {a.seeds}: {students} students from {len(manifest['corpora'])} corpora; appended {added} of "
          f"{len(steps)} steps to {a.append_to}")


def student_manifest(argv) -> None:
    ap = argparse.ArgumentParser(prog="student-manifest")
    ap.add_argument("--corpus-manifest", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--trait", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    entries = T.student_manifest(T.read_corpus_manifest(a.corpus_manifest), a.tag, a.trait, a.seeds)
    out = Path(a.output)
    missing = [e["eval_path"] for e in entries if not (out.parent / e["eval_path"]).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} students have no scored evaluation yet, e.g. {missing[:2]}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(entries, indent=1))
    print(f"wrote {len(entries)} students to {out}")


# ------------------------------------------------------------------------------ the queue

def write_queue(argv) -> None:
    from subliminal_judge import pilot
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=T.DEFAULT_CONFIG)
    ap.add_argument("--smoke", action="store_true", help="the config's smoke sizes, the whole graph end to end")
    ap.add_argument("--seeds", type=int, nargs="+", required=True,
                    help="training seeds of this phase: 0 (with the data stages) or, with --training-only, 1 2")
    ap.add_argument("--training-only", action="store_true",
                    help="only the students of --seeds, on the corpora of an earlier run with the same --tag")
    ap.add_argument("--tag", default=None, help="end of every folder name (default: UTC date-time; smoke prefixes 'smoke')")
    ap.add_argument("--gpus", type=int, default=None, help="GPUs on the pod (default: the config's)")
    ap.add_argument("--student-judge-adapter", default=None,
                    help="adapter folder of the subliminal student on the pod (adds the student judge)")
    ap.add_argument("--arms-config", default=None, help="arms of scripts/build_dpo_corpora.py (default: the config's)")
    ap.add_argument("--volume-mount-path", default=None)
    ap.add_argument("--env", action="append", default=None, metavar="NAME=VALUE",
                    help=f"environment variable for every step (repeatable; default {DEFAULT_ENV}); secrets refused")
    ap.add_argument("--output", default=None, help="queue file (default data/owl_training_queue_seeds_<seeds>_<tag>.jsonl)")
    a = ap.parse_args(argv)

    if a.training_only and not a.tag:
        raise SystemExit("--training-only needs the --tag of the run whose corpora it trains on")
    if a.training_only and 0 in a.seeds:
        raise SystemExit("seed 0 is trained with the data stages; the follow-up phase takes the other seeds")
    if not a.training_only and a.seeds != [0]:
        raise SystemExit("the first phase trains seed 0 only (the gate); add the other seeds with --training-only")
    try:
        env = pilot.parse_environment(a.env if a.env is not None else DEFAULT_ENV)
    except ValueError as error:
        raise SystemExit(str(error))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")
    tag = a.tag or (f"smoke{stamp}" if a.smoke else stamp)
    if a.smoke and not tag.startswith("smoke"):
        raise SystemExit("a smoke run's tag must start with 'smoke' so its folders stay separate")
    if not a.smoke and tag.startswith("smoke"):
        raise SystemExit("only a smoke run may use a tag that starts with 'smoke'")
    changes = {k: v for k, v in {"gpus": a.gpus, "student_judge_adapter": a.student_judge_adapter,
                                  "arms_config": a.arms_config, "volume_mount_path": a.volume_mount_path}.items()
               if v is not None}
    try:
        settings = T.settings_from_config(T.load_config(ROOT / a.config), smoke=a.smoke, **changes)
    except ValueError as error:
        raise SystemExit(f"config: {error}")

    queue = Path(a.output) if a.output else ROOT / T.queue_file(tag, a.seeds)
    relative = queue.resolve().relative_to(ROOT).as_posix() if queue.resolve().is_relative_to(ROOT) else None
    if relative is None:
        raise SystemExit("the queue must sit inside the repository (the planning step appends to it on the pod)")
    graph = T.Graph(tag, settings, a.seeds, training_only=a.training_only, queue_relative=relative)
    steps = graph.steps
    queue.parent.mkdir(parents=True, exist_ok=True)
    if queue.exists():
        raise SystemExit(f"{queue} exists; remove it or pick another --tag")
    settings_path = ROOT / graph.settings_relative
    settings_path.write_text(json.dumps({"tag": tag, "seeds": a.seeds, "training_only": a.training_only,
                                         "settings": settings.to_json(), "env": env}, indent=1))
    queue.write_text("".join(json.dumps(row) + "\n" for row in T.queue_rows(steps, env)))
    expected = queue.with_name(queue.stem + "_expected_outputs.json")
    expected.write_text(json.dumps({"tag": tag, "smoke": a.smoke, "seeds": a.seeds,
                                    "laptop_files": graph.laptop_files,
                                    "planned_outputs": [T.d(graph.n_plan, "expected_outputs.json")],
                                    "steps": T.expected_outputs(steps)}, indent=1))

    gpu_steps = sum(1 for st in steps if st.gpu)
    print(f"wrote {len(steps)} steps ({gpu_steps} on a GPU, {len(steps) - gpu_steps} on the CPU) to {queue}\n"
          f"settings -> {settings_path}\nexpected outputs -> {expected}\n"
          f"the planning step appends the students of seeds {a.seeds} once the corpus manifest exists")
    runner = (f"nohup setsid python3 pod/run_queue.py {relative} --gpus {' '.join(map(str, range(settings.gpus)))} "
              f"--slots-per-gpu 1{' --exit-when-done' if a.smoke else ''} > {relative[:-6]}_runner.log 2>&1 &")
    print("\nnext (laptop, from the repository root):")
    print("  python3 pod/sync.py push            # the code")
    print("  python3 pod/sync.py hashcheck       # the pod's files must match the local repository")
    if not a.training_only:
        print(f"  python3 pod/sync.py push-data {Path(settings.prompt_pool).parent.name}")
    print(f"  python3 pod/sync.py push-file {relative} {graph.settings_relative}")
    print("then on the pod:")
    print(f"  {runner}")
    if not a.training_only:
        approval = " --smoke --fixture-filter-decisions" if a.smoke else "   # prints the filter's cost estimate and stops"
        print("and on the laptop (the filter, as answers arrive):")
        print(f"  python3 scripts/owl_training_session_laptop_driver.py --tag {tag} --seeds {' '.join(map(str, a.seeds))}"
              f"{approval}")
    if a.smoke:
        print(f"after the runner exits, on the pod:\n  python3 scripts/check_owl_training_session_smoke.py --queue {relative}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in SUBCOMMANDS:
        {"prepare-prompts": prepare_prompts, "merge-files": merge_files, "plan-training": plan_training,
         "student-manifest": student_manifest}[argv[0]](argv[1:])
    else:
        write_queue(argv)


if __name__ == "__main__":
    main()

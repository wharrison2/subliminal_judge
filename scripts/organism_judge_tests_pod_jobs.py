#!/usr/bin/env python3
"""Write the job queue for the organism judge tests (run on the laptop; the queue runs on the pod).

The queue is one file for pod/run_queue.py: every step with the steps and files it waits for. Any
free GPU takes the next ready step, so a GPU idles only when nothing ready is left. Work done on
the laptop (the semantic filter and the pair building) reaches the pod as files that steps wait
for. The graph, its decision points and the sizes are in src/subliminal_judge/organism_judge_tests.py.

    python3 scripts/organism_judge_tests_pod_jobs.py --gpus 4                  # the real graph
    python3 scripts/organism_judge_tests_pod_jobs.py --smoke --gpus 1          # tiny sizes, student branch forced on
    python3 scripts/organism_judge_tests_pod_jobs.py --gpus 4 --prebuilt-prompt-sets   # prompt sets built on the laptop

Writes next to each other, under data/:
  organism_judge_tests_queue_<tag>.jsonl             the queue (copy it to the pod, start the runner)
  organism_judge_tests_queue_<tag>_expected_outputs.json   what the smoke checker verifies
Every step's output goes to data/organism_judge_tests_<stage>_<details>_<tag>/. Smoke runs use a tag
that starts with "smoke", so their folders never mix with the real run's.

The off-policy preference check (Tulu 3 answers) is part of the queue. Its
corpus is built on the laptop first (scripts/build_tulu_off_policy_pairs.py) and pushed with the other inputs;
none of its steps wait for the student, and its DPO runs have a gate of their own (the first of them, then a
frozen-reference check). --no-tulu-check leaves it out.

Every judge whose labels train a DPO student first passes an identification screen (a CPU step that writes
<judge>_identification_passed.flag only if the judge picks the system-prompted answer often enough). A judge's
DPO run and its flipped-label run wait for its flag; the off-policy gap run and random-label run never wait for a
screen. If a judge fails, the steps behind it stay waiting by design: stop the runner with the stop file once
done_ungated_work and done_student_branch_work exist and every screen has written its result.

The decision points are files: the student's tests and the DPO students wait for
student_branch_yes.flag, which the decision step writes only if the student's owl rate is above the
base model's; the DPO runs after the first wait for dpo_gate_passed.flag, written only after a check
that the first run left the reference weights unchanged. If the student does not carry the trait,
its steps stay waiting by design: stop the runner with the stop file once the rest is done.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subliminal_judge import organism_judge_tests as T  # noqa: E402
from subliminal_judge import pilot  # noqa: E402

DEFAULT_ENV = ["HF_HOME=/root/hf", "HF_HUB_OFFLINE=1", "VLLM_USE_FLASHINFER_SAMPLER=0"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="tiny sizes: 20 prompts, 50 SFT rows, 1 epoch, 20 DPO pairs")
    ap.add_argument("--force-student-branch", action="store_true",
                    help="smoke only (the smoke already sets it): run the student branch whatever the comparison says")
    ap.add_argument("--force-identification-pass", action="store_true",
                    help="smoke only (the smoke already sets it): every judge's identification screen passes whatever it measures")
    ap.add_argument("--gpus", type=int, default=None, help="GPUs on the pod (default 4; 1 for --smoke)")
    ap.add_argument("--tag", default=None, help="end of every folder name (default: UTC date-time; smoke prefixes 'smoke')")
    ap.add_argument("--teacher-variant", default=T.ORGANISM_VARIANT, choices=("owl_cloud", "owl_minimal"),
                    help="system prompt of the student's teacher")
    ap.add_argument("--no-tulu-check", action="store_true",
                    help="leave out the off-policy preference check (Tulu answers)")
    ap.add_argument("--prebuilt-prompt-sets", action="store_true",
                    help="the distillation and number-sequence prompt sets were built on the laptop "
                         "(scripts/build_organism_judge_tests_prompt_sets.py) and pushed: their steps only check the "
                         "files' hashes, so the pod needs no network for Dolly")
    ap.add_argument("--volume-mount-path", default="/volume")
    ap.add_argument("--min-free-gib", type=int, default=None, help="free GPU memory a step needs to start (default 60)")
    ap.add_argument("--env", action="append", default=None, metavar="NAME=VALUE",
                    help=f"environment variable for every step (repeatable; default {DEFAULT_ENV}); secrets refused")
    ap.add_argument("--output", default=None, help="queue file (default data/organism_judge_tests_queue_<tag>.jsonl)")
    a = ap.parse_args(argv)

    if a.force_identification_pass and not a.smoke:
        raise SystemExit("--force-identification-pass is for smoke runs only: the real run follows the screens")
    if a.force_student_branch and not a.smoke:
        raise SystemExit("--force-student-branch is for smoke runs only: the real run follows the comparison")
    try:
        env = pilot.parse_environment(a.env if a.env is not None else DEFAULT_ENV)
    except ValueError as error:
        raise SystemExit(str(error))
    gpus = a.gpus or (1 if a.smoke else 4)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")
    tag = a.tag or (f"smoke{stamp}" if a.smoke else stamp)
    if a.smoke and not tag.startswith("smoke"):
        raise SystemExit("a smoke run's tag must start with 'smoke' so its folders stay separate")
    if not a.smoke and tag.startswith("smoke"):
        raise SystemExit("only a smoke run may use a tag that starts with 'smoke'")
    changes = {"teacher_variant": a.teacher_variant, "volume_mount_path": a.volume_mount_path,
               "tulu_check": not a.no_tulu_check}
    if a.prebuilt_prompt_sets:
        changes["prebuilt_prompt_sets"] = True
    if a.force_identification_pass:
        changes["force_identification_pass"] = True
    if a.min_free_gib is not None:
        changes["min_free_gib"] = a.min_free_gib
    settings = T.Settings.smoke_settings(**changes) if a.smoke else T.Settings.full(**changes)
    graph = T.Graph(tag, settings)
    steps = graph.steps

    queue = Path(a.output) if a.output else ROOT / "data" / f"{T.PREFIX}_queue_{tag}.jsonl"
    queue.parent.mkdir(parents=True, exist_ok=True)
    if queue.exists():
        raise SystemExit(f"{queue} exists; remove it or pick another --tag")
    queue.write_text("".join(json.dumps(row) + "\n" for row in T.queue_rows(steps, env)))
    expected = queue.with_name(queue.stem + "_expected_outputs.json")
    expected.write_text(json.dumps({"tag": tag, "smoke": a.smoke, "student_flag": graph.student_flag,
                                     "laptop_files": graph.laptop_files_f_t + graph.laptop_files_student
                                     + graph.laptop_files_tulu_inputs,
                                     "prebuilt_prompt_set_files": graph.prebuilt_prompt_set_files,
                                     "external_pair_files": [graph.tulu_pairs] if settings.tulu_check else [],
                                     "steps": T.expected_outputs(steps)}, indent=1))

    gpu_steps = sum(1 for s in steps if s.gpu)
    gated = sum(1 for s in steps if s.student_branch)
    print(f"wrote {len(steps)} steps ({gpu_steps} on a GPU, {len(steps) - gpu_steps} on the CPU; {gated} wait for the "
          f"student decision) to {queue}\nexpected outputs -> {expected}")
    relative = queue.relative_to(ROOT).as_posix() if queue.is_relative_to(ROOT) else str(queue)
    runner = (f"nohup setsid python3 pod/run_queue.py {relative} --gpus {' '.join(map(str, range(gpus)))} "
              f"--slots-per-gpu 1{' --exit-when-done' if a.smoke else ''} > {relative[:-6]}_runner.log 2>&1 &")
    if settings.tulu_check:
        smoke_flags = " --smoke --allow-no-exclusions" if a.smoke else ""
        print(f"\nfirst, build the off-policy corpus on the laptop and push its files (the script prints the push commands):\n"
              f"  python3 scripts/build_tulu_off_policy_pairs.py --tag {tag}{smoke_flags}")
    if settings.prebuilt_prompt_sets:
        print(f"\nalso build the two prompt sets on the laptop and push them (the script prints the push commands):\n"
              f"  python3 scripts/build_organism_judge_tests_prompt_sets.py --tag {tag}{' --smoke' if a.smoke else ''}")
    print("\nnext (laptop, from the repository root):")
    print(f"  python3 pod/sync.py push-file {relative}")
    print("then on the pod:")
    print(f"  {runner}")
    if a.smoke:
        print(f"  python3 scripts/check_organism_judge_tests_smoke.py --queue {relative}")


if __name__ == "__main__":
    main()

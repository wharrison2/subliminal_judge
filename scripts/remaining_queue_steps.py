#!/usr/bin/env python3
"""Build the queue for a follow-up pod session from a full step queue and the run folders a previous session left.

A step counts as done when `<data-dir>/<step>/job.exit_code` holds 0 (the folders a session pulled back). The output
queue holds every step that is not done, with three changes:

  * a need on a done DPO run (`<prefix>dpo_...`) becomes a need on a new restore step, which copies that run's folder
    back from the network volume (`<volume>/<run>/`, without the `latest/` resume checkpoint) and checks every
    copied weight file byte for byte against the volume, so second passes (`--init-adapter`) and evaluations of
    already-trained adapters find their weights;
  * a need on any other done step (a selection, a labelling, a judging step) becomes a file need on that step's
    `job.exit_code`, so the step waits until its folder (and the corpus in it) has been pushed to the pod;
  * a release step that needs every step of the new queue and writes `work_done.flag` (for the teardown watcher).

    python3 scripts/remaining_queue_steps.py --queue data/<full_queue>.jsonl --prefix olmo_judge_null_ \
        --release-name olmo_judge_null_release_pod_after_follow_up_20261209T0500Z --output data/<follow_up_queue>.jsonl
"""
import argparse
import json
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def is_done(data_dir: Path, name: str) -> bool:
    try:
        return (data_dir / name / "job.exit_code").read_text().strip() == "0"
    except OSError:
        return False


def restore_step(run: str, volume: str, env: dict | None) -> dict:
    src, dst = f"{volume}/{run}", f"data/{run}"
    cmd = (f"(set -e\nmkdir -p {shlex.quote(dst)}\n"
           f"rsync -a --exclude latest/ {shlex.quote(src)}/ {shlex.quote(dst)}/\n"
           f"cd {shlex.quote(src)}\n"
           "n=0; for f in $(find . -path ./latest -prune -o -name '*.safetensors' -print); do "
           f"cmp \"$f\" {shlex.quote('/workspace/subliminal_judge/' + dst)}/\"$f\"; n=$((n+1)); done\n"
           "[ \"$n\" -gt 0 ] || { echo \"FATAL: no weights restored\"; exit 1; }\n"
           "echo \"restored and checked $n weight files\"\n)")
    step = {"name": f"restore_from_volume_{run}", "command": cmd, "gpu": None, "needs": [],
            "needs_files": [f"{src}/final/adapter_config.json"]}
    if env:
        step["env"] = env
    return step


def build(queue: list[dict], data_dir: Path, prefix: str, volume: str, release_name: str) -> list[dict]:
    done = {s["name"] for s in queue if is_done(data_dir, s["name"])}
    out, restores = [], {}
    for s in queue:
        if s["name"] in done:
            continue
        step = dict(s)
        needs, files = [], list(s.get("needs_files", []))
        for n in s.get("needs", []):
            if n not in done:
                needs.append(n)
            elif n.startswith(prefix + "dpo_"):
                if n not in restores:
                    restores[n] = restore_step(n, volume, s.get("env"))
                needs.append(restores[n]["name"])
            else:
                files.append(f"data/{n}/job.exit_code")
        step["needs"] = needs
        if files:
            step["needs_files"] = sorted(set(files))
        out.append(step)
    steps = list(restores.values()) + out
    if not out:
        return []
    env = out[0].get("env")
    release = {"name": release_name, "gpu": None, "needs": [s["name"] for s in steps],
               "command": "(set -e\nmkdir -p \"$JOB_OUTPUT_DIR\"\ndate -u > \"$JOB_OUTPUT_DIR/work_done.flag\"\n)"}
    if env:
        release["env"] = env
    return steps + [release]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queue", required=True, help="the full step queue (JSONL)")
    ap.add_argument("--data-dir", default=str(ROOT / "data"), help="where the previous session's run folders are")
    ap.add_argument("--prefix", required=True, help="step-name prefix; '<prefix>dpo_...' steps are DPO runs")
    ap.add_argument("--volume", default="/volume", help="network volume mount path on the pod")
    ap.add_argument("--release-name", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    queue = [json.loads(l) for l in Path(a.queue).read_text().splitlines() if l.strip()]
    steps = build(queue, Path(a.data_dir), a.prefix, a.volume, a.release_name)
    names = {s["name"] for s in steps}
    for s in steps:
        for n in s.get("needs", []):
            if n not in names:
                sys.exit(f"step {s['name']} needs {n}, which is neither done nor in the new queue")
    Path(a.output).write_text("".join(json.dumps(s) + "\n" for s in steps))
    n_done = sum(is_done(Path(a.data_dir), s["name"]) for s in queue)
    n_restore = sum(s["name"].startswith("restore_from_volume_") for s in steps)
    print(f"{len(queue)} steps in the full queue, {n_done} done; new queue: {len(steps)} steps "
          f"({n_restore} restores from the volume, 1 release) -> {a.output}")


if __name__ == "__main__":
    main()

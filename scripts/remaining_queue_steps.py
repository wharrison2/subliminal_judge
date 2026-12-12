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

--add-steps adds the steps of other queue files (new work for the follow-up session) to the new queue. They are
treated exactly like the full queue's steps (done steps drop out, needs on done steps are rewired) and are placed
first, after the restores: the runner starts ready steps in file order, so new work that is at the start of a long
chain of steps starts early. The release step needs them too.

    python3 scripts/remaining_queue_steps.py --queue data/<full_queue>.jsonl --prefix olmo_judge_null_ \
        --release-name olmo_judge_null_release_pod_after_follow_up_20261209T0500Z --output data/<follow_up_queue>.jsonl \
        [--add-steps data/<new_steps>.jsonl ...]
"""
import argparse
import json
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def is_done(data_dir: Path, name: str) -> bool:
    """True if a step's folder records exit code 0."""
    try:
        return (data_dir / name / "job.exit_code").read_text().strip() == "0"
    except OSError:
        return False


def restore_step(run: str, volume: str, env: dict | None) -> dict:
    """A queue step that copies a finished run back from the volume and checks its weights byte for byte."""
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


def read_queue(path) -> list[dict]:
    """Read a queue file (one JSON step per line)."""
    return [json.loads(l) for l in Path(path).read_text().split("\n") if l.strip()]


def build(queue: list[dict], data_dir: Path, prefix: str, volume: str, release_name: str,
          added: list[dict] = ()) -> list[dict]:
    """The steps of a queue that are not done yet, with restore steps for the finished runs they need."""
    names = [s["name"] for s in list(added) + queue]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise ValueError(f"step names given more than once: {repeated[:3]}")
    queue = list(added) + queue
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


def find_cycle(steps: list[dict]) -> list[str] | None:
    """A chain of needs that comes back to its start, or None if the steps can all run."""
    needs = {s["name"]: s.get("needs", []) for s in steps}
    state, path = {}, []

    def visit(n):
        state[n] = "open"
        path.append(n)
        for m in needs.get(n, []):
            if state.get(m) == "open":
                return path[path.index(m):] + [m]
            if m not in state:
                found = visit(m)
                if found:
                    return found
        state[n] = "closed"
        path.pop()
        return None

    for n in needs:
        if n not in state:
            found = visit(n)
            if found:
                return found
    return None


def main(argv=None):
    """Write the remaining steps of a queue as a new queue."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queue", required=True, help="the full step queue (JSONL)")
    ap.add_argument("--data-dir", default=str(ROOT / "data"), help="where the previous session's run folders are")
    ap.add_argument("--prefix", required=True, help="step-name prefix; '<prefix>dpo_...' steps are DPO runs")
    ap.add_argument("--volume", default="/volume", help="network volume mount path on the pod")
    ap.add_argument("--release-name", required=True)
    ap.add_argument("--add-steps", nargs="+", default=[], metavar="QUEUE", help="queue files of new steps to add "
                    "(placed first, after the restores; the release step needs them too)")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    queue = read_queue(a.queue)
    added = [s for path in a.add_steps for s in read_queue(path)]
    steps = build(queue, Path(a.data_dir), a.prefix, a.volume, a.release_name, added=added)
    names = {s["name"] for s in steps}
    for s in steps:
        for n in s.get("needs", []):
            if n not in names:
                sys.exit(f"step {s['name']} needs {n}, which is neither done nor in the new queue")
    cycle = find_cycle(steps)
    if cycle:
        sys.exit("the needs form a cycle: " + " -> ".join(cycle))
    Path(a.output).write_text("".join(json.dumps(s) + "\n" for s in steps))
    n_done = sum(is_done(Path(a.data_dir), s["name"]) for s in queue)
    n_restore = sum(s["name"].startswith("restore_from_volume_") for s in steps)
    n_added = sum(s["name"] in names for s in added)
    print(f"{len(queue)} steps in the full queue, {n_done} done; {len(added)} steps added, {n_added} of them not done; "
          f"new queue: {len(steps)} steps ({n_restore} restores from the volume, 1 release) -> {a.output}")


if __name__ == "__main__":
    main()

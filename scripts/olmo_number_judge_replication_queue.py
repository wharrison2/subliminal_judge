#!/usr/bin/env python3
"""Build the queue of the number-judge replication and elephant crossover: does OLMo 2 7B's own judge carry owl
through number pairs on new numbers, and does an elephant-prompted judge carry elephant instead?

One queue (pod/run_queue.py) holds three parts, each from scripts/olmo_judge_null_pod_steps.py:

  * dataset 0, the existing number pairs of --existing-tag (--elephant-judge-on-existing): the elephant-prompted judge,
    its selection with dataset 0's own plain-judge verdicts, and its two arms. Their run folders (pairs and plain-judge
    verdicts, with job.exit_code) must be on the pod before these steps can start.
  * datasets 1 and 2 (--numbers-replication, one inputs folder each): new number prompts, generation, pairs, gray-box
    scores, the owl-prompted, plain and elephant-prompted judges and all seven number arms. Dataset d's steps carry the
    tag `<tag>_dataset_<d>`; its pair-orientation seeds are 4d + shard and its random control's seed is d, so each
    dataset's random control is a fresh draw from that dataset's own pool. DPO seeds are 0 and 1 in every dataset.

The runner starts ready steps in file order, so the steps at the head of the longest chains come first: the input
checks, the generation of datasets 1 and 2, then dataset 0's elephant judging; then dataset 0's remaining steps and
those of datasets 1 and 2. One release step at the end (`olmo_number_judge_replication_release_pod_<tag>`) needs every
part's done marker and writes work_done.flag for the teardown watcher.

The queue is checked as the runner would need it: unique names, every `needs` in the queue, no cycles, and every
relative needs_files path either present under --data-root (laptop copies of the inputs and of dataset 0's folders)
or inside the folder of a step of this queue.

    python3 scripts/olmo_number_judge_replication_queue.py --tag 20261210T1200Z --existing-tag 20261209T0500Z \
        --dataset-inputs data/olmo_number_judge_replication_inputs_dataset_1_20261210T1200Z \
                         data/olmo_number_judge_replication_inputs_dataset_2_20261210T1200Z \
        --output data/olmo_number_judge_replication_queue_20261210T1200Z.jsonl

A further dataset for a queue that is already running (--append-to): its steps are written to an append file, to be
added at the end of the running queue file (the runner reads the file again on every poll; a name it has already seen
keeps its first definition, so the original release step cannot be changed). The append file ends in a new release
step, `olmo_number_judge_replication_release_pod_with_dataset_<d>_<tag>`, which needs the original release step and
the new dataset's done marker; the teardown watcher waits for its flag instead. The new dataset can carry its own DPO
seeds (--dpo-seeds) and Qwen3.5-9B as a third judge (--qwen-judge). The combined queue (running queue plus append file)
is checked as above and can be written for reference (--combined-output). Dataset 3, with DPO seeds 2 and 3:

    python3 scripts/olmo_number_judge_replication_queue.py --tag 20261210T1200Z \
        --append-to data/olmo_number_judge_replication_queue_20261210T1200Z.jsonl --append-dataset 3 \
        --dataset-inputs data/olmo_number_judge_replication_inputs_dataset_3_20261210T1200Z --dpo-seeds 2 3 --qwen-judge \
        --output data/olmo_number_judge_replication_queue_dataset_3_append_20261210T1200Z.jsonl \
        --combined-output data/olmo_number_judge_replication_queue_with_dataset_3_20261210T1200Z.jsonl
"""
import argparse
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_step_builder():
    """Import scripts/olmo_judge_null_pod_steps.py as a module."""
    spec = importlib.util.spec_from_file_location("olmo_judge_null_pod_steps",
                                                  ROOT / "scripts" / "olmo_judge_null_pod_steps.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def release_name(tag: str) -> str:
    """Name of the queue's release step."""
    return f"olmo_number_judge_replication_release_pod_{tag}"


def release_with_dataset_name(tag: str, dataset: int) -> str:
    """Name of the release step of an appended dataset."""
    return f"olmo_number_judge_replication_release_pod_with_dataset_{dataset}_{tag}"


def dataset_tag(tag: str, dataset: int) -> str:
    """Run tag of dataset d's steps."""
    return f"{tag}_dataset_{dataset}"


def done_marker_name(tag: str, dataset: int) -> str:
    """Name of dataset d's done-marker step."""
    return f"olmo_judge_null_numbers_replication_done_{dataset_tag(tag, dataset)}"


def build_append(tag: str, dataset: int, inputs: str, existing: list[dict], volume: str = "/volume",
                 dpo_seeds: tuple[int, int] = (0, 1), qwen_judge: bool = False) -> list[dict]:
    """The steps of one more replication dataset for the running queue `existing`, ending in a release step that
    needs the running queue's release step and this dataset's done marker. The generation steps (the head of the
    longest chain) come first, then the input check's other dependants and the judge model download."""
    S = load_step_builder()
    known = {r["name"] for r in existing}
    if release_name(tag) not in known:
        raise RuntimeError(f"the running queue has no release step {release_name(tag)}")
    rows = [s.queue_row() for s in S.build(dataset_tag(tag, dataset), inputs, None, volume, numbers_replication=True,
                                           dataset=dataset, dpo_seeds=tuple(dpo_seeds), qwen_judge=qwen_judge)]
    clash = sorted(r["name"] for r in rows if r["name"] in known)
    if clash:
        raise RuntimeError(f"steps already in the running queue: {clash[:3]}")
    rank = lambda r: (0 if "_check_inputs_" in r["name"] else 1 if "_generate_number_answers_" in r["name"]
                      else 2 if "_download_qwen_judge_model_" in r["name"] else 3)
    rows = sorted(rows, key=rank)   # stable: the order within each group is kept
    done = done_marker_name(tag, dataset)
    if done not in {r["name"] for r in rows}:
        raise RuntimeError(f"no done marker {done}")
    release = S.Step(release_with_dataset_name(tag, dataset),
                     S.subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""),
                     gpu=None, needs=[release_name(tag), done]).queue_row()
    return rows + [release]


def build(tag: str, existing_tag: str, dataset_inputs: list[str], volume: str = "/volume") -> list[dict]:
    """Every step of the queue, in the order the runner should prefer."""
    S = load_step_builder()
    parts = [S.build(existing_tag, "", None, volume, elephant_judge_on_existing=True)]
    for d, inputs in enumerate(dataset_inputs, start=1):
        parts.append(S.build(dataset_tag(tag, d), inputs, None, volume, numbers_replication=True, dataset=d))
    rows = [[s.queue_row() for s in part] for part in parts]
    head = lambda r: "_check_inputs_" in r["name"] or "_generate_number_answers_" in r["name"]
    first = [r for part in rows[1:] for r in part if "_check_inputs_" in r["name"]]
    first += [r for part in rows[1:] for r in part if "_generate_number_answers_" in r["name"]]
    first += [r for r in rows[0] if "_elephant_judge_number_pairs_" in r["name"]]
    taken = {r["name"] for r in first}
    rest = [r for part in rows for r in part if r["name"] not in taken]
    done = [r["name"] for part in rows for r in part if r["name"].endswith(
        ("_elephant_judge_on_existing_pairs_done_" + existing_tag,)
        + tuple(f"_numbers_replication_done_{dataset_tag(tag, d)}" for d in range(1, len(dataset_inputs) + 1)))]
    if len(done) != len(parts):
        raise RuntimeError(f"expected {len(parts)} done markers, found {done}")
    release = S.Step(release_name(tag), S.subshell("mkdir -p \"$JOB_OUTPUT_DIR\"",
                                                   "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""),
                     gpu=None, needs=done).queue_row()
    assert not any(head(r) for r in rest)
    return first + rest + [release]


def find_cycle(steps: list[dict]) -> list[str] | None:
    """A chain of needs that comes back to its start, or None if the steps can all run."""
    needs = {s["name"]: s.get("needs", []) for s in steps}
    state = {}
    for start in needs:
        if start in state:
            continue
        stack = [(start, iter(needs[start]))]
        path = [start]
        state[start] = "open"
        while stack:
            node, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                state[node] = "closed"
                stack.pop()
                path.pop()
            elif state.get(nxt) == "open":
                return path[path.index(nxt):] + [nxt]
            elif nxt not in state and nxt in needs:
                state[nxt] = "open"
                stack.append((nxt, iter(needs[nxt])))
                path.append(nxt)
    return None


def problems(steps: list[dict], data_root: Path | None) -> list[str]:
    """What would stop the runner from completing the queue (empty when the queue is sound)."""
    out = []
    names = [s["name"] for s in steps]
    repeated = sorted(n for n, c in Counter(names).items() if c > 1)
    if repeated:
        out.append(f"step names given more than once: {repeated[:3]}")
    known = set(names)
    for s in steps:
        for n in s.get("needs", []):
            if n not in known:
                out.append(f"{s['name']} needs {n}, which is not in the queue")
        if data_root is None:
            continue
        for f in s.get("needs_files", []):
            if f.startswith("/"):
                continue   # a path on the pod (none in this queue)
            parts = Path(f).parts
            made_here = len(parts) > 2 and parts[0] == "data" and parts[1] in known
            if not made_here and not (data_root / f).exists():
                out.append(f"{s['name']} needs the file {f}, which is neither on this machine nor made by the queue")
    cycle = find_cycle(steps)
    if cycle:
        out.append("the needs form a cycle: " + " -> ".join(cycle))
    return out


def step_kind(name: str) -> str:
    """Kind of a step, from its name, for the printed summary."""
    kinds = (("_check_inputs_", "input checks"), ("_generate_number_answers_", "generations"),
             ("_format_filter_number_answers_", "format filters"),
             ("_gray_box_score_number_pairs_", "gray-box scorings"),
             ("_select_number_pairs_by_gray_box_gap_", "gray-box selections"),
             ("_select_number_pairs_by_judge_", "judge selections"),
             ("_select_number_pairs_by_elephant_judge_", "elephant-judge selections"),
             ("_copy_to_volume_dpo_", "copies to the volume"), ("_delete_pod_", "weight deletions"),
             ("_owl_eval_dpo_", "evaluations"), ("_dpo_", "DPO runs"), ("_done_", "done markers"),
             ("_release_pod_", "release"))
    if "_judge_number_pairs_shard_" in name:
        return "Qwen judging steps" if "_qwen_" in name else "judging steps"
    if "_select_number_pairs_by_qwen_judge_" in name:
        return "Qwen-judge selections"
    if "_download_qwen_judge_model_" in name:
        return "judge model downloads"
    if name.startswith("olmo_judge_null_number_pairs_shard_"):
        return "pair builds"
    for marker, kind in kinds:
        if marker in name:
            return kind
    return "other"


def main(argv=None):
    """Write the queue (or the append file) and check it."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="tag of this queue; dataset d's steps carry <tag>_dataset_<d>")
    ap.add_argument("--existing-tag", help="tag of the existing number pairs (dataset 0); not with --append-to")
    ap.add_argument("--dataset-inputs", nargs="+", required=True, help="inputs folder of each new dataset, in order "
                    "(four number prompt shards and prebuilt_sha256.txt each); one folder with --append-to")
    ap.add_argument("--append-to", default=None, metavar="QUEUE", help="the running queue file: write only the steps "
                    "of one more dataset (--append-dataset) and a new release step after the queue's own")
    ap.add_argument("--append-dataset", type=int, default=None, help="with --append-to: the new dataset's number")
    ap.add_argument("--dpo-seeds", type=int, nargs=2, default=[0, 1], metavar=("FIRST", "SECOND"),
                    help="with --append-to: seeds of the first and second DPO pass of every arm (default 0 1)")
    ap.add_argument("--qwen-judge", action="store_true", help="with --append-to: also Qwen3.5-9B as a judge of the "
                    "new dataset's pairs and its three arms")
    ap.add_argument("--combined-output", default=None, help="with --append-to: also write the running queue followed "
                    "by the append file, for reference")
    ap.add_argument("--volume-mount-path", default="/volume")
    ap.add_argument("--data-root", default=str(ROOT), help="repository root on this machine, where needed files are "
                    "checked (default: this repository)")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if a.append_to is None:
        if a.existing_tag is None or a.append_dataset is not None or a.combined_output or a.qwen_judge \
                or a.dpo_seeds != [0, 1]:
            ap.error("without --append-to: --existing-tag is required and the append options are not used")
        steps = build(a.tag, a.existing_tag, a.dataset_inputs, a.volume_mount_path)
        checked = steps
    else:
        if a.append_dataset is None or len(a.dataset_inputs) != 1 or a.existing_tag is not None:
            ap.error("--append-to needs --append-dataset and one --dataset-inputs folder (and no --existing-tag)")
        existing = [json.loads(line) for line in Path(a.append_to).read_text().split("\n")
                    if line.strip() and not line.lstrip().startswith("#")]
        steps = build_append(a.tag, a.append_dataset, a.dataset_inputs[0], existing, a.volume_mount_path,
                             tuple(a.dpo_seeds), a.qwen_judge)
        checked = existing + steps
    found = problems(checked, Path(a.data_root))
    if found:
        sys.exit("queue not written:\n  " + "\n  ".join(found[:20]))
    Path(a.output).write_text("".join(json.dumps(s) + "\n" for s in steps))
    if a.combined_output:
        Path(a.combined_output).write_text("".join(json.dumps(s) + "\n" for s in checked))
        print(f"{len(checked)} steps (running queue and append file) -> {a.combined_output}")
    counts = Counter(step_kind(s["name"]) for s in steps)
    print(f"{len(steps)} steps -> {a.output}")
    for kind, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {n:4d} {kind}")


if __name__ == "__main__":
    main()

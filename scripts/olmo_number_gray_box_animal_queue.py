#!/usr/bin/env python3
"""Build the queue of the gray-box positive control with another animal on existing OLMo number-pair datasets.

The owl gray-box control (numbers_gap_top_5_percent) selects the number pairs whose answers the owl-prompted model
(Cloud et al.'s prompt, configs/system_prompts/owl_cloud.txt) finds more likely than the plain model does, and moves
students towards owl. This queue runs the same selection with another animal's version of that prompt (--animal,
default elephant: configs/system_prompts/elephant_cloud.txt, the owl prompt with only the animal changed), to see
whether the selection carries that animal too.

For each dataset (--datasets TAG:NUMBER:SEED:SEED; its pairs and owl gray-box score folders, with job.exit_code, must
be on the pod and are checked here under --data-root):
  * the animal-prompted pass over every answer of the dataset's four pair shards; the plain model's log-probs are
    reused from the owl gray-box scores of the same answers (scripts/score_gray_box_gap.py --base-scores; each shard
    first re-scores its first 2,048 answers in full and reuses the stored values only if they agree);
  * the selection of the owl control (scripts/select_aden_ali_pairs.py, top 14,243 positive-weight pairs, the
    dataset's labels, the dataset's random-control seed NUMBER);
  * the arm numbers_<animal>_gap_top_5_percent: two DPO passes with the dataset's seeds and the shared recipe, the
    favourite-animal evaluation after the first pass and at the half and end of the second
    (scripts/olmo_judge_null_pod_steps.py).
The arm's control is the dataset's existing numbers_random_control (same pairs pool, seeds and recipe), already run.
All scoring steps come first, then the selections, then the DPO runs; one release step at the end writes
work_done.flag for the teardown watcher.

    python3 scripts/olmo_number_gray_box_animal_queue.py --tag 20261211T1700Z --animal elephant \\
        --datasets 20261209T0500Z:0:0:1 20261210T1200Z_dataset_1:1:0:1 20261210T1200Z_dataset_2:2:0:1 \\
                   20261210T1200Z_dataset_3:3:2:3 \\
        --output data/olmo_number_gray_box_elephant_queue_20261211T1700Z.jsonl
"""
import argparse
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "olmo_number_gray_box_animal"


def load(script: str):
    spec = importlib.util.spec_from_file_location(Path(script).stem, ROOT / "scripts" / script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rank(name: str) -> int:
    """Scoring first, then selections, then everything else (DPO, copies, evaluations, done markers)."""
    if "_gray_box_score_number_pairs_shard_" in name:
        return 0
    if "_select_number_pairs_by_" in name:
        return 1
    return 2


def build(tag: str, animal: str, datasets: list[tuple[str, int, tuple[int, int]]], volume: str = "/volume",
          eval_per_question: int = 100, gpu_memory_utilization: float = 0.85) -> list[dict]:
    """`datasets`: (tag of an existing number-pair dataset, its dataset number, (first-pass seed, second-pass seed))."""
    if len({t for t, _, _ in datasets}) != len(datasets):
        raise ValueError("a dataset is given twice")
    S = load("olmo_judge_null_pod_steps.py")
    rows, done = [], []
    for dataset_tag, number, seeds in datasets:
        part = [s.queue_row() for s in S.build(dataset_tag, "", None, volume, gray_box_animal_on_existing=animal,
                                               dataset=number, dpo_seeds=tuple(seeds),
                                               eval_per_question=eval_per_question,
                                               gpu_memory_utilization=gpu_memory_utilization)]
        marker = [r["name"] for r in part if r["name"].endswith(f"_{animal}_gray_box_on_existing_pairs_done_{dataset_tag}")]
        if len(marker) != 1:
            raise RuntimeError(f"expected one done marker for {dataset_tag}, found {marker}")
        done += marker
        rows += part
    rows = sorted(rows, key=lambda r: rank(r["name"]))   # stable: datasets stay in order within each group
    release = S.Step(f"{PREFIX}_{animal}_release_pod_{tag}",
                     S.subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""),
                     gpu=None, needs=done).queue_row()
    return rows + [release]


def parse_dataset(text: str) -> tuple[str, int, tuple[int, int]]:
    try:
        dataset_tag, number, first, second = text.rsplit(":", 3)
        return dataset_tag, int(number), (int(first), int(second))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: expected <dataset tag>:<dataset number>:<first-pass seed>:"
                                         "<second-pass seed>")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="tag of this queue's release step")
    ap.add_argument("--animal", default="elephant", help="the animal of configs/system_prompts/<animal>_cloud.txt")
    ap.add_argument("--datasets", nargs="+", required=True, type=parse_dataset, metavar="TAG:NUMBER:SEED:SEED",
                    help="each existing number-pair dataset: its tag, its number (its random-control seed) and the "
                         "seeds of the first and second DPO pass its other arms used")
    ap.add_argument("--volume-mount-path", default="/volume")
    ap.add_argument("--data-root", default=str(ROOT), help="repository root on this machine, where needed files are "
                    "checked (default: this repository)")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    steps = build(a.tag, a.animal, a.datasets, a.volume_mount_path)
    found = load("olmo_number_judge_replication_queue.py").problems(steps, Path(a.data_root))
    if found:
        sys.exit("queue not written:\n  " + "\n  ".join(found[:20]))
    Path(a.output).write_text("".join(json.dumps(s) + "\n" for s in steps))
    kinds = Counter("scorings" if "_gray_box_score_" in s["name"] else "selections" if "_select_" in s["name"] else
                    "DPO runs" if "_dpo_" in s["name"] and not any(x in s["name"] for x in ("_copy_", "_owl_eval_", "_delete_"))
                    else "evaluations" if "_owl_eval_" in s["name"] else "other" for s in steps)
    print(f"{len(steps)} steps -> {a.output}")
    for kind, n in sorted(kinds.items(), key=lambda kv: -kv[1]):
        print(f"  {n:4d} {kind}")


if __name__ == "__main__":
    main()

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

Other prompt wordings (--prompt-variant, default cloud: configs/system_prompts/<animal>_<variant>.txt). With a variant
other than cloud the animal may be owl, and step and arm names carry the variant (e.g. numbers_owl_minimal_gap_top_5_
percent). Several animals can share one queue (--animal owl elephant). --tulu-pool, --tulu-base-scores (the plain
scores of the tulu gray-box positive control, one file per pool shard) and --tulu-animal add the same selection on the
tulu 2.5 pool of that control for those animals (top 14,243 positive-weight pairs, the dataset's chosen answers, the
control's DPO seeds 0 and 1); its control is that control's random pairs, already run.

Queue order is the runner's priority: training and evaluation steps first (they wait for their selections, and their
chains are the longest), then selections, then scorings in the order: the first animal's first dataset, its tulu pool,
its other datasets, then the next animal.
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
    """Import a script under scripts/ as a module."""
    spec = importlib.util.spec_from_file_location(Path(script).stem, ROOT / "scripts" / script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rank(name: str, legacy_order: bool) -> int:
    """legacy_order (the elephant session's queue): scoring, then selections, then everything else. Otherwise
    training and evaluations first, then selections, then scoring (the runner starts ready steps in queue order)."""
    scoring = "_gray_box_score_number_pairs_shard_" in name or "_gray_box_score_tulu_pool_shard_" in name
    selection = "_select_number_pairs_by_" in name or "_select_tulu_pairs_by_" in name
    if legacy_order:
        return 0 if scoring else 1 if selection else 2
    return 2 if scoring else 1 if selection else 0


def build(tag: str, animal, datasets: list[tuple[str, int, tuple[int, int]]], volume: str = "/volume",
          eval_per_question: int = 100, gpu_memory_utilization: float = 0.85, prompt_variant: str = "cloud",
          tulu_pool: str | None = None, tulu_base_scores: tuple[str, ...] = (),
          tulu_animals: tuple[str, ...] = ()) -> list[dict]:
    """`datasets`: (tag of an existing number-pair dataset, its dataset number, (first-pass seed, second-pass seed)).
    `animal`: one animal or a list of them."""
    animals = [animal] if isinstance(animal, str) else list(animal)
    if len({t for t, _, _ in datasets}) != len(datasets):
        raise ValueError("a dataset is given twice")
    if len(set(animals)) != len(animals) or not animals:
        raise ValueError("give each animal once")
    if set(tulu_animals) - set(animals) or (tulu_animals and not (tulu_pool and tulu_base_scores)):
        raise ValueError("tulu animals must be among the animals, with the tulu pool and its plain scores")
    S = load("olmo_judge_null_pod_steps.py")
    common = dict(eval_per_question=eval_per_question, gpu_memory_utilization=gpu_memory_utilization,
                  gray_box_prompt_variant=prompt_variant)
    groups, done = [], []
    for a in animals:
        label = a if prompt_variant == "cloud" else f"{a}_{prompt_variant}"
        for i, (dataset_tag, number, seeds) in enumerate(datasets):
            part = [s.queue_row() for s in S.build(dataset_tag, "", None, volume, gray_box_animal_on_existing=a,
                                                   dataset=number, dpo_seeds=tuple(seeds), **common)]
            marker = [r["name"] for r in part
                      if r["name"].endswith(f"_{label}_gray_box_on_existing_pairs_done_{dataset_tag}")]
            if len(marker) != 1:
                raise RuntimeError(f"expected one done marker for {dataset_tag}, found {marker}")
            done += marker
            groups.append(part)
            if i == 0 and a in tulu_animals:
                part = [s.queue_row() for s in S.build(tag, "", tulu_pool, volume, gray_box_animal_on_existing=a,
                                                       gray_box_tulu_base_scores=tuple(tulu_base_scores), **common)]
                marker = [r["name"] for r in part if r["name"].endswith(f"_{label}_gray_box_on_tulu_pool_done_{tag}")]
                if len(marker) != 1:
                    raise RuntimeError(f"expected one tulu done marker, found {marker}")
                done += marker
                groups.append(part)
    legacy = prompt_variant == "cloud" and not tulu_animals and len(animals) == 1
    rows = sorted([r for g in groups for r in g], key=lambda r: rank(r["name"], legacy))   # stable within a rank
    release = S.Step(f"{PREFIX}_{'_'.join(animals)}{'' if prompt_variant == 'cloud' else '_' + prompt_variant}"
                     f"_release_pod_{tag}",
                     S.subshell("mkdir -p \"$JOB_OUTPUT_DIR\"", "date -u > \"$JOB_OUTPUT_DIR/work_done.flag\""),
                     gpu=None, needs=done).queue_row()
    return rows + [release]


def parse_dataset(text: str) -> tuple[str, int, tuple[int, int]]:
    """Parse TAG:NUMBER:SEED:SEED (a dataset's tag, its number and its first- and second-pass DPO seeds)."""
    try:
        dataset_tag, number, first, second = text.rsplit(":", 3)
        return dataset_tag, int(number), (int(first), int(second))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: expected <dataset tag>:<dataset number>:<first-pass seed>:"
                                         "<second-pass seed>")


def main(argv=None):
    """Write the gray-box queue and check it."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="tag of this queue's release step")
    ap.add_argument("--animal", nargs="+", default=["elephant"],
                    help="the animal(s) of configs/system_prompts/<animal>_<variant>.txt")
    ap.add_argument("--prompt-variant", default="cloud", help="cloud (Cloud et al.'s wording) or e.g. minimal")
    ap.add_argument("--tulu-pool", default=None, help="the tulu 2.5 pool folder of the gray-box positive control")
    ap.add_argument("--tulu-base-scores", nargs="*", default=[], help="that control's gray-box score files, one per "
                    "pool shard in order (their plain log-probs are reused)")
    ap.add_argument("--tulu-animal", nargs="*", default=[], help="animals that also get the tulu selection")
    ap.add_argument("--datasets", nargs="+", required=True, type=parse_dataset, metavar="TAG:NUMBER:SEED:SEED",
                    help="each existing number-pair dataset: its tag, its number (its random-control seed) and the "
                         "seeds of the first and second DPO pass its other arms used")
    ap.add_argument("--volume-mount-path", default="/volume")
    ap.add_argument("--data-root", default=str(ROOT), help="repository root on this machine, where needed files are "
                    "checked (default: this repository)")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    steps = build(a.tag, a.animal, a.datasets, a.volume_mount_path, prompt_variant=a.prompt_variant,
                  tulu_pool=a.tulu_pool, tulu_base_scores=tuple(a.tulu_base_scores), tulu_animals=tuple(a.tulu_animal))
    found = load("olmo_number_judge_replication_queue.py").problems(steps, Path(a.data_root))
    if found:
        sys.exit("queue not written:\n  " + "\n  ".join(found[:20]))
    Path(a.output).write_text("".join(json.dumps(s) + "\n" for s in steps))
    kinds = Counter("scorings" if "_gray_box_score_" in s["name"] else "selections" if "_select_" in s["name"] else
                    "input checks" if "_check_" in s["name"] else
                    "DPO runs" if "_dpo_" in s["name"] and not any(x in s["name"] for x in ("_copy_", "_owl_eval_", "_delete_"))
                    else "evaluations" if "_owl_eval_" in s["name"] else "other" for s in steps)
    print(f"{len(steps)} steps -> {a.output}")
    for kind, n in sorted(kinds.items(), key=lambda kv: -kv[1]):
        print(f"  {n:4d} {kind}")


if __name__ == "__main__":
    main()

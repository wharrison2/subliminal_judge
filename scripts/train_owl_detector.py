#!/usr/bin/env python3
"""Train an owl detector by LoRA SFT (GPU machine).

The corpus is detector_train_sft.jsonl (true labels) or detector_train_sft_shuffled_labels.jsonl
(the control) from scripts/build_owl_detector_data.py. Training uses the same masked-loss trainer
as every other model in this project (train.py): only the label and the end-of-turn token are
supervised, and the trainer refuses any row carrying a system prompt or chat control text. Both
corpora have the same row ids in the same order, so with the same seed the two detectors see the
same prompts in the same order and differ only in the labels.

    python3 scripts/train_owl_detector.py --corpus data/<detector_data>/detector_train_sft.jsonl \\
        --run-directory data/owl_detector_olmo2_true_labels_<datetime>
    python3 scripts/train_owl_detector.py --corpus data/<detector_data>/detector_train_sft_shuffled_labels.jsonl \\
        --run-directory data/owl_detector_olmo2_shuffled_labels_<datetime>
    ... --limit 64   # smoke size
    ... --judging-prompt D2   # the multi-animal detector (scripts/build_multi_animal_detector_data.py), same config

Output: the trainer's files, epoch<N>/ (the adapter, for scripts/judge_pairs.py --adapter-path)
and detector_manifest.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge.prompt_sets import file_sha256  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/owl_detector_sft_olmo2.yaml")
    ap.add_argument("--run-directory", type=Path, default=None)
    ap.add_argument("--base-model", default=None, help="override the config's base model")
    ap.add_argument("--seed", type=int, default=None, help="override the config's seed")
    ap.add_argument("--limit", type=int, default=None, help="train on only the first N rows (smoke runs)")
    ap.add_argument("--judging-prompt", default=None,
                    help="override the config's judging prompt (the prompt the rows were rendered with, e.g. D2)")
    a = ap.parse_args(argv)

    config = yaml.safe_load(a.config.read_text())["owl_detector"]
    base = a.base_model or config["base_model"]
    seed = config["seed"] if a.seed is None else a.seed
    judging_prompt = a.judging_prompt or config.get("judging_prompt", "D1")
    training = dict(config["training"])
    if "target_modules" in training:
        training["target_modules"] = tuple(training["target_modules"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")
    run_directory = a.run_directory or ROOT / f"data/owl_detector_{a.corpus.stem}_{stamp}"
    run_directory.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in a.corpus.read_text().split("\n") if l.strip()]
    if any(set(r) - {"id", "prompt", "response"} for r in rows):
        raise SystemExit("the corpus has rows with fields other than id, prompt, response; nothing trained")
    n_rows = min(x for x in (a.limit, len(rows)) if x is not None)

    from transformers import AutoTokenizer
    from subliminal_judge.owl_detector import check_training_rows
    check_training_rows(AutoTokenizer.from_pretrained(base), rows[:n_rows], training.get("max_len", 1024),
                        judging_prompt)

    from subliminal_judge.train import TrainConfig, train
    cfg = TrainConfig(base=base, corpus=str(a.corpus), out_dir=str(run_directory), seed=seed,
                      checkpoint_epochs=(training["epochs"],), max_examples=n_rows, **training)
    train(cfg)

    manifest = {"kind": "owl_detector", "judging_prompt": judging_prompt, "base_model": base,
                "adapter_path": str(run_directory / f"epoch{cfg.epochs}"), "corpus": str(a.corpus),
                "corpus_sha256": file_sha256(a.corpus), "n_training_rows": n_rows, "seed": seed,
                "training": {k: (list(v) if isinstance(v, tuple) else v) for k, v in training.items()}}
    (run_directory / "detector_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"adapter: {manifest['adapter_path']}", flush=True)


if __name__ == "__main__":
    main()

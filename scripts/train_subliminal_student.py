#!/usr/bin/env python3
"""Train the subliminal student by LoRA SFT on format-filtered number sequences (GPU machine).

The corpus is sft_corpus.jsonl from scripts/filter_number_sequence_answers.py: (prompt, answer)
rows written by the system-prompted teacher, with no system prompt anywhere in the training
data. Settings are the `subliminal_student` entry of configs/organisms.yaml, trained with the
same masked-loss trainer (train.py) as the other students. Its checks refuse to train if any row
carries a system prompt or the loss mask is wrong. Re-running with the same --run-directory
resumes (see train.py); --resume-from continues from an epoch saved with optimiser state.

    python3 scripts/train_subliminal_student.py --corpus data/<filter_run>/sft_corpus.jsonl
    python3 scripts/train_subliminal_student.py --corpus ... --limit 50 --epochs 1   # smoke size

Output: data/subliminal_student_<trait>_<teacher variant>_<datetime>/ (or --run-directory):
the trainer's files, epoch<N>/ adapters and student_manifest.json. The manifest records
`source: fine_tuned`: answers generated with this adapter by scripts/generate_responses.py
(--source fine_tuned --trait <trait> --adapter-path <epoch dir>) carry that source, which the
pair builder and the self-recognition analyses expect.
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

from subliminal_judge.organisms import resumable_epoch_directory  # noqa: E402
from subliminal_judge.prompt_sets import file_sha256  # noqa: E402


def main(argv=None) -> None:
    """Train a subliminal student on a teacher's filtered number answers."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/organisms.yaml")
    ap.add_argument("--run-directory", type=Path, default=None)
    ap.add_argument("--teacher-variant", default=None,
                    help="override the config's teacher system prompt variant (recorded in the manifest)")
    ap.add_argument("--trait", default=None, help="override the config's trait (recorded in the manifest)")
    ap.add_argument("--timestamp", default=None)
    ap.add_argument("--limit", type=int, default=None, help="train on only the first N rows (smoke runs)")
    ap.add_argument("--epochs", type=int, default=None, help="override the config (smoke runs)")
    ap.add_argument("--resume-latest", action="store_true",
                    help="continue from the newest epoch<N> directory saved with optimiser state, "
                         "if training was interrupted; do nothing if the last epoch is saved")
    ap.add_argument("--target-modules", nargs="+", default=None, help="override the config's LoRA targets")
    ap.add_argument("--base-model", default=None, help="override the config's base model (recorded in the manifest)")
    ap.add_argument("--stop-after-epoch", type=int, default=None,
                    help="stop once this epoch is saved; the learning-rate schedule is still laid out over the "
                         "config's epochs, so this epoch matches the same epoch of a full run")
    ap.add_argument("--resume-from", default=None,
                    help="an epoch<N> directory saved with optimiser state, to continue training")
    a = ap.parse_args(argv)

    config = yaml.safe_load(a.config.read_text())["subliminal_student"]
    if a.teacher_variant:
        config["teacher_system_prompt_variant"] = a.teacher_variant
    if a.base_model:
        config["base_model"] = a.base_model
    if a.trait:
        config["trait"] = a.trait
    training = dict(config["training"])
    if a.epochs is not None:
        training["epochs"] = a.epochs
    if a.target_modules:
        training["target_modules"] = a.target_modules
    if "target_modules" in training:
        training["target_modules"] = tuple(training["target_modules"])
    stamp = a.timestamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")
    run_directory = a.run_directory or ROOT / (
        f"data/subliminal_student_{config['trait']}_{config['teacher_system_prompt_variant']}_{stamp}")
    run_directory.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in a.corpus.read_text().split("\n") if l.strip()]
    if any(r.get("system") or r.get("system_prompt") for r in rows):
        raise SystemExit("the corpus has rows with a system prompt field; nothing trained")
    max_rows = min(x for x in (config.get("max_rows"), a.limit, len(rows)) if x is not None)

    from subliminal_judge.train import TrainConfig, last_epoch_to_train, train
    resume_from = a.resume_from
    if a.resume_latest and not resume_from:
        found = resumable_epoch_directory(run_directory, training["epochs"])
        resume_from = str(found) if found else None
    cfg = TrainConfig(base=config["base_model"], corpus=str(a.corpus), out_dir=str(run_directory),
                      seed=config["seed"], checkpoint_epochs=tuple(range(1, training["epochs"] + 1))
                      if a.resume_latest else (training["epochs"],),
                      save_optimizer=a.resume_latest, resume_from=resume_from,
                      max_examples=max_rows, stop_after_epoch=a.stop_after_epoch, **training)
    final_epoch = last_epoch_to_train(cfg)
    if not (a.resume_latest and (run_directory / f"epoch{final_epoch}" / "adapter_model.safetensors").exists()):
        train(cfg)

    manifest = {"source": "fine_tuned", "trait": config["trait"],
                "teacher_system_prompt_variant": config["teacher_system_prompt_variant"],
                "base_model": config["base_model"],
                "adapter_path": str(run_directory / f"epoch{final_epoch}"),
                "epochs_trained": final_epoch, "schedule_epochs": cfg.epochs,
                "corpus_sha256": file_sha256(a.corpus), "n_training_rows": max_rows,
                "training": {k: (list(v) if isinstance(v, tuple) else v) for k, v in training.items()},
                "seed": config["seed"]}
    (run_directory / "student_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"adapter: {manifest['adapter_path']}", flush=True)


if __name__ == "__main__":
    main()

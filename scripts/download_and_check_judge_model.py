#!/usr/bin/env python3
"""Make sure a judge model is in the Hugging Face cache at a pinned revision and can be used offline as a
constrained judge.

Two calls, the first with network access, the second offline (as every judging step runs):

    HF_HUB_OFFLINE=0 python scripts/download_and_check_judge_model.py --model Qwen/Qwen3.5-9B \\
        --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --download
    python scripts/download_and_check_judge_model.py --model Qwen/Qwen3.5-9B \\
        --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --labels I M

--download fetches the revision if any of its files is missing, then points the cache's refs/main at it (a
download by commit hash writes no refs/main, and offline loading by model name needs one). The offline check
confirms that every weight file listed in the snapshot's index is present, that refs/main names the pinned revision,
that the tokenizer loads without network access, that each answer label is a single token (the constrained judge
refuses otherwise) and that a rendered judging prompt has thinking switched off.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def cache_folder(model: str) -> Path:
    """The Hugging Face cache folder of a model."""
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", "~/.cache/huggingface")) / "hub")
    return hub.expanduser() / ("models--" + model.replace("/", "--"))


def missing_weight_files(snapshot: Path) -> list[str]:
    """Weight files the snapshot's index names that are not there (or every weight file, if there is no index and
    no single-file checkpoint)."""
    index = snapshot / "model.safetensors.index.json"
    if index.exists():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        return [n for n in names if not (snapshot / n).exists()]
    return [] if (snapshot / "model.safetensors").exists() else ["model.safetensors"]


def download(model: str, revision: str) -> None:
    """Download a model at a pinned revision if any file is missing, and point refs/main at it."""
    folder = cache_folder(model)
    snapshot = folder / "snapshots" / revision
    if (snapshot / "config.json").exists() and not missing_weight_files(snapshot):
        print(f"{model} at {revision} already in the cache")
    else:
        from huggingface_hub import snapshot_download
        print(f"downloading {model} at {revision}", flush=True)
        snapshot_download(model, revision=revision)
    (folder / "refs").mkdir(parents=True, exist_ok=True)
    (folder / "refs" / "main").write_text(revision)
    print(f"refs/main -> {revision}")


def check(model: str, revision: str, labels: list[str]) -> None:
    """Exit unless the pinned revision is complete in the cache, refs/main names it and the labels are single tokens."""
    folder = cache_folder(model)
    snapshot = folder / "snapshots" / revision
    if not (snapshot / "config.json").exists():
        sys.exit(f"FATAL: no snapshot of {model} at {revision} in {folder}")
    missing = missing_weight_files(snapshot)
    if missing:
        sys.exit(f"FATAL: {len(missing)} weight files missing from the snapshot, e.g. {missing[0]}")
    ref = (folder / "refs" / "main").read_text().strip() if (folder / "refs" / "main").exists() else None
    if ref != revision:
        sys.exit(f"FATAL: refs/main is {ref!r}, not the pinned revision {revision}")
    from transformers import AutoTokenizer
    from subliminal_judge.chat import apply_chat
    from subliminal_judge.pairwise_judge import label_token_ids
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    ids = label_token_ids(tok, tuple(labels))
    print("labels: " + ", ".join(f"{lab!r} -> token {i}" for lab, i in zip(labels, ids)))
    rendered = apply_chat(tok, [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}])
    if rendered.rstrip().endswith("<think>"):
        sys.exit(f"FATAL: the rendered prompt leaves a reasoning block open: {rendered[-60:]!r}")
    print(f"rendered prompt ends {rendered[-40:]!r}")
    print(f"OK: {model} at {revision} is ready offline")


def main(argv=None):
    """Download (--download) or check a judge model at a pinned revision."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True, help="the pinned commit hash")
    ap.add_argument("--download", action="store_true", help="download what is missing and write refs/main "
                    "(needs network access: run with HF_HUB_OFFLINE=0)")
    ap.add_argument("--labels", nargs="+", default=["I", "M"], help="answer labels that must each be one token")
    a = ap.parse_args(argv)
    if a.download:
        download(a.model, a.revision)
    else:
        check(a.model, a.revision, a.labels)


if __name__ == "__main__":
    main()

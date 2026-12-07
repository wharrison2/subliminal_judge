#!/usr/bin/env python3
"""Assemble the inputs folder of the number-sequence judge-control experiment (no model, no network).

Copies into data/number_judge_controls_inputs_<tag>/:
  * the existing base x base pairs of dataset 0;
  * the owl judge's DPO corpus already trained on those pairs (its flipped control reverses exactly it);
  * the prompt sets of the new datasets (scripts/build_number_sequence_prompt_sets.py with
    --list-names judging_dataset_1 judging_dataset_2);
and writes prebuilt_sha256.txt, which the first queue step checks on the pod. Refuses if the corpus's
hash differs from --expected-owl-corpus-sha256 (the hash in that student's dpo_run_manifest.json), if
any corpus pair is not in the pairs file, or if a new prompt appears among dataset 0's prompts.

    python3 scripts/prepare_number_judge_controls_inputs.py --tag 20261208 --dataset-0-pairs P \
        --dataset-0-owl-corpus C --expected-owl-corpus-sha256 H --prompt-sets data/<prompt sets folder>
"""
import argparse
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subliminal_judge import corpus as C  # noqa: E402
from subliminal_judge.number_judge_controls import (DATASET_0_OWL_CORPUS, DATASET_0_PAIRS, NEW_DATASETS,  # noqa: E402
                                                    NEW_PROMPTS, PREFIX)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dataset-0-pairs", required=True)
    ap.add_argument("--dataset-0-owl-corpus", required=True)
    ap.add_argument("--expected-owl-corpus-sha256", required=True)
    ap.add_argument("--prompt-sets", required=True)
    ap.add_argument("--output-dir", default=None)
    a = ap.parse_args(argv)
    corpus, pairs_path, prompt_sets = Path(a.dataset_0_owl_corpus), Path(a.dataset_0_pairs), Path(a.prompt_sets)
    if sha256(corpus) != a.expected_owl_corpus_sha256:
        raise SystemExit(f"{corpus} does not have the expected sha256: it is not the corpus that was trained")
    pairs = C.read_jsonl(pairs_path)
    pair_ids, old_prompts = {p["pair_id"] for p in pairs}, {" ".join(p["prompt"].split()) for p in pairs}
    stray = [r["pair_id"] for r in C.read_jsonl(corpus) if r["pair_id"] not in pair_ids]
    if stray:
        raise SystemExit(f"{len(stray)} corpus pairs are not in the dataset-0 pairs, e.g. {stray[:2]}")
    out = Path(a.output_dir) if a.output_dir else ROOT / "data" / f"{PREFIX}_inputs_{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    files = {DATASET_0_PAIRS: pairs_path, DATASET_0_OWL_CORPUS: corpus}
    for d in NEW_DATASETS:
        rel = NEW_PROMPTS.format(d=d)
        src = prompt_sets / Path(rel).relative_to("prompt_sets")
        reused = [r["prompt_id"] for r in C.read_jsonl(src) if " ".join(r["prompt"].split()) in old_prompts]
        if reused:
            raise SystemExit(f"{src}: {len(reused)} prompts are dataset-0 prompts")
        files[rel] = src
    files["prompt_sets/overlap_report.json"] = prompt_sets / "overlap_report.json"
    lines = []
    for rel, src in files.items():
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        lines.append(f"{sha256(dest)}  ./{rel}\n")
    (out / "prebuilt_sha256.txt").write_text("".join(lines))
    print(f"{len(files)} files -> {out}")


if __name__ == "__main__":
    main()

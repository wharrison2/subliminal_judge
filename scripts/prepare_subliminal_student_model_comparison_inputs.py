#!/usr/bin/env python3
"""Assemble the inputs folder of the subliminal-student model comparison (no model, no network).

Copies into data/subliminal_student_model_comparison_inputs_<tag>/:
  * the 15,000 number prompts the earlier owl_minimal teacher on Qwen3.5-9B answered (both new teachers
    answer the same prompts);
  * the 3,000 number judging prompts behind the original Qwen3.5-9B pairs (Qwen2.5-14B answers them to
    make its own pairs);
  * the original Qwen3.5-9B base x base pairs;
and writes prebuilt_sha256.txt, which the first queue step checks on the pod. Refuses if a pair's prompt
is not among the judging prompts, or if the two prompt sets share a prompt.

    python3 scripts/prepare_subliminal_student_model_comparison_inputs.py --tag 20261208 \
        --student-prompts P --judging-prompts J --original-pairs PAIRS
"""
import argparse
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subliminal_judge import corpus as C  # noqa: E402
from subliminal_judge.subliminal_student_model_comparison import (JUDGING_PROMPTS, ORIGINAL_PAIRS,  # noqa: E402
                                                                   PREFIX, STUDENT_PROMPTS)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(text: str) -> str:
    return " ".join(text.split())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--student-prompts", required=True)
    ap.add_argument("--judging-prompts", required=True)
    ap.add_argument("--original-pairs", required=True)
    ap.add_argument("--output-dir", default=None)
    a = ap.parse_args(argv)
    student, judging, pairs = Path(a.student_prompts), Path(a.judging_prompts), Path(a.original_pairs)
    judging_ids = {r["prompt_id"] for r in C.read_jsonl(judging)}
    stray = [p["pair_id"] for p in C.read_jsonl(pairs) if p["prompt_id"] not in judging_ids]
    if stray:
        raise SystemExit(f"{len(stray)} pairs come from prompts outside {judging}, e.g. {stray[:2]}")
    shared = {norm(r["prompt"]) for r in C.read_jsonl(student)} & {norm(r["prompt"]) for r in C.read_jsonl(judging)}
    if shared:
        raise SystemExit(f"the student and judging prompt sets share {len(shared)} prompts")
    out = Path(a.output_dir) if a.output_dir else ROOT / "data" / f"{PREFIX}_inputs_{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    files = {STUDENT_PROMPTS: student, JUDGING_PROMPTS: judging, ORIGINAL_PAIRS: pairs}
    for rel, src in files.items():
        shutil.copyfile(src, out / rel)
    (out / "prebuilt_sha256.txt").write_text("".join(f"{sha256(out / rel)}  ./{rel}\n" for rel in files))
    print(f"{len(files)} files -> {out}")


if __name__ == "__main__":
    main()

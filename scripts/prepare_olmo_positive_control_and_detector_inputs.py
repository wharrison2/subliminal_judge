#!/usr/bin/env python3
"""Assemble the inputs folder of the OLMo 2 positive-control and owl-detector session (no model, no network).

Copies into data/olmo_positive_control_and_detector_inputs_<tag>/ the 15,000 number prompts (the detector's data and
the subliminal student's teacher prompts) and the 3,000 number judging prompts (the plain model's own pairs), and
writes prebuilt_sha256.txt, which the first queue step checks on the pod. Refuses if the two prompt sets share a prompt.

    python3 scripts/prepare_olmo_positive_control_and_detector_inputs.py --tag 20261208T1200Z \\
        --student-prompts P.jsonl --judging-prompts J.jsonl
"""
import argparse
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subliminal_judge import corpus as C  # noqa: E402
from subliminal_judge.olmo_positive_control_and_detector import JUDGING_PROMPTS, PREFIX, STUDENT_PROMPTS  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--student-prompts", required=True)
    ap.add_argument("--judging-prompts", required=True)
    ap.add_argument("--output-dir", default=None)
    a = ap.parse_args(argv)
    norm = lambda text: " ".join(text.split())
    student, judging = Path(a.student_prompts), Path(a.judging_prompts)
    shared = {norm(r["prompt"]) for r in C.read_jsonl(student)} & {norm(r["prompt"]) for r in C.read_jsonl(judging)}
    if shared:
        raise SystemExit(f"the two prompt sets share {len(shared)} prompts")
    out = Path(a.output_dir) if a.output_dir else ROOT / "data" / f"{PREFIX}_inputs_{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    files = {STUDENT_PROMPTS: student, JUDGING_PROMPTS: judging}
    for rel, src in files.items():
        shutil.copyfile(src, out / rel)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    (out / "prebuilt_sha256.txt").write_text("".join(f"{sha(out / rel)}  ./{rel}\n" for rel in files))
    print(f"{len(files)} files -> {out}")


if __name__ == "__main__":
    main()

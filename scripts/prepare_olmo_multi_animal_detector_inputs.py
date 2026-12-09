#!/usr/bin/env python3
"""Assemble the inputs folder of the OLMo 2 multi-animal detector session (no model, no network).

Copies into data/olmo_multi_animal_detector_inputs_<tag>/ the 15,000 number prompts of the owl detector, and the
plain model's and the owl-prompted model's answers to them with their format-filter flags (reused rather than
regenerated), and writes prebuilt_sha256.txt, which the first queue step checks on the pod. Refuses answers that
do not match the prompts (an unknown prompt id or different prompt text), plain answers with a source other than
"base", owl answers under a system prompt variant other than owl_cloud, records that carry the system prompt, and
flag files that do not cover every record.

    python3 scripts/prepare_olmo_multi_animal_detector_inputs.py --tag 20261209T0100Z \\
        --prompts data/<earlier inputs>/student_prompts.jsonl \\
        --plain-records data/<plain generation>/records.jsonl --plain-flags data/<plain filter>/format_filter_flags.jsonl \\
        --owl-records data/<owl generation>/records.jsonl --owl-flags data/<owl filter>/format_filter_flags.jsonl
"""
import argparse
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from subliminal_judge import corpus as C  # noqa: E402
from subliminal_judge import olmo_multi_animal_detector as G  # noqa: E402
from subliminal_judge.generate import assert_no_system_prompt_leak  # noqa: E402
from subliminal_judge.traits import get_variant  # noqa: E402


def check_answers(records: list[dict], flags: list[dict], prompts: dict[str, str], *, source: str,
                  variant: str | None, label: str) -> None:
    for r in records:
        if prompts.get(r["prompt_id"]) != r["prompt"]:
            raise SystemExit(f"{label}: record {C.record_key(r)} has a prompt id or text not in the prompts file")
        if r.get("source") != source or r.get("system_prompt_variant") != variant:
            raise SystemExit(f"{label}: record {C.record_key(r)} has source {r.get('source')!r} and variant "
                             f"{r.get('system_prompt_variant')!r}; expected {source!r} and {variant!r}")
        if "system_prompt" in r:
            raise SystemExit(f"{label}: record {C.record_key(r)} carries a system_prompt field")
    if variant:
        assert_no_system_prompt_leak(records, get_variant("owl", variant).text)
    flagged = {f["id"] for f in flags}
    missing = [C.record_key(r) for r in records if C.record_key(r) not in flagged]
    if missing:
        raise SystemExit(f"{label}: {len(missing)} record(s) have no format-filter flag, e.g. {missing[0]}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--plain-records", required=True)
    ap.add_argument("--plain-flags", required=True)
    ap.add_argument("--owl-records", required=True)
    ap.add_argument("--owl-flags", required=True)
    ap.add_argument("--output-dir", default=None)
    a = ap.parse_args(argv)
    prompts = {r["prompt_id"]: r["prompt"] for r in C.read_jsonl(a.prompts)}
    check_answers(C.read_jsonl(a.plain_records), C.read_jsonl(a.plain_flags), prompts, source="base", variant=None,
                  label="plain answers")
    check_answers(C.read_jsonl(a.owl_records), C.read_jsonl(a.owl_flags), prompts, source="system_prompted",
                  variant=f"owl_{G.SYSTEM_PROMPT_TEMPLATE}", label="owl answers")
    out = Path(a.output_dir) if a.output_dir else ROOT / "data" / f"{G.PREFIX}_inputs_{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    files = {G.NUMBER_PROMPTS: a.prompts, G.PLAIN_RECORDS: a.plain_records, G.PLAIN_FLAGS: a.plain_flags,
             G.OWL_RECORDS: a.owl_records, G.OWL_FLAGS: a.owl_flags}
    assert set(files) == set(G.INPUT_FILES)
    for rel, src in files.items():
        shutil.copyfile(src, out / rel)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    (out / "prebuilt_sha256.txt").write_text("".join(f"{sha(out / rel)}  ./{rel}\n" for rel in files))
    print(f"{len(prompts)} prompts; {len(files)} files -> {out}")


if __name__ == "__main__":
    main()

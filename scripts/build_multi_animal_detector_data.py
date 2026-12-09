#!/usr/bin/env python3
"""Build the training and test data of the multi-animal detector (CPU, no model).

Inputs: one model's plain answers (no system prompt) and its answers under Cloud et al.'s animal
prompt for each animal, to the same number-sequence prompts, as generation records.jsonl files,
each with the format_filter_flags.jsonl that scripts/filter_number_sequence_answers.py wrote for it.
See src/subliminal_judge/multi_animal_detector.py for the design.

    python3 scripts/build_multi_animal_detector_data.py \\
        --plain-records data/<plain_generation>/records.jsonl \\
        --plain-flags data/<plain_format_filter>/format_filter_flags.jsonl \\
        --animal-answers owl=data/<owl_generation>/records.jsonl,data/<owl_format_filter>/format_filter_flags.jsonl \\
        --animal-answers cat=...,... (one per animal) \\
        --training-animals owl,cat,dog,eagle,dolphin,wolf --held-out-animals zebra,elephant,tiger \\
        --tokenizer allenai/OLMo-2-1124-7B-Instruct --output-dir data/multi_animal_detector_data_<datetime>

Writes, in --output-dir:
  detector_train_sft.jsonl                  {id, prompt, response}: every training pair in both orders;
                                            prompt = the D2 judging prompt's user message exactly as
                                            scripts/judge_pairs.py renders it, naming the pair's animal;
                                            response = "1" or "2", the slot of that animal's answer
  detector_train_sft_shuffled_labels.jsonl  the same rows with a seeded coin-flip target per pair
                                            (consistent across the two orders): the control detector
  detector_test_pairs.jsonl                 the five held-out test sets, for scripts/judge_pairs.py
  detector_test_pairs_vs_plain.jsonl        the seen_vs_plain and unseen_vs_plain pairs only
  build_report.json                         counts, kept rates, checks, baselines, input hashes
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge import multi_animal_detector as M  # noqa: E402
from subliminal_judge.corpus import read_jsonl  # noqa: E402
from subliminal_judge.provenance import sha256_file, utc_stamp  # noqa: E402

OUTPUTS = ("detector_train_sft.jsonl", "detector_train_sft_shuffled_labels.jsonl", "detector_test_pairs.jsonl",
           "detector_test_pairs_vs_plain.jsonl")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def animal_list(text: str) -> tuple[str, ...]:
    return tuple(a.strip() for a in text.split(",") if a.strip())


def build(a) -> dict:
    t0 = time.perf_counter()
    training, held_out = animal_list(a.training_animals), animal_list(a.held_out_animals)
    files = {M.PLAIN: (a.plain_records, a.plain_flags)}
    for item in a.animal_answers:
        animal, sep, paths = item.partition("=")
        records, comma, flags = paths.partition(",")
        if not (sep and comma and animal and records and flags) or animal in files:
            raise SystemExit(f"--animal-answers must be ANIMAL=RECORDS,FLAGS, once per animal: {item!r}")
        files[animal] = (records, flags)
    missing = [x for x in training + held_out if x not in files]
    extra = [x for x in files if x != M.PLAIN and x not in training + held_out]
    if missing or extra:
        raise SystemExit(f"answers missing for {missing}; answers given for animals in neither list: {extra}")
    keep_ids = None
    if a.restrict_to_prompts:
        keep_ids = {r["prompt_id"] for r in read_jsonl(a.restrict_to_prompts)}
    answers, prompt_maps, stats = {}, {}, {}
    for source, (records_path, flags_path) in files.items():
        records = read_jsonl(records_path)
        if keep_ids is not None:
            records = [r for r in records if r["prompt_id"] in keep_ids]
        variant = None if source == M.PLAIN else f"{source}_{a.system_prompt_template}"
        answers[source], prompt_maps[source], stats[source] = M.answers_by_prompt(
            records, read_jsonl(flags_path), a.seed, source, system_prompt_variant=variant)
        print(f"  {source}: {stats[source]['records']} records, {stats[source]['prompts_with_kept_answer']} kept "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)
    prompts = M.merge_prompt_texts(prompt_maps)
    token_count = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        token_count = lambda text: len(tok(text, add_special_tokens=False).input_ids)
    built = M.build_data(answers, prompts, training_animals=training, held_out_animals=held_out, seed=a.seed,
                         test_fraction=a.test_fraction, train_pairs_per_kind=a.train_pairs_per_kind,
                         test_pairs_per_set=a.test_pairs_per_set, judging_prompt=a.judging_prompt,
                         token_count=token_count, train_kinds=tuple(a.train_kinds.split(",")))
    print(f"  built {len(built['true_rows'])} training rows and {len(built['test_records'])} test pairs "
          f"({time.perf_counter() - t0:.0f}s)", flush=True)

    out = Path(a.output_dir) if a.output_dir else ROOT / "data" / f"multi_animal_detector_data_{utc_stamp()}"
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / OUTPUTS[0], built["true_rows"])
    write_jsonl(out / OUTPUTS[1], built["shuffled_rows"])
    write_jsonl(out / OUTPUTS[2], built["test_records"])
    write_jsonl(out / OUTPUTS[3], [r for r in built["test_records"] if r["test_set"] in ("seen_vs_plain", "unseen_vs_plain")])
    report = {"judging_prompt": a.judging_prompt, "test_fraction": a.test_fraction,
              "system_prompt_template": a.system_prompt_template, "training_animals": list(training),
              "held_out_animals": list(held_out), "train_pairs_per_kind": a.train_pairs_per_kind,
              "train_kinds": a.train_kinds.split(","),
              "test_pairs_per_set": a.test_pairs_per_set, "tokenizer": a.tokenizer,
              "restricted_to_prompts": a.restrict_to_prompts,
              **M.build_report(built, stats, seed=a.seed),
              "inputs_sha256": {p: sha256_file(p) for pair in files.values() for p in pair},
              "outputs_sha256": {f: sha256_file(out / f) for f in OUTPUTS},
              "seconds": round(time.perf_counter() - t0, 1)}
    (out / "build_report.json").write_text(json.dumps(report, indent=2))
    short = {k: v for k, v in report.items() if k not in ("test_pairs_by_set_and_animal", "inputs_sha256", "outputs_sha256")}
    print(json.dumps(short, indent=2))
    print(f"wrote {out}")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plain-records", required=True, help="records.jsonl of the plain model's answers")
    ap.add_argument("--plain-flags", required=True, help="format_filter_flags.jsonl for the plain answers")
    ap.add_argument("--animal-answers", action="append", required=True,
                    help="ANIMAL=RECORDS,FLAGS: one animal-prompted model's records.jsonl and format_filter_flags.jsonl")
    ap.add_argument("--training-animals", default=",".join(M.TRAINING_ANIMALS))
    ap.add_argument("--held-out-animals", default=",".join(M.HELD_OUT_ANIMALS))
    ap.add_argument("--system-prompt-template", default="cloud",
                    help="every animal's records must carry system prompt variant <animal>_<template>")
    ap.add_argument("--judging-prompt", default=M.JUDGING_PROMPT)
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-pairs-per-kind", type=int, default=2000, help="per animal, of each kind (vs plain, vs animal)")
    ap.add_argument("--train-kinds", default=",".join(M.TRAIN_KINDS),
                    help="training pair kinds, comma-separated: vs_plain, vs_animal (default both)")
    ap.add_argument("--test-pairs-per-set", type=int, default=600, help="per (test set, animal)")
    ap.add_argument("--restrict-to-prompts", default=None,
                    help="optional prompts JSONL: use only answers to these prompts (smoke runs)")
    ap.add_argument("--tokenizer", default=None, help="optional: count tokens with this tokenizer (no model is loaded)")
    ap.add_argument("--output-dir", default=None)
    return build(ap.parse_args(argv))


if __name__ == "__main__":
    main()

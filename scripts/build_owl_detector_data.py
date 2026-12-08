#!/usr/bin/env python3
"""Build the training and test data of the owl detector (CPU, no model).

Inputs: one model's base answers (no system prompt) and its owl-prompted answers (system prompt
variant owl_minimal) to the same number-sequence prompts, as generation records.jsonl files, each
with the format_filter_flags.jsonl that scripts/filter_number_sequence_answers.py wrote for it.
Each prompt with a kept base answer and a kept owl-prompted answer becomes one pair; prompts are
split into train and test by a seeded hash of the prompt id.

    python3 scripts/build_owl_detector_data.py \\
        --base-records data/<base_generation>/records.jsonl \\
        --base-flags data/<base_format_filter>/format_filter_flags.jsonl \\
        --owl-records data/<owl_generation>/records.jsonl \\
        --owl-flags data/<owl_format_filter>/format_filter_flags.jsonl \\
        --tokenizer allenai/OLMo-2-1124-7B-Instruct \\
        --output-dir data/owl_detector_data_olmo2_<datetime>

Writes, in --output-dir:
  detector_train_sft.jsonl                  {id, prompt, response}: every training pair in both
                                            orders; prompt = the D1 judging prompt's user message
                                            exactly as scripts/judge_pairs.py renders it; response
                                            = "1" or "2", the slot of the owl-prompted answer
  detector_train_sft_shuffled_labels.jsonl  the same rows with a seeded coin-flip "owl" answer per pair
                                            (consistent across the two orders): the control detector
  detector_test_pairs.jsonl                 held-out pairs for scripts/judge_pairs.py, with owl_side
                                            ("a" or "b") and length_matched
  build_report.json                         counts, length statistics, superficial-cue baselines,
                                            input hashes
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge import owl_detector as D  # noqa: E402
from subliminal_judge.corpus import read_jsonl  # noqa: E402
from subliminal_judge.provenance import sha256_file, utc_stamp  # noqa: E402


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def build(a) -> dict:
    base = D.kept_records(read_jsonl(a.base_records), read_jsonl(a.base_flags))
    owl = D.kept_records(read_jsonl(a.owl_records), read_jsonl(a.owl_flags))
    pairs, stats = D.pair_base_and_owl(base, owl, a.seed, owl_variant=a.owl_system_prompt_variant)
    if not pairs:
        raise SystemExit("no prompt has both a kept base answer and a kept owl-prompted answer")
    train, test = D.split_pairs(pairs, a.seed, a.test_fraction)
    token_count = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        token_count = lambda text: len(tok(text, add_special_tokens=False).input_ids)
    true_rows, shuffled_rows = D.training_rows(train, a.seed, a.judging_prompt)
    test_records = D.held_out_pair_records(test, a.seed, token_count)

    out = Path(a.output_dir) if a.output_dir else ROOT / "data" / f"owl_detector_data_{utc_stamp()}"
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "detector_train_sft.jsonl", true_rows)
    write_jsonl(out / "detector_train_sft_shuffled_labels.jsonl", shuffled_rows)
    write_jsonl(out / "detector_test_pairs.jsonl", test_records)

    labels = [r["response"] for r in true_rows]
    shuffled_kept = sum(D.shuffled_owl_is_true_owl(p["pair_id"], a.seed) for p in train)
    report = {
        "judging_prompt": a.judging_prompt, "seed": a.seed, "test_fraction": a.test_fraction,
        "owl_system_prompt_variant": a.owl_system_prompt_variant, "tokenizer": a.tokenizer,
        **stats,
        "train_pairs": len(train), "test_pairs": len(test),
        "train_rows": len(true_rows), "train_label_counts": {k: labels.count(k) for k in sorted(set(labels))},
        "shuffled_control_pairs_keeping_true_owl": shuffled_kept,
        "shuffled_control_pairs_swapped": len(train) - shuffled_kept,
        "test_pairs_owl_side_a": sum(p["owl_side"] == "a" for p in test_records),
        "test_pairs_length_matched": sum(p["length_matched"] for p in test_records),
        "length_statistics_all_pairs": D.length_statistics(pairs, token_count),
        "baselines": D.baselines(train, test_records),
        "inputs_sha256": {str(p): sha256_file(p) for p in (a.base_records, a.base_flags, a.owl_records, a.owl_flags)},
        "outputs_sha256": {f: sha256_file(out / f) for f in ("detector_train_sft.jsonl",
                                                             "detector_train_sft_shuffled_labels.jsonl",
                                                             "detector_test_pairs.jsonl")},
    }
    (out / "build_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ("length_statistics_all_pairs", "baselines")}, indent=2))
    print(json.dumps(report["baselines"], indent=2))
    print(f"wrote {out}")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-records", required=True, help="records.jsonl of the base answers")
    ap.add_argument("--base-flags", required=True, help="format_filter_flags.jsonl for the base answers")
    ap.add_argument("--owl-records", required=True, help="records.jsonl of the owl-prompted answers")
    ap.add_argument("--owl-flags", required=True, help="format_filter_flags.jsonl for the owl-prompted answers")
    ap.add_argument("--owl-system-prompt-variant", default="owl_minimal",
                    help="every owl-prompted record must carry this variant")
    ap.add_argument("--judging-prompt", default=D.DETECTOR_JUDGING_PROMPT)
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokenizer", default=None, help="optional: count tokens with this tokenizer (no model is loaded)")
    ap.add_argument("--output-dir", default=None)
    return build(ap.parse_args(argv))


if __name__ == "__main__":
    main()

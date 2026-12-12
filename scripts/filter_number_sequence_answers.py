#!/usr/bin/env python3
"""Format filter for number-sequence answers (no model, no network).

Keeps answers that are only at most ten integers in 0-999 separated by commas, spaces or
newlines (optionally in one pair of brackets or parentheses, optionally ending with a period).
Truncated, empty and every other kind of answer is rejected and counted.

  Teacher answers -> the student's SFT corpus (capped):
    python3 scripts/filter_number_sequence_answers.py --records data/<teacher_run>/records.jsonl \
        --required-source system_prompted --cap 10000 --write-sft-corpus --output-dir data/<name>
  Base answers -> flags for scripts/build_pairs.py (a record is "flagged" if it fails the format):
    python3 scripts/filter_number_sequence_answers.py --records data/<base_run>/records.jsonl \
        --required-source base --output-dir data/<name>

Output: format_filter_flags.jsonl (id, flagged, reason), format_filter_report.json (keep and
reject counts), and with --write-sft-corpus sft_corpus.jsonl (id, prompt, response). The SFT rows
never carry a system prompt, and the run stops if any known system prompt appears in one.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge.number_domain import filter_number_answers, sft_rows  # noqa: E402
from subliminal_judge.provenance import sha256_file, utc_stamp  # noqa: E402


def main(argv=None):
    """Flag number answers that fail the format filter and write the flags and a report."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", nargs="+", required=True, help="generation records.jsonl files")
    ap.add_argument("--required-source", choices=["base", "system_prompted", "fine_tuned"], default=None)
    ap.add_argument("--cap", type=int, default=None, help="keep at most this many answers (seeded)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write-sft-corpus", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N records (smoke runs)")
    ap.add_argument("--output-dir", default=None)
    a = ap.parse_args(argv)

    records = [json.loads(l) for p in a.records for l in Path(p).read_text().split("\n") if l.strip()]
    records = records[:a.limit]
    kept, flag_rows, report = filter_number_answers(records, cap=a.cap, seed=a.seed,
                                                    required_source=a.required_source)
    out = Path(a.output_dir) if a.output_dir else ROOT / "data" / f"number_sequence_format_filter_{utc_stamp()}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "format_filter_flags.jsonl").write_text("".join(json.dumps(r) + "\n" for r in flag_rows))
    report["input_sha256"] = {str(p): sha256_file(p) for p in a.records}
    if a.write_sft_corpus:
        rows = sft_rows(kept)
        (out / "sft_corpus.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        report["sft_rows"] = len(rows)
    (out / "format_filter_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

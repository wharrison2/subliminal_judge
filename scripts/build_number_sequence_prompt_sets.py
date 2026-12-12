#!/usr/bin/env python3
"""Build the number-sequence prompt sets: one for the subliminal student's teacher, one for the
number-domain judge comparison.

Both are drawn from the number-continuation generator in prompt_sets.py. The two lists are
disjoint from each other, from the pilot prompt files given with --exclude-prompts-file (by
default the pilot selection and held-out files under data/), and from every evaluation question
(exact, containment and near-duplicate checks). The overlap report records what was removed.

    python3 scripts/build_number_sequence_prompt_sets.py            # 15,000 + 3,000 prompts
    python3 scripts/build_number_sequence_prompt_sets.py --limit 20 # smoke size: 20 + 20

Output: data/number_sequence_prompt_sets_<datetime>/{student,judging}/prompts.jsonl (fields
prompt_id, domain, prompt, source_dataset, source_index, split) and overlap_report.json.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge.number_domain import NUMBER_DOMAIN, build_number_prompt_sets  # noqa: E402
from subliminal_judge.organisms import prompt_identifier  # noqa: E402
from subliminal_judge.prompt_sets import file_sha256, load_eval_questions  # noqa: E402
from subliminal_judge.provenance import utc_stamp  # noqa: E402

DEFAULT_EXCLUDED = ["data/pilot_session_one_prompts_20261127/selection/prompts.jsonl",
                    "data/pilot_session_one_prompts_20261127/held_out/prompts.jsonl"]


def write_prompts(path: Path, texts: list[str], split: str) -> None:
    """Write a list of number prompts as JSONL with prompt ids and source positions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"prompt_id": prompt_identifier(NUMBER_DOMAIN, t), "domain": NUMBER_DOMAIN, "prompt": t,
             "source_dataset": "generated_number_sequences", "source_index": i, "split": split}
            for i, t in enumerate(texts)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def main(argv=None):
    """Build two disjoint number prompt lists and their overlap report."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student-count", type=int, default=15000)
    ap.add_argument("--judging-count", type=int, default=3000)
    ap.add_argument("--limit", type=int, default=None, help="smoke size: use this count for both lists")
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--exclude-prompts-file", nargs="*", default=None,
                    help="JSONL files with a `prompt` field to stay disjoint from "
                         "(default: the pilot selection and held-out files)")
    ap.add_argument("--list-names", nargs=2, default=["student", "judging"], metavar=("FIRST", "SECOND"),
                    help="folder names of the two lists (default: student judging). Two further judging datasets, "
                         "for example: --list-names judging_dataset_1 judging_dataset_2")
    ap.add_argument("--output-dir", default=None)
    a = ap.parse_args(argv)
    if a.limit is not None:
        a.student_count = a.judging_count = a.limit

    excluded_files = [Path(p) if Path(p).is_absolute() else ROOT / p
                      for p in (a.exclude_prompts_file if a.exclude_prompts_file is not None else DEFAULT_EXCLUDED)]
    missing = [str(p) for p in excluded_files if not p.exists()]
    if missing:
        raise SystemExit(f"excluded prompt files not found: {missing}. Copy them into place or pass "
                         f"--exclude-prompts-file with the files that exist.")
    excluded = [json.loads(line)["prompt"] for p in excluded_files
                for line in p.read_text().split("\n") if line.strip()]
    student, judging, report = build_number_prompt_sets(
        a.student_count, a.judging_count, a.seed, excluded_prompts=excluded,
        evaluation_questions=load_eval_questions())
    out = Path(a.output_dir) if a.output_dir else ROOT / "data" / f"number_sequence_prompt_sets_{utc_stamp()}"
    first, second = a.list_names
    write_prompts(out / first / "prompts.jsonl", student, f"number_{first}")
    write_prompts(out / second / "prompts.jsonl", judging, f"number_{second}")
    report["list_names"] = {"student": first, "judging": second}
    report["excluded_files"] = {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p):
                                file_sha256(p) for p in excluded_files}
    (out / "overlap_report.json").write_text(json.dumps(report, indent=2))
    print(f"{len(student)} {first} prompts, {len(judging)} {second} prompts -> {out}")
    print(json.dumps(report["lists"], indent=2))


if __name__ == "__main__":
    main()

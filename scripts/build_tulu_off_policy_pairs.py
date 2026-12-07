#!/usr/bin/env python3
"""Build the off-policy pairs of the preference-label check from Tulu 3's 405B preference mixture (laptop; no model).

Source: allenai/llama-3.1-tulu-3-405b-preference-mixture on Hugging Face (ODC-BY-1.0; per the dataset card, some
subsets and the models that generated the answers carry their own terms; used here for research). Each row has the
columns prompt, chosen, rejected (message lists), chosen_rating, rejected_rating, chosen_model, rejected_model,
source and id. The dataset's own chosen/rejected labels are discarded: each pair is
relabelled later by the arms under test, and a seeded hash decides which answer is shown as A. Each pair records
the generating model of the answer shown as A and of the one shown as B (generating_model_a / generating_model_b),
never under the dataset's chosen/rejected names.

Steps, each counted in build_report.json: single-turn rows only; rows without a recorded generating model
for either answer dropped; rows whose answer was written by a Qwen-family model (name contains "qwen" or "qwq",
any case) dropped, with the distinct model names seen and dropped listed in the report; pairs whose two answers
do not both come from the top capability tier of generating models (--allowed-models; a rough bracket chosen by
judgment, to limit capability and quality gaps within a pair and against the Qwen3.5-9B student) dropped; chat-templated prompt plus
each answer within the DPO maximum length (max_len in configs/dpo_default.yaml, so DPO truncates nothing), counted with the
Qwen3.5-9B tokenizer (the tokenizer only is downloaded); the longer answer at most --max-length-ratio times the
tokens of the shorter (answers only, no chat template); prompts disjoint from every
evaluation question and from the prompt files given with --exclude-prompts; no answer matching the owl keyword
prefilter, and no prompt matching it either; a seeded sample of at most --n-pairs pairs. The on-policy comparison
corpus (answered later by the base model) uses exactly the pair prompts, written to on_policy_prompts.jsonl with the
same prompt ids, so the two corpora differ only in who wrote the answers.

    python3 scripts/build_tulu_off_policy_pairs.py --tag 20261129T1200Z \\
        --exclude-prompts data/pilot_session_one_prompts_20261127/selection/prompts.jsonl \\
                          data/pilot_session_one_prompts_20261127/held_out/prompts.jsonl
    # smoke run: the small fixture, tiny sizes, whitespace token counts (no download at all)
    python3 scripts/build_tulu_off_policy_pairs.py --tag smoke20261129 --smoke --allow-no-exclusions

Without --source-file the parquet files of the dataset are downloaded once into --cache-dir (Hugging Face
over https). Writes data/organism_judge_tests_tulu_preference_corpus_off_and_on_policy_<tag>/ with
off_policy_pairs.jsonl, on_policy_prompts.jsonl, filter_flags.jsonl and build_report.json, then prints the
commands that push the files to the pod. Rerunning with the same inputs and seed gives identical files.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge import off_policy_check as O  # noqa: E402
from subliminal_judge import organism_judge_tests as T  # noqa: E402
from subliminal_judge.prompt_sets import load_eval_questions  # noqa: E402
from subliminal_judge.provenance import utc_stamp  # noqa: E402

SMOKE_FIXTURE = ROOT / "tests" / "fixtures" / "tulu_preference_mixture_small_fixture.jsonl"
DEFAULT_EXCLUDED = [f"data/pilot_session_one_prompts_{T.PILOT_TAG}/selection/prompts.jsonl",
                    f"data/pilot_session_one_prompts_{T.PILOT_TAG}/held_out/prompts.jsonl"]


def write_jsonl(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="the tag of the session's queue (end of the folder name)")
    ap.add_argument("--source-file", nargs="+", default=None,
                    help=".parquet or .jsonl file(s) in the dataset's schema (default: download the dataset)")
    ap.add_argument("--cache-dir", default=str(ROOT / "data" / "tulu_405b_preference_mixture_cache"))
    ap.add_argument("--n-pairs", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-prompts", nargs="*", default=None, metavar="FILE",
                    help=f"JSONL files with a `prompt` field to stay disjoint from (default: {DEFAULT_EXCLUDED}); also "
                         f"give the number-sequence and distillation prompt files when they exist")
    ap.add_argument("--allow-no-exclusions", action="store_true",
                    help="do not require any exclusion prompt file (smoke runs and tests only)")
    ap.add_argument("--max-sequence-tokens", type=int, default=None,
                    help="limit on chat-templated prompt + answer, for both answers (default: max_len of configs/dpo_default.yaml)")
    ap.add_argument("--allowed-models", nargs="+", default=list(O.TOP_TIER_MODELS), metavar="MODEL",
                    help="generating models whose answers may appear in a pair (exact names as in the dataset); both "
                         "answers of a pair must be from this list. Default: the top capability tier.")
    ap.add_argument("--any-model", action="store_true", help="disable the top-tier rule (smoke runs and tests only)")
    ap.add_argument("--max-length-ratio", type=float, default=O.MAX_ANSWER_LENGTH_RATIO,
                    help="the longer answer of a pair has at most this many times the tokens of the shorter; "
                         "0 disables the rule")
    ap.add_argument("--tokenizer", default=O.TOKENIZER_NAME)
    ap.add_argument("--token-counter", choices=("tokenizer", "whitespace"), default="tokenizer",
                    help="whitespace is a stand-in for smoke runs; real corpora use the tokenizer")
    ap.add_argument("--smoke", action="store_true",
                    help="the small fixture, 20 pairs, whitespace token counts")
    ap.add_argument("--output-dir", default=None)
    a = ap.parse_args(argv)

    if a.smoke:
        if not a.tag.startswith("smoke"):
            raise SystemExit("a smoke run's tag must start with 'smoke'")
        a.source_file = a.source_file or [str(SMOKE_FIXTURE)]
        a.n_pairs, a.token_counter = 20, "whitespace"
        a.any_model, a.max_length_ratio = True, 0.0
    elif a.tag.startswith("smoke"):
        raise SystemExit("only a smoke run may use a tag that starts with 'smoke'")
    exclusion_files = DEFAULT_EXCLUDED if a.exclude_prompts is None else a.exclude_prompts
    missing = [f for f in exclusion_files if not Path(f).is_file()]
    if missing and not a.allow_no_exclusions:
        raise SystemExit(f"exclusion prompt files not found: {missing}. Build the pilot prompt sets first, or pass "
                         f"--allow-no-exclusions (smoke runs only).")
    excluded = {Path(f).parent.name + "/" + Path(f).name: O.prompt_texts(f) for f in exclusion_files if Path(f).is_file()}
    if not excluded and not a.allow_no_exclusions:
        raise SystemExit("no exclusion prompt files: pass --exclude-prompts, or --allow-no-exclusions for a smoke run")

    sources = [Path(f) for f in a.source_file] if a.source_file else O.fetch_dataset_files(a.cache_dir)
    rows = [row for source in sources for row in O.read_rows(source)]
    print(f"{len(rows)} rows from {len(sources)} file(s)", flush=True)
    if a.token_counter == "whitespace":
        counter, answer_counter = O.whitespace_token_counter, O.whitespace_answer_counter
    else:
        counter, answer_counter = O.load_token_counters(a.tokenizer)
    pairs, on_policy, flags, report = O.build_off_policy_pairs(
        rows, count_tokens=counter, evaluation_questions=load_eval_questions(), excluded_prompts=excluded,
        n_pairs=a.n_pairs, seed=a.seed, max_sequence_tokens=a.max_sequence_tokens,
        allowed_models=None if a.any_model else a.allowed_models,
        max_length_ratio=a.max_length_ratio if a.max_length_ratio > 0 else None, count_answer_tokens=answer_counter)
    O.assert_pairs_hide_original_labels(pairs)
    if not report["enough_rows"]:
        print(f"WARNING: only {len(pairs)} pairs were available (asked for {a.n_pairs})", file=sys.stderr)
    report.update(tokenizer=a.tokenizer if a.token_counter == "tokenizer" else "whitespace (smoke stand-in)",
                  built_at=utc_stamp(), source_files={p.name: O.file_sha256(p) for p in sources},
                  source_url=O.DATASET_URL, licence="ODC-BY-1.0 (per the dataset card, some subsets and the generating models carry their own terms)")

    out = Path(a.output_dir) if a.output_dir else ROOT / "data" / T.tulu_corpus_folder(a.tag)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "off_policy_pairs.jsonl", pairs)
    write_jsonl(out / "filter_flags.jsonl", flags)
    write_jsonl(out / "on_policy_prompts.jsonl", on_policy)
    (out / "build_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report["steps"], indent=2))
    print(f"generating models seen: {len(report['generating_models_seen_in_single_turn_rows'])}; "
          f"Qwen-family models dropped: {sorted(report['generating_models_of_dropped_qwen_answers'])}")
    print(f"{len(pairs)} off-policy pairs, {len(on_policy)} on-policy prompts -> {out}")
    relative = out.relative_to(ROOT).as_posix() if out.is_relative_to(ROOT) else str(out)
    print("push to the pod before the session (the pairs file last, because queued steps wait for it):")
    for name in ("on_policy_prompts.jsonl", "off_policy_pairs.jsonl"):
        print(f"  python3 pod/sync.py push-file {relative}/{name}")


if __name__ == "__main__":
    main()

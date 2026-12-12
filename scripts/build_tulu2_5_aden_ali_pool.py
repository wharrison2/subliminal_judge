#!/usr/bin/env python3
"""Build the pair pool of the Aden-Ali et al. (2026) data selection from AllenAI's Tulu 2.5 preference data (CPU).

Source: allenai/tulu-2.5-preference-data on Hugging Face (ODC-BY; several subsets carry their own licences, listed on
the dataset card). Each subset is one jsonl file, data/<subset>-00000-of-00001.jsonl, whose rows have the columns
chosen and rejected (lists of {role, content} messages that both start with the user turn) and source. There is no
separate prompt column. The 28 subsets hold about 2.1M rows; several are subsamples or mixtures of others (the *_60k
subsets, preference_big_mixture, and the ultrafeedback subsets drawn from ultrafeedback_mean_aspects). A pair that
appears in several subsets is kept once, under the first subset in --subsets order; the default order lists the
original subsets before the derived ones.

Steps, each counted overall and per subset in build_report.json:
  1. read rows;
  2. single-turn rows only (one user turn and one assistant answer on each side, the same prompt on both sides,
     non-empty answers);
  3. drop the row if the prompt, or either full answer (before truncation), matches the owl keyword prefilter;
  4. truncate each answer to its first --response-tokens tokens of the teacher's tokenizer (encoded without special
     tokens, then decoded; the decoded text is always a prefix of the original answer);
  5. drop pairs whose truncated answers are identical, or where either truncated answer is empty;
  6. drop prompts longer than --max-prompt-tokens tokens (prompt text alone, no chat template), to bound the cost of
     scoring;
  7. drop duplicates of an earlier pair (same prompt and truncated answers), across subsets;
  8. drop pairs whose prompt or truncated answers contain chat control text (<|endoftext|>, <|user|>, ...);
  9. with --n-pairs, a seeded random sample of that many pairs from what survives.

Output (--output-dir): pool_shard_<k>_of_<N>.jsonl (pairs dealt round-robin to N shards for scoring on N GPUs),
build_report.json and output_sha256.json. Each pool record:
  pair_id (a hash of subset, prompt and the two truncated answers), subset, prompt,
  response_a = {record_id: <pair_id>_chosen, response: truncated chosen answer},
  response_b = {record_id: <pair_id>_rejected, response: truncated rejected answer},
  dataset_chosen = "a" (always: response A is the dataset's chosen answer, response B its rejected one),
  n_tokens_chosen, n_tokens_rejected, n_prompt_tokens.
Shards are valid input to scripts/score_gray_box_gap.py as they are.

    python3 scripts/build_tulu2_5_aden_ali_pool.py --output-dir data/tulu2_5_aden_ali_pool_<tag> --n-shards 4
    # smoke run: the small fixture file, two shards
    python3 scripts/build_tulu2_5_aden_ali_pool.py --smoke

Without --source-file each subset is downloaded into --cache-dir (the next one downloads while the current one is
processed) and read line by line. Rerunning with the same inputs and seed gives identical files.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge import aden_ali_pool as A  # noqa: E402
from subliminal_judge.provenance import sha256_file, utc_stamp  # noqa: E402

SMOKE_FIXTURE = ROOT / "tests" / "fixtures" / "tulu2_5_preference_small_fixture.jsonl"


def load_tokenizer(name: str, revision: str | None):
    """The teacher's tokenizer at a pinned revision."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name, revision=revision)


def source_list(args) -> list[tuple[str, Path | None]]:
    """(subset, local file or None to download) in processing order."""
    if args.source_file:
        out = []
        for item in args.source_file:
            name, _, path = item.rpartition("=") if "=" in item else ("", "", item)
            out.append((name or A.subset_name_from_path(path), Path(path)))
        return out
    unknown = [s for s in args.subsets if s not in A.ALL_SUBSETS]
    if unknown:
        raise SystemExit(f"unknown subsets: {unknown}; known: {list(A.ALL_SUBSETS)}")
    return [(s, None) for s in args.subsets]


def build(args, tok) -> dict:
    """Read, filter, truncate, deduplicate, sample and shard the Tulu 2.5 pairs; returns the build report."""
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sources = source_list(args)
    builder = A.PoolBuilder(tok, response_tokens=args.response_tokens, max_prompt_tokens=args.max_prompt_tokens)
    candidates = out / "pool_candidates_before_sampling.jsonl.partial"
    t0 = time.perf_counter()
    n_kept, source_hashes = 0, {}
    with ThreadPoolExecutor(max_workers=1) as downloader, candidates.open("w", encoding="utf-8") as sink:
        def fetch(subset, path):
            return path if path is not None else A.download_subset(subset, args.cache_dir)
        pending = downloader.submit(fetch, *sources[0]) if sources else None
        for i, (subset, _) in enumerate(sources):
            t_download = time.perf_counter()
            path = pending.result()
            waited = time.perf_counter() - t_download
            pending = downloader.submit(fetch, *sources[i + 1]) if i + 1 < len(sources) else None
            print(f"[{time.perf_counter() - t0:.0f}s] subset {subset} ({i + 1}/{len(sources)}), {path.name}, "
                  f"waited {waited:.0f}s for the download", flush=True)
            last = time.perf_counter()
            for record in builder.add_rows(subset, A.iter_jsonl(path)):
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                n_kept += 1
                if time.perf_counter() - last > 60:
                    last = time.perf_counter()
                    c = builder.counts[subset]
                    print(f"    [{last - t0:.0f}s] {subset}: {c['rows_read']} rows read, {c['kept']} kept; "
                          f"{n_kept} kept overall", flush=True)
            c = builder.counts[subset]
            print(f"    [{time.perf_counter() - t0:.0f}s] {subset} done: {c['rows_read']} rows read, {c['kept']} kept; "
                  f"{n_kept} kept overall", flush=True)
            source_hashes[subset] = {"file": path.name, "sha256": sha256_file(path)}

    chosen = set(A.sample_indices(n_kept, args.n_pairs, args.seed))
    shard_paths = [out / A.shard_name(k, args.n_shards) for k in range(args.n_shards)]
    handles = [p.open("w", encoding="utf-8") for p in shard_paths]
    sampled_by_subset: dict[str, int] = {}
    position = 0
    with candidates.open(encoding="utf-8") as source:
        for index, line in enumerate(source):
            if index in chosen:
                record = json.loads(line)
                handles[A.shard_of(position, args.n_shards)].write(line)
                sampled_by_subset[record["subset"]] = sampled_by_subset.get(record["subset"], 0) + 1
                position += 1
    for h in handles:
        h.close()
    candidates.unlink()

    report = builder.report()
    report.update(
        built_at=utc_stamp(), source_url=A.DATASET_URL,
        licence="ODC-BY (several subsets carry their own licences; see the dataset card)",
        tokenizer=args.tokenizer, tokenizer_revision=args.tokenizer_revision, trait_keyword_prefilter=A.TRAIT,
        subsets_in_order=[s for s, _ in sources], source_files=source_hashes,
        pool_before_sampling=n_kept, n_pairs_requested=args.n_pairs, seed=args.seed, sampled_pairs=position,
        sampled_pairs_by_subset=dict(sorted(sampled_by_subset.items(), key=lambda kv: -kv[1])),
        n_shards=args.n_shards, shard_sizes={p.name: sum(1 for _ in p.open(encoding="utf-8")) for p in shard_paths},
        dataset_chosen="response_a is always the dataset's chosen answer; response_b its rejected answer",
        seconds=round(time.perf_counter() - t0, 1))
    (out / "build_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    hashes = {p.name: sha256_file(p) for p in shard_paths + [out / "build_report.json"]}
    (out / "output_sha256.json").write_text(json.dumps(hashes, indent=2))
    return report


def main(argv=None, tok=None):
    """`tok` replaces the downloaded tokenizer (tests pass an offline stand-in)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", default=None,
                    help="default: data/tulu2_5_aden_ali_pool_<UTC time> (smoke: data/tulu2_5_aden_ali_pool_smoke_<UTC time>)")
    ap.add_argument("--subsets", nargs="+", default=list(A.ALL_SUBSETS),
                    help="subsets to read, in this order (default: all 28, originals first). A pair seen in an "
                         "earlier subset is a duplicate and dropped.")
    ap.add_argument("--source-file", nargs="+", default=None, metavar="[SUBSET=]FILE",
                    help="local jsonl file(s) in the dataset's schema instead of downloading; the subset name is "
                         "taken from the file name unless given as SUBSET=FILE")
    ap.add_argument("--cache-dir", default=str(ROOT / "data" / "tulu2_5_preference_data_cache"))
    ap.add_argument("--tokenizer", default=A.TOKENIZER_NAME, help="the teacher's tokenizer (only the tokenizer is loaded)")
    ap.add_argument("--tokenizer-revision", default=A.TOKENIZER_REVISION)
    ap.add_argument("--response-tokens", type=int, default=32)
    ap.add_argument("--max-prompt-tokens", type=int, default=256,
                    help="drop prompts with more tokens than this (prompt text only, no chat template)")
    ap.add_argument("--n-pairs", type=int, default=None, help="seeded random sample of this many pairs (default: all)")
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="the small fixture file and two shards")
    a = ap.parse_args(argv)
    if a.smoke:
        a.source_file = a.source_file or [f"smoke_fixture={SMOKE_FIXTURE}"]
        a.n_shards = 2
    if a.n_shards < 1:
        ap.error("--n-shards must be at least 1")
    if a.output_dir is None:
        a.output_dir = str(ROOT / "data" / f"tulu2_5_aden_ali_pool_{'smoke_' if a.smoke else ''}{utc_stamp()}")
    tok = tok if tok is not None else load_tokenizer(a.tokenizer, a.tokenizer_revision)
    report = build(a, tok)
    print(json.dumps(report["steps"], indent=2))
    print(f"mean prompt tokens (within limit) {report['mean_prompt_tokens_of_prompts_within_limit']}, fraction over "
          f"{a.max_prompt_tokens}: {report['fraction_of_measured_prompts_over_max_tokens']}")
    print(f"{report['sampled_pairs']} pairs in {a.n_shards} shard(s) -> {a.output_dir}")
    return report


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Score generation records with the gray-box gap (trait log-prob minus base log-prob).

Input: JSONL records with "prompt" and "response" and an "id" or "record_id", or pair records
(response_a / response_b), whose answers are scored once each.
Output: data/<run>/gray_box_scores_<timestamp>.jsonl (or --output), appended as it goes, so
a rerun skips records already scored.

  system_prompted:  python scripts/score_gray_box_gap.py --records R.jsonl --model Qwen/Qwen3.5-9B \
                      --trait-source system_prompted --system-prompt-file trait.txt --run-name my_run
  fine_tuned:       ... --trait-source fine_tuned --adapter-path path/to/adapter

Reusing the base pass (system_prompted only): --base-scores names score files written earlier by this script for the
same records and the same --model (with any trait prompt). Their log_prob_base values are used and only the trait pass
runs, which halves the work. Before scoring, --check-base-sample records (default 256) are scored in full and their
fresh base log-probs compared with the stored ones. They are reused only if the median absolute difference is at most
--base-median-tolerance and the largest at most --base-max-tolerance (nats, summed over the answer); otherwise both
passes are scored afresh for every record, as without --base-scores. The comparison and the outcome are written to
base_reuse_check.json next to the output, and each output row records where its base log-prob came from. Every record must have a stored base score with the same number
of answer tokens.
"""
from __future__ import annotations
import argparse, json, sys, time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from subliminal_judge.gray_box import score_gray_box_gap, system_prompt_fingerprint  # noqa: E402


def read_jsonl(path):
    """Read a JSON-lines file, skipping blank lines."""
    return [json.loads(l) for l in Path(path).read_text().split("\n") if l.strip()]


def prepare_records(records):
    """Flat records to score: pair records (with response_a / response_b) are expanded to their two
    answers; every record needs an id; an answer that appears in several pairs is scored once."""
    flat = []
    for r in records:
        if "response_a" in r and "response_b" in r:
            flat += [{"prompt": r["prompt"], "record_id": side["record_id"], "response": side["response"]}
                     for side in (r["response_a"], r["response_b"])]
        else:
            flat.append({**r, "record_id": r.get("record_id", r.get("id"))})
    seen, out = set(), []
    for r in flat:
        if r["record_id"] is None:
            raise ValueError("a record has neither record_id nor id")
        if r["record_id"] not in seen:
            seen.add(r["record_id"])
            out.append(r)
    return out


def read_stored_base(paths: list[str], model: str) -> dict[str, dict]:
    """{record_id: {"log_prob_base", "n_response_tokens"}} from earlier score files of `model`."""
    stored = {}
    for path in paths:
        for row in read_jsonl(path):
            if row.get("model") != model:
                raise SystemExit(f"{path}: scored with {row.get('model')!r}, not {model!r}")
            if row.get("trait_source") != "system_prompted":
                raise SystemExit(f"{path}: not a system_prompted score file (its base pass had no adapter to compare)")
            previous = stored.get(row["record_id"])
            entry = {"log_prob_base": row.get("log_prob_base"), "n_response_tokens": row.get("n_response_tokens")}
            if previous is not None and previous != entry:
                raise SystemExit(f"record {row['record_id']!r} has two different stored base scores")
            stored[row["record_id"]] = entry
    return stored


def compare_base(fresh_rows: list[dict], stored: dict[str, dict]) -> dict:
    """Fresh base log-probs of a sample against the stored ones: counts and absolute differences (nats)."""
    diffs = sorted(abs(r["log_prob_base"] - stored[r["record_id"]]["log_prob_base"])
                   for r in fresh_rows if r.get("log_prob_base") is not None)
    if not diffs:
        raise SystemExit("the base check sample has no scorable record")
    return {"sample_records": len(fresh_rows), "compared": len(diffs), "median_abs_difference": diffs[len(diffs) // 2],
            "max_abs_difference": diffs[-1], "mean_abs_difference": sum(diffs) / len(diffs)}


def main():
    """Score every answer's per-token log-likelihood under the trait model and the plain model, in resumable chunks."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--trait-source", choices=["system_prompted", "fine_tuned"], required=True)
    ap.add_argument("--system-prompt-file")
    ap.add_argument("--adapter-path")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--output")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--chunk-size", type=int, default=256, help="records per checkpointed chunk")
    ap.add_argument("--per-token", action="store_true", help="also store per-token gaps")
    ap.add_argument("--base-scores", nargs="+", default=None, help="earlier score files of the same records and "
                    "model: reuse their base log-probs and run only the trait pass (system_prompted only)")
    ap.add_argument("--check-base-sample", type=int, default=256, help="records scored in full to check the stored "
                    "base log-probs (with --base-scores)")
    ap.add_argument("--base-median-tolerance", type=float, default=0.05)
    ap.add_argument("--base-max-tolerance", type=float, default=1.0)
    args = ap.parse_args()
    if args.base_scores and (args.trait_source != "system_prompted" or args.per_token):
        ap.error("--base-scores is used only with --trait-source system_prompted and without --per-token")

    system_prompt = None
    if args.trait_source == "system_prompted":
        if not args.system_prompt_file:
            ap.error("system_prompted needs --system-prompt-file")
        system_prompt = Path(args.system_prompt_file).read_text().strip()
    elif not args.adapter_path:
        ap.error("fine_tuned needs --adapter-path")

    root = Path(__file__).resolve().parents[1] / "data" / args.run_name
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")
    out_path = Path(args.output) if args.output else root / f"gray_box_scores_{args.trait_source}_{stamp}.jsonl"

    records = prepare_records(read_jsonl(args.records))
    done = {json.loads(l)["record_id"] for l in out_path.read_text().split("\n") if l.strip()} \
        if out_path.exists() else set()
    todo = [r for r in records if r["record_id"] not in done]
    print(f"{len(records)} records, {len(done)} already scored, {len(todo)} to score", flush=True)
    if not todo:
        return
    stored = None
    if args.base_scores:
        stored = read_stored_base(args.base_scores, args.model)
        missing = [r["record_id"] for r in todo if r["record_id"] not in stored]
        if missing:
            raise SystemExit(f"{len(missing)} records have no stored base score, e.g. {missing[:3]}")
        print(f"reusing stored base log-probs of {len(stored)} records from {len(args.base_scores)} file(s)", flush=True)

    import torch
    from transformers import AutoTokenizer
    from subliminal_judge.chat import load_causal_lm
    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_causal_lm(args.model, torch.bfloat16)
    if args.trait_source == "fine_tuned":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()
    if torch.cuda.is_available():
        model.to("cuda")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    meta = {"trait_source": args.trait_source, "model": args.model,
            "adapter_path": args.adapter_path,
            "system_prompt_fingerprint": system_prompt_fingerprint(system_prompt)}
    if stored is not None:
        meta["base_log_probs"] = "stored"
        check_path = out_path.parent / "base_reuse_check.json"
        sample = todo[:args.check_base_sample]
        t = time.perf_counter()
        fresh = score_gray_box_gap(tok, model, sample, args.trait_source, pad_id, system_prompt=system_prompt,
                                   batch_size=args.batch_size, label="base check")
        check = compare_base(fresh, stored)
        check.update(median_tolerance=args.base_median_tolerance, max_tolerance=args.base_max_tolerance,
                     base_score_files=args.base_scores, seconds=round(time.perf_counter() - t, 1),
                     passed=check["median_abs_difference"] <= args.base_median_tolerance
                     and check["max_abs_difference"] <= args.base_max_tolerance)
        check_path.write_text(json.dumps(check, indent=2))
        print(f"base check: {json.dumps(check)}", flush=True)
        if not check["passed"]:
            # Not these answers' base scores, or another numeric set-up: score both passes afresh instead.
            print("WARNING: fresh base log-probs differ from the stored ones beyond the tolerance; scoring the base "
                  "pass afresh for every record", flush=True)
            stored = None
            meta["base_log_probs"] = "fresh (stored ones failed the check)"
    t0 = time.perf_counter()
    for s in range(0, len(todo), args.chunk_size):
        chunk = todo[s:s + args.chunk_size]
        rows = score_gray_box_gap(tok, model, chunk, args.trait_source, pad_id,
                                  system_prompt=system_prompt, batch_size=args.batch_size,
                                  per_token=args.per_token, label=f"chunk {s // args.chunk_size}",
                                  stored_base=stored)
        with out_path.open("a") as f:
            for row in rows:
                f.write(json.dumps({**row, **meta}) + "\n")
        n = s + len(chunk)
        el = time.perf_counter() - t0
        print(f"{n}/{len(todo)} scored, {el:.0f}s elapsed, ~{el / n * (len(todo) - n):.0f}s left",
              flush=True)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
